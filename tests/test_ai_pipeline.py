"""The AI extraction pipeline: Azure Vision OCR, Azure OpenAI extraction, grounding.

No network. Both Azure clients take an injected ``httpx`` transport, so the
tests script the services' answers — including the ways they fail — and check
what the pipeline makes of them. The grounding tests are the point: a model
that invents a GSTIN must not get it into the invoice draft.
"""

from __future__ import annotations

import io
import json
from collections.abc import AsyncGenerator
from typing import Any

import httpx
import pytest
import pytest_asyncio
from httpx import AsyncClient

from app.config import get_settings
from app.core import pipelines
from app.core.azure_vision_engine import AzureVisionEngine
from app.core.llm_extractor import AzureOpenAIExtractor, LlmExtractionError, build_user_message
from app.core.ocr_engine import OcrLine, get_ocr_engine
from app.exceptions import BadRequestError, ServiceUnavailableError
from app.main import app
from app.services import document_service, llm_fields, ocr_service
from app.services.document_classifier import DocumentKind
from app.services.ocr_service import OcrDocument, OcrPage
from tests.test_gaps import FakeEngine, make_png, upload

SUPPLIER_GSTIN = "27AAPFU0939F1ZV"
BUYER_GSTIN = "07AAGFF2194N1Z1"
INVENTED_GSTIN = "29AAACR5055K1Z3"  # checksum-valid, but not on the page

OCR_TEXT = f"""TAX INVOICE
Acme Supplies Pvt Ltd
GSTIN: {SUPPLIER_GSTIN}
Plot 4, MIDC, Pune, Maharashtra 411001
Invoice No: INV-2026-0042    Date: 02/09/2026
Bill To: Bharat Traders
GSTIN: {BUYER_GSTIN}
Connaught Place, New Delhi 110001
Place of Supply: 07 - Delhi
Sl  Description        HSN     Qty  Rate     Amount
1   Office chair       9401    10   500.00   5,000.00
2   Desk lamp          9405    4    250.00   1,000.00
Taxable Value: 6,000.00
IGST @ 18%: 1,080.00
Total Invoice Value: 7,080.00
"""

MODEL_PAYLOAD: dict[str, Any] = {
    "document": {
        "document_type": "tax_invoice",
        "document_type_label": "TAX INVOICE",
        "invoice_number": "INV-2026-0042",
        "invoice_date": "2026-09-02",
        "irn": None,
        "supply_type": "B2B",
        "place_of_supply": "07 - Delhi",
        "reverse_charge": False,
        "currency": "INR",
    },
    "supplier": {"name": "Acme Supplies Pvt Ltd", "gstin": SUPPLIER_GSTIN, "address": "Plot 4, MIDC, Pune, Maharashtra 411001", "state": "Maharashtra", "pincode": "411001"},
    "buyer": {"name": "Bharat Traders", "gstin": BUYER_GSTIN, "address": "Connaught Place, New Delhi 110001", "pincode": "110001"},
    "ship_to": {"name": None, "gstin": None},
    "line_items": [
        {"description": "Office chair", "hsn_sac": "9401", "quantity": 10, "unit": None, "unit_price": 500, "gst_rate": 18, "line_total": 5000},
        {"description": "Desk lamp", "hsn_sac": "9405", "quantity": 4, "unit_price": 250, "gst_rate": 18, "line_total": 1000},
    ],
    "totals": {"taxable_amount": 6000, "igst": 1080, "cgst": None, "sgst": None, "total_invoice_value": 7080},
    "notes": [],
}


def _chat_response(payload: Any, *, fenced: bool = False, finish: str = "stop") -> dict[str, Any]:
    content = json.dumps(payload) if not isinstance(payload, str) else payload
    if fenced:
        content = f"```json\n{content}\n```"
    return {
        "model": "gpt-4.1-2025-04-14",
        "choices": [{"finish_reason": finish, "message": {"role": "assistant", "content": content}}],
        "usage": {"prompt_tokens": 800, "completion_tokens": 300},
    }


class ScriptedOpenAI:
    """An Azure OpenAI that answers from a list, one response per call."""

    def __init__(self, *responses: httpx.Response) -> None:
        self.responses = list(responses)
        self.requests: list[httpx.Request] = []

    def handle(self, request: httpx.Request) -> httpx.Response:
        """Answers in order, then repeats the last answer.

        Repeating matters where a background task and the test itself both reach
        the model: the test is about what the pipeline makes of an answer, not
        about how many times it was asked.
        """
        self.requests.append(request)
        return self.responses.pop(0) if len(self.responses) > 1 else self.responses[0]

    def extractor(self, **kwargs: Any) -> AzureOpenAIExtractor:
        return AzureOpenAIExtractor(
            "https://example.openai.azure.com/", "key", "gpt-4.1", transport=httpx.MockTransport(self.handle), **kwargs
        )


# -- Azure OpenAI client -------------------------------------------------------------


def test_extractor_sends_the_prompt_and_parses_json() -> None:
    scripted = ScriptedOpenAI(httpx.Response(200, json=_chat_response(MODEL_PAYLOAD)))
    result = scripted.extractor().extract(OCR_TEXT, filename="inv.pdf")

    assert result.payload["document"]["invoice_number"] == "INV-2026-0042"
    assert result.prompt_tokens == 800 and result.model.startswith("gpt-4.1")
    request = scripted.requests[0]
    assert request.url.path == "/openai/deployments/gpt-4.1/chat/completions"
    assert request.url.params["api-version"] == "2024-10-21"
    assert request.headers["api-key"] == "key"
    body = json.loads(request.content)
    assert body["temperature"] == 0 and body["response_format"] == {"type": "json_object"}
    assert body["messages"][1]["content"] == build_user_message(OCR_TEXT, "inv.pdf")
    assert "<<<DOCUMENT" in body["messages"][1]["content"]


def test_extractor_tolerates_fenced_json() -> None:
    scripted = ScriptedOpenAI(httpx.Response(200, json=_chat_response(MODEL_PAYLOAD, fenced=True)))
    assert scripted.extractor().extract(OCR_TEXT).payload["totals"]["igst"] == 1080


def test_extractor_retries_rate_limits_then_succeeds() -> None:
    scripted = ScriptedOpenAI(
        httpx.Response(429, headers={"Retry-After": "0"}, json={"error": {"code": "429", "message": "slow down"}}),
        httpx.Response(200, json=_chat_response(MODEL_PAYLOAD)),
    )
    assert scripted.extractor().extract(OCR_TEXT).payload["supplier"]["gstin"] == SUPPLIER_GSTIN
    assert len(scripted.requests) == 2


def test_extractor_reports_bad_key_and_missing_deployment() -> None:
    with pytest.raises(ServiceUnavailableError, match="rejected the key"):
        ScriptedOpenAI(httpx.Response(401, json={"error": {"code": "401", "message": "denied"}})).extractor().extract("x")
    with pytest.raises(ServiceUnavailableError, match="deployment not found"):
        ScriptedOpenAI(httpx.Response(404, json={"error": {"code": "DeploymentNotFound", "message": "no"}})).extractor().extract("x")


def test_extractor_rejects_non_json_answers() -> None:
    scripted = ScriptedOpenAI(httpx.Response(200, json=_chat_response("Sorry, I cannot help with that.")))
    with pytest.raises(LlmExtractionError, match="not JSON"):
        scripted.extractor().extract(OCR_TEXT)


def test_extractor_reports_content_filter() -> None:
    scripted = ScriptedOpenAI(httpx.Response(200, json=_chat_response("", finish="content_filter")))
    with pytest.raises(LlmExtractionError, match="content filter"):
        scripted.extractor().extract(OCR_TEXT)


def test_extractor_refuses_to_start_unconfigured() -> None:
    with pytest.raises(ServiceUnavailableError, match="not configured"):
        AzureOpenAIExtractor("", "", "gpt-4.1")


# -- Azure Vision client ---------------------------------------------------------------

READ_RESULT = {
    "status": "succeeded",
    "analyzeResult": {
        "version": "3.2.0",
        "readResults": [
            {
                "page": 1, "angle": 0.0, "width": 8.5, "height": 11.0, "unit": "inch",
                "lines": [
                    {"boundingBox": [1.0, 1.0, 3.0, 1.0, 3.0, 1.3, 1.0, 1.3], "text": "TAX INVOICE",
                     "words": [{"text": "TAX", "confidence": 0.99}, {"text": "INVOICE", "confidence": 0.97}]},
                    {"boundingBox": [1.0, 2.0, 4.0, 2.0, 4.0, 2.3, 1.0, 2.3], "text": f"GSTIN: {SUPPLIER_GSTIN}",
                     "words": [{"text": "GSTIN:", "confidence": 0.9}, {"text": SUPPLIER_GSTIN, "confidence": 0.8}]},
                ],
            }
        ],
    },
}


class ScriptedVision:
    def __init__(self, *, polls_before_done: int = 1, submit_status: int = 202, final: dict[str, Any] | None = None) -> None:
        self.polls_before_done = polls_before_done
        self.submit_status = submit_status
        self.final = final or READ_RESULT
        self.requests: list[httpx.Request] = []

    def handle(self, request: httpx.Request) -> httpx.Response:
        self.requests.append(request)
        if request.method == "POST":
            if self.submit_status != 202:
                return httpx.Response(self.submit_status, json={"error": {"code": "InvalidImage", "message": "Input data is not a valid image."}})
            return httpx.Response(202, headers={"Operation-Location": "https://example.cognitiveservices.azure.com/vision/v3.2/read/analyzeResults/op-1"})
        if self.polls_before_done > 0:
            self.polls_before_done -= 1
            return httpx.Response(200, json={"status": "running"})
        return httpx.Response(200, json=self.final)

    def engine(self, **kwargs: Any) -> AzureVisionEngine:
        return AzureVisionEngine(
            "https://example.cognitiveservices.azure.com/", "key", poll_interval=0, transport=httpx.MockTransport(self.handle), **kwargs
        )


def test_vision_submits_polls_and_returns_positioned_lines() -> None:
    scripted = ScriptedVision(polls_before_done=2)
    pages = scripted.engine(dpi=100).parse_document(b"%PDF-1.4 fake", "inv.pdf")

    submit = scripted.requests[0]
    assert submit.method == "POST" and submit.url.path == "/vision/v3.2/read/analyze"
    assert submit.headers["Ocp-Apim-Subscription-Key"] == "key"
    assert submit.headers["Content-Type"] == "application/pdf"
    assert len(scripted.requests) == 4  # submit + 2 running + 1 succeeded

    page = pages[0]
    assert page.page_number == 1 and page.width == 850 and page.height == 1100
    assert page.text == f"TAX INVOICE\nGSTIN: {SUPPLIER_GSTIN}"
    first = page.lines[0]
    assert first.text == "TAX INVOICE" and first.confidence == 0.98
    assert first.box == [[100.0, 100.0], [300.0, 100.0], [300.0, 130.0], [100.0, 130.0]]


def test_vision_pages_flow_into_the_document_pipeline_with_geometry() -> None:
    from tests.test_ocr import make_pdf

    result = ocr_service.extract_document(make_pdf(["TAX INVOICE"]), "inv.pdf", ScriptedVision().engine())
    assert result.engine == "azure-vision"
    assert result.pages[0].width == 1700  # 8.5in at the default 200 dpi
    assert result.pages[0].lines[1].box  # positions kept, so the grid can be rebuilt


def test_vision_translates_errors() -> None:
    with pytest.raises(BadRequestError, match="not a valid image"):
        ScriptedVision(submit_status=400).engine().parse_document(b"junk", "x.bin")
    with pytest.raises(ServiceUnavailableError, match="credentials"):
        ScriptedVision(submit_status=401).engine().parse_document(b"junk", "x.bin")
    failed = {"status": "failed", "error": {"code": "InternalServerError", "message": "boom"}}
    with pytest.raises(BadRequestError, match="boom"):
        ScriptedVision(final=failed).engine().parse_document(b"junk", "x.bin")


def test_vision_times_out_when_the_job_never_finishes() -> None:
    scripted = ScriptedVision(polls_before_done=10_000)
    with pytest.raises(ServiceUnavailableError, match="did not finish"):
        scripted.engine(timeout_seconds=0).parse_document(b"x", "x.png")


# -- grounding: the model's answer against the page ------------------------------------


def test_payload_maps_onto_the_rule_based_shape() -> None:
    fields = llm_fields.from_payload(MODEL_PAYLOAD, OCR_TEXT)

    assert fields.extraction_method == "ai"
    s = fields.structured
    assert s.supplier.gstin == SUPPLIER_GSTIN and s.supplier.state_code == "27"
    assert s.recipient.gstin == BUYER_GSTIN and s.recipient.legal_name == "Bharat Traders"
    assert s.recipient.pincode == "110001"
    assert s.document.document_number == "INV-2026-0042" and s.document.document_date == "2026-09-02"
    assert s.document.place_of_supply_code == "07" and s.document.supply_type == "B2B"
    assert s.document.document_type == "INV"
    assert s.totals.assessable_value == 6000 and s.totals.igst_value == 1080 and s.totals.total_invoice_value == 7080
    assert fields.gstins == [SUPPLIER_GSTIN, BUYER_GSTIN]
    assert fields.invoice_numbers == ["INV-2026-0042"] and fields.dates == ["2026-09-02"]
    assert fields.hsn_codes == ["9401", "9405"] and fields.gst_rates == [18.0]
    assert fields.total_amount == 7080 and fields.place_of_supply_code == "07"
    assert [item.description for item in fields.line_items] == ["Office chair", "Desk lamp"]
    assert fields.line_items[0].quantity == 10 and fields.line_items[0].amount == 5000
    assert all(e.method == "llm" for e in s.evidence) or any(e.method == "derived" for e in s.evidence)
    assert not s.warnings, s.warnings
    assert fields.classification.kind is DocumentKind.TAX_INVOICE and fields.classification.confidence >= 0.85
    assert "cue classifier agrees" in fields.classification.evidence


def test_an_invented_gstin_is_dropped_and_reported() -> None:
    payload = json.loads(json.dumps(MODEL_PAYLOAD))
    payload["buyer"]["gstin"] = INVENTED_GSTIN
    fields = llm_fields.from_payload(payload, OCR_TEXT)

    assert fields.structured.recipient.gstin is None
    assert INVENTED_GSTIN not in fields.gstins
    assert any("Dropped recipient gstin" in note and "not found" in note for note in fields.extraction_notes)


def test_a_misread_gstin_fails_its_check_digit() -> None:
    bad = SUPPLIER_GSTIN[:-1] + "X"
    payload = json.loads(json.dumps(MODEL_PAYLOAD))
    payload["supplier"]["gstin"] = bad
    fields = llm_fields.from_payload(payload, OCR_TEXT.replace(SUPPLIER_GSTIN, bad))
    assert fields.structured.supplier.gstin is None
    assert bad in fields.invalid_gstins


def test_a_computed_total_is_flagged_not_believed_silently() -> None:
    payload = json.loads(json.dumps(MODEL_PAYLOAD))
    payload["totals"]["total_invoice_value"] = 7079.5  # not printed anywhere
    fields = llm_fields.from_payload(payload, OCR_TEXT)
    assert fields.structured.totals.total_invoice_value == 7079.5
    assert any("total invoice value" in note and "not printed" in note for note in fields.extraction_notes)


def test_an_invoice_number_not_on_the_page_is_dropped() -> None:
    payload = json.loads(json.dumps(MODEL_PAYLOAD))
    payload["document"]["invoice_number"] = "PO-9999"
    fields = llm_fields.from_payload(payload, OCR_TEXT)
    assert fields.structured.document.document_number is None and fields.invoice_numbers == []


def test_indian_date_formats_are_normalised_and_garbage_dates_dropped() -> None:
    payload = json.loads(json.dumps(MODEL_PAYLOAD))
    payload["document"]["invoice_date"] = "02/09/2026"
    assert llm_fields.from_payload(payload, OCR_TEXT).structured.document.document_date == "2026-09-02"
    payload["document"]["invoice_date"] = "sometime"
    fields = llm_fields.from_payload(payload, OCR_TEXT)
    assert fields.structured.document.document_date is None
    assert any("not a real date" in note for note in fields.extraction_notes)


def test_a_note_routes_and_cross_checks_against_the_cues() -> None:
    text = OCR_TEXT.replace("TAX INVOICE", "CREDIT NOTE\nAgainst invoice INV-2026-0001 dated 01/08/2026")
    payload = json.loads(json.dumps(MODEL_PAYLOAD))
    payload["document"].update({"document_type": "credit_note", "preceding_invoice_number": "INV-2026-0001", "preceding_invoice_date": "2026-08-01"})
    fields = llm_fields.from_payload(payload, text)
    assert fields.structured.document.document_type == "CRN"
    assert fields.structured.document.preceding_invoice_number == "INV-2026-0001"
    assert fields.classification.kind is DocumentKind.CREDIT_NOTE and fields.classification.document_type == "CRN"


def test_model_and_cues_disagreeing_lowers_confidence_and_names_the_runner_up() -> None:
    payload = json.loads(json.dumps(MODEL_PAYLOAD))
    payload["document"]["document_type"] = "purchase_order"  # the page plainly says TAX INVOICE
    fields = llm_fields.from_payload(payload, OCR_TEXT)
    c = fields.classification
    assert c.kind is DocumentKind.PURCHASE_ORDER and not c.invoice_like
    assert c.runner_up is DocumentKind.TAX_INVOICE and c.confidence < 0.6
    assert any("cue classifier read it as tax invoice" in e for e in c.evidence)


def test_validation_warnings_still_apply_to_model_output() -> None:
    payload = json.loads(json.dumps(MODEL_PAYLOAD))
    payload["totals"]["igst"] = 500  # 6000 + 500 != 7080
    fields = llm_fields.from_payload(payload, OCR_TEXT.replace("1,080.00", "500.00"))
    assert any("add up" in w or "total" in w.lower() for w in fields.structured.warnings), fields.structured.warnings


def test_an_empty_answer_yields_an_other_document_not_a_crash() -> None:
    fields = llm_fields.from_payload({"document": {}, "line_items": [], "totals": {}, "notes": ["Page is blank."]}, "")
    assert fields.classification.kind is DocumentKind.OTHER
    assert fields.extraction_notes == ["Model note: Page is blank."]


IRN = "def8077c6256c7742085a71875aad0d79207b2e260581875307d2cd519a7e57f"


def test_an_irn_split_across_lines_by_ocr_is_still_grounded() -> None:
    """Seen on the first live run: Azure put the IRN's tail three lines away."""
    text = OCR_TEXT + f"IRN:\n00\n{IRN[:58]}\nTax is Payable on Reverse Charge: No\n{IRN[58:]}\n"
    payload = json.loads(json.dumps(MODEL_PAYLOAD))
    payload["document"]["irn"] = IRN
    fields = llm_fields.from_payload(payload, text)
    assert fields.structured.document.irn == IRN and fields.irn == IRN
    assert any("wrapped across lines" in note for note in fields.extraction_notes)


def test_an_irn_that_is_not_on_the_page_at_all_is_dropped() -> None:
    payload = json.loads(json.dumps(MODEL_PAYLOAD))
    payload["document"]["irn"] = IRN
    fields = llm_fields.from_payload(payload, OCR_TEXT)
    assert fields.structured.document.irn is None
    assert any("Dropped document irn" in note for note in fields.extraction_notes)


def test_a_redacted_gstin_fragment_is_reported_as_incomplete_not_misread() -> None:
    """Also from the live run: the sample prints its GSTINs as grey boxes; OCR sees '2'."""
    payload = json.loads(json.dumps(MODEL_PAYLOAD))
    payload["supplier"]["gstin"] = "2"
    fields = llm_fields.from_payload(payload, OCR_TEXT.replace(SUPPLIER_GSTIN, "2"))
    assert fields.structured.supplier.gstin is None
    assert fields.invalid_gstins == []
    assert any("incomplete or unclear" in note for note in fields.extraction_notes)


# -- the pipeline as a whole -----------------------------------------------------------


def _ocr_result(text: str = OCR_TEXT) -> OcrDocument:
    lines = [OcrLine(text=t, confidence=0.9) for t in text.splitlines() if t.strip()]
    return OcrDocument(filename="inv.pdf", source_type="pdf", engine="azure-vision", pages=[OcrPage(1, 1700, 2200, 0.0, lines)])


def test_extract_records_provenance_in_the_first_note() -> None:
    llm = ScriptedOpenAI(httpx.Response(200, json=_chat_response(MODEL_PAYLOAD))).extractor()
    fields = llm_fields.extract(_ocr_result(), llm)
    assert fields.extraction_method == "ai"
    assert fields.extraction_notes[0].startswith("Read by azure-vision; fields extracted by Azure OpenAI (gpt-4.1")
    assert "800 tokens in / 300 out" in fields.extraction_notes[0]


class _Doc:
    id = 1
    filename = "inv.pdf"


def test_run_ocr_falls_back_to_rules_when_the_model_fails() -> None:
    llm = ScriptedOpenAI(httpx.Response(401, json={"error": {"message": "denied"}})).extractor()
    fields = document_service._extract_fields(_Doc(), _ocr_result(), llm)  # type: ignore[arg-type]
    assert fields.extraction_method == "rules"
    assert fields.gstins  # the rules still read the page
    assert any("AI pipeline was requested but failed" in n for n in fields.extraction_notes)
    assert all("rejected the key" not in n for n in fields.extraction_notes)


def test_run_ocr_with_no_llm_is_the_rules() -> None:
    fields = document_service._extract_fields(_Doc(), _ocr_result(), None)  # type: ignore[arg-type]
    assert fields.extraction_method == "rules" and fields.extraction_notes == []


# -- choosing a pipeline ---------------------------------------------------------------


@pytest.fixture()
def unconfigured(monkeypatch: pytest.MonkeyPatch) -> Any:
    settings = get_settings()
    for name in ("azure_vision_endpoint", "azure_vision_key", "azure_openai_endpoint", "azure_openai_api_key"):
        monkeypatch.setattr(settings, name, "")
    monkeypatch.setattr(settings, "extraction_pipeline", "rules")
    pipelines.reset_pipelines()
    yield settings
    pipelines.reset_pipelines()


@pytest.fixture()
def configured(monkeypatch: pytest.MonkeyPatch) -> Any:
    settings = get_settings()
    monkeypatch.setattr(settings, "azure_vision_endpoint", "https://example.cognitiveservices.azure.com/")
    monkeypatch.setattr(settings, "azure_vision_key", "vkey")
    monkeypatch.setattr(settings, "azure_openai_endpoint", "https://example.openai.azure.com/")
    monkeypatch.setattr(settings, "azure_openai_api_key", "okey")
    monkeypatch.setattr(settings, "azure_openai_deployment", "gpt-4.1")
    monkeypatch.setattr(settings, "extraction_pipeline", "rules")
    pipelines.reset_pipelines()
    yield settings
    pipelines.reset_pipelines()


def test_describe_reports_both_pipelines(unconfigured: Any) -> None:
    rules, ai = pipelines.describe(unconfigured, local_ocr_available=True)
    assert rules.name == "rules" and rules.available and not rules.data_leaves_server
    assert ai.name == "ai" and not ai.available and "AZURE_OPENAI" in ai.reason and ai.data_leaves_server


def test_describe_with_azure_configured(configured: Any) -> None:
    _, ai = pipelines.describe(configured, local_ocr_available=False)
    assert ai.available and ai.ocr == "azure-vision" and ai.extractor == "azure-openai:gpt-4.1"


def test_resolve_refuses_ai_when_unconfigured(unconfigured: Any) -> None:
    fake = FakeEngine(["x"])
    assert pipelines.resolve(None, lambda: fake, unconfigured).engine is fake
    with pytest.raises(BadRequestError, match="not configured"):
        pipelines.resolve("ai", lambda: fake, unconfigured)
    with pytest.raises(BadRequestError, match="Unknown extraction pipeline"):
        pipelines.resolve("magic", lambda: fake, unconfigured)


def test_resolve_ai_uses_vision_and_never_touches_the_local_engine(configured: Any) -> None:
    def boom() -> Any:
        raise AssertionError("local engine must not be built")

    resolved = pipelines.resolve("ai", boom, configured)
    assert resolved.name == "ai"
    assert isinstance(resolved.engine, AzureVisionEngine)
    assert isinstance(resolved.llm, AzureOpenAIExtractor)


def test_resolve_ai_without_vision_reads_with_the_local_engine(configured: Any, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(configured, "azure_vision_key", "")
    pipelines.reset_pipelines()
    fake = FakeEngine(["x"])
    resolved = pipelines.resolve("ai", lambda: fake, configured)
    assert resolved.engine is fake and resolved.llm is not None


# -- over HTTP ---------------------------------------------------------------------------


@pytest_asyncio.fixture()
async def fake_engine(client: AsyncClient) -> AsyncGenerator[FakeEngine, None]:
    engine = FakeEngine(OCR_TEXT.splitlines())
    app.dependency_overrides[get_ocr_engine] = lambda: engine
    yield engine
    app.dependency_overrides.pop(get_ocr_engine, None)


@pytest.mark.asyncio
async def test_status_lists_pipelines(client: AsyncClient, auth_headers: dict[str, str], unconfigured: Any) -> None:
    response = await client.get("/api/v1/ocr/status", headers=auth_headers)
    assert response.status_code == 200
    body = response.json()
    assert body["default_pipeline"] == "rules"
    names = {p["name"]: p for p in body["pipelines"]}
    assert set(names) == {"rules", "ai"}
    assert names["ai"]["available"] is False and names["ai"]["data_leaves_server"] is True


@pytest.mark.asyncio
async def test_upload_with_ai_is_refused_before_storing_when_unconfigured(
    client: AsyncClient, auth_headers: dict[str, str], unconfigured: Any, fake_engine: FakeEngine
) -> None:
    before = (await client.get("/api/v1/documents/", headers=auth_headers)).json()
    response = await client.post(
        "/api/v1/documents/?pipeline=ai",
        headers=auth_headers,
        files={"file": ("inv.png", io.BytesIO(b"\x89PNG\r\n\x1a\n" + b"0" * 64), "image/png")},
    )
    assert response.status_code == 400
    assert "not configured" in response.json()["detail"]
    after = (await client.get("/api/v1/documents/", headers=auth_headers)).json()
    assert len(after) == len(before)


@pytest.mark.asyncio
async def test_retry_with_ai_runs_the_model_and_grounds_its_answer(
    client: AsyncClient, auth_headers: dict[str, str], configured: Any, fake_engine: FakeEngine, monkeypatch: pytest.MonkeyPatch
) -> None:
    # No Azure Vision here: the fake local engine reads, the scripted model extracts.
    monkeypatch.setattr(configured, "azure_vision_key", "")
    pipelines.reset_pipelines()
    payload = json.loads(json.dumps(MODEL_PAYLOAD))
    payload["buyer"]["gstin"] = INVENTED_GSTIN
    scripted = ScriptedOpenAI(httpx.Response(200, json=_chat_response(payload)))
    monkeypatch.setattr(pipelines, "llm_extractor", lambda settings=None: scripted.extractor())

    document = await upload(client, auth_headers, make_png("TAX INVOICE"))

    # Retry queues the work rather than doing it in the request, so the model is
    # driven directly here; the endpoint's own contract is covered by
    # test_gaps.test_failed_ocr_is_recorded_and_can_be_retried.
    queued = await client.post(
        f"/api/v1/documents/{document['document_id']}/retry?pipeline=ai", headers=auth_headers
    )
    assert queued.status_code == 202, queued.text
    assert queued.json()["status"] == "pending"

    resolved = pipelines.resolve("ai", lambda: fake_engine, configured)
    assert resolved.llm is not None
    result = ocr_service.extract_document(make_png("TAX INVOICE"), "scan.png", fake_engine)
    fields = llm_fields.extract(result, resolved.llm)

    assert fields.extraction_method == "ai"
    assert fields.structured.supplier.gstin == SUPPLIER_GSTIN
    assert fields.structured.recipient.gstin is None
    assert any("Dropped recipient gstin" in n for n in fields.extraction_notes)
    assert fields.classification.kind is DocumentKind.TAX_INVOICE
