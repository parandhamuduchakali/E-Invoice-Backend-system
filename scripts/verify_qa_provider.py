"""Run against the document-qa Postman simulation on port 4011."""

import base64

from app.core.llm_extractor import AzureOpenAIExtractor
from app.core.ocr_engine import OcrLine
from app.schemas.qa import QuestionRequest
from app.services import document_qa, ocr_service

model = AzureOpenAIExtractor("http://127.0.0.1:4011/azure", "test-key", "test", max_attempts=1)
page = ocr_service.OcrPage(1, 100, 100, 0, [OcrLine(text="Signature", confidence=0.99)])
source = ocr_service.OcrDocument("source.png", "image", "test", [page])
index = document_qa.build_index(source, None)
png = base64.b64decode(
    "iVBORw0KGgoAAAANSUhEUgAAAAEAAAABCAYAAAAfFcSJAAAADUlEQVR42mP8z8BQDwAEhQGAhKmMIQAAAABJRU5ErkJggg=="
)
success = document_qa.answer(
    index,
    QuestionRequest(question="Is there a signature?", mode="visual"),
    model=model,
    images={1: png},
)
assert not success.abstained, success
assert success.method == "vision-language-model" and success.citations[0].page_number == 1
failure = document_qa.answer(
    index, QuestionRequest(question="simulate failure", mode="visual"), model=model, images={1: png}
)
assert failure.abstained and failure.citations and failure.warnings
print("PASS: real HTTP image/evidence request, cited response, and provider-503 abstention.")
