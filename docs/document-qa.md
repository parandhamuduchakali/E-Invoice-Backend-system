# Document Q&A and extraction verification

The attached architecture is implemented within the existing invoice application.
Uploads still use the existing authenticated OCR pipeline. Each successful scan
now stores a `retrieval_index` JSON column on its SQL document record, containing
page geometry, text vectors, page-attributed item rows and grounded structured
field records. Existing stored documents need **Re-run OCR** once to build it.

| Diagram stage | Implementation |
| --- | --- |
| PDF/image parser, text/OCR, tables/layout | Existing PaddleOCR, LlamaParse or Azure Vision intake and invoice table reconstruction |
| Text embeddings and text index | Deterministic normalized 512-dimension hashed word vectors plus keyword matching; lexical, not learned semantic text embeddings |
| Structured records / SQL table store | Existing extracted invoice JSON and per-page item/field evidence stored in SQL JSON |
| Page images | Rendered from the stored original in the OCR coordinate system; no public file URLs |
| Visual embeddings / visual index | Optional local `sentence-transformers/clip-ViT-B-32`, 512-dimension shared image/text vectors persisted per page |
| Multimodal router | Automatic visual, text or combined text/table routing; manual mode and page override |
| Evidence aggregation | Ranked, deduplicated source evidence with server-assigned citation IDs |
| Vision language model | Existing Azure OpenAI deployment receives retrieved evidence and, for visual queries, up to three selected PNG pages |
| Answer / citations | Cited answer or explicit abstention; authenticated source preview with normalized OCR region highlights when available |

## Use

1. Open **Documents**, select a processed upload, and use **Ask this document**.
2. Text/table retrieval works without an external model. It returns evidence,
   not a synthesized answer. **Use AI to answer** sends retrieved evidence to the
   configured Azure OpenAI service; visual questions also send selected images.
3. **Build local visual index** enables CLIP semantic image search. First use
   downloads model weights. Install `pip install -r requirements-retrieval.txt`
   in the backend environment when deploying elsewhere. These dependencies and
   weights were available and verified on this machine during implementation.
4. Without CLIP, visual queries use OCR text to choose candidate pages. Use the
   optional page number for graphics without text. Without a model, visual
   queries return candidate pages and explicitly abstain from interpretation.

Azure uses the existing `AZURE_OPENAI_ENDPOINT`, `AZURE_OPENAI_API_KEY`,
`AZURE_OPENAI_DEPLOYMENT`, and `AZURE_OPENAI_API_VERSION`. The deployment must
support image inputs. The request format follows Microsoft's
[vision chat documentation](https://learn.microsoft.com/azure/ai-foundry/openai/how-to/gpt-with-vision).

## Contract

All endpoints require the existing `ocr:run` permission and enforce workspace
ownership before reading source files or evidence.

| Method | Path suffix under `/api/v1/documents/{id}` | Purpose |
| --- | --- | --- |
| GET | `/retrieval` | Index/model availability |
| POST | `/index-visual` | Build the local CLIP page index |
| POST | `/ask` | `{question, mode: auto/text/table/visual, use_model, page_number?}` |
| GET | `/pages/{page_number}` | Authenticated PNG preview |

Production schema upgrade: `alembic upgrade head` (revision `f6a31b9d8c20`).
The local SQLite startup migration also adds the nullable JSON column.
Generated backend OpenAPI and frontend schema/types include these endpoints.

## Accuracy and limits

The **99% requirement is an evaluation target**, not an OCR confidence threshold
or a guarantee. The existing regression gate is now 0.99 macro F1. Its dataset
contains one hand-labeled invoice and eleven field-level checks, including item
count; it does not grade every character, every line-item cell, every party
field, or Q&A factual correctness. A passing result cannot establish accuracy
across unseen invoices.

Verified on 16 November 2026:

- The attached `mermaid-diagram.png` completed a real upload, Azure Vision OCR,
  local CLIP index, page preview and live vision-model answer in a disposable
  database. All 19 node labels were present in the OCR output. Arrows also
  produced stray OCR characters, so this is node-label recall, not 100% OCR
  precision. The answer correctly described the three branches and final
  page/region-cited output and included a source-page citation.
- The existing recorded invoice benchmark scored 1.000 macro F1, 11/11 field
  checks exact, against the 0.99 gate.
- A fresh Azure Vision + AI scan of `s_data/sample_invoice.png` also scored
  1.000 macro F1 and 11/11 exact on the same golden fields. The source is a
  dummy invoice with redacted GSTINs and inconsistent row arithmetic; those
  issues must still be reviewed before creating a real invoice.
- Backend tests exercise workspace isolation, page filtering, region retention,
  missing evidence, invalid citations and model failure. A Postman simulation
  verified actual HTTP image serialization, a cited success response and 503
  abstention; it does not establish provider reasoning quality.

Results and previews are in local ignored `.qa-verification/`. Reproduce with:

```powershell
$env:DEBUG = 'false'
.venv/Scripts/python.exe -m scripts.verify_document_flow C:/Users/DELL/Downloads/mermaid-diagram.png --pipeline ai --visual --model
.venv/Scripts/python.exe -m scripts.verify_document_flow s_data/sample_invoice.png --pipeline ai --golden eval/golden/sample_invoice.json --question 'What is the invoice total?' --output .qa-verification/invoice
.venv/Scripts/python.exe -m app.eval --fail-under 0.99
```

The verification script creates its account, upload and SQL records in a
temporary directory, separate from application data. AI flags send the named
file to the configured Azure services.

Retrieval currently searches a selected document, not a cross-workspace corpus.
Table reconstruction targets invoice item tables. PDF text-layer backends and
some parsers have no region geometry; those citations are page-only. Visual
answers cite whole retrieved pages, not model-invented image regions. Citation
IDs are validated against retrieved evidence, but source IDs alone do not prove
every generated claim: review the shown evidence. The browser automation host
was unavailable during this session; source previews were visually inspected,
and frontend behavior was verified with component tests and the production build.
