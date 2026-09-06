"""Tests for reconstructing an invoice's item table from OCR box positions.

The pipeline under test is:

    OcrPage(lines with boxes) -> reconstruct_grid -> extract_line_items

so the fixtures here build pages the way PaddleOCR would hand them over — one
box per table cell, in no particular order — rather than mocking the grid.
"""

from __future__ import annotations

from app.core.ocr_engine import OcrLine
from app.services import ocr_service
from app.services.ocr_service import (
    ExtractedLineItem,
    OcrPage,
    extract_line_items,
    map_header_columns,
    reconstruct_cells,
    reconstruct_grid,
    suppress_overlapping,
    validate_line_item,
)

PAGE_WIDTH = 1000
PAGE_HEIGHT = 700
ROW_HEIGHT = 30

# x-extent of each column on the synthetic page.
COLUMNS = {
    "sl": (20, 70),
    "desc": (90, 380),
    "hsn": (400, 500),
    "qty": (520, 580),
    "unit": (600, 660),
    "rate": (680, 780),
    "gst": (800, 860),
    "amount": (880, 980),
}


def cell(text: str, column: str, row: int, confidence: float = 0.95) -> OcrLine:
    """One recognised cell, positioned like a real table cell."""
    x0, x1 = COLUMNS[column]
    y0 = 100 + row * ROW_HEIGHT
    y1 = y0 + 20
    return OcrLine(
        text=text,
        confidence=confidence,
        box=[[x0, y0], [x1, y0], [x1, y1], [x0, y1]],
    )


def build_page(rows: list[dict[str, str]]) -> OcrPage:
    """Builds a page from ``[{column: text}]``, shuffled the way OCR emits it."""
    lines: list[OcrLine] = []
    for index, row in enumerate(rows):
        for column, text in row.items():
            if text:
                lines.append(cell(text, column, index))
    # Reading order is not guaranteed by the engine; reverse it to prove the
    # grid is rebuilt from geometry rather than from list order.
    lines.reverse()
    return OcrPage(page_number=1, width=PAGE_WIDTH, height=PAGE_HEIGHT, skew_degrees=0.0, lines=lines)


INVOICE_ROWS = [
    {"sl": "Sl", "desc": "Description of Goods", "hsn": "HSN/SAC", "qty": "Qty",
     "unit": "Unit", "rate": "Rate", "gst": "GST %", "amount": "Amount"},
    {"sl": "1", "desc": "Consulting services", "hsn": "998314", "qty": "10",
     "unit": "NOS", "rate": "1,500.00", "gst": "18", "amount": "15,000.00"},
    {"sl": "2", "desc": "Annual maintenance", "hsn": "998719", "qty": "1",
     "unit": "NOS", "rate": "22,000.50", "gst": "18", "amount": "22,000.50"},
    {"desc": "Sub Total", "amount": "37,000.50"},
    {"desc": "Grand Total", "amount": "43,660.59"},
]


# ── Geometry primitives ────────────────────────────────────────────────────


def test_suppression_collapses_overlapping_strips() -> None:
    """Boxes on the same line must reduce to one representative row."""
    boxes = [
        (0.0, 100.0, 1000.0, 120.0),  # row A
        (0.0, 102.0, 1000.0, 121.0),  # row A again, a cell 2px lower
        (0.0, 200.0, 1000.0, 220.0),  # row B
    ]
    kept = suppress_overlapping(boxes, [0.9, 0.95, 0.8], 0.1)
    assert len(kept) == 2
    # The higher-confidence box represents its cluster.
    assert 1 in kept and 0 not in kept


def test_suppression_keeps_distinct_columns() -> None:
    """Side-by-side columns do not overlap, so none are suppressed."""
    boxes = [(x, 0.0, x + 50.0, 700.0) for x in (0.0, 100.0, 200.0, 300.0)]
    assert len(suppress_overlapping(boxes, [0.9] * 4, 0.1)) == 4


# ── Grid reconstruction ────────────────────────────────────────────────────


def test_grid_does_not_depend_on_confidence() -> None:
    """Geometry must not move when confidences do.

    The grid used to be built by ranking boxes by confidence, so which of two
    boxes on a line the engine was marginally surer about decided where columns
    fell. Rounding a confidence in the fourth decimal — exactly what recording
    a fixture does — was enough to change a 35x21 grid into 36x18 and lose the
    quantity column. Layout is now swept by position and size only.
    """
    page = build_page(INVOICE_ROWS)
    baseline = reconstruct_grid(page)

    for index, line in enumerate(page.lines):
        # Wildly different, still-valid confidences; some now tie.
        line.confidence = 0.5 if index % 2 else 0.999999
    assert reconstruct_grid(page) == baseline

    for line in page.lines:
        line.confidence = 1.0  # every box identical — pure tie-breaking
    assert reconstruct_grid(page) == baseline


def test_a_wide_box_does_not_swallow_narrow_columns() -> None:
    """A spanning header must not suppress the columns underneath it.

    Considering boxes left-to-right let the first wide box absorb every narrow
    column behind it, collapsing the table to a handful of columns.
    """
    page = build_page(INVOICE_ROWS)
    # A description spanning most of the row, as a long product name would.
    page.lines.append(
        OcrLine(text="Supply of services rendered during the period",
                confidence=0.97,
                box=[[90, 100], [980, 100], [980, 120], [90, 120]])
    )
    grid = reconstruct_grid(page)
    header = grid[0]
    for column in ("Qty", "Rate", "Amount"):
        assert column in header, f"{column} column was swallowed: {header}"


def test_grid_recovers_rows_and_columns_in_reading_order() -> None:
    """Cells come back top-to-bottom, left-to-right whatever order OCR emitted."""
    grid = reconstruct_grid(build_page(INVOICE_ROWS))

    assert len(grid) == len(INVOICE_ROWS)
    assert grid[0][:3] == ["Sl", "Description of Goods", "HSN/SAC"]
    assert "Consulting services" in grid[1]
    assert "998719" in grid[2]
    # Column order follows x position.
    header = grid[0]
    assert header.index("Description of Goods") < header.index("HSN/SAC") < header.index("Qty")


def test_grid_is_empty_without_box_positions() -> None:
    """The PDF text layer and LlamaParse return text only — no grid to build."""
    page = OcrPage(
        page_number=1, width=0, height=0, skew_degrees=0.0,
        lines=[OcrLine(text=f"line {i}", confidence=1.0) for i in range(10)],
    )
    assert reconstruct_grid(page) == []


def test_grid_ignores_a_page_with_too_little_text() -> None:
    page = build_page([{"desc": "Hello"}])
    assert reconstruct_grid(page) == []


# ── Header mapping ─────────────────────────────────────────────────────────


def test_header_mapping_prefers_the_specific_column() -> None:
    """'GST %' must not be claimed by the 'rate' pattern meant for unit price."""
    mapping = map_header_columns(["Sl", "Description", "HSN/SAC", "Qty", "Unit", "Rate", "GST %", "Amount"])
    assert mapping[1] == "description"
    assert mapping[2] == "hsn_code"
    assert mapping[3] == "quantity"
    assert mapping[5] == "unit_price"
    assert mapping[6] == "gst_rate"
    assert mapping[7] == "amount"


def test_header_mapping_rejects_a_row_that_is_not_a_header() -> None:
    """A data row of numbers must not be mistaken for column titles."""
    assert map_header_columns(["1", "998314", "10", "1500.00", "15000.00"]) == {}
    assert map_header_columns(["", "", ""]) == {}
    # Naming only an amount is not enough — a header has to say what the row is.
    assert map_header_columns(["Amount"]) == {}


# ── Line items ─────────────────────────────────────────────────────────────


def test_line_items_are_read_with_their_numbers() -> None:
    """The whole point: real per-row quantities and prices, not a spread total."""
    items = extract_line_items(reconstruct_grid(build_page(INVOICE_ROWS)))

    assert len(items) == 2
    first, second = items
    assert first == ExtractedLineItem(
        description="Consulting services", hsn_code="998314", quantity=10.0,
        unit="NOS", unit_price=1500.0, discount=None, gst_rate=18.0, amount=15000.0,
    )
    assert second.description == "Annual maintenance"
    assert second.unit_price == 22000.5  # thousands separator handled
    assert second.hsn_code == "998719"


def test_totals_rows_close_the_table() -> None:
    """'Sub Total' and 'Grand Total' are not items."""
    items = extract_line_items(reconstruct_grid(build_page(INVOICE_ROWS)))
    assert [i.description for i in items] == ["Consulting services", "Annual maintenance"]


def test_rows_without_a_figure_are_skipped() -> None:
    """OCR invents blank spacer rows and section headings; neither is an item."""
    rows = [
        INVOICE_ROWS[0],
        {"desc": "Services", "hsn": "", "qty": "", "rate": "", "amount": ""},  # sub-heading
        INVOICE_ROWS[1],
    ]
    items = extract_line_items(reconstruct_grid(build_page(rows)))
    assert [i.description for i in items] == ["Consulting services"]


def test_a_table_without_a_header_yields_nothing() -> None:
    rows = [
        {"desc": "Consulting services", "hsn": "998314", "qty": "10", "rate": "1500", "amount": "15000"},
        {"desc": "Annual maintenance", "hsn": "998719", "qty": "1", "rate": "22000", "amount": "22000"},
    ]
    assert extract_line_items(reconstruct_grid(build_page(rows))) == []


def test_hsn_only_rows_get_a_description() -> None:
    """A row with a code but no text still becomes a usable item."""
    rows = [
        {"desc": "Description", "hsn": "HSN", "qty": "Qty", "amount": "Amount"},
        {"hsn": "998314", "qty": "2", "amount": "500.00"},
    ]
    items = extract_line_items(reconstruct_grid(build_page(rows)))
    assert len(items) == 1
    assert items[0].description == "HSN 998314"
    assert items[0].quantity == 2.0


# ── Validation: model output must not silently pre-fill an invoice ─────────


def test_a_row_that_does_not_add_up_is_flagged() -> None:
    """qty x rate has to reach the printed amount, or the row is suspect."""
    ok = ExtractedLineItem(description="A", quantity=10, unit_price=1500, amount=15000)
    assert validate_line_item(ok) == []

    # Per-line rounding is absorbed; a real mismatch is not.
    assert validate_line_item(ExtractedLineItem(description="A", quantity=3, unit_price=33.33, amount=100.0)) == []
    broken = validate_line_item(ExtractedLineItem(description="A", quantity=1, unit_price=19.0, amount=1000.0))
    assert broken and "but the row reads 1000.0" in broken[0]


def test_implausible_rate_and_unit_are_flagged() -> None:
    """This is the exact shape the real sample invoice produced: unit='0.00'."""
    warnings = validate_line_item(ExtractedLineItem(description="A", unit="0.00", gst_rate=37.5))
    assert any("not a unit code" in w for w in warnings)
    assert any("not a GST slab" in w for w in warnings)
    # A genuine slab and unit pass.
    assert validate_line_item(ExtractedLineItem(description="A", unit="NOS", gst_rate=18.0)) == []


def test_rows_carry_the_confidence_of_the_cells_they_came_from() -> None:
    page = build_page(INVOICE_ROWS)
    for line in page.lines:
        line.confidence = 0.6
    items = extract_line_items(reconstruct_cells(page))
    assert items and all(item.confidence == 0.6 for item in items)


def test_rows_that_do_not_reconcile_are_returned_flagged_not_hidden() -> None:
    """The user must see the row to correct it; silence looks like a broken app.

    Real invoices are sometimes internally inconsistent (the reference document
    in ``s_data`` prints QTY 0.00 against a Total of 1,000.00 and its own line
    total reads "NaN"). Dropping such rows leaves the Scan page showing nothing
    with no reason given, so they come back carrying their warnings instead.
    """
    rows = [
        INVOICE_ROWS[0],
        {"sl": "1", "desc": "Item one", "hsn": "998314", "qty": "2", "rate": "19.00", "amount": "1000.00"},
        {"sl": "2", "desc": "Item two", "hsn": "998719", "qty": "3", "rate": "21.00", "amount": "9999.00"},
    ]
    items = extract_line_items(reconstruct_cells(build_page(rows)))
    assert [i.description for i in items] == ["Item one", "Item two"]
    assert all(i.warnings for i in items), "a row that cannot be true must say so"


def test_a_mostly_sound_table_survives_one_bad_row() -> None:
    """One odd row does not throw away a table that is otherwise coherent."""
    rows = [
        INVOICE_ROWS[0],
        INVOICE_ROWS[1],
        INVOICE_ROWS[2],
        {"sl": "3", "desc": "Odd row", "hsn": "998314", "qty": "2", "rate": "19.00", "amount": "1000.00"},
    ]
    items = extract_line_items(reconstruct_cells(build_page(rows)))
    assert len(items) == 3
    assert [bool(i.warnings) for i in items] == [False, False, True]


# ── Integration with field extraction ──────────────────────────────────────


def test_extract_invoice_fields_returns_line_items_and_their_hsn_codes() -> None:
    page = build_page(INVOICE_ROWS)
    fields = ocr_service.extract_invoice_fields(page.text, pages=[page])

    assert [i.description for i in fields.line_items] == ["Consulting services", "Annual maintenance"]
    # Codes tied to a row lead the list, ahead of anything scraped from text.
    assert fields.hsn_codes[:2] == ["998314", "998719"]


def test_extract_invoice_fields_without_pages_is_unchanged() -> None:
    """Callers that pass only text keep the old text-only behaviour."""
    page = build_page(INVOICE_ROWS)
    fields = ocr_service.extract_invoice_fields(page.text)
    assert fields.line_items == []


def test_a_broken_page_does_not_fail_the_upload(monkeypatch) -> None:
    """Table reconstruction is a best-effort extra, never a reason to 500."""
    def boom(page: OcrPage, iou_threshold: float = 0.1) -> list[list[str]]:
        raise ValueError("bad geometry")

    monkeypatch.setattr(ocr_service, "reconstruct_cells", boom)
    page = build_page(INVOICE_ROWS)
    fields = ocr_service.extract_invoice_fields(page.text, pages=[page])
    assert fields.line_items == []
    # The text-level extraction still ran, so the upload keeps its other hints.
    assert fields.amounts


# ── Supplier header vocabulary ─────────────────────────────────────────────
#
# Real invoices label the same column a dozen ways. These cases come from the
# header synonyms a previous line-item extractor accumulated across many
# suppliers; each one used to fall through unmapped, which meant a column of
# real data was thrown away.


def test_supplier_synonyms_map_to_the_right_columns() -> None:
    mapping = map_header_columns(
        ["Item Code", "Description of Supply", "Qty Supp", "U/M", "Unit Price Ex GST", "Total (Ex GST)"]
    )
    assert mapping == {
        0: "product_code",
        1: "description",
        2: "quantity",
        3: "unit",
        4: "unit_price",
        5: "amount",
    }


def test_a_tax_inclusive_total_is_not_read_as_the_taxable_value() -> None:
    """``amount`` becomes ``AssAmt`` on the e-invoice, so this one matters.

    Before the inclusive/tax column kinds existed, the generic ``total``
    pattern claimed 'Total Inc GST' and a tax-inclusive figure was filed as the
    assessable amount — overstating the taxable value by the tax on every line.
    """
    mapping = map_header_columns(["Description", "Qty", "Rate", "Total Ex GST", "GST Amount", "Total Inc GST"])
    assert mapping[3] == "amount"
    assert mapping[4] == "tax_amount"
    assert mapping[5] == "inclusive_total"


def test_the_gst_rate_is_derived_from_a_tax_column() -> None:
    """A table that prints tax but no rate still tells you the rate."""
    items = extract_line_items(
        [
            ["Description", "Qty", "Rate", "Taxable Value", "GST Amount"],
            ["Office chair", "2", "500", "1000", "180"],
        ]
    )
    assert len(items) == 1
    assert items[0].gst_rate == 18.0
    assert items[0].amount == 1000.0
    assert items[0].warnings == []


def test_an_implied_rate_that_is_not_a_slab_is_discarded() -> None:
    """A misread digit must not invent a rate no Indian invoice can carry."""
    items = extract_line_items(
        [
            ["Description", "Qty", "Rate", "Taxable Value", "GST Amount"],
            # 22% is not a slab, and is not near one: 18 and 28 are both far.
            ["Office chair", "2", "500", "1000", "220"],
        ]
    )
    assert items[0].gst_rate is None


def test_an_inclusive_only_table_backs_the_tax_out_and_says_so() -> None:
    items = extract_line_items(
        [
            ["Description", "Qty", "Unit Price", "GST %", "Amount (Inc GST)"],
            ["Office chair", "2", "500", "18", "1180"],
        ]
    )
    assert len(items) == 1
    assert items[0].amount == 1000.0
    assert any("tax-inclusive" in w for w in items[0].warnings)


def test_an_inclusive_total_with_no_rate_is_kept_but_flagged() -> None:
    """Better a flagged figure than a confidently wrong taxable value."""
    items = extract_line_items(
        [
            ["Description", "Qty", "Unit Price", "Total Incl. Tax"],
            ["Office chair", "2", "590", "1180"],
        ]
    )
    assert items[0].amount == 1180.0
    assert any("tax could not be backed out" in w for w in items[0].warnings)


def test_a_product_code_column_does_not_steal_the_description() -> None:
    items = extract_line_items(
        [
            ["Stock Code", "Description", "Qty", "Rate", "Amount"],
            ["SKU-9401", "Office chair", "2", "500", "1000"],
        ]
    )
    assert items[0].description == "Office chair"


def test_a_line_identified_only_by_stock_code_still_extracts() -> None:
    """Plenty of trade invoices name a line by part number and nothing else."""
    items = extract_line_items(
        [
            ["Part No", "Qty", "Unit Price", "Amount"],
            ["9401-BLK", "2", "500", "1000"],
        ]
    )
    assert len(items) == 1
    assert items[0].description == "9401-BLK"


def test_an_address_block_is_not_an_item_table_header() -> None:
    """One wide label repeated across column strips is not a header row.

    'Details of Customer (Bill to)' spans five strips on the reference
    document; counting columns rather than distinct fields let it pass and
    swallow the real item table further down the page.
    """
    assert map_header_columns(
        ["", "Details of Customer (Bill to)", "Details of Customer (Bill to)", "Details of Customer (Bill to)"]
    ) == {}


def test_snap_to_gst_slab_is_tolerant_of_rounding_but_not_of_misreads() -> None:
    assert ocr_service.snap_to_gst_slab(17.98) == 18.0
    assert ocr_service.snap_to_gst_slab(5.1) == 5.0
    assert ocr_service.snap_to_gst_slab(22.0) is None
    # 14 is a real slab, so a figure that lands on it is kept, not discarded.
    assert ocr_service.snap_to_gst_slab(13.9) == 14.0
