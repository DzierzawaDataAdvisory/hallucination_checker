"""Fill the Gutachten Word template from a dict of `GutachtenField`s.

The template at `templates/gutachten_vorlage.docx` is a converted copy of
the institute's `.dotx`. Target cells are addressed by `(table, row, col)`
coordinates resolved through `CELL_MAP`. Run
`tests/test_gutachten_filler.py` after any change here.
"""
from __future__ import annotations

import logging
from pathlib import Path

from docx import Document
from docx.table import _Cell

from graph.gutachten_state import GutachtenField


log = logging.getLogger("referenzpruefer.gutachten_filler")

# Default template; the FastAPI handler can override per-request.
DEFAULT_TEMPLATE_PATH = Path("templates") / "gutachten_vorlage.docx"

# Marker prepended to any field whose extractor flagged `needs_review`.
# Plain ASCII so it survives clipboard round-trips and shows up in Word's
# search; reviewers can grep for it to find every cell that needs a pass.
REVIEW_MARKER = "[Bitte prüfen] "
REVIEW_EMPTY = "[Bitte prüfen — kein Wert extrahiert]"


# (table_index, row_index, cell_index_in_row) — verified against the
# converted template by tests/test_gutachten_filler.py. The body rows of
# tables 2/3/4 only expose 3 cells via python-docx because Word merges the
# "Bewertung" and "Kommentar" header columns into one wide body cell, so
# col index 2 is the wide write target on those rows.
CELL_MAP: dict[str, tuple[int, int, int]] = {
    # Tabelle 0 — Stammdaten (value cells are always column 1)
    "titel_de":                     (0, 0, 1),
    "titel_en":                     (0, 1, 1),
    "verfasser":                    (0, 2, 1),
    "matrikelnummer":               (0, 3, 1),
    "betreuer":                     (0, 4, 1),
    "problemstellung":              (0, 5, 1),
    "ziel":                         (0, 6, 1),
    "forschungsfragen":             (0, 7, 1),
    "abgabedatum":                  (0, 8, 1),
    # Tabelle 3 — Formale Bewertung (Kommentar cells are column 2 in body rows)
    "orthographie_kommentar":       (3, 0, 2),
    "zitierrichtlinien_kommentar":  (3, 1, 2),
    "umfang_kommentar":             (3, 3, 2),
    # row 2 (Abbildungen) intentionally left unmapped — Stufe 1 doesn't
    # extract it. Adding the key here later wires it up automatically.
}


class UnknownFieldError(KeyError):
    """A field_id was passed that has no entry in CELL_MAP."""


def _set_cell_text(cell: _Cell, text: str) -> None:
    """Replace a cell's content with `text`, preserving the cell's first
    paragraph properties (style, alignment) and splitting `\n` into
    paragraphs."""
    # Word requires every cell to contain at least one paragraph; the
    # template ships exactly one empty paragraph per target cell. Keep
    # that first paragraph (it carries the cell's style) and rewrite its
    # runs in place; drop any extras a previous fill may have added.
    first_p = cell.paragraphs[0]
    for run in list(first_p.runs):
        run._element.getparent().remove(run._element)
    for extra in list(cell.paragraphs[1:]):
        extra._element.getparent().remove(extra._element)

    lines = (text or "").split("\n")
    first_p.add_run(lines[0])
    for line in lines[1:]:
        cell.add_paragraph(line)


def _render(field: GutachtenField) -> str:
    """Apply the needs-review marker convention. Kept separate so the test
    suite can assert on the marker shape without owning the filler internals."""
    value = (field.value or "").strip()
    if field.needs_review:
        return REVIEW_MARKER + value if value else REVIEW_EMPTY
    return value


def fill_gutachten(
    fields: dict[str, GutachtenField],
    output_path: Path,
    template_path: Path = DEFAULT_TEMPLATE_PATH,
) -> Path:
    """Open the template, write each provided field into its target cell,
    save to `output_path`, and return the path. Unknown field_ids raise
    `UnknownFieldError`; missing field_ids leave the cell as-is in the
    template (i.e. empty)."""
    if not template_path.exists():
        raise FileNotFoundError(template_path)

    unknown = sorted(set(fields) - set(CELL_MAP))
    if unknown:
        raise UnknownFieldError(f"No CELL_MAP entry for: {unknown}")

    doc = Document(str(template_path))
    for field_id, field in fields.items():
        ti, ri, ci = CELL_MAP[field_id]
        cell = doc.tables[ti].rows[ri].cells[ci]
        _set_cell_text(cell, _render(field))

    output_path.parent.mkdir(parents=True, exist_ok=True)
    doc.save(str(output_path))
    log.info(
        "gutachten written: %s (%d/%d fields filled)",
        output_path, len(fields), len(CELL_MAP),
    )
    return output_path
