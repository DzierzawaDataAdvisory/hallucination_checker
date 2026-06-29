"""State schema for the Gutachten-filling graph (Stufe 1).

For now this module only carries `GutachtenField`. The full `GutachtenState`
TypedDict and intermediate report types arrive with Step 7 (graph wiring).
"""
from __future__ import annotations

from typing import Optional

from pydantic import BaseModel, Field


# Every extractor produces fields of this shape. The filler keys its
# cell map by `field_id` (see services/gutachten_filler.py CELL_MAP).
class GutachtenField(BaseModel):
    field_id: str
    value: Optional[str] = None
    confidence: float = Field(default=0.0, ge=0.0, le=1.0)
    # Verbatim quote from the thesis that justifies the value — surfaced
    # to the reviewer so they can audit each auto-filled cell.
    source_span: Optional[str] = None
    # True whenever a human should look at the cell before accepting:
    # set explicitly by extractors or implied by low confidence.
    needs_review: bool = False
    # Free-form tag identifying which extractor produced the value
    # (e.g. "deckblatt_regex", "llm_kap1", "ref_workflow", "formal_check").
    extraction_method: str = "unknown"
