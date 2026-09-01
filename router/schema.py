"""
CutCart / HyperCut — Internal + External contract schemas.
Internal: QuadStateUpdate (LLM router output, never seen by evaluator).
External: TurnResponse (the ONLY thing Agent.respond() may return).
"""

from enum import Enum
from typing import List, Optional
from pydantic import BaseModel, Field

class Facet(str, Enum):
    CATEGORY = "category"
    AUDIENCE = "audience"
    BRAND = "brand"
    PRICE_MIN = "price_min"
    PRICE_MAX = "price_max"
    COLOR = "color"
    MATERIAL = "material"

class AddItem(BaseModel):
    facet: Facet
    value: str

class ReplaceItem(BaseModel):
    facet: Facet
    value: str

class NegativeItem(BaseModel):
    facet: Optional[Facet] = None
    value: str

class RemoveItem(BaseModel):
    facet: Facet

class QuadStateUpdate(BaseModel):
    add: List[AddItem] = Field(default_factory=list)
    replace: List[ReplaceItem] = Field(default_factory=list)
    negative: List[NegativeItem] = Field(default_factory=list)
    remove: List[RemoveItem] = Field(default_factory=list)

class AskAttribute(str, Enum):
    CATEGORY = "category"
    MATERIAL = "material"
    COLOR = "color"
    SIZE = "size"
    STYLE = "style"
    BRAND = "brand"
    BUDGET = "budget"
    FEATURE = "feature"
    USE_CASE = "use_case"
    OTHER = "other"
    NULL = "null"  # Added to ensure complete compliance

FACET_TO_ASK_ATTRIBUTE = {
    Facet.CATEGORY: AskAttribute.CATEGORY,
    Facet.BRAND: AskAttribute.BRAND,
    Facet.PRICE_MIN: AskAttribute.BUDGET,
    Facet.PRICE_MAX: AskAttribute.BUDGET,
    Facet.COLOR: AskAttribute.COLOR,
    Facet.MATERIAL: AskAttribute.MATERIAL,
    Facet.AUDIENCE: AskAttribute.OTHER,
}

class Recommendation(BaseModel):
    parent_asin: str
    score: Optional[float] = None

class Usage(BaseModel):
    prompt_tokens: int = 0
    completion_tokens: int = 0

class TurnResponse(BaseModel):
    message: str
    ask_attribute: Optional[AskAttribute] = None
    recommendations: List[Recommendation] = Field(default_factory=list)
    usage: Optional[Usage] = Field(default_factory=Usage)

    def to_dict(self) -> dict:
        """Evaluator wants a plain dict, not a Pydantic object."""
        return self.model_dump(mode="json", exclude_none=False)