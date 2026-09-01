"""
CutCart / HyperCut — Convergence + clarification decision.
Simplified for time budget: score-gap convergence check +
"ask about the most impactful unset facet" heuristic, rather than
full CutScore bisection math. Document this scope cut in your report.
"""
from typing import List, Optional, Tuple
from retrieval.facets import ProductFacets
from router.state import ConversationState
from router.schema import Facet, FACET_TO_ASK_ATTRIBUTE, AskAttribute

CONVERGENCE_THRESHOLD = 3.0  # tune based on your scorer's typical score range

# Order reflects rough impact/coverage in this catalog — category and
# audience split the pool most cleanly; price is least reliable due to
# 78.9% null coverage, so ask about it last.
FACET_ASK_PRIORITY = [
    Facet.CATEGORY,
    Facet.AUDIENCE,
    Facet.COLOR,
    Facet.MATERIAL,
    Facet.BRAND,
    Facet.PRICE_MAX,
]


def has_converged(scored_asins: List[Tuple[str, float]]) -> bool:
    """scored_asins: [(asin, score), ...] sorted descending, already top-10."""
    if len(scored_asins) < 2:
        return True
    top1 = scored_asins[0][1]
    bottom = scored_asins[-1][1]
    return (top1 - bottom) >= CONVERGENCE_THRESHOLD


def choose_clarifying_attribute(state: ConversationState) -> Optional[AskAttribute]:
    """
    Picks the highest-priority facet not yet set AND not yet asked about.
    Returns the OFFICIAL ask_attribute value (never an internal-only facet
    like AUDIENCE directly) via FACET_TO_ASK_ATTRIBUTE.
    Returns None if nothing left worth asking (recommend instead).
    """
    for facet in FACET_ASK_PRIORITY:
        if state.has_facet(facet):
            continue
        ask_attr = FACET_TO_ASK_ATTRIBUTE.get(facet, AskAttribute.OTHER)
        if ask_attr.value in state.asked_facets:
            continue
        state.asked_facets.add(ask_attr.value)
        return ask_attr
    return None