"""
CutCart / HyperCut — Retrieval + scoring.
BM25 (keyword) + deterministic facet bonuses/penalties on top.
No external vector DB — everything in-memory, per constraint.
"""
from typing import Dict, List, Optional
from rank_bm25 import BM25Okapi
from retrieval.facets import ProductFacets
from router.state import ConversationState
from router.schema import Facet

# Tunable weights — log these in experiments.md if you change them.
FACET_MATCH_BONUS = 2.0
NEGATIVE_PENALTY = 5.0
NULL_PRICE_SOFT_PENALTY = 0.5  # small, since 78.9% of catalog has null price


class Retriever:
    def __init__(self, facet_index: Dict[str, ProductFacets]):
        self.facet_index = facet_index
        self.asins = list(facet_index.keys())
        tokenized_corpus = [facet_index[a].raw_text.split() for a in self.asins]
        self.bm25 = BM25Okapi(tokenized_corpus)

    def search(self, query_text: str, state: ConversationState, top_k: int = 10) -> List[str]:
        tokenized_query = query_text.lower().split()
        bm25_scores = self.bm25.get_scores(tokenized_query)

        scored = []
        for i, asin in enumerate(self.asins):
            product = self.facet_index[asin]
            score = float(bm25_scores[i])
            score += self._facet_bonus(product, state)
            score -= self._negative_penalty(product, state)
            scored.append((asin, score))

        scored.sort(key=lambda x: x[1], reverse=True)
        return [asin for asin, _ in scored[:top_k]]

    def _facet_bonus(self, product: ProductFacets, state: ConversationState) -> float:
        bonus = 0.0
        cat = state.get(Facet.CATEGORY)
        if cat and product.category and cat.lower() in product.category.lower():
            bonus += FACET_MATCH_BONUS

        audience = state.get(Facet.AUDIENCE)
        if audience and product.audience and audience.lower() == product.audience.lower():
            bonus += FACET_MATCH_BONUS

        brand = state.get(Facet.BRAND)
        if brand and product.brand and brand.lower() in product.brand.lower():
            bonus += FACET_MATCH_BONUS

        color = state.get(Facet.COLOR)
        if color and color.lower() in [c.lower() for c in product.colors]:
            bonus += FACET_MATCH_BONUS

        material = state.get(Facet.MATERIAL)
        if material and material.lower() in [m.lower() for m in product.materials]:
            bonus += FACET_MATCH_BONUS

        price_max = state.get(Facet.PRICE_MAX)
        if price_max:
            try:
                pm = float(price_max)
                if product.price is None:
                    bonus -= NULL_PRICE_SOFT_PENALTY
                elif product.price <= pm:
                    bonus += FACET_MATCH_BONUS
                else:
                    bonus -= FACET_MATCH_BONUS  # over budget, penalize but don't exclude
            except ValueError:
                pass

        price_min = state.get(Facet.PRICE_MIN)
        if price_min:
            try:
                pmin = float(price_min)
                if product.price is None:
                    bonus -= NULL_PRICE_SOFT_PENALTY
                elif product.price >= pmin:
                    bonus += FACET_MATCH_BONUS
                else:
                    bonus -= FACET_MATCH_BONUS
            except ValueError:
                pass

        return bonus

    def _negative_penalty(self, product: ProductFacets, state: ConversationState) -> float:
        penalty = 0.0
        for facet_key, value in state.negatives:
            value_low = value.lower()
            if facet_key == Facet.BRAND.value and product.brand and value_low in product.brand.lower():
                penalty += NEGATIVE_PENALTY
            elif facet_key == Facet.COLOR.value and value_low in [c.lower() for c in product.colors]:
                penalty += NEGATIVE_PENALTY
            elif facet_key == Facet.MATERIAL.value and value_low in [m.lower() for m in product.materials]:
                penalty += NEGATIVE_PENALTY
            elif facet_key is None:
                # facet-agnostic negative -> raw text match
                if value_low in product.raw_text:
                    penalty += NEGATIVE_PENALTY
        return penalty