"""
CutCart / HyperCut — Offline facet pre-computation.
Runs ONCE at agent startup (or as a separate offline script), builds an
in-memory index. No LLM involved — pure dictionary/regex matching against
the real catalog fields we inspected: title, features, categories, price, store.
"""
import json
import re
from dataclasses import dataclass, field
from typing import Dict, List, Optional

COLOR_VOCAB = [
    "black", "white", "red", "blue", "green", "yellow", "pink", "purple",
    "orange", "brown", "grey", "gray", "beige", "navy", "gold", "silver",
    "tan", "khaki", "maroon", "teal", "turquoise", "burgundy", "ivory",
    "olive", "coral", "lavender", "mint", "charcoal", "cream", "multicolor",
]

MATERIAL_VOCAB = [
    "cotton", "polyester", "leather", "wool", "silk", "denim", "linen",
    "nylon", "spandex", "satin", "velvet", "suede", "cashmere", "rayon",
    "fleece", "canvas", "lace", "mesh", "faux leather", "stainless steel",
]

AUDIENCE_KEYWORDS = {
    "men": "Men", "mens": "Men", "man": "Men",
    "women": "Women", "womens": "Women", "woman": "Women",
    "kids": "Kids", "kid": "Kids", "boys": "Kids", "girls": "Kids",
    "unisex": "Unisex",
}


@dataclass
class ProductFacets:
    parent_asin: str
    title: str
    category: Optional[str] = None
    audience: Optional[str] = None
    brand: Optional[str] = None
    price: Optional[float] = None
    colors: List[str] = field(default_factory=list)
    materials: List[str] = field(default_factory=list)
    raw_text: str = ""  # title + features + description, lowercased, for negative-term matching


def _extract_audience(categories: List[str], details: dict) -> Optional[str]:
    dept = (details or {}).get("Department", "")
    if dept:
        dept_low = dept.lower()
        if dept_low in AUDIENCE_KEYWORDS:
            return AUDIENCE_KEYWORDS[dept_low]
    for cat in categories or []:
        cat_low = cat.lower()
        for kw, normalized in AUDIENCE_KEYWORDS.items():
            if kw == cat_low:
                return normalized
    return None


def _extract_vocab_matches(text: str, vocab: List[str]) -> List[str]:
    text_low = text.lower()
    found = []
    for term in vocab:
        # word-boundary match to avoid "tan" matching inside "instant"
        if re.search(r"\b" + re.escape(term) + r"\b", text_low):
            found.append(term)
    return found


def build_facet_index(catalog_path: str) -> Dict[str, ProductFacets]:
    """
    Reads catalog.jsonl once, returns {parent_asin: ProductFacets}.
    Call this ONCE at Agent construction time, never per-turn.
    """
    index: Dict[str, ProductFacets] = {}
    with open(catalog_path, "r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            row = json.loads(line)
            asin = row.get("parent_asin")
            if not asin:
                continue

            title = row.get("title") or ""
            features = row.get("features") or []
            description = row.get("description") or []
            categories = row.get("categories") or []
            details = row.get("details") or {}
            store = row.get("store")
            price = row.get("price")

            combined_text = " ".join(
                [title] + list(features) + list(description)
            )

            category = categories[-1] if categories else (categories[0] if categories else None)

            index[asin] = ProductFacets(
                parent_asin=asin,
                title=title,
                category=category,
                audience=_extract_audience(categories, details),
                brand=store,
                price=float(price) if isinstance(price, (int, float)) else None,
                colors=_extract_vocab_matches(combined_text, COLOR_VOCAB),
                materials=_extract_vocab_matches(combined_text, MATERIAL_VOCAB),
                raw_text=combined_text.lower(),
            )
    return index