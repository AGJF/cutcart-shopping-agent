from __future__ import annotations

import json
import re
import sqlite3
import traceback
from pathlib import Path
from typing import Optional

from router.llm_router import extract_state_update
from router.state import ConversationState
from router.schema import Facet, FACET_TO_ASK_ATTRIBUTE, AskAttribute, TurnResponse, Recommendation, Usage

TOKEN_RE = re.compile(r"[a-z0-9]+", re.IGNORECASE)
STOPWORDS = {
    "a", "an", "and", "are", "as", "at", "be", "but", "by", "for", "from",
    "i", "in", "is", "it", "me", "my", "of", "on", "or", "please", "some",
    "that", "the", "this", "to", "want", "with", "would", "you", "looking", "actually", "not", "no"
}

COLOR_VOCAB = [
    "black", "white", "red", "blue", "green", "yellow", "pink", "purple",
    "orange", "brown", "grey", "gray", "beige", "navy", "gold", "silver",
    "tan", "khaki", "maroon", "teal", "burgundy", "ivory", "olive",
]
MATERIAL_VOCAB = [
    "cotton", "polyester", "leather", "wool", "silk", "denim", "linen",
    "nylon", "spandex", "satin", "velvet", "suede", "cashmere", "rayon",
    "fleece", "canvas", "mesh",
]
AUDIENCE_KEYWORDS = {
    "men": "Men", "mens": "Men", "women": "Women", "womens": "Women",
    "kids": "Kids", "boys": "Kids", "girls": "Kids", "unisex": "Unisex",
}
FACET_ASK_PRIORITY = [Facet.CATEGORY, Facet.AUDIENCE, Facet.COLOR, Facet.MATERIAL, Facet.BRAND, Facet.PRICE_MAX]

def _text(value: object) -> str:
    if value is None:
        return ""
    if isinstance(value, dict):
        return " ".join(f"{key} {item}" for key, item in value.items())
    if isinstance(value, list):
        return " ".join(str(item) for item in value)
    return str(value)

def _terms(text: str) -> list[str]:
    return [t.lower() for t in TOKEN_RE.findall(text) if len(t) > 1 and t.lower() not in STOPWORDS]

def _match_vocab(text: str, vocab: list[str]) -> list[str]:
    low = text.lower()
    return [w for w in vocab if re.search(r"\b" + re.escape(w) + r"\b", low)]

def _extract_audience(categories: str, details: str) -> Optional[str]:
    combined = f"{categories} {details}".lower()
    for kw, normalized in AUDIENCE_KEYWORDS.items():
        if re.search(r"\b" + kw + r"\b", combined):
            return normalized
    return None

class Agent:
    def __init__(self, catalog_path: str | Path = "data/catalog.jsonl") -> None:
        self.catalog_path = Path(catalog_path)
        self.connection = sqlite3.connect(":memory:")
        self._sessions: dict[str, ConversationState] = {}
        self._facets: dict[str, dict] = {}
        self._build_index()

    def _build_index(self) -> None:
        cursor = self.connection.cursor()
        cursor.execute(
            "CREATE VIRTUAL TABLE products USING fts5("
            "parent_asin UNINDEXED, title, categories, features, details, store, description, "
            "tokenize='unicode61 remove_diacritics 2')"
        )
        batch: list[tuple] = []
        with self.catalog_path.open(encoding="utf-8") as handle:
            for line in handle:
                product = json.loads(line)
                asin = str(product["parent_asin"])
                title = _text(product.get("title"))
                categories = _text(product.get("categories"))
                features = _text(product.get("features"))
                details = _text(product.get("details"))
                store = _text(product.get("store"))
                description = _text(product.get("description"))

                batch.append((asin, title, categories, features, details, store, description))

                combined = f"{title} {features} {description}"
                price = product.get("price")
                self._facets[asin] = {
                    "category": categories.split()[-1] if categories else None,
                    "audience": _extract_audience(categories, details),
                    "brand": store or None,
                    "price": float(price) if isinstance(price, (int, float)) else None,
                    "colors": _match_vocab(combined, COLOR_VOCAB),
                    "materials": _match_vocab(combined, MATERIAL_VOCAB),
                    "raw_text": combined.lower(),
                }

                if len(batch) >= 1000:
                    cursor.executemany("INSERT INTO products VALUES (?, ?, ?, ?, ?, ?, ?)", batch)
                    batch.clear()
        if batch:
            cursor.executemany("INSERT INTO products VALUES (?, ?, ?, ?, ?, ?, ?)", batch)
        self.connection.commit()

    def reset(self, session_id: str, user_profile: dict) -> None:
        state = ConversationState()
        state.profile_tags = (user_profile or {}).get("preference_tags") or []
        self._sessions[session_id] = state

    def respond(self, session_id: str, user_message: str, turn: int, top_k: int) -> dict:
        try:
            state = self._sessions.get(session_id)
            if state is None:
                raise RuntimeError("reset must be called before respond")
            state.turn = turn

            # 1. Update State
            update = extract_state_update(user_message)
            state.apply(update)

            # 2. Retrieve & Rerank
            candidates = self._bm25_candidates(user_message, state, top_k=max(top_k * 5, 50))
            scored_candidates = self._rerank(candidates, state)
            
            final_ranked_asins = [a for a, _ in scored_candidates[:top_k]]

            # 3. Restored Exp 2.0 Stable Convergence Math
            is_converged = False
            if turn >= 9:
                is_converged = True
            elif len(state.constraints) >= 4:
                is_converged = True
            elif len(scored_candidates) >= 2:
                top_score = scored_candidates[0][1]
                runner_up = scored_candidates[1][1]
                if (top_score - runner_up) >= 3.0:  # Restored safe delta
                    is_converged = True
            elif len(scored_candidates) == 1:
                is_converged = True

            # 4. Clarify or Recommend
            ask_attribute = None
            if is_converged:
                message = "Here are some top options that perfectly match what you're looking for."
            else:
                ask_attribute = self._choose_ask_attribute(state, final_ranked_asins)
                if ask_attribute:
                    message = f"Do you have a {ask_attribute.value.replace('_', ' ')} preference?"
                else:
                    message = "Here are the top options based on what you shared."

            return TurnResponse(
                message=message,
                ask_attribute=ask_attribute,
                recommendations=[Recommendation(parent_asin=a) for a in final_ranked_asins],
            ).to_dict()

        except Exception as e:
            traceback.print_exc()
            return TurnResponse(
                message="I encountered an issue finding that, but here are some options.",
                recommendations=[]
            ).to_dict()

    def _bm25_candidates(self, user_message: str, state: ConversationState, top_k: int) -> list[str]:
        negative_terms = set()
        for _, val in state.negatives:
            negative_terms.update(_terms(val))

        query_terms = _terms(user_message)
        for val in state.constraints.values():
            query_terms.extend(_terms(str(val)))
            
        unique_terms = []
        for term in dict.fromkeys(query_terms):
            if term not in negative_terms:
                unique_terms.append(term)
                
        unique_terms = unique_terms[:40]
        
        if not unique_terms:
            rows = self.connection.execute("SELECT parent_asin FROM products LIMIT ?", (top_k,)).fetchall()
            return [str(r[0]) for r in rows]

        expression = " OR ".join(f'"{term}"' for term in unique_terms)
        rows = self.connection.execute(
            "SELECT parent_asin FROM products WHERE products MATCH ? "
            "ORDER BY bm25(products, 6.0, 4.0, 2.5, 2.5, 1.5, 1.0) LIMIT ?",
            (expression, top_k),
        ).fetchall()
        return [str(r[0]) for r in rows]

    def _rerank(self, candidates: list[str], state: ConversationState) -> list[tuple[str, float]]:
        scored = []
        for asin in candidates:
            f = self._facets.get(asin, {})
            score = 0.0

            # Positives
            cat = state.get(Facet.CATEGORY)
            if cat and f.get("category") and cat.lower() in f["category"].lower():
                score += 3.0
            audience = state.get(Facet.AUDIENCE)
            if audience and f.get("audience") and audience.lower() == f["audience"].lower():
                score += 3.0
            brand = state.get(Facet.BRAND)
            if brand and f.get("brand") and brand.lower() in f["brand"].lower():
                score += 3.0
            color = state.get(Facet.COLOR)
            if color and color.lower() in [c.lower() for c in f.get("colors", [])]:
                score += 3.0
            material = state.get(Facet.MATERIAL)
            if material and material.lower() in [m.lower() for m in f.get("materials", [])]:
                score += 3.0
            
            # Price handling
            price_max = state.get(Facet.PRICE_MAX)
            if price_max:
                try:
                    pm = float(price_max)
                    price = f.get("price")
                    score += 2.0 if (price is not None and price <= pm) else (-0.5 if price is None else -2.0)
                except ValueError:
                    pass
                    
            # Negatives
            for facet_key, value in state.negatives:
                value_low = value.lower()
                if facet_key == Facet.BRAND.value and f.get("brand") and value_low in f["brand"].lower():
                    score -= 8.0
                elif facet_key == Facet.COLOR.value and value_low in [c.lower() for c in f.get("colors", [])]:
                    score -= 8.0
                elif facet_key == Facet.MATERIAL.value and value_low in [m.lower() for m in f.get("materials", [])]:
                    score -= 8.0
                elif facet_key is None and value_low in f.get("raw_text", ""):
                    score -= 8.0
                    
            scored.append((asin, score))
            
        scored.sort(key=lambda x: x[1], reverse=True)
        return scored

    def _choose_ask_attribute(self, state: ConversationState, candidates: list[str]) -> Optional[AskAttribute]:
        if not candidates:
            return None
            
        best_facet = None
        best_score = -1.0
        
        for facet in FACET_ASK_PRIORITY:
            if state.has_facet(facet):
                continue
                
            ask_attr = FACET_TO_ASK_ATTRIBUTE.get(facet, AskAttribute.OTHER)
            if ask_attr.value in state.asked_facets:
                continue
                
            # Distribution Math
            value_counts = {}
            valid_count = 0
            
            for asin in candidates:
                f = self._facets.get(asin, {})
                val = None
                if facet == Facet.CATEGORY: val = f.get("category")
                elif facet == Facet.AUDIENCE: val = f.get("audience")
                elif facet == Facet.BRAND: val = f.get("brand")
                elif facet == Facet.COLOR: val = f.get("colors")[0] if f.get("colors") else None
                elif facet == Facet.MATERIAL: val = f.get("materials")[0] if f.get("materials") else None
                elif facet == Facet.PRICE_MAX: val = "has_price" if f.get("price") is not None else None
                
                if val:
                    value_counts[val] = value_counts.get(val, 0) + 1
                    valid_count += 1
            
            if valid_count < 3:
                continue
                
            # Balance * Coverage
            max_freq = max(value_counts.values())
            balance = 1.0 - (max_freq / valid_count)
            coverage = valid_count / len(candidates)
            cut_score = balance * coverage
            
            if cut_score > best_score:
                best_score = cut_score
                best_facet = facet
                
        if best_facet and best_score > 0.05:
            ask_attr = FACET_TO_ASK_ATTRIBUTE.get(best_facet, AskAttribute.OTHER)
            state.asked_facets.add(ask_attr.value)
            return ask_attr
            
        return None