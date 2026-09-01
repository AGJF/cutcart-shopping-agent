"""
CutCart / HyperCut — Conversation state manager.
Pure deterministic code. Takes QuadStateUpdate objects and merges them
into a running ConversationState. No LLM calls here.
"""
from dataclasses import dataclass, field
from typing import Dict, List, Optional
from router.schema import QuadStateUpdate, Facet, FACET_TO_ASK_ATTRIBUTE

@dataclass
class ConversationState:
    constraints: Dict[str, str] = field(default_factory=dict)
    negatives: List[tuple] = field(default_factory=list)
    asked_facets: set = field(default_factory=set)
    profile_tags: List[str] = field(default_factory=list)
    turn: int = 0

    def apply(self, update: QuadStateUpdate) -> None:
        """Merge one QuadStateUpdate into this state. Order: remove -> replace -> add -> negative."""
        for item in update.remove:
            self.constraints.pop(item.facet.value, None)

        for item in update.replace:
            self.constraints[item.facet.value] = item.value
            self._clear_contradicting_negatives(item.facet.value, item.value)
            self._reopen_ask_attribute(item.facet)

        for item in update.add:
            self.constraints[item.facet.value] = item.value
            self._clear_contradicting_negatives(item.facet.value, item.value)
            self._reopen_ask_attribute(item.facet)

        for item in update.negative:
            key = item.facet.value if item.facet else None
            self.negatives.append((key, item.value))

    def _clear_contradicting_negatives(self, facet_key: str, new_value: str) -> None:
        self.negatives = [
            (k, v) for k, v in self.negatives
            if not (k == facet_key and v.lower() == new_value.lower())
        ]

    def _reopen_ask_attribute(self, facet: Facet) -> None:
        ask_attr = FACET_TO_ASK_ATTRIBUTE.get(facet)
        if ask_attr:
            self.asked_facets.discard(ask_attr.value)

    def has_facet(self, facet: Facet) -> bool:
        return facet.value in self.constraints

    def get(self, facet: Facet) -> Optional[str]:
        return self.constraints.get(facet.value)