"""
CutCart / HyperCut — NLU Router. The ONLY place an LLM touches raw text.
"""
import os
from openai import OpenAI
from router.schema import QuadStateUpdate

client = OpenAI() if os.environ.get("OPENAI_API_KEY") else None

SYSTEM_PROMPT = """You are the NLU Router for a high-performance e-commerce shopping agent.
Your ONLY job is to extract user constraints from their latest message and map them to a strict JSON state update.

RULES:
1. ONLY use these facets: category, audience, brand, price_min, price_max, color, material.
2. If the user changes their mind about a facet they already set (e.g. "actually, red not blue"), use REPLACE.
3. If the user states a brand-new constraint, use ADD.
4. If the user says they do NOT want something, use NEGATIVE. If it doesn't cleanly map to one of the 7 facets, leave facet null and just put the raw disliked term/brand in value.
5. If the user says to forget/ignore a constraint entirely, use REMOVE (facet only, no value).
6. Budgets: "under $50" -> price_max=50. "over $20" -> price_min=20. "between 20 and 50" -> both.
7. Only extract what is explicitly stated. Do not guess or infer facets the user did not mention.
8. If nothing in the message maps to any facet, return all empty lists. This is valid and expected.
"""


def extract_state_update(user_message: str) -> QuadStateUpdate:
    """
    Calls the LLM to parse one user utterance into a QuadStateUpdate.
    Returns an EMPTY QuadStateUpdate (never raises) on any failure —
    a turn with no state change is far better than a crashed session,
    since exceptions count as a miss for the whole session per spec.
    """
    if client is None:
        # No API key configured — degrade gracefully instead of crashing.
        return QuadStateUpdate()

    try:
        response = client.beta.chat.completions.parse(
            model="gpt-4o-mini",
            messages=[
                {"role": "system", "content": SYSTEM_PROMPT},
                {"role": "user", "content": user_message},
            ],
            response_format=QuadStateUpdate,
            temperature=0.0,
            timeout=8.0,  # hard cap — a hung call must not eat the whole session
        )
        parsed = response.choices[0].message.parsed
        if parsed is None:
            return QuadStateUpdate()
        return parsed
    except Exception:
        # Any API error, timeout, or malformed response -> safe empty update.
        return QuadStateUpdate()


if __name__ == "__main__":
    test_message = "I'm looking for men's running shoes under 100 dollars. No Nike."
    parsed_update = extract_state_update(test_message)
    print(parsed_update.model_dump_json(indent=2))