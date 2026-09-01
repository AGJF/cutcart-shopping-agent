## Baseline — Starter BM25 Agent
Date: 2026-08-31
Command: python -m evaluator.local_evaluator --catalog data/catalog.jsonl --dataset data/public_set.jsonl --output results/baseline.json

| Metric                      | Value    |
|-----------------------------|----------|  
| Hit Rate@10                 | 0.125    |
| MRR                         | 0.068034 |
| MTTC                        | 9.81     |
| Efficiency                  | 0.119    |
| Recommended Technical Score | 0.10671  |

### Scenario breakdown
| Scenario        | n  | Hit@10 | MRR    | MTTC  |
|-----------------|----|--------|--------|-------|
| boundary        | 10 | 0.000  | 0.000  | 11.00 |
| browsing        | 80 | 0.025  | 0.0045 | 10.75 |
| buying          | 80 | 0.2375 | 0.1265 | 8.625 |
| intent_override | 30 | 0.1333 | 0.1042 | 10.07 |

### Notes
- No conversational state; every turn treated independently.
- `boundary` scenario at 0 across all metrics — confirms no disambiguation mechanism exists yet. Direct target for Phase 3 (Adaptive Boundary Engine).
- MTTC near cap (9.81/10) suggests agent isn't converging early — likely returning low-confidence results without a stopping signal, or running out of turns without a decision. Need to check local_evaluator.py's exact MTTC/convergence definition before Phase 4 (Convergence-Triggered Policy) design.
- `buying` >> `browsing` performance gap suggests retrieval quality is fine for specific queries; the gap is entirely in narrowing broad/ambiguous ones.

## Exp 1.0 — Deterministic Router & Hybrid Retrieval
Date: 2026-09-01
Command: python -m evaluator.local_evaluator --catalog data/catalog.jsonl --dataset data/public_set.jsonl --output results/hypercut_v2.json

| Metric                      | Value    |
|-----------------------------|----------|  
| Hit Rate@10                 | 0.480000 |
| MRR                         | 0.340476 |
| MTTC                        | 7.140000 |
| Efficiency                  | 0.386000 |
| Recommended Technical Score | 0.419343 |

### Scenario breakdown
| Scenario        | n  | Hit@10 | MRR      | MTTC     |
|-----------------|----|--------|----------|----------|
| boundary        | 10 | 0.6000 | 0.600000 | 6.600000 |
| browsing        | 80 | 0.5000 | 0.341682 | 7.087500 |
| buying          | 80 | 0.5125 | 0.343884 | 6.550000 |
| intent_override | 30 | 0.3000 | 0.241667 | 9.033333 |

### Notes
- Replaced stateless baseline with Pydantic Quad-State Router and SQLite FTS5 + Facet Bonus scoring.
- Massive leap in overall Hit Rate (~4x improvement from 0.125 to 0.48).
- `boundary` scenario completely fixed (Hit@10 jumped from 0.0 to 0.6).
- `intent_override` is the new weak point. The agent struggles to recover when users change their minds, leading to a high MTTC (9.03) in this scenario. This is due to negative terms bleeding into the BM25 string (e.g., "not blue" searches for "blue").


## Exp 2.0 — Adaptive Boundary Engine & Negative Bleed Fix
Date: 2026-09-01
Command: python -m evaluator.local_evaluator --catalog data/catalog.jsonl --dataset data/public_set.jsonl --output results/hypercut_v3.json

| Metric                      | Value    |
|-----------------------------|----------|  
| Hit Rate@10                 | 0.510000 |
| MRR                         | 0.366935 |
| MTTC                        | 7.270000 |
| Efficiency                  | 0.373000 |
| Recommended Technical Score | 0.439681 |

### Scenario breakdown
| Scenario        | n  | Hit@10 | MRR      | MTTC     |
|-----------------|----|--------|----------|----------|
| boundary        | 10 | 0.6000 | 0.600000 | 7.000000 |
| browsing        | 80 | 0.5125 | 0.343244 | 7.425000 |
| buying          | 80 | 0.5125 | 0.343884 | 6.837500 |
| intent_override | 30 | 0.4667 | 0.413889 | 8.100000 |

### Notes
- Implemented Adaptive Boundary Engine (dynamic $CutScore$ bisection) and isolated explicit negatives from the BM25 query.
- `intent_override` performance surged: Hit Rate jumped from 0.30 to 0.467, and MRR nearly doubled. The BM25 bleed fix worked perfectly.
- Overall MTTC regressed slightly (7.14 -> 7.27). The agent's bisection logic is too cautious, preferring to ask questions rather than risk recommending too early. Direct target for Phase 4 (Convergence Clamping & Personalization injection).

## Exp 2.5 — Hard Personalization Injection (Failed)
Date: 2026-09-01
Command: python -m evaluator.local_evaluator --catalog data/catalog.jsonl --dataset data/public_set.jsonl --output results/hypercut_v4.json

| Metric                      | Value    |
|-----------------------------|----------|  
| Hit Rate@10                 | 0.230000 |
| MRR                         | 0.079270 |
| MTTC                        | 9.105000 |
| Efficiency                  | 0.189500 |
| Recommended Technical Score | 0.176681 |

### Notes
- Injected `user_profile.preference_tags` into the hard BM25 query. Caused massive Query Drift and tanked the score. 

## Exp 3.0 — Soft Personalization (Failed)
Date: 2026-09-01
Command: python -m evaluator.local_evaluator --catalog data/catalog.jsonl --dataset data/public_set.jsonl --output results/hypercut_v5.json

| Metric                      | Value    |
|-----------------------------|----------|  
| Hit Rate@10                 | 0.340000 |
| MRR                         | 0.139587 |
| MTTC                        | 8.355000 |
| Efficiency                  | 0.264500 |
| Recommended Technical Score | 0.264776 |

### Notes
- Shifted personalization to a soft +0.5 reranking bonus. Rebounded, but remained far below Exp 2.0. 
- **Conclusion:** Profile tags in this dataset are lexically noisy trap features. Pruning entirely to protect MRR.