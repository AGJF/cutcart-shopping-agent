# CutCart: HyperCut Shopping Agent

CutCart is a high-performance, deterministic e-commerce conversational agent built for TechJam. It replaces naive conversational LLM generation with a mathematically bounded state machine, slashing MTTC (Mean Turns to Completion) while quadrupling HitRate.

## Project Overview
Instead of feeding raw chat history into an LLM and hoping it generates a good vector search, CutCart uses a dual-layer architecture:
1. **Quad-State NLU Router:** Uses `gpt-4o-mini` strictly for NLU, coercing user intents into a Pydantic `QuadStateUpdate` (Add, Replace, Negative, Remove).
2. **Adaptive Boundary Engine:** An SQLite FTS5 + BM25 retrieval engine that calculates a dynamic $CutScore$ on remaining candidates to ask mathematically optimal bisection questions.

## Empirical Results (Public Set)
| Metric          | Baseline  | CutCart Final   | Improvement     |
| --------------- | --------- | --------------- | --------------- |
| **Hit Rate@10** | 0.125     | **0.510**       | **+308%**       |
| **MRR**         | 0.068     | **0.367**       | **+440%**       |
| **MTTC**        | 9.81      | **7.27**        | **-2.54 turns** |
| **Tech Score**  | 0.106     | **0.439**       | **+314%**       |
 
*Note on Personalization:* We explicitly disabled injecting user profile tags into the hard vector search after empirical testing (Exp 2.5) proved it caused catastrophic Query Drift, artificially inflating MTTC. 

## Setup and Installation
1. Clone the repository.
2. Install dependencies: `pip install openai pydantic python-dotenv rank_bm25`
3. Create a `.env` file in the root directory and add: `OPENAI_API_KEY="sk-..."`
4. Ensure `data/catalog.jsonl` and `data/public_set.jsonl` are present.

## Steps to Reproduce Results
Run the automated evaluator:
```bash
python -m evaluator.local_evaluator --catalog data/catalog.jsonl --dataset data/public_set.jsonl --output results/final_eval.json