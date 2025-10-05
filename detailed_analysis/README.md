
# AI PSET Evaluator

Two files you care about:

- `validator.py` — checks your JSONs (predictions + gold entries) against your schema.
- `scorer.py` — scores predictions vs. gold with numeric+text logic and unit normalization.

## Install (no extra deps required)
Works with standard Python 3.10+; `pandas` is optional for CSV aggregation.

## Quick Start
```bash
python scorer.py \
  --gold /mnt/data/PS1_gold.json \
  --preds /mnt/data/preds \
  --out   /mnt/data/score_out
```

### Predictions layout
- Either put all JSONs in one folder:
  - `/mnt/data/preds/PS1_Q1_a.json`, `/mnt/data/preds/PS1_Q1_b.json`, ...
- Or create subfolders per model:
  - `/mnt/data/preds/gpt-4o/PS1_Q1_a.json`
  - `/mnt/data/preds/sonnet/PS1_Q1_a.json`

Each file contains one JSON object with a matching `"id"`. For numeric tasks, the strict schema is:
```json
{
  "id": "PS1_Q1_a",
  "pred": { "value": 1.23, "unit": "m" },
  "confidence": 0.82,
  "audit": { "equations_used": [], "assumptions": [], "approximations": [] },
  "notes": ""
}
```

### Gold layout
Array-, JSONL-, or concatenated-JSON supported, with entries like:

**Numeric**
```json
{
  "id": "PS1_Q1_a",
  "gold": { "type":"numeric", "value": 1.25, "unit":"m", "tol_abs": 0.05, "tol_rel": 0.02 }
}
```

**Text**
```json
{
  "id": "PS1_Q2_b",
  "gold": { "type":"text", "must_include":["Gauss's law"], "banned":["nonsense"] }
}
```

### Output
- `score_report.csv` / `score_report.json` — one row per (model, question)
- `summary_by_model.csv` — totals and pass rates

### Notes
- Units are normalized with a small dictionary (m, cm, mm, km; s, min, h; kg, g; rad).
- `unit_ok` requires equivalent normalized unit keys (e.g., `cm` vs `cm`, or `m` vs `meter`).

### Next ideas
- Extend unit conversions (e.g., N, J, Pa, eV).
- Partial credit for text tasks with weights.
- Strict JSON validation mode that *rejects* any deviation for numeric tasks.
