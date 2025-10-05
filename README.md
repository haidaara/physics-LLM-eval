# Physics LLM Evaluation Pack (Starter)

**Goal (3 days):** Author 5 physics problems with worked solutions, score AI answers with a simple rubric (0–3), and make a 1–2 page summary.

## How to use (quick)
1) Open each file in `problems/` and **keep or edit** the problems & solutions.
2) Ask any AI model to answer each problem (one by one). Copy its answers into a doc for yourself.
3) Fill `scoring/scores_template.csv` with your scores (0–3) for **Setup**, **Method**, **Final** for each problem.
4) Run the analysis script to get averages and a bar chart:
   ```bash
   # In a Python environment with pandas + matplotlib installed
   python analysis/metrics.py --in scoring/scores_template.csv --out scoring/summary.csv
   ```
5) Write a short summary in `docs/report_template.md` (1–2 pages).

## Files
- `problems/` — 5 ready problems (Mechanics, E&M, Thermo, QM, Plasma) with step-by-step solutions.
- `rubric/rubric.csv` — 3 criteria per problem (Setup, Method, Final/Units), each 0–3 with descriptors.
- `scoring/scores_template.csv` — rows ready to fill for your model runs.
- `analysis/metrics.py` — computes per-problem & per-domain averages; makes a bar chart.
- `docs/report_template.md` — paste your key findings.

*Tip:* If time is short, keep the problems as-is. If you want to customize later, edit them after your first run.
