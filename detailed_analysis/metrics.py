import argparse, pandas as pd
from pathlib import Path
import matplotlib.pyplot as plt

parser = argparse.ArgumentParser()
parser.add_argument("--in", dest="inpath", required=True, help="CSV with columns: problem_id, setup_score, method_score, final_score")
parser.add_argument("--out", dest="outpath", required=True, help="Where to write summary CSV")
args = parser.parse_args()

df = pd.read_csv(args.inpath)

# Clean numeric
for c in ["setup_score","method_score","final_score"]:
    df[c] = pd.to_numeric(df[c], errors="coerce")

df["avg_0_to_3"] = df[["setup_score","method_score","final_score"]].mean(axis=1)

# Map domains
domain_map = {"P1":"Mechanics","P2":"E&M","P3":"Thermo","P4":"QM","P5":"Plasma"}
df["domain"] = df["problem_id"].map(domain_map)

# Summary per problem
per_problem = df.groupby(["problem_id","domain"], dropna=False)["avg_0_to_3"].mean().reset_index()

# Summary per domain
per_domain = df.groupby("domain", dropna=False)["avg_0_to_3"].mean().reset_index()

# Save summary CSV
outpath = Path(args.outpath)
outpath.parent.mkdir(parents=True, exist_ok=True)

summary = per_problem.merge(per_domain, on="domain", suffixes=("_problem_mean","_domain_mean"))
summary.to_csv(outpath, index=False)

# Plot domain averages (0-3 scale)
plt.figure()
plt.bar(per_domain["domain"], per_domain["avg_0_to_3"])
plt.ylim(0, 3)
plt.title("Average Score by Domain (0–3)")
plt.xlabel("Domain"); plt.ylabel("Average score")
fig_path = outpath.parent / "domain_scores.png"
plt.tight_layout()
plt.savefig(fig_path)

print(f"Wrote summary CSV to: {outpath}")
print(f"Wrote bar chart to: {fig_path}")
