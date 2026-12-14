# Join results/*.jsonl into one CSV: run on the login node after all tasks finish
import glob, json
import pandas as pd
files = sorted(glob.glob("results/*.jsonl"))
rows = [json.loads(line) for f in files for line in open(f) if line.strip()]
table = pd.DataFrame(rows)
table.to_csv("dec2026_results.csv", index=False)
print(len(rows), "rows from", len(files), "task files -> dec2026_results.csv")
print(table.groupby(["dof", "part"]).id.nunique().to_string())
