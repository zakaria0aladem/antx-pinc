# Join results_mass/*.jsonl and results_hidden/*.jsonl -> dec2026_now_results.csv
import glob, json
import pandas as pd
rows = [dict(json.loads(line), study=d) for d in ("mass", "hidden") for f in sorted(glob.glob(f"results_{d}/*.jsonl")) for line in open(f) if line.strip()]
if not rows:
    print("nothing yet (the run has not written any results)")
else:
    t = pd.DataFrame(rows)
    t.to_csv("dec2026_now_results.csv", index=False)
    print("dec2026_now_results.csv", len(rows), "rows,", t.id.nunique(), "jobs,", int(t.id.astype(str).str.startswith("ERROR").sum()), "errors")
