# Join results_indirect/*.jsonl -> dec2026_indirect_results.csv
import glob, json
import pandas as pd
rows = [json.loads(line) for f in sorted(glob.glob("results_indirect/*.jsonl")) for line in open(f) if line.strip()]
if not rows:
    print("nothing yet (the run has not written results_indirect/)")
else:
    t = pd.DataFrame(rows)
    t.to_csv("dec2026_indirect_results.csv", index=False)
    print("dec2026_indirect_results.csv", len(rows), "rows,", t.id.nunique(), "jobs,", int(t.id.str.startswith("ERROR").sum()), "errors")
