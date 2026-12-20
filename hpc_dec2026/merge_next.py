# Join results_next/*.jsonl -> dec2026_next_results.csv
import glob, json
import pandas as pd
rows = [json.loads(line) for f in sorted(glob.glob("results_next/*.jsonl")) for line in open(f) if line.strip()]
if not rows:
    print("nothing yet (the run has not written results_next/)")
else:
    t = pd.DataFrame(rows)
    t.to_csv("dec2026_next_results.csv", index=False)
    print("dec2026_next_results.csv", len(rows), "rows,", t.id.nunique(), "jobs,", int(t.id.astype(str).str.startswith("ERROR").sum()), "errors")
