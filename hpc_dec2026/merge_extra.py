# Join results/*.jsonl -> dec2026_results.csv (whole study, leftovers included) and results_extra/*.jsonl -> dec2026_extra_results.csv
import glob, json
import pandas as pd
for folder, out in [("results", "dec2026_results.csv"), ("results_extra", "dec2026_extra_results.csv")]:
    rows = [json.loads(line) for f in sorted(glob.glob(f"{folder}/*.jsonl")) for line in open(f) if line.strip()]
    if not rows:
        print(out, ": nothing yet (the run has not written results here)"); continue
    t = pd.DataFrame(rows)
    t.to_csv(out, index=False)
    print(out, len(rows), "rows,", t.id.nunique(), "jobs,", int(t.id.str.startswith("ERROR").sum()), "errors")
