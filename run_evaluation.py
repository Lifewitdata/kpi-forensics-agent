"""Regenerate outputs/ from the agent. Synthetic data, seed 42."""
import json
from pathlib import Path

import kpi_forensics as kf

Path("outputs").mkdir(exist_ok=True)
df = kf.generate_orders()
cases = kf.build_cases(df)
results, summary = kf.evaluate(cases)
results.to_csv("outputs/case_results.csv", index=False)
kf.confusion_matrix(results).to_csv("outputs/confusion_matrix.csv")
Path("outputs/summary.json").write_text(json.dumps(summary, indent=2))
print(json.dumps(summary, indent=2))
