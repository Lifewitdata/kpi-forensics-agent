# Evaluation report (synthetic fault suite, seed 42)

Measured by `python run_evaluation.py`. Full per-case evidence is in
`outputs/case_results.csv`; confusion matrix in `outputs/confusion_matrix.csv`.

- Cases: 30 (6 real, 6 definition, 7 logging, 6 pipeline, 5 weak evidence)
- Verdict accuracy: 100% (30/30) on this synthetic suite
- SQL execution success: 100%
- False alarm rate on real-change cases: 0% (0/6)
- Refusal accuracy on weak-evidence cases: 100% (5/5)
- Mean latency: ~88 ms per investigation

Honest limit: one injected fault at a time on synthetic data. This does not
claim equal accuracy on real company data.
