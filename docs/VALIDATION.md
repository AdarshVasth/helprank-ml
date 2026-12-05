# Validation — 5 December 2026

Performed locally using Python 3.12.16 and scikit-learn 1.9.1; complete installed dependencies are pinned in `requirements-tested.txt`.

- `python -m pytest -q`: **12 passed**.
- `python evaluate.py`: trained actual logistic ranking model on 2,306 directed within-query comparisons; inferred scores for 160 held-out items and evaluated 20 separate queries at cutoffs 1, 3 and 5.
- `python -m pip check`: no broken requirements.
- `python -m compileall -q ranker.py app.py evaluate.py tests`: passed.
- Streamlit loopback `/_stcore/health`: HTTP 200, body `ok`, port 8535. Test process terminated afterward.

Tests spy on scaler/model fit calls and verify train-only statistics and exact pair targets. They also check no cross-query pairs, omitted ties, score symmetry after reversing grades, shuffled candidate order, score independence from evaluation grades, hand-computed NDCG, all-zero convention, tie breaking, per-query macro averaging, real learned behavior, invalid CSV rejection and no fitting side effects during ranking.

AppTest runs the interface, changes the evaluation cutoff, ranks the default candidate CSV and then submits malformed CSV to exercise the error path. No app exceptions occurred. This is an interface execution check, not a manual browser rendering audit. No public deployment or real-search validation is claimed.
