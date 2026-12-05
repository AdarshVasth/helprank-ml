# Original synthetic artifacts

These data files are generated entirely by `ranker.py` and `evaluate.py` and distributed under the MIT license. No external datasets, personal records, real article content or search logs are used.

- `train.csv`: all 480 training items, grouped into 60 queries, seed 17. Grades are synthetic observed training targets.
- `test_predictions.csv`: all 160 separate test items in 20 queries, seed 10017, synthetic evaluation grades and learned scores.
- `query_metrics_k3.csv`: all 20 per-query NDCG@3 comparisons.
- `weights.csv`: fitted coefficient per standardized feature unit.
- `metrics.json`: full-precision summary at cutoffs 1, 3 and 5, including pair count.

CSV floats are rounded to eight decimals; fitting and metrics use full precision. `article_0` through `article_7` are query-local candidate positions, not real article identifiers. The root README gives the complete generator formula. Regenerate with `python evaluate.py`; these five files are intentionally overwritten.
