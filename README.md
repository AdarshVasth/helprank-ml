# HelpRank ML

Learn to order fictional help-center search candidates with **pairwise learning to rank**. A logistic model learns which feature differences tend to put one candidate ahead of another. Inspect held-out query rankings, compare against a match-only baseline, or paste a small numeric candidate table in the local Streamlit demo.

This is a ranking lab, not a search engine: it does not retrieve documents, read article text, generate answers or automatically extract features. Unlike lexical catalog matching, it learns ordering preferences from graded examples grouped by query.

## Run

Python 3.12 recommended; verified on 3.12.16. No paid services, API keys, GPU, account or model download is needed. Internet is needed once to install dependencies; fitting and inference then run locally.

```bash
git clone https://github.com/AdarshVasth/helprank-ml.git
cd helprank-ml
python -m venv .venv
source .venv/bin/activate
# Windows PowerShell instead: .venv\Scripts\Activate.ps1
python -m pip install -r requirements-tested.txt
python -m streamlit run app.py --server.address 127.0.0.1
```

Open http://127.0.0.1:8501. Stop with Ctrl+C. The interface trains a small model at startup and caches it in memory. No model pickle or external inference service is used. The pinned environment is in `requirements-tested.txt`; broader compatible ranges are in `requirements.txt`.

```bash
python -m pytest -q
python evaluate.py
python -m pip check
```

`evaluate.py` regenerates five named files in `data/`, overwriting those generated outputs.

## Use the demo

Choose a cutoff (1, 3 or 5) and inspect a test query. The table contains synthetic relevance grades only for evaluation; scoring never consumes the grade column. Paste 2–20 candidate rows to rank one custom query:

```csv
item_id,match,coverage,clarity,freshness,distraction
article_a,0.9,0.8,0.7,0.2,0.1
article_b,0.1,0.2,0.2,0.8,0.9
```

Features must be finite numbers in [0,1]. IDs must be 1–40 letters/digits, underscores or hyphens and unique within the query; use letter-prefixed IDs so CSV parsing preserves strings. CSV must contain exactly those columns in that order, no more than 12,000 characters. Download the ranking or per-query metric audit with the explicit download controls.

The numeric features are hypothetical: query match, topic coverage, readability, recency and an irrelevant distraction signal. You must define and supply them yourself for custom input; applying these learned weights to real features is unvalidated. A ranking score is a relative linear score, **not a relevance probability**.

## Learning and architecture

| Stage | What happens |
|---|---|
| Training partition | 60 generated queries, 8 candidates each: 480 items |
| Scaling | StandardScaler fitted only to training item features |
| Pair construction | For each training query, compare all unequal-grade pairs in both directions; omit ties |
| Model fit | LogisticRegression on standardized feature differences, no intercept, C=1, max_iter=500 |
| Inference | Score an individual candidate as w · standardized_features; sort descending, with item-ID tie break |
| Evaluation | 20 separate queries (160 items), never included in scaling or pair construction |

For a pair A,B, the input is `z(A)-z(B)` and the target is 1 if grade(A)>grade(B), otherwise 0. The reverse pair has the negated difference and opposite target. This produces **2,306 directed training rows**, which are correlated comparisons from only 60 queries, not 2,306 independent user judgments. No cross-query comparisons are constructed. Both directions balance the binary targets. Intercept is disabled so reversing the difference reverses its linear score.

Individual candidate scores use the same weights. Their difference equals the learned pair score; shared scaler centering cancels when comparing two items. The weights table shows signed coefficients per standardized feature unit, not causal importance.

| File | Responsibility |
|---|---|
| `ranker.py` | Original data generator, validation, within-query pairs, model, ranking, NDCG and CSV parsing |
| `app.py` | Interactive test-query inspection, custom table ranking and downloads |
| `evaluate.py` | Actual model fit and reproducible test reports |
| `tests/` | Fit-boundary spies, exact pair behavior, hand-computed metrics, label sensitivity, parsing and app interaction |
| `data/` | Complete synthetic training and test examples, weights and audits |
| `docs/LEARNING_GUIDE.md` | Short student guide and interview discussion |
| `docs/VALIDATION.md` | Exact checks performed |

## Evaluation and measured results

Actual CPU fitting and inference on 5 December 2026, scikit-learn 1.9.1. Arithmetic mean NDCG across 20 held-out synthetic queries:

| Cutoff k | Pairwise model | Match-only sort |
|---|---:|---:|
| 1 | 0.9714 | 0.7619 |
| 3 (default) | 0.9888 | 0.8261 |
| 5 | 0.9789 | 0.8652 |

NDCG uses gains `2**grade - 1`, discounts `log2(rank+1)`, and divides by the ideal ordering's DCG at the same cutoff. All-zero queries score 0 by convention. Score ties sort by item ID. Metrics are averaged per query, not over pairs. NDCG is not classification accuracy or a percentage of satisfied users.

The settings and cutoffs were fixed before evaluation. These descriptive results use one train/test seed pair and a deliberately favorable simulator; no confidence intervals, statistical significance, deployment or real-search quality claim is made. If these test results influence parameter selection, reserve fresh final test queries before claiming generalization.

## Data provenance and limitations

All data is original synthetic output distributed under the MIT license. Each feature is independently uniform [0,1]. A latent utility is:

```text
2*match + 2*coverage + clarity + 0.3*freshness + Normal(0, 0.25)
```

Distraction has zero true coefficient. Convert utility into grades 0–3 using thresholds 1.4, 2.6 and 3.6. Train seed=17, test seed=10017. Query IDs include the seed. Reused `article_0`…`article_7` IDs denote candidate positions within each query, not shared real articles. There are no actual query strings, scraped articles, customer logs or human relevance judgments.

- The shared linear utility across all queries favors this linear ranker. It does not model changing intent, nonlinear interactions or query-specific feature weights.
- Pairwise training is a surrogate objective and does not directly optimize NDCG. Grade ties are excluded and grade-gap magnitudes do not weight training pairs.
- No text encoder, retrieval pipeline, click feedback, position-bias correction or personalization is included.
- Larger candidate sets produce quadratic numbers of pairs. Training and inference validation caps inputs at 2,000 rows; the UI deliberately allows only 20 custom candidates. No scalability benchmark is claimed.
- The scorer ignores extra metadata and grades; training requires grades 0–3. Input bounds do not ensure model applicability to real feature distributions.
- A score orders items within a query; scores should not be interpreted as calibrated cross-query relevance or confidence.
- No public deployment, manual visual browser audit or production security review was performed.

Official APIs checked on 5 December 2026:

- [LogisticRegression: fit, decision_function and fit_intercept](https://scikit-learn.org/stable/modules/generated/sklearn.linear_model.LogisticRegression.html)
- [StandardScaler: training statistics and transformation](https://scikit-learn.org/stable/modules/generated/sklearn.preprocessing.StandardScaler.html)
- [Streamlit AppTest](https://docs.streamlit.io/develop/api-reference/app-testing/st.testing.v1.apptest)

Read [the learning guide](docs/LEARNING_GUIDE.md) to prepare an internship explanation. Dependencies retain their own licenses.
