# HelpRank learning guide

1. **Start with a query.** A ranker orders multiple candidates for one need. A good grade on a different query does not necessarily make an article useful here, so comparisons stay within a query.
2. **Inspect `pairs`.** Take two unequal-grade candidates. Subtract their standardized feature vectors and mark which is better. Reversing the order negates the vector and flips the label. Tied grades do not create a comparison.
3. **Read `fit`.** The scaler sees only training items. Logistic regression learns a weight vector from training pair differences. The test queries enter neither stage. Explain why a random split of pair rows could leak the same query/candidates into both sets.
4. **Connect pair and item scores.** The pair score is `w·(zA-zB)`, equal to `w·zA-w·zB`. Sorting individual scores therefore implements the learned pair preference. Disabling the intercept keeps the reverse comparison symmetric.
5. **Compute one NDCG by hand.** Gains for grades 3,2,0 are 7,3,0. Divide each gain by log2(rank+1), sum the top k, then divide by the ideal top-k sum. The test suite contains a nonideal hand-calculated example and a deterministic tie case.
6. **Inspect the custom CSV.** Change coverage while holding other features fixed. Observe score movement. This is a model response, not a causal experiment on real user satisfaction.

## Be ready to discuss

- Why logistic regression is real ML here: coefficients are fitted from synthetic graded comparisons, not hard-coded ordering rules.
- Why pairwise classification accuracy is insufficient: the product task is ordering, so evaluate a ranking metric on complete held-out queries.
- Why 2,306 pair rows are not 2,306 independent labels: many comparisons reuse the same items and judgments.
- Why a high NDCG on this generator is unsurprising: the shared true utility is approximately linear in exactly the supplied features.
- Why scores are not relevance probabilities: the model learned relative pair preferences; absolute per-item probability labels were never fitted.

## Manageable extensions

Add development queries before tuning C. Introduce a nonlinear feature interaction and compare the failure of a linear ranker. Weight pair loss by grade gaps or compare a pointwise ordinal baseline. Keep a fresh final set and report every protocol change. These are suggestions, not implemented results.
