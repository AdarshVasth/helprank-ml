import streamlit as st
import pandas as pd
from ranker import generate,fit,evaluate,parse_candidates,FEATURES,CANDIDATE_COLUMNS

st.set_page_config(page_title='HelpRank ML',page_icon='🔎',layout='wide')
st.title('HelpRank ML')
st.caption('Learn to order candidates · pairwise logistic regression · local CPU')
st.info('This demo learns preferences between fictional help articles from numeric features. It does not search the web, read article text or extract these features automatically. Scores order candidates; they are not relevance probabilities.')

@st.cache_resource
def experiment():
    train=generate(60,17);test=generate(20,10017)
    return fit(train),test

model,test=experiment()
k=st.selectbox('Evaluation cutoff k',[1,3,5],index=1)
report,audit=evaluate(model,test,k)
a,b=st.columns(2)
a.metric('Learned mean test NDCG',f'{report["mean_learned_ndcg"]:.3f}')
b.metric('Match-only mean test NDCG',f'{report["mean_match_only_ndcg"]:.3f}')
st.caption('20 separate test queries, 8 candidates each. All pairs for a query stay together. The training partition contains 60 different queries. Results are synthetic, not evidence of real search quality.')
query=st.selectbox('Inspect a test query',sorted(test.query_id.unique()))
group=test[test.query_id==query]
st.dataframe(model.rank(group))
st.caption('Grade is synthetic evaluation truth and is not passed to the scorer. Tied scores sort by item ID. Higher scores appear first.')

st.subheader('Rank your own small candidate table')
st.write('Supply 0–1 numeric features in the order below. Match = query match, coverage = topic coverage, clarity = readability, freshness = recency, distraction = an irrelevant simulated signal. These quantities require your own feature definition; the model has only seen the toy generator.')
sample=group[CANDIDATE_COLUMNS].to_csv(index=False)
text=st.text_area('Candidate CSV',sample,height=230)
if st.button('Rank candidates'):
    try:
        ranked=model.rank(parse_candidates(text))
        st.dataframe(ranked)
        st.download_button('Download ranked candidates',ranked.to_csv(index=False),'helprank-custom.csv','text/csv')
    except (ValueError,TypeError) as error:st.error(str(error))
with st.expander('Learned feature weights and test audit'):
    st.dataframe(pd.DataFrame({'feature':FEATURES,'weight_per_standardized_unit':model.model.coef_[0]}))
    st.caption('Signed linear score weights, not causal importance. A feature’s actual score contribution also depends on its standardized value.')
    st.dataframe(audit)
    st.download_button('Download per-query metrics',audit.to_csv(index=False),'helprank-audit.csv','text/csv')
with st.expander('Protocol and limits'):
    st.write('All unequal-grade pairs are constructed only within training queries, both directions. Ties contribute no pair. StandardScaler is fitted only on training items. The logistic model has no intercept, C=1 and max_iter=500. All settings and cutoffs are fixed in advance; choosing from test results requires a fresh final test set.')
    st.write('The same linear utility generates all synthetic queries, so this deliberately favors a linear ranker. Pair rows are correlated, not independent observations. No raw-text encoder, live retrieval, click logs, position-bias correction or production deployment is included. CSV export is an explicit download; no external inference service is used.')
