"""Linear pairwise ranking with query-grouped training and evaluation."""
from dataclasses import dataclass
from io import StringIO
import numpy as np
import pandas as pd
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression

FEATURES=['match','coverage','clarity','freshness','distraction']
CANDIDATE_COLUMNS=['item_id',*FEATURES]


def values(frame):
    if not isinstance(frame,pd.DataFrame) or not set(FEATURES)<=set(frame.columns):
        raise ValueError('Missing ranking features')
    x=frame[FEATURES].to_numpy(dtype=float)
    if not 1<=len(x)<=2000 or not np.isfinite(x).all() or ((x<0)|(x>1)).any():
        raise ValueError('Features must be finite numbers between 0 and 1; maximum 2000 rows')
    return x


def validate_ids(frame):
    if not {'query_id','item_id'}<=set(frame.columns):raise ValueError('Missing query/item IDs')
    for col in ['query_id','item_id']:
        if not frame[col].map(lambda s:isinstance(s,str) and 1<=len(s)<=40 and s.replace('_','').replace('-','').isalnum()).all():
            raise ValueError('IDs must be 1–40 letters/digits, underscores or hyphens')
    if frame.duplicated(['query_id','item_id']).any():raise ValueError('Duplicate item within query')


def generate(queries=60,seed=17):
    if not isinstance(queries,int) or not 1<=queries<=100:raise ValueError('Use 1–100 queries')
    rng=np.random.default_rng(seed)
    x=rng.uniform(0,1,(queries*8,5))
    utility=x@np.array([2,2,1,.3,0])+rng.normal(0,.25,len(x))
    frame=pd.DataFrame(x,columns=FEATURES)
    frame.insert(0,'item_id',[f'article_{i%8}' for i in range(len(x))])
    frame.insert(0,'query_id',[f's{seed}_q{i//8}' for i in range(len(x))])
    frame['grade']=np.digitize(utility,[1.4,2.6,3.6])
    return frame


def pairs(frame,scaled):
    """Both directions of every unequal-grade within-query pair; ties excluded."""
    if len(frame)!=len(scaled):raise ValueError('Pair features must align with rows')
    differences=[];labels=[]
    for positions in frame.groupby('query_id',sort=False).indices.values():
        for offset,i in enumerate(positions):
            for j in positions[offset+1:]:
                a,b=frame.grade.iloc[i],frame.grade.iloc[j]
                if a==b:continue
                diff=scaled[i]-scaled[j]
                differences.extend([diff,-diff]);labels.extend([int(a>b),int(b>a)])
    if not differences:raise ValueError('Need at least one unequal-grade within-query pair')
    return np.array(differences),np.array(labels)


@dataclass
class Ranker:
    scaler: StandardScaler
    model: LogisticRegression
    pair_rows: int

    def scores(self,frame):
        return self.model.decision_function(self.scaler.transform(values(frame)))

    def rank(self,candidates):
        validate_ids(candidates)
        if candidates.query_id.nunique()!=1:raise ValueError('Rank one query at a time')
        return candidates.assign(score=self.scores(candidates)).sort_values(['score','item_id'],ascending=[False,True]).reset_index(drop=True)


def fit(train):
    validate_ids(train);x=values(train)
    if 'grade' not in train or not train.grade.isin([0,1,2,3]).all():raise ValueError('Grades must be integers 0–3')
    scaler=StandardScaler().fit(x)
    diff,y=pairs(train,scaler.transform(x))
    model=LogisticRegression(fit_intercept=False,C=1,max_iter=500).fit(diff,y)
    return Ranker(scaler,model,len(y))


def ndcg(grades,scores,item_ids,k=3):
    """Exponential gains; deterministic item-ID tie break; all-zero query => 0."""
    grades=np.asarray(grades,dtype=float);scores=np.asarray(scores,dtype=float)
    if grades.ndim!=1 or len(grades)!=len(scores) or len(item_ids)!=len(grades) or not len(grades):raise ValueError('Aligned nonempty inputs required')
    if not isinstance(k,int) or not 1<=k<=len(grades):raise ValueError('k must be inside query size')
    if not np.isfinite(scores).all() or not np.isfinite(grades).all() or not np.isin(grades,[0,1,2,3]).all():raise ValueError('Finite scores and grades 0–3 required')
    order=np.lexsort((np.asarray(item_ids,dtype=str),-scores))[:k]
    discount=np.log2(np.arange(2,k+2))
    dcg=np.sum((2**grades[order]-1)/discount)
    ideal=np.sum((2**np.sort(grades)[::-1][:k]-1)/discount)
    return float(dcg/ideal) if ideal else 0.


def evaluate(ranker,test,k=3):
    validate_ids(test);values(test)
    rows=[]
    for query,group in test.groupby('query_id',sort=True):
        learned=ranker.scores(group)
        rows.append({'query_id':query,'items':len(group),
            'learned_ndcg':ndcg(group.grade,learned,group.item_id,k),
            'match_only_ndcg':ndcg(group.grade,group['match'],group.item_id,k)})
    audit=pd.DataFrame(rows)
    return {'test_queries':len(audit),'test_items':len(test),'k':k,'train_pair_rows':ranker.pair_rows,
            'mean_learned_ndcg':float(audit.learned_ndcg.mean()),
            'mean_match_only_ndcg':float(audit.match_only_ndcg.mean())},audit


def parse_candidates(text):
    if not isinstance(text,str) or not 1<=len(text)<=12000:raise ValueError('Paste 1–12000 characters of CSV')
    try:frame=pd.read_csv(StringIO(text),keep_default_na=False)
    except (pd.errors.ParserError,pd.errors.EmptyDataError) as e:raise ValueError('Invalid CSV') from e
    if list(frame.columns)!=CANDIDATE_COLUMNS or not 2<=len(frame)<=20:raise ValueError('Use item_id then the five features, 2–20 rows')
    frame.insert(0,'query_id','custom')
    validate_ids(frame);values(frame)
    return frame
