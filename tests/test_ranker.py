import numpy as np
import pandas as pd
import pytest
from ranker import FEATURES,generate,pairs,fit,ndcg,evaluate,parse_candidates,values
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression

@pytest.fixture(scope='module')
def model():return fit(generate())


def test_pair_construction_never_crosses_queries():
    frame=pd.DataFrame({'query_id':['a','a','b','b'],'grade':[0,3,2,2]})
    z=np.array([[1,0],[4,1],[99,99],[100,100]])
    x,y=pairs(frame,z)
    np.testing.assert_array_equal(x,[[-3,-1],[3,1]])
    np.testing.assert_array_equal(y,[0,1])
    with pytest.raises(ValueError):pairs(frame.iloc[2:],z[2:])


def test_fit_boundaries_and_group_split(monkeypatch):
    calls=[]
    for cls,name in [(StandardScaler,'scaler'),(LogisticRegression,'model')]:
        original=cls.fit
        def spy(self,x,y=None,*args,_original=original,_name=name,**kwargs):
            calls.append((_name,np.asarray(x).copy(),None if y is None else np.asarray(y).copy()))
            return _original(self,x,y,*args,**kwargs)
        monkeypatch.setattr(cls,'fit',spy)
    train,test=generate(),generate(20,10017)
    m=fit(train)
    assert set(train.query_id).isdisjoint(test.query_id)
    assert calls[0][1].shape==(480,5) and len(calls)==2
    np.testing.assert_allclose(m.scaler.mean_,train[FEATURES].mean())
    expected_x,expected_y=pairs(train,m.scaler.transform(values(train)))
    np.testing.assert_allclose(calls[1][1],expected_x)
    np.testing.assert_array_equal(calls[1][2],expected_y)
    assert m.pair_rows==len(expected_y) and len(expected_y)>1000
    evaluate(m,test);assert len(calls)==2


def test_ndcg_hand_calculation_ties_and_zero():
    expected=(3/np.log2(3))/(7+3/np.log2(3))
    assert ndcg([3,2,0],[0,1,2],['a','b','c'],2)==pytest.approx(expected)
    assert ndcg([3,2,0],[3,2,0],['a','b','c'],3)==pytest.approx(1)
    assert ndcg([0,0],[1,2],['a','b'],2)==0
    assert ndcg([3,0],[1,1],['b','a'],1)==0 # ID tie-break selects a
    with pytest.raises(ValueError):ndcg([3,0],[1,2],['a','b'],3)


def test_model_learns_labels_and_not_row_order(model):
    train=generate();other=fit(train.assign(grade=3-train.grade))
    np.testing.assert_allclose(other.model.coef_,-model.model.coef_,atol=1e-7)
    group=generate(1,10017)
    assert model.rank(group).item_id.tolist()==model.rank(group.sample(frac=1,random_state=2)).item_id.tolist()
    np.testing.assert_allclose(model.scores(group),model.scores(group.assign(grade=0)))
    assert np.max(model.model.n_iter_)<500
    assert not model.model.fit_intercept


def test_evaluation_is_macro_query_average(model):
    test=generate(20,10017);report,audit=evaluate(model,test)
    assert report['test_queries']==20 and report['test_items']==160
    assert report['mean_learned_ndcg']==pytest.approx(audit.learned_ndcg.mean())
    assert audit.learned_ndcg.between(0,1).all()
    # Fixed easy simulator only: not a promised production improvement.
    assert report['mean_learned_ndcg']>report['mean_match_only_ndcg']
    pd.testing.assert_frame_equal(generate(),generate())


@pytest.mark.parametrize('bad',[
 'item_id,match,coverage,clarity,freshness,distraction\na,0.1,0.1,0.1,0.1,0.1',
 'item_id,match,coverage,clarity,freshness,distraction\na,2,.1,.1,.1,.1\nb,.1,.1,.1,.1,.1',
 'item_id,match,coverage,clarity,freshness,distraction\na,NaN,.1,.1,.1,.1\nb,.1,.1,.1,.1,.1',
 'item_id,match,coverage,clarity,freshness,distraction\na,.1,.1,.1,.1,.1\na,.1,.1,.1,.1,.1',
 'item_id,match\na,.1\nb,.2'])
def test_reject_bad_candidate_csv(bad):
    with pytest.raises(ValueError):parse_candidates(bad)


def test_valid_custom_input_and_no_training_side_effect(model):
    text='item_id,match,coverage,clarity,freshness,distraction\na,.9,.8,.7,.2,.1\nb,.1,.2,.2,.8,.9'
    frame=parse_candidates(text);before=model.model.coef_.copy()
    ranked=model.rank(frame)
    assert ranked.item_id.tolist()==['a','b'] and np.isfinite(ranked.score).all()
    np.testing.assert_array_equal(before,model.model.coef_)
    with pytest.raises(ValueError):model.rank(generate(2))
