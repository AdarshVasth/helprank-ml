import json
from pathlib import Path
import pandas as pd
from ranker import generate,fit,evaluate,FEATURES

if __name__=='__main__':
    out=Path(__file__).resolve().parent/'data';out.mkdir(exist_ok=True)
    train,test=generate(60,17),generate(20,10017)
    model=fit(train)
    reports=[]
    for k in [1,3,5]:
        report,audit=evaluate(model,test,k);reports.append(report)
        if k==3:audit.to_csv(out/'query_metrics_k3.csv',index=False,float_format='%.8f')
    train.to_csv(out/'train.csv',index=False,float_format='%.8f')
    test.assign(score=model.scores(test)).to_csv(out/'test_predictions.csv',index=False,float_format='%.8f')
    pd.DataFrame({'feature':FEATURES,'weight':model.model.coef_[0]}).to_csv(out/'weights.csv',index=False,float_format='%.8f')
    (out/'metrics.json').write_text(json.dumps(reports,indent=2)+'\n')
    print(json.dumps(reports,indent=2))
