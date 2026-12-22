from pathlib import Path
import joblib, json, numpy as np, pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline
from sklearn.metrics import classification_report,confusion_matrix
from threadpoolctl import threadpool_limits

def evaluate(model,data):
    prob=model.predict_proba(data.text)
    assert np.isfinite(prob).all() and np.allclose(prob.sum(1),1)
    pred=model.classes_[prob.argmax(1)]
    report=classification_report(data.genre,pred,output_dict=True,zero_division=0)
    report['matrix']=confusion_matrix(data.genre,pred,labels=model.classes_).tolist()
    report['examples']=[]
    for correct in [True,False]:
        for i in np.flatnonzero((pred==data.genre.values)==correct)[:3]:
            report['examples'].append([str(data.id.iloc[i]),data.genre.iloc[i],pred[i],float(prob[i].max())])
    return report

def run(baseline_only=False):
    tr=pd.read_csv('train.csv')
    va=pd.read_csv('validation.csv')
    assert set(tr.artist).isdisjoint(va.artist)
    reports={}
    best=-1
    for name,balanced,log,c in [('Base',False,False,1),('H1',True,False,1),('H2',True,True,1),('H3',True,True,4)]:
        if name in ['Base','H2']:
            v=TfidfVectorizer(min_df=5,max_features=40000,sublinear_tf=log)
            x=v.fit_transform(tr.text)
        with threadpool_limits(limits=1):
            m=LogisticRegression(C=c,class_weight='balanced' if balanced else None,max_iter=400,tol=1e-5).fit(x,tr.genre)
        pipe=Pipeline([('tfidf',v),('lr',m)])
        r=reports[name]=evaluate(pipe,va)
        score=r['macro avg']['f1-score']
        print(name,score,r['accuracy'],r['matrix'],flush=True)
        if name=='Base':
            joblib.dump(pipe,'baseline.joblib',compress=3)
            if baseline_only: return reports
        if score>best:
            best=score
            winner=name
            joblib.dump(pipe,'model.joblib',compress=3)
    Path('validation.json').write_text(json.dumps(dict(winner=winner,results=reports),ensure_ascii=False,indent=2),encoding='utf8')
    return reports

if __name__=='__main__':
    run()
