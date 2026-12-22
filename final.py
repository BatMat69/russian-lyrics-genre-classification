from train import *
from prepare import clean
from time import perf_counter
model=joblib.load('model.joblib')
data=pd.read_csv('test.csv')
r=evaluate(model,data)
times=[]
for s in data.text[:500]:
    start=perf_counter()
    model.predict_proba([clean(s)])
    times.append((perf_counter()-start)*1000)
r['ms_p50_p95']=np.percentile(times,[50,95]).tolist()
print(r)
Path('test.json').write_text(json.dumps(r,ensure_ascii=False,indent=2),encoding='utf8')
