import joblib,json
from pathlib import Path
v,m=joblib.load('model.joblib').steps
v,m=v[1],m[1]
params=dict(names=m.classes_.tolist(),bias=m.intercept_.tolist(),log=v.sublinear_tf,
            words={k:[a,*b] for k,a,b in zip(v.get_feature_names_out(),v.idf_,m.coef_.T)})
Path('Lirika.html').write_text(Path('app.template').read_text('utf8').replace('__MODEL__',json.dumps(params,ensure_ascii=False)),encoding='utf8')
