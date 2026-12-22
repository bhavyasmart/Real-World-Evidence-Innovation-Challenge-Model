"""Fixed schema numeric binary development benchmark."""
import sys,json
from pathlib import Path
import pandas as pd,numpy as np
from sklearn.model_selection import StratifiedGroupKFold
from rwe.modeling.core import *
from rwe.dashboard import build
study,folder=sys.argv[1:];root=Path(folder)
df=pd.read_csv(root/'input.csv')
if 'outcome' not in df or not df.outcome.isin([0,1]).all():raise ValueError('Require binary outcome column with no missing labels')
y=df.pop('outcome').to_numpy(dtype=int)
if min(np.bincount(y,minlength=2))<10:raise ValueError('At least 10 examples of each class required')
if not 1<=len(df.columns)<=150 or any(c.lower() in FORBIDDEN or c.lower().endswith(('_id','_missing','_date')) or c.lower() in ['id','label','target','diagnosis','name'] for c in df):raise ValueError('Use 1–150 numeric predictors only. Remove identifiers, labels, dates and follow-up fields.')
x=df.apply(pd.to_numeric,errors='raise')
if np.isinf(x.to_numpy(dtype=float)).any():raise ValueError('Infinite input')
groups=pd.util.hash_pandas_object(x,index=False).to_numpy()
reg=[dict(name=c,kind='continuous',core=True) for c in x]
x['site_id']='single';p=np.full(len(x),np.nan);folds=[]
def fit(x,y):
    prep=fit_preprocessor(x,reg)
    return prep,fit_logistic(transform(x,prep),y)
for i,(tr,te) in enumerate(StratifiedGroupKFold(5,shuffle=True,random_state=42).split(x,y,groups)):
    print('Training fold',i+1,'of 5')
    prep,model=fit(x.iloc[tr],y[tr])
    p[te]=sigmoid(linear(transform(x.iloc[te],prep),model))
    folds.append(metrics(y[te],p[te]))
if not np.isfinite(p).all():raise ValueError('Incomplete predictions')
out=root/'results'/study;out.mkdir(parents=True)
prep,model=fit(x,y)
dump(dict(study=study,model='logistic',source='custom-csv',seed=42,n_train=len(x),preprocessor=prep,linear=model,calibration={'intercept':0,'slope':1},threshold=.5),out/'artifact.json')
dump(dict(study=study,evaluation_source='User CSV • internal five-fold validation',overall=metrics(y,p),folds=folds,artifact_sha256=digest(out/'artifact.json')),out/'metrics.json')
page=build(out/'metrics.json',out/'artifact.json',out/'dashboard')
page.write_text(page.read_text().replace('locked model','internal validation • subsequent full-data refit'))
print('Complete')
