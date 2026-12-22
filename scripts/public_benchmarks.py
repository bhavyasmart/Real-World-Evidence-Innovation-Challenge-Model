"""Independent public diagnostic studies. Never import these data into a longitudinal tenant."""
import argparse, hashlib, json, urllib.request
from pathlib import Path
import numpy as np
import pandas as pd
from sklearn.model_selection import StratifiedGroupKFold
from rwe.modeling.core import fit_preprocessor,transform,fit_logistic,linear,sigmoid,metrics,dump,digest
from rwe.dashboard import build
root=Path(__file__).resolve().parents[1]/'public_data'
tasks={'kidney':(336,'class','ckd','notckd','age bp sg al su bgr bu sc sod pot hemo pcv wbcc rbcc'),
       'cancer':(17,'Diagnosis','M','B',None),
       'pediatrics':(938,'Diagnosis','appendicitis','no appendicitis','Age BMI CRP RBC_Count Hemoglobin RDW Thrombocyte_Count')}
def run(name,output,fetch):
    i,target,pos,neg,features=tasks[name]
    path=root/f'{i}.csv'
    sha=next(line.split()[0] for line in (root/'SHA256SUMS').read_text().splitlines() if line.split()[1]==path.name)
    if not path.exists() and fetch:
        with urllib.request.urlopen(f'https://archive.ics.uci.edu/static/public/{i}/data.csv',timeout=60) as r:
            data=r.read()
        if hashlib.sha256(data).hexdigest()!=sha: raise ValueError('Source changed. Review before updating snapshot.')
        path.write_bytes(data)
    if digest(path)!=sha: raise ValueError('Snapshot checksum mismatch')
    raw=pd.read_csv(path)
    labels=raw[target].astype('string').str.strip()
    if not labels.dropna().isin([pos,neg]).all(): raise ValueError('Unexpected label')
    keep=labels.notna()
    if name=='pediatrics':keep &= raw.Age.ge(0)&raw.Age.lt(18)
    cols=features.split() if features else [c for c in raw if c not in ['ID',target]]
    x=raw.loc[keep,cols].apply(pd.to_numeric,errors='coerce').reset_index(drop=True)
    y=labels[keep].eq(pos).to_numpy(dtype=int)
    groups=pd.util.hash_pandas_object(x,index=False).to_numpy()
    x['site_id']='single_source'
    registry=[dict(name=c,kind='continuous',core=True) for c in cols]
    probs=np.full(len(y),np.nan)
    folds=[]
    for train,test in StratifiedGroupKFold(5,shuffle=True,random_state=42).split(x,y,groups):
        fit=x.iloc[train].reset_index(drop=True)
        prep=fit_preprocessor(fit,registry)
        model=fit_logistic(transform(fit,prep),y[train])
        probs[test]=sigmoid(linear(transform(x.iloc[test],prep),model))
        folds.append(metrics(y[test],probs[test]))
    assert np.isfinite(probs).all()
    dest=output/name
    dest.mkdir(parents=True,exist_ok=False)
    prep=fit_preprocessor(x,registry)
    model=fit_logistic(transform(x,prep),y)
    title=f'{name} / {pos} vs {neg}'
    dump(dict(study=title,model='logistic',source=f'UCI {i}',seed=42,n_train=len(x),preprocessor=prep,linear=model,
              calibration=dict(slope=1.,intercept=0.),threshold=.5,source_sha256=sha),dest/'artifact.json')
    report=dict(study=title,evaluation_source='Public data • five-fold out-of-fold predictions',raw_rows=len(raw),
                excluded=int((~keep).sum()),overall=metrics(y,probs),folds=folds,sites=[],subgroups=[],
                artifact_sha256=digest(dest/'artifact.json'),warning='Cross-validation precedes full-data refit. No external validation.')
    if name=='pediatrics':
        for lo,hi in [(0,6),(6,12),(12,18)]:
            m=x.Age.ge(lo)&x.Age.lt(hi)
            report['subgroups'].append(dict(field='Age',group=f'{lo}–{hi-1}',**metrics(y[m],probs[m])))
    dump(report,dest/'metrics.json')
    page=build(dest/'metrics.json',dest/'artifact.json',dest/'dashboard')
    page.write_text(page.read_text().replace('locked model','internal validation only').replace('Independent-site AUROC','Cross-validation scope').replace('Insufficient data for site discrimination.','Single public source. Metrics use five held-out folds. The exported model was subsequently refit on all eligible rows.'))
    print(name,len(x),report['overall']['events'],report['overall']['auroc'],report['overall']['brier'])
if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('--study',choices=['all',*tasks],default='all')
    p.add_argument('--fetch',action='store_true')
    p.add_argument('--out',type=Path,required=True)
    a=p.parse_args()
    for task in tasks if a.study=='all' else [a.study]:run(task,a.out,a.fetch)
