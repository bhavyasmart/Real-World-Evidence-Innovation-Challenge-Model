"""Frozen-model development validation plans and missingness/measurement stress."""
import itertools
from collections import defaultdict
import numpy as np

def pool_sequences(sites, seed=42, maximum=20):
    """Generate ordered nested prefixes prior to looking at performance."""
    sites=tuple(sorted(map(str,sites)))
    if len(sites)<2: return []
    if len(sites)<=4:
        return [list(s) for s in itertools.islice(itertools.permutations(sites),maximum)]
    rng=np.random.default_rng(seed)
    result=[sites]
    while len(result)<maximum:
        s=tuple(rng.permutation(sites).tolist())
        if s not in result: result.append(s)
    return [list(s) for s in result]

def validate_sequences(sequences, sites):
    sites=set(map(str,sites))
    if not sequences or len(sites)<2: raise ValueError("Provide at least two evaluation sites")
    for seq in sequences:
        if len(seq)!=len(sites) or set(seq)!=sites:
            raise ValueError("Every sequence must contain each evaluation site exactly once")
    if len({tuple(s) for s in sequences})!=len(sequences):
        raise ValueError("Duplicate sequences")
    return sequences

def progression(data,sequences,calc):
    # Cache repeated pooled sets; ordered prefixes quantify changes with added sites.
    cache={}
    results=[]
    for i,seq in enumerate(sequences):
        baseline=None
        stages=[]
        for n in range(2,len(seq)+1):
            subset=tuple(sorted(seq[:n]))
            if subset not in cache: cache[subset]=calc(data[data.site_id.isin(subset)])
            values=cache[subset]
            if n==2: baseline=values
            delta={k:values[k]-baseline[k] for k in ["auroc","auprc","brier","ece_10"]
                   if k in values and k in baseline}
            stages.append({"sites":seq[:n],"metrics":values,"change_vs_initial_pool":delta})
        results.append({"permutation":i,"site_order":seq,"stages":stages})
    return results

def stress_scenarios(df,prep,seed=42):
    """Prespecified artificial shift tests, not evidence from real health systems."""
    rng=np.random.default_rng(seed)
    continuous=[f for f in prep if f.get("kind")=="continuous" and f["name"]!="age"]
    for rate in [.1,.3,.5]:
        changed=df.copy()
        for f in continuous:
            name=f["name"]
            mask=rng.random(len(df))<rate
            changed.loc[mask,name]=np.nan
        yield f"extra_missing_{int(rate*100)}pct",changed
    for offset in [-.25,.25]:
        changed=df.copy()
        for f in continuous:
            name=f["name"]
            changed[name]=changed[name]+offset*f["scale"]
        yield f"measurement_shift_{offset:+.2f}_train_sd",changed
