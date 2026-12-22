"""Dependency-light regression checks using synthetic tables; does not establish clinical validity."""
import json
import pandas as pd
import numpy as np
from rwe.config import Config
from rwe.studies.kidney.cohort import compute_egfr
from rwe.studies.common import finalise_followup
from rwe.modeling.stability import pool_sequences,progression,validate_sequences
from rwe.modeling.core import metrics
from rwe.transform.units import harmonise_measurements
from rwe.validate.checks import coerce_table
from rwe.studies import get_study
from rwe.synthetic import GENERATORS

def main():
    cfg=Config()
    d=pd.Timestamp("2020-01-01")
    people=pd.DataFrame({"person_id":[1,2],"site_id":["A","A"],"gender_concept_id":[8507,0],"birth_datetime":[pd.NaT,pd.NaT],"year_of_birth":[1960,1960]})
    m=pd.DataFrame({"person_id":[1,1,2],"measurement_date":[d,d+pd.Timedelta(days=100),d],"analyte":["creatinine"]*3,"value_as_number":[2.,2.,2.]})
    t={"person":people,"measurement":m}
    a=compute_egfr(t,30,cfg.concept_sets)
    t["condition_occurrence"]=pd.DataFrame({"person_id":[1],"condition_start_date":[d+pd.Timedelta(days=101)],"condition_concept_id":[cfg.concept_sets["sets"]["aki"]["concepts"][0]]})
    b=compute_egfr(t,30,cfg.concept_sets)
    pd.testing.assert_frame_equal(a,b)
    assert set(a.person_id)=={1}
    print("PASS future AKI cannot change prior eGFR; unknown sex not treated as male")

    cohort=pd.DataFrame({"person_id":[1,2,3],"index_date":[d]*3,"outcome_date":[d+pd.Timedelta(days=40),pd.NaT,pd.NaT],"outcome":[1,0,0],"outcome_type":["event","",""]})
    death=pd.DataFrame({"person_id":[1],"death_date":[d+pd.Timedelta(days=20)]})
    op=pd.DataFrame({"person_id":[1,2,2,3],"observation_period_start_date":[d,d,d+pd.Timedelta(days=80),d],"observation_period_end_date":[d+pd.Timedelta(days=20),d+pd.Timedelta(days=10),d+pd.Timedelta(days=150),d+pd.Timedelta(days=150)]})
    result=finalise_followup(cohort,{"death":death,"observation_period":op},100).set_index("person_id")
    assert result.loc[1,"outcome"]==0 and result.loc[1,"competing_death"]==1
    assert not result.loc[2,"in_primary"] and result.loc[3,"in_primary"]
    print("PASS death before event and disconnected follow-up handled")

    lab=pd.DataFrame({"measurement_concept_id":[3016723]*3,"measurement_source_value":[None]*3,"unit_source_value":[None,"umol/L","mg/dL"],"value_as_number":[1.,88.4,1.]})
    cleaned,report=harmonise_measurements(lab,cfg.measurements["analytes"])
    assert np.isnan(cleaned.value_as_number.iloc[0]) and abs(cleaned.value_as_number.iloc[1]-1.)<.01
    print("PASS unknown unit rejected; known conversion preserved")

    seq=validate_sequences(pool_sequences(["A","B","C"]),["A","B","C"])
    rng=np.random.default_rng(1)
    pred=pd.DataFrame({"site_id":np.repeat(["A","B","C"],100),"outcome":np.tile([0,1],150),"probability":rng.uniform(.01,.99,300)})
    report=progression(pred,seq,lambda f: metrics(f.outcome,f.probability))
    assert len(report)==6 and all(len(x["stages"])==2 for x in report)
    assert all("auroc" in x["stages"][1]["change_vs_initial_pool"] for x in report)
    print("PASS ordered nested pool permutations and change relative to baseline")

    for study,gen in GENERATORS.items():
        c=Config(overrides={"study":study})
        parts={}
        for i,(site,params) in enumerate(gen.DEFAULT_SITES.items()):
            raw=gen.generate_site(site,100,15+i,params,c.concept_sets,c.measurements)
            for table,df in raw.items():
                df=coerce_table(table,df)[0]
                df["site_id"]=site
                df["person_id"]=df.person_id+i*10000
                if table=="measurement": df,_=harmonise_measurements(df,c.measurements["analytes"])
                parts.setdefault(table,[]).append(df)
        tables={k:pd.concat(v,ignore_index=True) for k,v in parts.items()}
        build,features=get_study(study)
        cohort,_=build(tables,c,c.study)
        f,registry,_,subgroups=features(tables,cohort,c,c.study)
        assert len(cohort)==len(f)==len(subgroups)>0
        assert cohort.person_id.is_unique and cohort.outcome.isin([0,1]).all()
        assert cohort.loc[cohort.in_primary,"outcome"].nunique()==2
        print(f"PASS {study} synthetic in-memory OMOP cohort and features ({len(cohort)} rows); no clinical evidence")
if __name__=="__main__": main()
