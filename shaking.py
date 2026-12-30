"""Separate ShakeMap intensity estimator. Never writes to legacy artifacts."""
from functools import lru_cache
from pathlib import Path
import numpy as np
import pandas as pd
import lightgbm as lgb

ROOT=Path(__file__).resolve().parent
MODEL=ROOT/"models"/"shaking_v2.txt"
FEATURES=["Magnitude","Depth","Latitude","Longitude"]

def select_model(events,v2):
    return events.assign(ActiveModel="V2" if v2 else "V1",
                         ActiveValue=events.EstimatedMMI if v2 else events.Score,
                         ActiveBand=events.ShakingBand if v2 else events.Band)

def explain(row):
    frame=pd.DataFrame([{name:float(row[name]) for name in FEATURES}])
    parts=booster().predict(frame,pred_contrib=True,num_threads=2)[0]
    return pd.Series(parts[:-1],index=FEATURES),parts[-1]

@lru_cache
def booster():
    return lgb.Booster(model_file=str(MODEL))

def describe(r):
    if pd.isna(r.EstimatedMMI):
        return "V2 shaking estimate unavailable outside the training magnitude or depth range."
    label=f"V2 estimated peak shaking · MMI {r.EstimatedMMI:.2f} ({r.ShakingBand})"
    if pd.notna(r.get("USGS MMI")):
        label+=f" · USGS MMI {r['USGS MMI']:.2f}"
    return label+". Shaking intensity does not establish actual damage."

def add_estimates(events):
    d=events.copy()
    b=booster()
    valid=pd.Series(True,index=d.index)
    for key,limits in b.dump_model(num_iteration=1)["feature_infos"].items():
        if key in ("Magnitude","Depth"):
            valid &= d[key].between(limits["min_value"],limits["max_value"])
    d["EstimatedMMI"]=np.nan
    if valid.any():
        d.loc[valid,"EstimatedMMI"]=b.predict(d.loc[valid,FEATURES],num_threads=2,validate_features=True)
    d["ShakingBand"]=np.select([~valid,d.EstimatedMMI<4,d.EstimatedMMI<6],
                               ["Outside range","Low","Moderate"],default="High")
    return d
