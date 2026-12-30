"""Run from the project directory after collect_shaking.py. Fixed 2025 holdout."""
import json
import numpy as np
import pandas as pd
import lightgbm as lgb
from sklearn.isotonic import IsotonicRegression
import engine
import shaking

def main():
    df=pd.concat([pd.read_csv(f"training_usgs/{year}.csv") for year in range(2018,2026)],ignore_index=True)
    df=df.drop_duplicates("id").dropna(subset=shaking.FEATURES+["MMI"])
    df=df[df.MMI.between(1,12) & df.Depth.between(-20,1000) & df.Magnitude.between(2.5,10)].reset_index(drop=True)
    train=df.date<"2025-01-01"
    x=df[shaking.FEATURES]
    y=df.MMI
    model=lgb.LGBMRegressor(n_estimators=180,learning_rate=.045,num_leaves=20,
        min_child_samples=25,reg_lambda=2,random_state=42,n_jobs=2,
        monotone_constraints=[1,-1,0,0],verbosity=-1,deterministic=True,force_col_wise=True)
    model.fit(x[train],y[train])
    predicted=pd.Series(model.predict(x),index=df.index)
    old,_=engine.score(df.assign(Type="Earthquake"))
    assert len(old)==len(df)
    def calibrate(values):
        mapper=IsotonicRegression(out_of_bounds="clip").fit(values[train],y[train])
        return pd.Series(mapper.predict(values),index=df.index)
    # Scores are on different scales. Learn the baseline conversions on training rows only.
    preds={"v1_mapped":calibrate(old.Score),"magnitude_only":calibrate(x.Magnitude),"v2":predicted}
    summary={"train":int(train.sum()),"train_below_5_5":int((train & (x.Magnitude<5.5)).sum()),
             "training_ranges":{k:[float(x.loc[train,k].min()),float(x.loc[train,k].max())] for k in x}}
    for name,mask in [("all",~train),("below_5_5",~train & (x.Magnitude<5.5)),("larger",~train & (x.Magnitude>=5.5))]:
        metrics={"n":int(mask.sum())}
        for key,p in preds.items():
            error=p[mask]-y[mask]
            metrics[key]={"mae":float(abs(error).mean()),"rmse":float(np.sqrt((error**2).mean())),
                          "bias":float(error.mean())}
        summary[name]=metrics
    print(json.dumps(summary,indent=2))
    model.booster_.save_model(str(shaking.MODEL))
    shaking.MODEL.with_suffix(".json").write_text(json.dumps(summary,indent=2))

if __name__=="__main__":
    main()
