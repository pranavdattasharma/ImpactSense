"""Run with Python 3.13 and Node 22 to compare the Pages and Python models."""
import json
import subprocess
import numpy as np
import pandas as pd
import engine

if __name__=="__main__":
    d=pd.read_csv("training_usgs/2025.csv").assign(Type="Earthquake")
    d.loc[:19,"Root Mean Square"]=np.nan
    scored,_=engine.score(d)
    payload=d.rename(columns={"Magnitude":"mag","Longitude":"lon","Latitude":"lat","Depth":"depth",
        "Magnitude Type":"magType","Root Mean Square":"rms","Status":"status"}).to_json(orient="records",double_precision=15)
    js="""
    const {infer}=require('./docs/predict.js'),fs=require('fs'),z=require('zlib')
    const read=file=>z.gunzipSync(fs.readFileSync('docs/'+file+'.bin'))
    const b=JSON.parse(read('trees')),f=read('rms')
    const rms=f.buffer.slice(f.byteOffset,f.byteOffset+f.length)
    const results=JSON.parse(fs.readFileSync(0,'utf8')).map(e=>infer(b,e,rms))
    console.log(JSON.stringify(results))
    """
    web=pd.DataFrame(json.loads(subprocess.check_output(["node","-e",js],input=payload,text=True)))
    for field,col in [("v1","Score"),("v2","EstimatedMMI")]:
        print(field,len(web),abs(scored[col]-web[field]).max(),flush=True)
        np.testing.assert_allclose(web[field],scored[col],atol=1e-8,rtol=0,equal_nan=True)
