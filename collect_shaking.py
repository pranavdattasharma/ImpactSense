"""Collect annual USGS ShakeMap events, retaining only training fields."""
import csv
from datetime import datetime, timezone
from pathlib import Path
import requests
from requests.adapters import HTTPAdapter
from urllib3.util.retry import Retry

CAT="https://earthquake.usgs.gov/fdsnws/event/1/query"
if __name__=="__main__":
    out=Path("training_usgs")
    out.mkdir(exist_ok=True)
    session=requests.Session()
    session.mount("https://",HTTPAdapter(max_retries=Retry(total=2,backoff_factor=2,status_forcelist=[429,502,503,504])))
    for year in range(2018,2026):
        target=out/f"{year}.csv"
        if target.exists():
            continue
        r=session.get(CAT,params=dict(format="geojson",starttime=f"{year}-01-01",
            endtime=f"{year}-12-31T23:59:59.999",minmagnitude=2.5,eventtype="earthquake",
            producttype="shakemap",limit=20000),timeout=75)
        r.raise_for_status()
        events=r.json()["features"]
        assert 0<len(events)<20000
        rows=[]
        for event in events:
            p=event["properties"]
            lon,lat,depth=event["geometry"]["coordinates"]
            if p.get("mmi") is None or p.get("mag") is None or depth is None:
                continue
            rows.append([event["id"],datetime.fromtimestamp(p["time"]/1000,timezone.utc).date(),
                         lat,lon,depth,p["mag"],p["mmi"],p.get("magType"),p.get("status"),p.get("rms")])
        with target.with_suffix(".tmp").open("w",newline="") as f:
            w=csv.writer(f)
            w.writerow(["id","date","Latitude","Longitude","Depth","Magnitude","MMI","Magnitude Type","Status","Root Mean Square"])
            w.writerows(rows)
        target.with_suffix(".tmp").replace(target)
        print(year,len(rows),sum(row[5]<5.5 for row in rows),flush=True)
