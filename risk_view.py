"""Presentation of existing model scores. Thresholds match engine.score."""
import pandas as pd
import plotly.express as px

COLORS = {"Low":"#38d7bc","Moderate":"#ffc35c","High":"#ff647c"}
RANGES = {"Low":"below 4","Moderate":"4 to below 6","High":"6 or above"}

def examples():
    return pd.DataFrame({
        "Place":["Practice A · deep","Practice B · intermediate","Practice C · shallow"],
        "Latitude":[-22,12,32],"Longitude":[-175,125,-118],"Magnitude":[4.,6.,7.],
        "Depth":[600.,100.,10.],"Type":"Earthquake","Status":"Reviewed",
        "Magnitude Type":"MW","Root Mean Square":0.5,
    })

def compare_magnitudes(events):
    """Approximate thirds by event count, without splitting identical magnitudes."""
    counts=events.Magnitude.value_counts().sort_index()
    values=counts.index
    if len(values)==1:
        return events.assign(RelativeMagnitude="Moderate"),{
            "Low":"—","Moderate":f"all M{values[0]:g}","High":"—"}
    if len(values)==2:
        lo,hi=values
    else:
        cumulative=counts.cumsum()/len(events)
        lo=(cumulative.iloc[:-2]-1/3).abs().idxmin()
        last_middle=(cumulative.loc[cumulative.index>lo].iloc[:-1]-2/3).abs().idxmin()
        hi=values[values.get_loc(last_middle)+1]
    group=pd.Series("Moderate",index=events.index)
    group.loc[events.Magnitude<=lo]="Low"
    group.loc[events.Magnitude>=hi]="High"
    return events.assign(RelativeMagnitude=group),{
        "Low":f"M ≤ {lo:g}","Moderate":f"{lo:g} < M < {hi:g}" if len(values)>2 else "—","High":f"M ≥ {hi:g}"}

def key_html(d,ranges=None,v2=False):
    counts=d["ShakingBand" if v2 else "RelativeMagnitude" if ranges else "Band"].value_counts()
    items=[]
    for band,color in COLORS.items():
        items.append(f'<span style="border-left:5px solid {color};padding:4px 12px">'
                     f'<strong style="color:{color}">{band} · {counts.get(band,0)}</strong>'
                     f'<br>{ranges[band] if ranges else ("MMI " if v2 else "Score ")+RANGES[band]}</span>')
    if v2 and counts.get("Outside range",0):
        items.append(f'<span style="border-left:5px solid #94a3b8;padding:4px 12px">Outside range · {counts["Outside range"]}<br>No V2 estimate</span>')
    return '<div style="display:flex;flex-wrap:wrap;gap:12px;justify-content:space-between">'+"".join(items)+'</div>'

def epicenters(d,params,relative=False,v2=False):
    field="ShakingBand" if v2 else "RelativeMagnitude" if relative else "Band"
    colors={**COLORS,"Outside range":"#94a3b8"}
    extras=[]
    if "EstimatedMMI" in d:
        d=d.assign(V2Label=d.EstimatedMMI.map(lambda n:f"{n:.2f}" if pd.notna(n) else "Unavailable"))
        extras=["V2Label","ShakingBand"]
    fig=px.scatter_map(d,size=d.Magnitude.clip(lower=1)**2,size_max=28,opacity=.9,
        color=field,color_discrete_map=colors,category_orders={field:list(colors)},
        custom_data=["Place","Magnitude","Depth","Score","Band"]+extras,**params)
    for trace in fig.data:
        trace.hovertemplate=("<b>%{customdata[0]}</b><br>M%{customdata[1]:.2f} · %{customdata[2]:.1f} km deep"
            +("<br><b>"+trace.name+" relative magnitude</b>" if relative else "")
            +"<br>V1 potential · %{customdata[4]} (%{customdata[3]:.3f})"
            +("" if relative or v2 else "<br>Score "+RANGES[trace.name])
            +("<br>V2 shaking · %{customdata[6]} · MMI %{customdata[5]}" if extras else "")+"<extra></extra>")
    fig.update_layout(showlegend=False)
    return fig
