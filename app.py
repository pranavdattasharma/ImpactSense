import json
from datetime import datetime, timezone, timedelta
import pandas as pd
import plotly.express as px
import requests
import streamlit as st
import engine as e
import guide
import onboarding as intro
import risk_view
import conversation
import shaking
import comparison
if not hasattr(e,"comparison"):
    from importlib import reload
    for module in (shaking,risk_view,guide,conversation,e,intro):
        reload(module)
st.set_page_config(page_title="ImpactSense",layout="wide",page_icon="🌐")
action=st.session_state.pop("map_action",None)
if action=="demo":
    intro.go("Explore","Sample")
    st.session_state.demo_bands=True
elif action=="reset":
    for field in ("region","bands_V1","bands_V2","depth"):
        st.session_state.pop(field,None)
elif action=="explain":
    st.session_state.page="Analysis"

def shortcut(label,action,icon):
    if st.button(label,icon=f":material/{icon}:",key="go_"+action):
        st.session_state.map_action=action
        st.rerun()
if st.session_state.get("screen")!="Explore":
    st.session_state.pop("visible_events",None)
intro.start()
st.session_state.pop("visible_events",None)
touring = st.session_state.step is not None
colors = risk_view.COLORS
today = datetime.now(timezone.utc).date()
fetch = st.cache_data(ttl=120,max_entries=6)(e.retrieve)
predict = st.cache_data(max_entries=3)(e.score)
with st.sidebar:
    with st.popover("App guide",icon=":material/help:",width="stretch"):
        st.write(guide.GUIDE["Start"])
        for name,details in list(guide.GUIDE.items())[1:]:
            with st.expander(name):
                st.write(details)
    mode = st.segmented_control("Data source",["Live","History","CSV","Sample"],required=True,key="mode",disabled=touring,
        help="Live and History use USGS. Sample opens saved events. CSV accepts your own data.")
    model = st.segmented_control("Active model",["V2 shaking","V1 potential"],
        default="V2 shaking" if mode in ("Live","History") else "V1 potential",
        required=True,key=f"model_{mode}",disabled=touring,
        help="Changes filters, rankings, chart colors, reports and chat. Both estimates stay available for comparison.")
    use_v2=model=="V2 shaking"
    version="V2" if use_v2 else "V1"
    band_options=list(colors)+(["Outside range"] if use_v2 else [])
    if mode=="Live":
        feed = st.selectbox("USGS feed",["2.5_day","4.5_day","2.5_week","4.5_month","significant_month"],
            format_func=lambda v:v.replace("_","+ · past ").replace("significant+","Significant"))
        auto = st.toggle("Refresh every 2 minutes",True)
        if st.button("Refresh now",icon=":material/refresh:"):
            fetch.clear()
    elif mode=="History":
        with st.form("dates"):
            start = st.date_input("From (UTC)",today-timedelta(days=30),min_value=datetime(1900,1,1).date(),max_value=today)
            end = st.date_input("Through (UTC)",today,min_value=datetime(1900,1,1).date(),max_value=today)
            minimum = st.number_input("Minimum magnitude",-2.,10.,5.,.1)
            if st.form_submit_button("Search USGS",type="primary"):
                st.session_state.query = (start,end,minimum)
    elif mode=="Sample":
        sample = json.loads((e.ROOT/"snapshot.json").read_text(encoding="utf8"))
        demo = not touring and st.toggle("Practice all three bands",key="demo_bands",help="Use three fictional test events instead of the saved USGS sample.")
        st.download_button("Download sample CSV",(risk_view.examples() if demo else e.normalize(sample)).to_csv(index=False),"sample.csv","text/csv")
    else:
        file = st.file_uploader("Earthquake records",type="csv")
        st.download_button("CSV template",",".join(e.COLS)+"\n35,140,20,6,Earthquake,MW,Reviewed,0.5","template.csv")
    st.divider()
    sidebar_region = st.text_input("Place contains",placeholder="e.g. Alaska",key="region",disabled=touring,help="Matches text in USGS location labels, including partial names.")
    bands = st.multiselect(model+" bands",band_options,default=band_options,key="bands_"+version,disabled=touring,help=intro.TERMS["Score bands"])
    depth = st.slider("Depth · km",-20,1000,(-20,1000),key="depth",disabled=touring,help=intro.TERMS["Depth"])
    st.caption("Low < 4  ·  Moderate 4–<6  ·  High ≥ 6")
    st.caption("V2 estimates peak shaking in Modified Mercalli Intensity (MMI). Gray marks unavailable estimates. Shaking does not establish actual damage." if use_v2 else e.NOTE)

if (mode=="History" and "query" not in st.session_state) or (mode=="CSV" and not file):
    st.title("Search historical earthquakes" if mode=="History" else "Analyze your earthquake data")
    st.info("Open the sidebar with the arrow at the top left if the controls are hidden.")
    st.write(guide.GUIDE["History" if mode=="History" else "Upload"])
    intro.nav("Try sample data","Explore","Sample",key="empty_sample")
    st.stop()

@st.fragment(run_every=120 if mode=="Live" and auto else None)
def dashboard():
    st.session_state.pop("visible_events",None)
    region=sidebar_region
    st.title("Earthquake intelligence")
    try:
        if mode=="Sample" and demo:
            raw=risk_view.examples()
            source="Practice only · Three fictional earthquakes · No USGS observations"
            st.warning("Practice mode uses fictional locations and magnitudes to demonstrate the three model bands.")
        elif mode=="CSV":
            file.seek(0)
            raw = pd.read_csv(file)
            source = "Uploaded CSV · "+file.name
        else:
            if mode=="Sample":
                data=sample
                label="Sample · Saved USGS events"
            elif mode=="Live":
                try:
                    data = fetch(feed)
                    label = data["metadata"]["title"]
                except requests.RequestException:
                    data = json.loads((e.ROOT/"snapshot.json").read_text(encoding="utf8"))
                    label = "Offline snapshot · M4.5+ past day"
                    st.warning("Feed unavailable. Showing a saved M4.5+ snapshot instead of the requested feed.")
            else:
                a,b,m = st.session_state.query
                data = fetch(None,a,b,m)
                label = f"USGS catalog · {a} – {b} · M{m}+"
                if len(data["features"])==5000:
                    label += " · latest 5,000 only"
                    st.warning("Result limit reached. Narrow the date range for full coverage.")
            stamp = pd.to_datetime(data["metadata"]["generated"],unit="ms",utc=True)
            source = label+" · generated "+stamp.strftime("%d %b %Y %H:%M UTC")
            raw = e.normalize(data)
        st.caption(source)
        all_events,x = predict(raw)
    except (ValueError,requests.RequestException,KeyError) as exc:
        st.error(str(exc))
        return
    if len(raw)!=len(all_events):
        st.caption(f"Excluded {len(raw)-len(all_events)} invalid or non-earthquake records.")
    ranges=None
    if mode in ("Live","History"):
        all_events,ranges=risk_view.compare_magnitudes(all_events)
    if touring and st.session_state.step==1:
        region=st.selectbox("Practice filter",[""]+all_events.Place.unique().tolist(),
                            format_func=lambda v:v or "All places",key="practice")
        if region:
            st.success("Filtered to the selected place. The next step restores all sample events.")
    all_events=shaking.select_model(all_events,use_v2)
    d = all_events[all_events.ActiveBand.isin(bands) & all_events.Depth.between(*depth)
        & all_events.Place.astype(str).str.contains(region,case=False,regex=False,na=False)].sort_values("ActiveValue",ascending=False)
    if d.empty:
        st.info("No events match these filters.")
        shortcut("Reset filters","reset","restart_alt")
        return
    st.session_state.visible_events=d
    st.caption("Active model · "+model+(" · Estimated peak MMI" if use_v2 else " · Original damage potential score"))
    outside=int((~d.Magnitude.between(5.5,9.1)).sum())
    if use_v2 and d.EstimatedMMI.isna().any():
        st.caption(f"{d.EstimatedMMI.isna().sum()} outside V2’s magnitude or depth range. These records have no V2 band estimate and are excluded from rankings.")
    elif not use_v2 and outside:
        st.caption(f"{outside:,} of {len(d):,} events fall outside V1’s M5.5–9.1 range. Try V2 shaking for events from M2.5 to M8.2.")
    for col,(label,value) in zip(st.columns(4),[
        ("Earthquakes",f"{len(d):,}"),("Peak magnitude",f"{d.Magnitude.max():.2f}"),
        ("High shaking" if use_v2 else "High potential",int((d.ActiveBand=="High").sum())),("Median depth",f"{d.Depth.median():.1f} km")]):
        col.metric(label,value,border=True,help=intro.TERMS[label])
    page = st.segmented_control("Workspace",["Map","Compare","Analysis","Report","Assistant","Records"],
        default=None if "page" in st.session_state else "Map",required=True,label_visibility="collapsed",key="page",disabled=touring)
    opts = dict(color="ActiveBand",color_discrete_map={**colors,"Outside range":"#94a3b8"},hover_name="Place",
        labels={"ActiveBand":model},hover_data={"Magnitude":":.2f","Depth":":.1f","Score":":.3f","EstimatedMMI":":.2f"})
    if page=="Map":
        left,right = st.columns([2.3,1])
        with left:
            style = st.segmented_control("Layer",["Epicenters","Density"],default="Epicenters",required=True,key="layer",help=intro.TERMS["Density"])
            params = dict(lat="Latitude",lon="Longitude",map_style="carto-darkmatter",
                center=dict(lat=12,lon=0),zoom=.65,height=440)
            if style=="Epicenters":
                choices=[model]+(["Relative magnitude"] if ranges else [])
                coloring=st.segmented_control("Color epicenters by",choices,default=model,required=True,key=f"map_colors_{mode}_{version}") if ranges else model
                relative=coloring=="Relative magnitude"
                v2=coloring=="V2 shaking"
                if relative:
                    st.caption("Low, Moderate and High compare magnitudes within this feed or search. Cutoffs target thirds before sidebar filters. High here does not imply high damage potential.")
                    if all_events.Magnitude.nunique()==1:
                        st.caption("All magnitudes are equal. There is no relative difference to display.")
                if v2:
                    st.caption("Estimated peak shaking · Gray means no V2 estimate. Switch Active model in the sidebar to compare V1.")
                st.html(risk_view.key_html(d,ranges if relative else None,v2=v2))
                if not relative and not v2 and d.Band.nunique()==1:
                    st.caption(f"Only {d.Band.iloc[0]} scores appear in this selection.")
                if not touring:
                    st.caption("Hover to compare both models. The sidebar filters and country list follow the active model.")
                    with st.container(horizontal=True):
                        if not (mode=="Sample" and demo):
                            shortcut("Practice all colors","demo","palette")
                        shortcut("Explain a score","explain","insights")
                        if region or len(bands)<len(band_options) or tuple(depth)!=(-20,1000):
                            shortcut("Reset filters","reset","restart_alt")
                fig = risk_view.epicenters(d,params,relative,v2)
            else:
                st.caption("Density colors show how closely events cluster. Switch to Epicenters for damage potential.")
                fig = px.density_map(d,radius=24,color_continuous_scale="Inferno",**params)
            fig.update_layout(margin=dict(l=0,r=0,b=0,t=0),legend=dict(orientation="h",y=-.02))
            st.plotly_chart(fig,alt="Earthquakes by location and relative magnitude, model band or event density")
            st.caption("Circle size follows magnitude. Density counts nearby events at the current zoom. Basemap © OpenStreetMap contributors © CARTO.")
        with right:
            st.subheader("Countries with High "+model,help="Only High events for the active model. Locations are inferred from labels, including nearby offshore events.")
            st.text(conversation.high_places(d))
            if (d.ActiveBand=="High").any():
                st.subheader("High-scoring events")
            else:
                st.info("Want to explore larger events? Choose History and raise Minimum magnitude, then press Search USGS.",icon=":material/history:")
            for row in d[d.ActiveBand=="High"].head(5).itertuples():
                with st.container(border=True):
                    st.write(row.Place)
                    st.caption(f"M {row.Magnitude:.1f}  ·  {row.Depth:.1f} km  ·  {model} {row.ActiveValue:.2f}")
    elif page=="Records":
        d=d[["Place","ActiveModel","ActiveBand","ActiveValue","EstimatedMMI","ShakingBand","Score","Band"]+
            [c for c in d if c not in {"Place","ActiveModel","ActiveBand","ActiveValue","EstimatedMMI","ShakingBand","Score","Band"}]]
        st.dataframe(d,hide_index=True,alt="Filtered earthquake records")
        st.download_button("Export predictions",d.to_csv(index=False),"predictions.csv","text/csv")
    elif page=="Analysis":
        st.subheader("Magnitude and depth")
        fig = px.scatter(d,x="Magnitude",y="Depth",**opts)
        fig.update_yaxes(autorange="reversed",title="Depth (km)")
        st.plotly_chart(fig,alt="Magnitude versus depth by score band")
        if "UTC" in d:
            st.plotly_chart(px.histogram(d,x="UTC",color="ActiveBand",color_discrete_map=opts["color_discrete_map"],labels={"ActiveBand":model}),
                alt="Event frequency over time")
    if page in ["Report","Assistant","Analysis","Compare"]:
        ids = {j:(row.Source if mode!="CSV" and "Source" in d and pd.notna(row.Source) else
                  (source,j,str(row.Place),row.Magnitude,row.Depth)) for j,row in d.iterrows()}
        selected = st.session_state.get("chosen")
        default = next((n for n,k in enumerate(ids.values()) if k==selected),0)
        i = st.selectbox("Event",d.index.tolist(),index=default,format_func=lambda j:
            f"M {d.at[j,'Magnitude']:.2f} · {d.at[j,'Place']} · #{j+1}")
        st.session_state.chosen = ids[i]
        r = d.loc[i]
        if page=="Compare":
            comparison.panel(r,x.loc[[i]])
            return
        report = e.brief(d,r,source)
        if page=="Report":
            report+="\n\nWhy the models differ\n"+comparison.compare(r,x.loc[[i]])[2]
        st.write(shaking.describe(r))
        st.caption(f"V1 damage potential · {r.Score:.3f} ({r.Band}). V1 and V2 use different scales.")
        if page=="Analysis":
            with st.expander("How was V2 evaluated?"):
                st.write("Training used 2018–2024 USGS ShakeMap events. On 1,456 held-out 2025 events below M5.5, average absolute error was 0.46 MMI for V2 versus 0.79 for V1 mapped to MMI. V2 is trained on events with published ShakeMaps, so its accuracy may differ for other events.")
                st.link_button("USGS ShakeMap limitations","https://earthquake.usgs.gov/data/shakemap/disclaimer.php")
            if pd.isna(r.ActiveValue):
                st.info("No V2 explanation is available for this event. Switch to V1 potential for comparison.")
                return
            values,base = shaking.explain(r) if use_v2 else e.explain(x.loc[[i]])
            st.subheader("What shaped this score?",help=intro.TERMS["Tree SHAP"])
            st.caption(f"{model} · Tree SHAP contributions move the baseline of {base:.3f} to {r.ActiveValue:.3f}.")
            v = values.loc[values.abs().nlargest(6).index].sort_values()
            st.plotly_chart(px.bar(x=v.values,y=v.index,orientation="h",labels={"x":"Score contribution","y":"Feature"}),
                            alt="Top six signed model contributions")
        elif page=="Report":
            st.download_button("Download impact report",report,"ImpactSense.txt","text/plain",type="primary")
            with st.container(border=True):
                st.text(report)
        else:
            st.subheader("ImpactSense assistant")
            st.caption("Ask how to use the app, explore your filtered records or understand the selected event. Check generated explanations against the report.")
            context = (version,ids[i],region,tuple(bands),depth,source.split(" · generated ")[0])
            if st.session_state.get("context")!=context:
                st.session_state.update(context=context,history=[])
            history = st.session_state.history
            with st.container(horizontal=True):
                prompts = [comparison.PROMPT,"How do I use ImpactSense?", conversation.RISK_QUESTION, "Why only Moderate?", "Search historical earthquakes", "Explain this score", "Download a report"]
                if history:
                    prompts.append("Explain more simply")
                prompt = None
                for p in prompts:
                    if st.button(p):
                        prompt = p
                if st.button("Clear chat",icon=":material/delete:"):
                    history.clear()
            for role,msg in history:
                st.chat_message(role).text(msg)
            typed = st.chat_input("Ask about ImpactSense or your earthquakes",max_chars=1500)
            if q:=typed or prompt:
                st.chat_message("user").text(q)
                try:
                    with st.spinner("Reading the report locally…"):
                        answer = e.answer(q,d,r,report,history)
                except (requests.RequestException,KeyError):
                    answer = "Ollama unavailable. Here is the computed report.\n"+report
                st.chat_message("assistant").text(answer)
                history.extend([("user",q),("assistant",answer)])

dashboard()
