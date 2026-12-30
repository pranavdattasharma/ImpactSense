"""Explain two predictions for one event without treating their units as equivalent."""
import re
import pandas as pd
import shaking

PROMPT = "Why do V1 and V2 differ for this event?"

def requested(question):
    q=question.casefold()
    return bool(re.search(r"\bv1\b.*\bv2\b|\bv2\b.*\bv1\b|compare (?:the |both )?(?:models|predictions|scores)|why.*(?:models|estimates|scores|they|predictions).*?(?:differ|disagree|don't match)|why.*one.*(?:low|high|moderate)",q))

def drivers(values):
    """Group additive Tree SHAP terms before ranking so coordinates count once."""
    combined={}
    for feature,amount in values.items():
        name=feature.split("_")[0]
        name={"Latitude":"location","Longitude":"location","Root Mean Square":"measurement residual",
              "Status":"review status","Magnitude Type":"magnitude measurement method"}.get(name,name.lower())
        combined[name]=combined.get(name,0)+float(amount)
    return sorted(combined.items(),key=lambda item:abs(item[1]),reverse=True)

def driver_text(name,values):
    key,amount=drivers(values)[0]
    if abs(amount)<0.005:
        return f"{name} stayed close to its usual starting value."
    return f"For {name}, {key} had the largest influence. It moved the estimate {'up' if amount>0 else 'down'} from the model’s starting point."

def compare(row,features=None):
    import engine
    if features is None:
        _,features=engine.score(row.to_frame().T.reset_index(drop=True))
    if len(features)!=1 or any(float(features.iloc[0][key])!=float(row[key]) for key in shaking.FEATURES):
        raise ValueError("Comparison requires one event.")
    v1=engine.explain(features)
    if abs(v1[0].sum()+v1[1]-row.Score)>1e-6:
        raise ValueError("The V1 explanation does not match the selected prediction.")
    available=pd.notna(row.EstimatedMMI)
    v2=shaking.explain(row) if available else None
    intro=f"V1 gives a {row.Band} potential score ({row.Score:.3f}). "
    if available:
        intro+=f"V2 estimates {row.ShakingBand} shaking (MMI {row.EstimatedMMI:.2f}). "
        intro+=("The labels match, but they answer different questions." if row.Band==row.ShakingBand else
                "The labels differ because the models learned different things.")
    else:
        intro+="V2 has no estimate because the magnitude or depth is outside its training range. There is no second score to compare."
    text=[intro,"V1 learned a formula based on earthquake size and depth. V2 learned from USGS ShakeMaps to estimate how strongly the ground shook."]
    if row.Magnitude<5.5:
        text.append("This event is smaller than any earthquake V1 trained on. V1 may give similar scores to several smaller events.")
    elif row.Magnitude>9.1:
        text.append("This event is larger than any earthquake V1 trained on.")
    text.append(driver_text("V1",v1[0]))
    if available:
        text.append(driver_text("V2",v2[0]))
    text.append("The numbers use different scales. Neither tells us what buildings were damaged.")
    return v1,v2," ".join(text)

def panel(row,features):
    import streamlit as st
    v1,v2,explanation=compare(row,features)
    st.subheader("One earthquake, two estimates")
    st.text(f"{row.Place}  ·  M{row.Magnitude:.2f}  ·  {row.Depth:.1f} km deep")
    if pd.notna(row.get("UTC")):
        st.caption(str(row["UTC"]))
    for column,version,title,parts,band,number,unit,desc in zip(
        st.columns(2),["V1","V2"],["Damage potential","Peak shaking"],[v1,v2],
        [row.Band,row.ShakingBand],[row.Score,row.EstimatedMMI],["score","MMI"],
        ["Learned from a formula · M5.5–9.1","Learned from USGS ShakeMaps · M2.5–8.2"]):
        with column.container(border=True):
            st.markdown(f"**{version} · {title}**")
            st.badge(band,color={"Low":"green","Moderate":"orange","High":"red"}.get(band,"gray"))
            st.metric(unit,f"{number:.3f}" if parts else "Unavailable")
            st.caption(desc)
            if parts:
                key,amount=drivers(parts[0])[0]
                st.write(f"Largest influence · {key} ({amount:+.3f})")
                with st.expander(f"See {version} contributions"):
                    st.caption(f"Starting value {parts[1]:.3f}. All contributions add up to the change from that value.")
                    for feature,delta in drivers(parts[0]):
                        st.text(f"{feature.capitalize()}  {delta:+.4f}")
            else:
                st.write("Magnitude or depth outside V2 coverage.")
    st.subheader("AI explanation",help="Each explanation uses this earthquake’s Tree SHAP values from the trained models. Contributions explain the predictions, not physical causes.")
    st.write(explanation)
    if pd.notna(row.get("USGS MMI")):
        st.caption(f"USGS ShakeMap reference · MMI {row['USGS MMI']:.2f}")
    st.download_button("Save comparison",f"ImpactSense | {row.Place} | M{row.Magnitude:.2f} | Depth {row.Depth:.1f} km\n{row.get('UTC','')}\n\n{explanation}\n{row.get('Source','')}",
                       "ImpactSense-comparison.txt","text/plain",icon=":material/download:")
