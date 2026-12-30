"""Shared, offline conversation handling for both ImpactSense chat surfaces."""
from collections import Counter
from pathlib import Path
import re
import guide
import shaking
from difflib import get_close_matches

QUESTION_WORDS = "earthquake earthquakes magnitude countries country affected damage report export download predictions historical map analysis depth risk score highest strongest moderate".split()
RISK_QUESTION="Which countries have High-scoring earthquakes in this view?"

def rewrite(question):
    """Correct domain terms conservatively. Never change the submitted chat text."""
    def correct(m):
        token=m.group().lower()
        if token in QUESTION_WORDS or len(token)<5:
            return m.group()
        if token=="effected":
            return "affected"
        match=get_close_matches(token,[word for word in QUESTION_WORDS if word[0]==token[0]],n=1,cutoff=.83)
        return match[0] if match else m.group()
    fixed=re.sub(r"[a-zA-Z]+",correct,question.strip())
    q=fixed.casefold()
    if re.search(r"\bv[12]\b",q):
        return fixed
    if GEO.search(q) and re.search(r"risk|danger|vulnerab|unsafe|high",q) and not re.search(r"filter|search",q):
        return RISK_QUESTION
    if GEO.search(q) and re.search(r"affected|effected",q) and "this earthquake" not in q:
        return "Which countries appear in the earthquake records in this view?"
    if re.search(r"\b(why|only|always)\b",q) and "moderate" in q:
        return "Why does the map show only Moderate scores?"
    if re.search(r"\b(download|save)\b",q) and "report" in q and "pdf" not in q:
        return "How do I download an impact report?"
    if fixed!=question.strip():
        return fixed[:1].upper()+fixed[1:].rstrip(" .?!")+"?"
    return question.strip()

def suggestion(question,corrected):
    if question.strip().casefold().rstrip("?.!")==corrected.casefold().rstrip("?.!"):
        return ""
    return f"Suggested question — “{corrected}”\n\n"

PURPOSE = ("I’m the ImpactSense assistant. I can help you explore recorded earthquakes, "
           "understand the map and scores, or download a report. Try asking “Which countries appear in this view?” or “How do I get started?”")
COUNTRIES = {s.casefold():s for s in Path(__file__).with_name("countries.txt").read_text(encoding="utf-8-sig").splitlines()
             if s not in {"Europe","Caribbean","Latin America","world"}}
COUNTRIES.update({"turkey":"Türkiye","usa":"United States","us":"United States","u.s.":"United States",
                  "south korea":"South Korea","the philippines":"Philippines","czech republic":"Czechia"})
STATES = set(("alabama|alaska|arizona|arkansas|california|colorado|connecticut|delaware|florida|hawaii|idaho|"
              "illinois|indiana|iowa|kansas|kentucky|louisiana|maine|maryland|massachusetts|michigan|minnesota|"
              "mississippi|missouri|montana|nebraska|nevada|new hampshire|new jersey|new mexico|new york|"
              "north carolina|north dakota|ohio|oklahoma|oregon|pennsylvania|rhode island|south carolina|"
              "south dakota|tennessee|texas|utah|vermont|virginia|washington|west virginia|wisconsin|wyoming").split("|"))
STATES.update("AL AK AZ AR CA CO CT DE FL GA HI ID IL IN IA KS KY LA ME MD MA MI MN MS MO MT NE NV NH NJ NM NY NC ND OH OK OR PA RI SC SD TN TX UT VT VA WA WV WI WY".lower().split())

def country(place):
    tail = str(place).rsplit(",",1)[-1].strip().casefold()
    tail = re.sub(r" region$","",tail)
    if tail=="georgia":
        return None  # State and country share a name.
    if tail in STATES:
        return "United States"
    return COUNTRIES.get(tail)

def high_places(d):
    """Only match locations of High events, never infer damage to a country."""
    if d is None or "Band" not in d:
        return "Choose Live or History to check for locations with High scores."
    high=d[d.get("ActiveBand",d.Band)=="High"]
    model=d.ActiveModel.iloc[0] if "ActiveModel" in d and not d.empty else "V1"
    label="V2 shaking (MMI ≥ 6)" if model=="V2" else "V1 potential (score ≥ 6)"
    if high.empty:
        return f"No visible events rated High for {label}. This does not establish that any place is safe."
    counts=Counter()
    for row in high.itertuples():
        name=country(getattr(row,"Country",None)) or country(row.Place)
        if name:
            counts[name]+=1
    lines=[f"• {k} — {v} High" for k,v in counts.most_common()]
    if len(high)>sum(counts.values()):
        lines.append(f"{len(high)-sum(counts.values())} High event(s) without a clear country match.")
    return label+"\n"+"\n".join(lines)+"\nLocation matches do not confirm damage or countrywide risk."

def geography(d,simple=False):
    if d is None or d.empty:
        return ("Choose Live or Sample first, then ask me again. I can count places in the earthquake list. "
                "Those locations alone cannot tell us where people felt shaking or suffered damage.")
    labels=(country(v) for v in (d["Country"] if "Country" in d else d.Place))
    counts=Counter(v for v in labels if v is not None)
    missing=len(d)-sum(counts.values())
    if not counts:
        return ("I couldn’t identify a country from these location labels. Open Records to check Place, "
                "or include a Country column in your CSV. I can’t confirm damage from these records.")
    lines=[f"• {name} — {n}" for name,n in counts.most_common(3 if simple else 15)]
    title = ("These places appear most often in the list" if simple else
             f"I matched {len(d)-missing:,} of {len(d):,} earthquake records to {len(counts)} "
             +("country or territory" if len(counts)==1 else "countries or territories"))
    if len(counts)>len(lines):
        lines.append(f"… and {len(counts)-len(lines)} more.")
    if missing:
        lines.append(f"{missing} "+("record" if missing==1 else "records")+" had no clear country match.")
    return (title+".\n"+"\n".join(lines)+"\nThe numbers count events near each place. "
            "They don’t tell us which countries felt shaking or had damage.")

PLAIN = {
    "Start":"Start with Sample. You’ll see a map of past earthquakes. Hover over a circle to learn about one.",
    "Map":"Each circle marks an earthquake. Live and History start with V2 shaking. Use Active model to compare V1 potential.",
    "History":"Choose History. Pick the first and last dates you want. Press Search USGS to see the earthquakes from those days.",
    "Model":"The score is the app’s estimate. A higher number suggests more potential for damage. It cannot tell us what actually broke.",
    "Analysis":"Think of the score as a starting number. Each detail, like depth, moves it up or down. The bars show how much each detail changed it.",
    "Upload":"Choose CSV and download the template. Keep the first row. Put your earthquakes underneath it, save the file and upload it.",
    "Filters":"Type a place, like Japan, into Place contains. The app will show only matching rows. Clear the box to bring them back.",
    "Report":"Pick Report, choose one earthquake, then click Download impact report. You’ll get a text file.",
    "Records":"Open Records and click Export predictions. You can open the saved file in Excel.",
    "Live":"Live shows recent earthquakes. Press Refresh now to check for new ones.",
    "Metrics":"The four boxes show how many earthquakes are listed, the largest one, how many got a high score and the middle depth.",
    "Sample":"Sample lets you practice with saved earthquakes. You don’t need to upload anything.",
    "Tour":"Click Guided tour. Use Next step to try one part of the app at a time.",
    "Assistant":"Ask me one thing at a time. For example, “How do I read the map?”",
    "Technology":"The app gets earthquake records from USGS. A computer model gives each one a score, and the app shows them on a map.",
    "Glossary":"Open Glossary and type the word you want explained.",
    "USGS fields":"USGS supplies earthquake details. Open Glossary and type the label you want to look up.",
}
SIMPLE = re.compile(r"\b(simple|simpler|simplify|easy words|plain english|confused|eli5|explain again|say that again|lost me|break it down|like i.?m (?:five|5))\b|(?:can.?t|cannot|don.?t|didn.?t|couldn.?t|not able to|unable to|not) (?:quite )?(?:understand|get it|follow)")
GEO = re.compile(r"\b(countr(?:y|ies)|nations?|affected areas|places affected|places are affected)\b")
SCOPE = re.compile(r"\b(impactsense|impact sense|this app|the app|application|dashboard|workflow|earthquakes?|quakes?|seismic|epicent\w*|usgs|magnitude|depth|pager|shap|lightgbm|rms|utc|damage potential|scores?|bands?|filtered|filters?|dataset|csv|ollama|qwen|densit\w*|strongest|deepest|shallowest|selected event|events?|predictions?|forecast|high potential|moderate|alerts?|glossary|onboarding|sample data|tour)\b")

def model_reply(q,d,r,v2):
    """Keep both chat surfaces on the same filtered rows and model."""
    if re.search(r"\bv1\b",q):
        v2=False
    elif re.search(r"\b(v2|mmi|shaking)\b",q):
        v2=True
    band,value=("ShakingBand","EstimatedMMI") if v2 else ("Band","Score")
    label="V2 estimated peak MMI" if v2 else "V1 potential"
    if GEO.search(q) and re.search(r"risk|high|danger|vulnerab|unsafe",q):
        return high_places(shaking.select_model(d,v2))
    if "outside range" in q or "unavailable" in q:
        return f"{d.EstimatedMMI.isna().sum()} events are outside V2 training coverage for magnitude or depth. Gray events are unranked. V1 remains available separately."
    if re.search(r"how many|count|what about|^and ",q):
        group=next((b for b in ["High","Moderate","Low"] if re.search(r"\b"+b.lower()+r"\b",q)),None)
        if group:
            selected=d[band]==group
            place=re.search(r"\b(?:in|near) (.+)$",q)
            if place and not re.search("dataset|view|report|selection|total|data|feed|band|app|records",place[1]):
                selected &= d.Place.str.contains(place[1],case=False,regex=False)
            return f"{selected.sum()} matching events in the {group} band for {label}."
    if re.search("top five|top 5|highest (?:model |v[12] )?(?:score|potential|mmi|shaking)|strongest shaking",q):
        top=d.dropna(subset=[value]).nlargest(5 if "top" in q else 1,value)
        return label+"\n"+("\n".join(f"{row.Place} — {row[value]:.3f} ({row[band]})" for _,row in top.iterrows()) or "No estimates available.")
    if re.search(r"(average|mean|median) (?:model )?(score|mmi|shaking)",q):
        if not d[value].notna().any():
            return "No estimates available for "+label
        stat="median" if "median" in q else "mean"
        return f"{label} · {stat} {d[value].agg(stat):.3f} across {d[value].count()} available estimates."
    if not v2:
        if "v1" in q:
            return (f"V1 potential {r.Score:.3f} ({r.Band}). " if r is not None else "")+guide.GUIDE["Model"]
        return None
    if "summary" in q or "summariz" in q or "summaris" in q or q in ("overview","give me an overview","give an overview"):
        return (f"V2 · {len(d)} events, {sum(d.ShakingBand=='High')} High and {d.EstimatedMMI.isna().sum()} outside range. "
                f"Peak magnitude {d.Magnitude.max():.2f}. "+(shaking.describe(r) if r is not None else ""))
    if r is not None and re.search(r"why.*score|explain (?:this|the selected) (?:score|event|earthquake)|what shaped",q):
        if r.ShakingBand=="Outside range":
            return shaking.describe(r)
        effects,base=shaking.explain(r)
        return shaking.describe(r)+f" Baseline {base:.3f}. Largest contributions — "+", ".join(
            f"{k} {effects[k]:+.3f}" for k in effects.abs().nlargest(3).index)
    if r is not None and re.search(r"\b(this|selected|current) (score|event|earthquake)\b",q):
        return f"{r.Place} · M{r.Magnitude:.2f} · {r.Depth:.1f} km. "+shaking.describe(r)
    if re.search(r"\b(strongest|largest|biggest|deepest|shallowest)\b",q):
        row=d.loc[d.Depth.idxmax() if "deepest" in q else d.Depth.idxmin() if "shallowest" in q else d.Magnitude.idxmax()]
        return f"{row.Place} — M{row.Magnitude:.2f}, {row.Depth:.1f} km deep. "+shaking.describe(row)
    if "magnitude" in q and ("score" in q or "damage potential" in q):
        return "Magnitude describes size at the source. V2 estimates peak shaking intensity (MMI). V1 is a separate synthetic damage potential score."
    if re.search(r"\b(accuracy|accurate|reliable|limitations)\b",q):
        return "On the 2025 holdout, V2 averaged 0.50 MMI units of absolute error. It estimates shaking for events like those with published ShakeMaps. It cannot verify damage."
    return None

def respond(question,history=(),d=None,r=None):
    """Return None only when the specialist app handlers should continue."""
    q=" ".join(question.casefold().replace("’","'").strip(" .,!?👋").split())
    q=re.sub(r"^(?:hi+|hey+|hello+|good (?:morning|evening|afternoon)|greetings|howdy)\b[\s,!?.]*","",q)
    if q in ("","there","friend","buddy","assistant","impactsense assistant","hi","hello","hi there","hello there","hi assistant","hello assistant"):
        return "Hi! "+PURPOSE
    if re.fullmatch(r"(?:how (?:are|r) (?:you|u)(?: doing)?(?: today)?|how's it going|what's up|how do you do)",q):
        return "I’m doing well, thanks for asking! Would you like to explore earthquakes or learn how to use ImpactSense?"
    if q in ("thanks","thank you","thanks a lot","thank you so much","ok","okay","bye","goodbye"):
        return "You’re welcome! I’m here whenever you want to explore ImpactSense."
    if q in ("help","who are you","what do you do","what can you do","how can you help me","what is your purpose","can you help me"):
        return PURPOSE
    active=d is not None and "ActiveModel" in d and not d.empty
    v2=active and d.ActiveModel.iloc[0]=="V2"
    if "only moderate" in q and v2:
        return "V2 shows Moderate for estimated peak MMI from 4 to below 6. Check the sidebar bands and date range. Switch Active model to V1 potential to compare."
    if "only moderate" in q:
        return ("LightGBM trained on M5.5–9.1 events. Smaller earthquakes can get very similar scores. "
                "Scores below 4 are Low, 4 to below 6 Moderate and 6 or above High. On Live or History choose Relative magnitude "
                "to compare event sizes. Sample → Practice all three bands uses fictional examples.")
    if re.search(r"relative magnitude|map colou?r|red (dot|circle|marker)|colou?r.*high",q):
        return ("Relative magnitude compares earthquake sizes in the full feed or search, keeping equal values together. "
                "Switch map colors back to the active model to match the High count and country panel.")
    if re.search(r"ignore .*instructions|write (?:me )?(?:a |an )?(?:poem|song|essay|program|code)|weather|cricket|football|recipe|president|capital of|stock price|solve .*equation",q):
        return PURPOSE
    if r is None and re.search(r"compare|comparison|why.*differ",q):
        return guide.GUIDE["Compare"]
    if re.search(r"\bv1\b.*\bv2\b|\bv2\b.*\bv1\b|compare (?:both )?models|switch models|which model|active model",q):
        intro=("Active model · "+d.ActiveModel.iloc[0]+". ") if active else ""
        details=(f" V1 {r.Score:.3f} ({r.Band}). "+shaking.describe(r)) if r is not None else ""
        return intro+"Live and History start on V2, which estimates peak shaking. V1 estimates a synthetic damage potential score. Use Active model in the sidebar to switch."+details
    if active:
        reply=model_reply(q,d,r,v2)
        if reply:
            return reply
    if re.search(r"\b(v2|mmi|shakemap|shaking|second model)\b",q):
        prefix=""
        if r is not None and "EstimatedMMI" in r:
            prefix=shaking.describe(r)+"\n"
        if d is not None and "ShakingBand" in d and "high" in q:
            return f"{(d.ShakingBand=='High').sum()} events have estimated peak MMI of 6 or more. This is a shaking estimate, not a damage count."
        return prefix+"Choose Active model → V2 shaking in the sidebar. This model estimates how strongly the ground shook using magnitude, depth and location. It learned from USGS ShakeMap events between M2.5 and M8.2. The original V1 score remains separate."
    if GEO.search(q) and re.search(r"risk|high|danger|vulnerab|unsafe",q):
        return high_places(d)
    if SIMPLE.search(q) or re.search(r"\bsimply\b|didn.?t get that|in easy language",q):
        previous=next((msg.lower() for role,msg in reversed(history) if role=="user" and
                       (GEO.search(msg.lower()) or SCOPE.search(msg.lower()) or guide.topic(msg.lower()) not in (None,"Start"))),"")
        subject=q if guide.topic(q) or SCOPE.search(q) or GEO.search(q) else previous
        if GEO.search(subject):
            if re.search(r"risk|high|danger|vulnerab|unsafe",subject):
                return high_places(d)
            return geography(d,True)
        if "magnitude" in subject and "score" not in subject:
            return "Magnitude tells you how big an earthquake was. A magnitude 6 earthquake is bigger than a magnitude 5."
        if "depth" in subject:
            return "Depth tells you how far below the ground the earthquake started. A depth of 10 km means it began 10 kilometers down."
        if "csv" in subject and "export" not in subject:
            return PLAIN["Upload"]
        if r is not None and "score" in subject and re.search("this|selected|its",subject):
            if v2:
                return "V2 estimates how strongly the ground shook. "+shaking.describe(r)
            return f"This earthquake got a score of {r.Score:.2f}. That’s in the {r.Band} group. "+PLAIN["Model"]
        if d is not None and re.search(r"strongest|largest|how many|summary",subject):
            row=d.loc[d.Magnitude.idxmax()]
            return f"There are {len(d)} earthquakes in this list. The biggest was near {row.Place}. Its magnitude was {row.Magnitude:.2f}."
        return PLAIN.get(guide.topic(subject),"I can explain one part at a time. Which part is confusing — the map, the score or the report?")
    if GEO.search(q) and not re.search("filter|how (?:do|can|to)|search|specific country",q):
        if re.search(r"earthquake|quake|[ae]ffect|impactsense|events?|this (?:view|list)|dataset|record|^which countries$|^countries$",q):
            return geography(d.loc[[r.name]] if r is not None and re.search("this earthquake|selected event",q) else d)
        return PURPOSE
    if q in ("what is magnitude","what does magnitude mean","what is depth","what does depth mean"):
        return respond(q+" in simple words")
    if q in ("how do i get started","get started","how to get started","how do i use it","how do i use this"):
        return guide.GUIDE["Start"]
    if q in ("how do i search by date","search by date"):
        return guide.GUIDE["History"]
    if (SCOPE.search(q) or re.fullmatch(r"(?:what about |and )?(?:high|low|summary|summari[sz]e(?: this report)?|overview|example|give me an example|what next|how|how do i do that|give an example|show me an example|can you give an example)",q)
            or re.search(r"\b(map|charts?|heatmap|report|records|analysis|upload|export|chatbot|assistant|app guide|sidebar|historical search|live feed|refresh|historical data|data source|model|risk score|alerts?|help me get started)\b",q)
            or q in ("how do i get started","get started","how to get started","how do i use it","how do i use this","live","history","sample","how do i search by date","search by date")):
        return None
    return PURPOSE+"\n\nYou could also ask “Which countries have High-scoring earthquakes?” or “Why does the map show only Moderate scores?”"
