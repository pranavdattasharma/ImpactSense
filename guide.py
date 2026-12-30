"""Shared help for the sidebar and the context-aware assistant."""
import re
from functools import lru_cache
from sklearn.feature_extraction.text import TfidfVectorizer

GUIDE = {
    "Start": (
        "Choose Live in the sidebar and pick a USGS feed. Open Map and hover over an epicenter. "
        "Use Place contains to narrow the list. In Analysis, choose an Event to see its score and explanation. "
        "Open Report to save a briefing, or Records to export all matching events. "
        "Try asking me “How do I search historical earthquakes?”"),
    "Tour": "Choose Guided tour in the sidebar. Use Next step and Back to practice on a saved dataset. Exit tour keeps you in Sample. Finish and open live switches to USGS.",
    "Sample": "Choose Sample under Data source or Try sample data on Welcome. These are saved USGS records. You can download the sample CSV in the sidebar and upload it in CSV mode.",
    "Glossary": "Open Glossary in the sidebar and search for a term. About & FAQ explains the model and data sources.",
    "Live": (
        "Select Live → USGS feed. Choose M2.5+ or M4.5+ for the past day, M2.5+ for the week, "
        "or M4.5+ or Significant for the month. Refresh now requests new USGS data. "
        "Automatic refresh checks every two minutes while the dashboard is open. The UTC timestamp comes "
        "from USGS and may stay unchanged. An offline warning means you're seeing a saved M4.5+ day snapshot."),
    "History": (
        "In the sidebar choose History. Set From (UTC), Through (UTC) and Minimum magnitude, then press Search USGS. "
        "For example, try 11–12 March 2011 with minimum magnitude 8, then enter Japan in Place contains. "
        "Both dates are included. The catalog returns the latest 5,000 matches. Use shorter date ranges for larger searches."),
    "Upload": (
        "Select CSV in the sidebar → CSV template. Keep these headers exactly as written — Latitude, Longitude, "
        "Depth, Magnitude, Type, Magnitude Type, Status, Root Mean Square. Replace the example with your records. "
        "Use Earthquake for Type, depth in km, and decimal coordinates. Save as UTF-8 CSV and upload under "
        "Earthquake records. Blank RMS values are imputed. Check Records for Score and Band."),
    "Filters": (
        "In the sidebar, choose Active model, enter part of a location in Place contains, choose bands, and move both Depth handles. "
        "The filters apply together. To reset, clear the place, select Low, Moderate and High, and restore −20 to 1,000 km. "
        "Place matches text, so a country name may miss events labeled only by region. For empty results try a broader feed."),
    "Map": (
        "Choose Map → Epicenters. Hover over a circle to inspect an event, scroll to zoom and drag to pan. "
        "Larger circles mean higher magnitude. Teal, amber and pink indicate Low, Moderate and High. "
        "Live and History start with V2 shaking. Switch Active model to V1 potential for comparison. Relative magnitude colors change only the map. "
        "Density shows where events cluster at this zoom. It does not estimate population or damage. "
        "A blank basemap can mean the online CARTO tiles are unavailable. Records still lists coordinates."),
    "Compare": "Open Compare and choose an Event. V1 shows a formula-based damage potential score. V2 estimates peak shaking. The AI explanation uses each model’s strongest contributions. Save comparison downloads a text file. An unavailable estimate means V2 is outside its training coverage.",
    "Analysis": (
        "Open Analysis. Each point compares magnitude with depth, with deeper events lower on the chart. "
        "The timeline requires a UTC column. Choose an Event and scroll to What shaped this score? "
        "Tree SHAP measures each feature's contribution relative to the model baseline. Positive values raise the score, "
        "negative ones lower it. The chart shows the six largest contributions. All contributions together plus the baseline equal the score."),
    "Report": (
        "Open Report → Event, select the earthquake and check its location. Click Download impact report to save "
        "ImpactSense.txt. The briefing includes the selected event, filtered totals and up to five highest scores. "
        "For USGS events it also includes available source details. PDF export is not built in."),
    "Records": (
        "Open Records to see the filtered table. Click a column heading to sort it. Choose Export predictions to save "
        "predictions.csv. ActiveValue and ActiveBand follow ActiveModel. EstimatedMMI and ShakingBand are V2, Score and Band are V1. To export one region, filter with Place contains first."),
    "Model": (
        "V2 uses magnitude, depth and location to estimate peak shaking intensity (MMI). Gray marks events outside V2 magnitude or depth coverage. "
        "The V1 LightGBM regressor estimates a synthetic target based on 0.6 × magnitude + 2 × (700 − depth in km) / 700. "
        "Its predictions can differ from that formula. Low is below 4, Moderate is 4 to below 6, and High is 6 or more. "
        "The score is not a probability, an observed loss or a forecast. Similar scores for small earthquakes can reflect training limits."),
    "Metrics": (
        "Earthquakes counts the filtered rows. Peak magnitude is the largest recorded magnitude. "
        "High shaking counts V2 MMI estimates of at least 6. V1 High potential counts V1 scores of at least 6. Median depth is the middle depth in km. "
        "A shallow event can rank above a larger deep event because the model also uses depth."),
    "Assistant": (
        "Open Assistant, select an Event and type a question. Ask for a walkthrough, a comparison or a summary. "
        "Help and common calculations work locally without Ollama. Other questions use local Qwen through Ollama. "
        "If it is unavailable, run ollama list in a terminal and check for qwen3:0.6b. Start Ollama if needed. "
        "Clear chat forgets previous turns. Changing the event or filters starts a new conversation."),
    "Technology": (
        "ImpactSense runs in Python with Streamlit, pandas, Plotly, LightGBM and local Qwen via Ollama. "
        "USGS supplies GeoJSON feeds and the historical FDSN catalog. From the project folder with the original "
        "environment activated run python -m streamlit run app.py. Run python -m unittest -v test_platform for tests. "
        "The model files are models/lgb_damage_model.pkl and models/data_preprocessing_pipeline.pkl."),
    "USGS fields": (
        "UTC is the event time in Coordinated Universal Time. Depth is in km. RMS is the root mean square travel-time residual. "
        "Status indicates review state. Felt reports counts submitted reports, not casualties. PAGER is a separate USGS alert "
        "when available. Unavailable means the feed did not supply an alert.")
}

TOPICS = {
    "Compare": r"compare|comparison|side by side",
    "Tour": r"tour|walkthrough|onboarding",
    "Sample": r"sample|demo|practice",
    "Glossary": r"glossary|faq",
    "Upload": r"upload|import|template|missing columns|my own data|csv format|csv file",
    "Report": r"reports?|briefing|pdf|txt",
    "Records": r"export|records|table|spreadsheet|excel|download predictions",
    "History": r"histor\w*|past earthquakes|old earthquakes|date range|previous earthquakes|catalog|\d{4}",
    "Filters": r"filters?|no (?:events|results|data)|empty|reset|place contains|narrow|specific (?:country|region|place)",
    "Map": r"maps?|heatmap|density|epicenters?|circles?|colou?rs?|zoom|dots",
    "Analysis": r"shap|analysis|charts?|graph|contributions?|baseline|scatter|timeline",
    "Technology": r"tech\w*|stack|framework|architecture|install|vs code|vscode|run the app|unit tests?|libraries|programming",
    "Assistant": r"ollama|assistant|qwen|chatbot|clear chat|chat history",
    "USGS fields": r"pager|rms|root mean square|utc|felt reports?|reviewed",
    "Metrics": r"metrics?|dashboard cards|kpi|median depth|peak magnitude|high potential",
    "Model": r"lightgbm|model|scores?|bands?|risk|damage potential|prediction|trained|thresholds?",
    "Live": r"live|refresh|offline|feeds?|real time|usgs|data source|where.*data come",
    "Start": r"hello|hi|hey|help|guide me|walk me through|get started|beginner|tour|features|impactsense|use (?:this |the )?app|what can you do",
}

def topic(q):
    return next((k for k,pattern in TOPICS.items() if re.search(r'\b(?:'+pattern+r')\b',q)),None)

@lru_cache
def index():
    vectorizer = TfidfVectorizer(analyzer="char_wb",ngram_range=(3,5))
    return vectorizer,vectorizer.fit_transform([k+" "+v for k,v in GUIDE.items()])

def related(q):
    vec,docs = index()
    scores = (docs @ vec.transform([q]).T).toarray().ravel()
    return [list(GUIDE)[i] for i in scores.argsort()[::-1][:3]]

def help_answer(question,messages,events=None):
    import conversation
    corrected=conversation.rewrite(question)
    return conversation.suggestion(question,corrected)+_help_answer(corrected,messages,events)

def _help_answer(question,messages,events=None):
    import conversation
    direct=conversation.respond(question,messages,events)
    if direct is not None:
        return direct
    import engine
    import requests
    from onboarding import TERMS
    q=question.casefold().strip(" ?.!")
    if "next earthquake" in q or "forecast" in q:
        return engine.NOTE
    if "download" in q or "export" in q:
        return GUIDE["Report" if "report" in q else "Records"]
    if "date" in q and "refresh" not in q:
        return GUIDE["History"]
    if "csv" in q:
        return GUIDE["Upload"]
    if q.startswith(("define ","what is ","what does ")):
        for term in sorted(TERMS,key=len,reverse=True):
            if re.search(r"\b"+re.escape(term.casefold())+r"\b",q):
                return TERMS[term]
    key=topic(q)
    if key:
        return GUIDE[key]
    keys=related(q)
    try:
        return engine.ask(question,"No records in this guide. Direct event questions to the Assistant tab.",messages,
                          "\n".join(GUIDE[k] for k in keys)) or GUIDE[keys[0]]
    except (requests.RequestException,ValueError,KeyError,TypeError):
        return GUIDE[keys[0]]
