"""First-run navigation, reference material and hands-on practice."""
import streamlit as st
import engine as e
import guide

TERMS = {
    "High shaking": "Count of events with V2 estimated peak intensity of at least 6 MMI. No estimate is substituted for unavailable values.",
    "Magnitude": "A measure of earthquake size at its source. M5.2 means magnitude 5.2.",
    "Epicenter": "The point on Earth's surface above the earthquake's starting point.",
    "Depth": "How far below the surface the earthquake started, in kilometers.",
    "Peak magnitude": "The largest magnitude among the events currently shown.",
    "Median depth": "The middle depth when event depths are sorted.",
    "Earthquakes": "Number of earthquake records matching your filters.",
    "High potential": "Count of model scores at or above 6. This does not confirm damage.",
    "Density": "Where recorded events cluster on the map. Zooming changes the pattern.",
    "Score bands": "Low is below 4. Moderate is 4 to below 6. High is 6 or more. These are experimental model categories.",
    "LightGBM": "A machine learning model that combines decision trees to estimate a score.",
    "Tree SHAP": "Shows how much each input increases or decreases a prediction from the model's baseline.",
    "USGS": "The United States Geological Survey supplies the earthquake feeds and historical catalog.",
    "UTC": "Coordinated Universal Time, the shared time zone for event times and historical search dates.",
    "RMS": "Root mean square of seismic travel-time residuals. The saved pipeline can fill a missing value.",
    "PAGER": "An impact alert from USGS when available. It is separate from the ImpactSense score.",
    "CSV": "A text table with comma-separated values. Use the template to match the expected column names.",
}

STEPS = [
    ("Map","Read the map","Hover over a circle to read its magnitude and depth. Switch to Density to see where events cluster."),
    ("Map","Narrow the results","Use the practice filter below. Watch the earthquake count and map change. Clear the filter to see all events again."),
    ("Analysis","Understand a prediction","Compare depth and magnitude, then choose an Event below the charts. Look for the largest contribution under What shaped this score?"),
    ("Assistant","Ask about an event","Try Explain this score or ask “Which earthquake was strongest?” Then ask “What was its depth?”"),
    ("Report","Save a briefing","Check the selected event and try Download impact report. The text file includes your filtered totals and the highest scores."),
    ("Records","Explore the table","Sort by Magnitude or choose Export predictions. Finish opens the live dashboard with filters cleared."),
]

def go(screen,mode="Live",step=None):
    s=st.session_state
    s.screen=screen
    s.mode=mode
    s.step=step
    s.page=STEPS[step][0] if step is not None else "Map"
    for key in ("region","bands_V1","bands_V2","depth","practice","chosen","context","event","query","layer","model_Live","model_History","model_Sample","model_CSV"):
        s.pop(key,None)

def advance(number):
    st.session_state.step=number
    st.session_state.page=STEPS[number][0]

def nav(label,screen="Explore",mode="Live",step=None,**kwargs):
    st.button(label,on_click=go,args=(screen,mode,step),**kwargs)

def sidebar():
    with st.sidebar:
        st.image((e.ROOT/"brand.svg").read_text(encoding="utf8"),width=218,alt="ImpactSense")
        nav("Welcome","Welcome",icon=":material/home:",width="stretch")
        nav("Guided tour","Explore","Sample",0,icon=":material/explore:",width="stretch")
        nav("About & FAQ","About",icon=":material/info:",width="stretch")
        nav("Glossary","Glossary",icon=":material/menu_book:",width="stretch")
        if st.session_state.screen!="Explore":
            nav("Open dashboard",icon=":material/public:",width="stretch")
        st.divider()

def welcome():
    left,right=st.columns([1.55,1],vertical_alignment="center")
    with left:
        st.badge("Earthquake intelligence",icon=":material/public:",color="green")
        st.title("Welcome to ImpactSense")
        st.write("See where earthquakes happened, compare their magnitude and depth, and explore what influenced each model score.")
        with st.container(horizontal=True):
            nav("Take the guided tour","Explore","Sample",0,type="primary",icon=":material/explore:")
            nav("Try sample data","Explore","Sample",icon=":material/science:")
        st.caption("New here? Practice on a saved USGS dataset. No upload or account needed.")
    with right:
        st.image((e.ROOT/"pulse.svg").read_text(),width="stretch",alt="Illustration of seismic waves radiating from an epicenter")
    st.subheader("Choose where to start")
    for col,(title,body,action,mode,icon) in zip(st.columns(3),[
        ("Recent earthquakes","See the latest USGS events on a world map.","Monitor live","Live","public"),
        ("Historical search","Find earthquakes by date and minimum magnitude.","Search history","History","history"),
        ("Your dataset","Upload a CSV and export model predictions.","Analyze a CSV","CSV","upload_file")]):
        with col.container(border=True):
            st.markdown(f"**:material/{icon}: {title}**")
            st.write(body)
            nav(action,"Explore",mode,width="stretch")
    st.subheader("How it works")
    st.write("1. Choose a feed, date range or CSV. ImpactSense checks each row and prepares the model inputs.\n"
             "2. Open Compare to see V1 damage potential and V2 shaking for the same earthquake. Read what influenced each estimate.\n"
             "3. Ask the assistant about an event, download a report or export the filtered table.")
    st.info("Use ImpactSense for learning and research. Scores do not confirm actual losses or predict future earthquakes. This app does not issue emergency alerts.")
    with st.container(horizontal=True):
        st.button("Ask the AI assistant",on_click=open_help,icon=":material/chat:")
        nav("Read the FAQ","About")
        nav("Browse the glossary","Glossary")

def reference():
    if st.session_state.screen=="Glossary":
        st.title("Earthquake glossary")
        term=st.text_input("Find a term",placeholder="Try magnitude, depth or SHAP").strip().casefold()
        matches=[(k,v) for k,v in sorted(TERMS.items()) if term in (k+" "+v).casefold()]
        if not matches:
            st.info("No matching term. Clear the search or ask the assistant.")
        for k,v in matches:
            st.markdown(f"**{k}**  \n{v}")
    else:
        st.title("About ImpactSense")
        st.write("Students, researchers and curious readers can use ImpactSense to compare recorded earthquakes and learn how a model scores them. USGS observations and model estimates have different meanings.")
        st.subheader("Frequently asked questions")
        for q,a in [
            ("Where should I begin?",guide.GUIDE["Start"]),
            ("What do the colors and circles mean?",guide.GUIDE["Map"]),
            ("How do I look up an older earthquake?",guide.GUIDE["History"]),
            ("Why are no events showing?",guide.GUIDE["Filters"]),
            ("Can the score tell me whether a place is safe?",e.NOTE),
            ("How is damage potential calculated?",guide.GUIDE["Model"]),
            ("What happens without internet?","Sample uses a saved USGS snapshot. CSV scoring and the local guide also work offline. Map tiles and current USGS searches require internet."),
            ("Where can I download results?",guide.GUIDE["Report"]+" "+guide.GUIDE["Records"]),
            ("How does the assistant work?",guide.GUIDE["Assistant"])]:
            with st.expander(q):
                st.write(a)
        st.link_button("Visit the USGS earthquake catalog","https://earthquake.usgs.gov/earthquakes/search/")
    nav("Start exploring",type="primary")

def tour():
    step=st.session_state.step
    page,title,task=STEPS[step]
    with st.container(border=True):
        st.progress((step+1)/len(STEPS),text=f"Guided tour · {step+1} of {len(STEPS)} · {page}")
        st.subheader(title)
        st.write(task)
        with st.container(horizontal=True):
            st.button("Back",disabled=step==0,on_click=advance,args=(step-1,))
            if step+1<len(STEPS):
                st.button("Next step",type="primary",on_click=advance,args=(step+1,))
            else:
                nav("Finish and open live",type="primary")
            nav("Exit tour","Explore","Sample")

def open_help():
    st.session_state.open_help=True

@st.dialog("Ask ImpactSense")
def help_dialog():
    s=st.session_state
    messages=s.setdefault("help_messages",[])
    st.caption("Ask about the app or countries in your current view. Say “explain more simply” at any time.")
    with st.container(height=280):
        if not messages:
            st.write("Try “How do I search by date?” or “What do the map colors mean?”")
        for role,msg in messages:
            st.chat_message(role).text(msg)
    with st.form("ask_guide",clear_on_submit=True):
        question=st.text_input("Your question",max_chars=800)
        send=st.form_submit_button("Ask",type="primary")
    if st.button("Clear help chat"):
        messages.clear()
        st.rerun(scope="fragment")
    if send and question.strip():
        with st.spinner("Checking the app guide…"):
            reply=guide.help_answer(question.strip(),messages,s.get("visible_events"))
        messages.extend([("user",question.strip()),("assistant",reply)])
        st.rerun(scope="fragment")

def start():
    s=st.session_state
    s.setdefault("screen","Welcome")
    s.setdefault("step",None)
    sidebar()
    st.html("<style>.st-key-floating_help{position:fixed;bottom:16px;right:18px;z-index:90;width:auto;box-shadow:0 4px 18px #0004;border-radius:12px}@media(max-width:600px){.st-key-floating_help{bottom:8px;right:8px}.st-key-floating_help button{min-width:44px}}</style>")
    if s.get("page")!="Assistant" or s.screen!="Explore":
        st.button("Ask ImpactSense",icon=":material/chat:",key="floating_help",on_click=open_help,type="primary")
    if s.pop("open_help",False):
        help_dialog()
    if s.screen=="Welcome":
        welcome()
        st.stop()
    if s.screen!="Explore":
        reference()
        st.stop()
    if s.step is not None:
        tour()
