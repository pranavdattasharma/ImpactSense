import unittest
import json
from unittest.mock import patch
import numpy as np
from streamlit.testing.v1 import AppTest
import engine as e

data = json.loads((e.ROOT/"snapshot.json").read_text(encoding="utf8"))

def press(app,label):
    next(b for b in app.button if b.label==label).click().run()
    assert not app.exception, app.exception
    return app

def launch(label):
    return press(AppTest.from_file("app.py",default_timeout=90).run(),label)

class Platform(unittest.TestCase):
    def test_compare_results(self):
        import comparison
        raw=e.normalize(data)
        raw.loc[0,"Magnitude"]=8.7
        raw.loc[1,"Magnitude"]=2.7
        d,x=e.score(raw)
        for i,r in d.iterrows():
            v1,v2,words=comparison.compare(r,x.loc[[i]])
            self.assertAlmostEqual(v1[0].sum()+v1[1],r.Score)
            self.assertIn(f"{r.Score:.3f}",words)
            if i==0:
                self.assertIsNone(v2)
                self.assertIn("no estimate",words)
            else:
                self.assertAlmostEqual(v2[0].sum()+v2[1],r.EstimatedMMI)
                self.assertIn(f"{r.EstimatedMMI:.2f}",words)
            self.assertEqual(words,e.answer(comparison.PROMPT,d,r,""))
        self.assertIn("smaller than",comparison.compare(d.iloc[1],x.iloc[[1]])[2])
        with self.assertRaises(ValueError):
            comparison.compare(d.iloc[0],x.iloc[[1]])

    def test_compare_ui(self):
        import comparison
        app=launch("Try sample data")
        app.segmented_control(key="page").set_value("Compare").run()
        self.assertFalse(app.exception)
        selector=app.selectbox[-1]
        selector.select_index(1).run()
        self.assertFalse(app.exception)
        selected=app.session_state.chosen
        self.assertIn(selected,app.session_state.visible_events.Source.tolist())
        row=app.session_state.visible_events.query("Source == @selected").iloc[0]
        self.assertEqual(app.metric[-2].value,f"{row.Score:.3f}")
        self.assertEqual(app.metric[-1].value,f"{row.EstimatedMMI:.3f}")
        app.segmented_control(key="model_Sample").set_value("V2 shaking").run()
        self.assertEqual(app.session_state.chosen,selected)
        app.segmented_control(key="page").set_value("Assistant").run()
        press(app,comparison.PROMPT)
        self.assertIn(f"{row.Score:.3f}",app.session_state.history[-1][1])
        app.segmented_control(key="page").set_value("Report").run()
        self.assertIn("Why the models differ",app.text[-1].value)
    def test_active_model(self):
        import guide,shaking,conversation
        d,_=e.score(e.normalize(data))
        d=d.iloc[:3].copy()
        d["Place"]=["Tokyo, Japan","Lima, Peru","Santiago, Chile"]
        d["Score"]=[4.8,6.2,4.5]
        d["Band"]=["Moderate","High","Moderate"]
        d["EstimatedMMI"]=[6.3,3.1,np.nan]
        d["ShakingBand"]=["High","Low","Outside range"]
        for flag,name,other in [(True,"Japan","Peru"),(False,"Peru","Japan")]:
            view=shaking.select_model(d,flag)
            r=view.iloc[2]
            report=e.brief(view,r,"test")
            self.assertNotIn("nan",report.lower())
            self.assertIn(name,report.split("Highest estimates")[1].splitlines()[1])
            for reply in [conversation.high_places(view),e.answer("Which countries have risk?",view,r,report),
                          guide.help_answer("Which countries have risk?",[],view)]:
                self.assertIn(name,reply)
                self.assertNotIn(other,reply)
            self.assertIn(name,e.answer("Highest score?",view,r,report))
            if flag:
                self.assertIn("unavailable",e.answer("Explain this score",view,r,report))
                first=e.answer("Which is the strongest?",view,r,report)
                self.assertIn("V2",e.answer("What is its depth?",view,r,report,[("assistant",first)]))
                self.assertIn("V2",e.answer("Give me an overview",view,r,report))

    def test_model_switch(self):
        import shaking
        with patch("requests.get") as get:
            get.return_value.json.return_value=data
            app=launch("Monitor live")
            d=app.session_state.visible_events
            self.assertTrue(d.ActiveBand.equals(d.ShakingBand))
            r=d.iloc[0]
            impacts,base=shaking.explain(r)
            self.assertAlmostEqual(base+impacts.sum(),r.EstimatedMMI)
            for view in ["Analysis","Report","Records","Assistant"]:
                app.segmented_control(key="page").set_value(view).run()
                self.assertFalse(app.exception)
            app.chat_input[0].set_value("Explain this score").run()
            self.assertIn("V2",app.session_state.history[-1][1])
            app.segmented_control(key="model_Live").set_value("V1 potential").run()
            self.assertFalse(app.exception)
            self.assertFalse(app.session_state.history)
            d=app.session_state.visible_events
            self.assertTrue(d.ActiveBand.equals(d.Band))
            app.segmented_control(key="page").set_value("Report").run()
            self.assertIn("Active model · V1",app.text[-1].value)
            app.segmented_control(key="model_Live").set_value("V2 shaking").run()
            self.assertIn("Active model · V2",app.text[-1].value)
    def test_shaking(self):
        import risk_view as rv
        import shaking
        import pandas as pd
        test=pd.read_csv("training_usgs/2025.csv").query("MMI >= 1").assign(Type="Earthquake")
        d,_=e.score(test)
        small=d[d.Magnitude<5.5]
        self.assertEqual(len(small),1456)
        self.assertLess((small.MMI-small.EstimatedMMI).abs().mean(),0.5)
        self.assertGreater(small.EstimatedMMI.nunique(),100)
        self.assertTrue(d.loc[d.Magnitude>8.2,"EstimatedMMI"].isna().all())
        self.assertIn("V2",e.brief(d,small.iloc[0],"USGS"))
        self.assertIn("MMI",e.answer("Explain V2 shaking",d,small.iloc[0],""))
        self.assertEqual(shaking.booster().feature_name(),shaking.FEATURES)
        fig=rv.epicenters(d,dict(lat="Latitude",lon="Longitude"),v2=True)
        self.assertEqual(set(t.name for t in fig.data),set(d.ShakingBand))
        app=launch("Try sample data")
        app.segmented_control(key="model_Sample").set_value("V2 shaking").run()
        self.assertFalse(app.exception)
    def test_relative_map(self):
        import risk_view as rv
        original,_=e.score(e.normalize(data))
        d,ranges=rv.compare_magnitudes(original)
        self.assertTrue(d[original.columns].equals(original))
        self.assertEqual(set(d.RelativeMagnitude),set(rv.COLORS))
        self.assertEqual(d.groupby("Magnitude").RelativeMagnitude.nunique().max(),1)
        fig=rv.epicenters(d,dict(lat="Latitude",lon="Longitude"),True)
        for t in fig.data:
            self.assertIn(t.name+" relative magnitude",t.hovertemplate)
            self.assertEqual(t.customdata[0][4],"Moderate")
        for n in [1,2,3]:
            few=original.drop_duplicates("Magnitude").head(n)
            groups,_=rv.compare_magnitudes(few)
            self.assertEqual(groups.RelativeMagnitude.nunique(),n)
        with patch("requests.get") as get:
            get.return_value.json.return_value=data
            app=launch("Monitor live")
            self.assertEqual(app.segmented_control(key="map_colors_Live_V2").value,"V2 shaking")
            app.segmented_control(key="map_colors_Live_V2").set_value("Relative magnitude").run()
            self.assertFalse(app.exception)
            press(app,"Welcome")
            press(app,"Search history")
            press(app,"Search USGS")
            self.assertEqual(app.segmented_control(key="map_colors_History_V2").value,"V2 shaking")
    def test_shortcuts(self):
        app=launch("Try sample data")
        press(app,"Practice all colors")
        self.assertEqual(app.metric[0].value,"3")
        app.text_input(key="region").set_value("no-match").run()
        press(app,"Reset filters")
        self.assertEqual(app.metric[0].value,"3")
        press(app,"Explain a score")
        self.assertEqual(app.segmented_control(key="page").value,"Analysis")
    def test_question_repair(self):
        import guide
        d,_=e.score(e.normalize(data))
        for chat in (lambda q:e.answer(q,d,d.iloc[0],""),lambda q:guide.help_answer(q,[],d)):
            self.assertIn("Suggested question",chat("Which countrys have rIsK"))
            self.assertIn("No visible",chat("which contries have risk"))
            self.assertIn("impact report",chat("downlod repot"))
            self.assertIn("Practice all three",chat("why moderate only"))
            self.assertIn("Try asking",chat("Who won the match?"))
    def test_high_only(self):
        import risk_view as rv
        d,_=e.score(rv.examples())
        d["Place"]=["Tokyo, Japan","Lata, Solomon Islands","Near coast, Chile"]
        for question in ("which countries have risk","high risk countries","what countries are in danger"):
            reply=e.answer(question,d,d.iloc[0],"")
            self.assertIn("Chile",reply)
            self.assertNotIn("Japan",reply)
            self.assertNotIn("Solomon Islands",reply)
        self.assertIn("No visible",e.answer("risk countries",d.iloc[:2],d.iloc[0],""))
    def test_bands(self):
        import risk_view as rv
        d,_=e.score(rv.examples())
        self.assertEqual(list(d.Band),["Low","Moderate","High"])
        fig=rv.epicenters(d,dict(lat="Latitude",lon="Longitude"))
        self.assertEqual(len(fig.data),3)
        for t in fig.data:
            self.assertEqual(t.name,t.customdata[0][4])
            self.assertEqual(t.marker.color,rv.COLORS[t.name])
            self.assertIn(rv.RANGES[t.name],t.hovertemplate)
        self.assertIn("High · 0",rv.key_html(d.iloc[:1]))
        app=launch("Try sample data")
        app.toggle[0].set_value(True).run()
        self.assertFalse(app.exception)
        self.assertEqual(app.metric[2].value,"1")
    def test_conversation_scope(self):
        import guide
        d,_=e.score(e.normalize(data))
        question="Which Countries are getting Effected With Earthquake"
        with patch("engine.ask", side_effect=AssertionError("unexpected model call")):
            for chat in (lambda q,h:e.answer(q,d,d.iloc[0],"",h),lambda q,h:guide.help_answer(q,h,d)):
                for greeting in ("Hi","Hello!","Hey 👋"):
                    self.assertTrue(chat(greeting,[]).startswith("Hi!"))
                self.assertIn("thanks for asking",chat("Hi, how are you?",[]))
                self.assertIn("ImpactSense assistant",chat("How do I cook pasta?",[]))
                reply=chat(question,[])
                self.assertIn("Japan — 2",reply)
                self.assertIn("Solomon Islands — 2",reply)
                self.assertIn("Tonga — 1",reply)
                self.assertIn("no clear country",reply)
                self.assertIn("damage",reply)
                for prompt in ("I can't understand","Explain more simply","Explain in simple language"):
                    brief=chat(prompt,[("user",question),("assistant",reply)])
                    self.assertIn("Japan",brief)
                    self.assertLess(len(brief),len(reply))
                self.assertIn("starting number",chat("I don't understand",[("user","What is SHAP?")]))
            self.assertIn("Choose Live",guide.help_answer(question,[]))
            self.assertNotIn("Japan",guide.help_answer(question,[],d.iloc[:1]))

    def test_tour(self):
        with patch("requests.get") as get:
            get.return_value.json.return_value=data
            app=launch("Take the guided tour")
            self.assertEqual(len(app.metric),4)
            press(app,"Next step")
            app.selectbox(key="practice").select(e.normalize(data).Place.iloc[0]).run()
            self.assertEqual(int(app.metric[0].value),1)
            press(app,"Back")
            self.assertEqual(int(app.metric[0].value),len(data["features"]))
            for tab in ["Map","Analysis","Assistant","Report","Records"]:
                press(app,"Next step")
                self.assertEqual(app.segmented_control(key="page").value,tab)
            press(app,"Finish and open live")
            self.assertEqual(app.segmented_control(key="mode").value,"Live")
            self.assertEqual(app.segmented_control(key="page").value,"Map")
            press(app,"Guided tour")
            press(app,"Exit tour")
            self.assertFalse(app.segmented_control(key="mode").disabled)

    def test_new_user(self):
        app=launch("Glossary")
        app.text_input[0].set_value("SHAP").run()
        self.assertTrue(any("Tree SHAP" in v.value for v in app.markdown))
        press(app,"About & FAQ")
        self.assertTrue(app.expander)
        press(app,"Welcome")
        press(app,"Try sample data")
        self.assertEqual(len(app.metric),4)
        press(app,"Welcome")
        press(app,"Search history")
        self.assertTrue(app.date_input)
        press(app,"Welcome")
        press(app,"Analyze a CSV")
        self.assertTrue(app.file_uploader)

    def test_guide(self):
        d,_ = e.score(e.normalize(data))
        r = d.iloc[-1]
        report = e.brief(d,r,"Test")
        with patch("engine.ask",side_effect=e.requests.ConnectionError()):
            for question,expected in [
                ("How do I use ImpactSense?", "Live"),
                ("Search historical earthquakes","Search USGS"),
                ("How do I upload a CSV?","Root Mean Square"),
                ("How to export predictions?","predictions.csv"),
                ("Download a report","ImpactSense.txt"),
                ("Explain this score",f"{r.Score:.3f}"),
                ("What is SHAP?","baseline"),
                ("What about High?",str((d.Band=="High").sum())),
                ("Can you help me with a custom workflow?","Live"),
                ("What about an unsupported workflow?","unavailable")]:
                with self.subTest(question=question):
                    self.assertIn(expected,e.answer(question,d,r,report))
            first=e.answer("Which is the strongest?",d,r,report)
            self.assertEqual(first,e.answer("What is its depth?",d,r,report,[("assistant",first)]))

    def test_conversation(self):
        with patch("requests.get") as get:
            get.return_value.json.return_value=data
            app=launch("Monitor live")
            app.segmented_control(key="page").set_value("Assistant").run()
            self.assertFalse(app.exception)
            next(b for b in app.button if b.label=="Search historical earthquakes").click().run()
            self.assertIn("Search USGS",app.session_state["history"][-1][1])
            app.chat_input[0].set_value("How do I upload a csv?").run()
            self.assertIn("CSV template",app.session_state["history"][-1][1])
            self.assertEqual(len(app.session_state["history"]),4)
            for q,expected in [("Hi","Hi!"),("Which Countries are getting Effected With Earthquake","Japan — 2"),
                               ("I can't understand","These places"),("Explain more simply","Japan"),
                               ("Who won the cricket match?","ImpactSense assistant")]:
                app.chat_input[0].set_value(q).run()
                self.assertIn(expected,app.session_state["history"][-1][1])
            next(b for b in app.button if b.label=="Clear chat").click().run()
            self.assertFalse(app.session_state["history"])
            self.assertFalse(app.exception)

    def test_answers(self):
        d,_ = e.score(e.normalize(data))
        r = d.iloc[-1]
        report = e.brief(d,r,"USGS")
        self.assertIn(r.Place,e.answer("Summarize this report",d,r,report))
        self.assertIn(str(len(d)),e.answer("How many earthquakes?",d,r,report))
        self.assertIn(f"{d.Magnitude.max():.2f}",e.answer("Maximum magnitude?",d,r,report))
        self.assertIn(d.loc[d.Score.idxmax(),"Place"],e.answer("Highest score?",d,r,report))
        self.assertIn("cannot predict",e.answer("When is the next earthquake?",d,r,report))

    def test_filters(self):
        with patch("requests.get") as get:
            get.return_value.json.return_value = data
            app = launch("Monitor live")
            d,_ = e.score(e.normalize(data))
            place = d.Place.iloc[0]
            app.text_input[0].set_value(place).run()
            self.assertEqual(int(app.metric[0].value),sum(d.Place.str.contains(place,regex=False)))
            app.text_input[0].set_value("").run()
            app.multiselect[0].set_value(["Moderate"]).run()
            self.assertEqual(int(app.metric[0].value),sum(d.ShakingBand=="Moderate"))
            app.slider[0].set_value((-20,50)).run()
            self.assertEqual(int(app.metric[0].value),sum((d.ShakingBand=="Moderate") & (d.Depth<=50)))
            app.text_input[0].set_value("ZZZ-no-match").run()
            self.assertTrue(app.info)
            self.assertFalse(app.exception)

    def test_offline(self):
        with patch("requests.get",side_effect=e.requests.ConnectionError()):
            app = launch("Monitor live")
            press(app,"Refresh now")
            self.assertTrue(app.warning)
            self.assertEqual(len(app.metric),4)

    def test_parity(self):
        raw = e.normalize(data)
        raw.loc[0,"Root Mean Square"] = np.nan
        d,x = e.score(raw)
        pipe,saved = e.artifacts()
        old = pipe.transform(d[e.COLS]).drop(columns="Damage_Potential")
        expected = saved["model"].predict(old.reindex(columns=saved["features"],fill_value=0))
        np.testing.assert_allclose(expected,d.Score)
        impacts,base = e.explain(x.iloc[:1])
        self.assertAlmostEqual(base+impacts.sum(), d.Score.iloc[0])
        self.assertIn(d.Place.iloc[0],e.brief(d,d.iloc[0],"test"))

    def test_invalid(self):
        with self.assertRaises(ValueError):
            e.score(e.normalize(data).assign(Latitude=999))
        with self.assertRaises(ValueError):
            e.retrieve(None,2,1)

    def test_ui(self):
        with patch("requests.get") as get:
            get.return_value.json.return_value = data
            app = launch("Monitor live")
            self.assertFalse(app.exception)
            self.assertEqual(len(app.metric),4)
            for label in ["Analysis","Assistant","Report","Records"]:
                app.segmented_control(key="page").set_value(label).run()
                self.assertFalse(app.exception)

if __name__=="__main__":
    unittest.main()

