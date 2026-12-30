"""Optional integration smoke test using live USGS endpoints and Streamlit."""
from datetime import date
from test_platform import launch,press

def check(app,mode):
    assert not app.exception and not app.warning
    assert app.segmented_control(key="model_"+mode).value=="V2 shaking"
    for model in ["V2 shaking","V1 potential"]:
        if model=="V1 potential":
            app.segmented_control(key="model_"+mode).set_value(model).run()
        d=app.session_state.visible_events
        expected=d.ShakingBand if model=="V2 shaking" else d.Band
        assert d.ActiveBand.equals(expected)
        assert int(app.metric[2].value)==sum(expected=="High")
        print(mode,model,len(d),expected.value_counts().to_dict(),flush=True)
        app.segmented_control(key="page").set_value("Compare").run()
        assert not app.exception
        assert any(b.label=="Save comparison" for b in app.get("download_button"))
        app.segmented_control(key="page").set_value("Report").run()
        assert "Active model · "+model[:2] in app.text[-1].value
        assert "Why the models differ" in app.text[-1].value
        app.segmented_control(key="page").set_value("Assistant").run()
        app.chat_input[0].set_value("Which countries are high risk?").run()
        assert model[:2] in app.session_state.history[-1][1]
        app.segmented_control(key="page").set_value("Records").run()
        assert len(app.dataframe[0].value)==len(d)
        if (expected=="High").any():
            app.multiselect[0].set_value(["High"]).run()
            assert len(app.session_state.visible_events)==sum(expected=="High")
        app.segmented_control(key="page").set_value("Map").run()
        assert not app.exception

if __name__=="__main__":
    app=launch("Monitor live")
    check(app,"Live")
    press(app,"Welcome")
    press(app,"Search history")
    app.date_input[0].set_value(date(2023,2,1))
    app.date_input[1].set_value(date(2023,2,28))
    app.number_input[0].set_value(4.5)
    press(app,"Search USGS")
    check(app,"History")
