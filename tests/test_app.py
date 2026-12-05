from pathlib import Path
from streamlit.testing.v1 import AppTest


def test_demo_cutoff_custom_ranking_and_errors():
    a=AppTest.from_file(Path(__file__).resolve().parents[1]/'app.py',default_timeout=30).run()
    assert not a.exception and len(a.metric)==2
    a.selectbox[0].set_value(5).run()
    a.button[0].click().run()
    assert not a.exception and len(a.dataframe)==4
    assert a.dataframe[1].value.score.is_monotonic_decreasing
    a.text_area[0].set_value('invalid csv')
    a.button[0].click().run()
    assert not a.exception and len(a.error)==1
