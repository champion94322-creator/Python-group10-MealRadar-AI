"""透過公開網址（經過 ngrok）連進來：只能用實測模式，看不到示範時間與示範模式。"""
from pathlib import Path

import pytest
from streamlit.testing.v1 import AppTest

ROOT = Path(__file__).resolve().parents[1]
DEMO = ROOT / "data" / "trial" / "demo_reports.csv"


@pytest.fixture
def keep_demo():
    before = DEMO.read_bytes()
    yield
    DEMO.write_bytes(before)


def _run(monkeypatch, where: str) -> AppTest:
    """where＝"local"（筆電直接打開）或 "remote"（經過 ngrok）；已通過通行碼。"""
    import access
    monkeypatch.setattr(access, "is_local_request", lambda _headers: where == "local")
    at = AppTest.from_file(str(ROOT / "app.py"), default_timeout=60)
    at.query_params["diet"] = "none"
    at.session_state["authed"] = True
    at.run()
    assert not at.exception
    return at


def test_remote_sees_trial_only(monkeypatch, keep_demo):
    at = _run(monkeypatch, "remote")
    keys = {w.key for w in at.toggle} | {w.key for w in at.radio}
    assert "trial_demo" not in keys and "mode" not in keys
    assert "future_on" in keys


def test_local_sees_demo_controls(monkeypatch, keep_demo):
    at = _run(monkeypatch, "local")
    keys = {w.key for w in at.toggle} | {w.key for w in at.radio}
    assert {"trial_demo", "mode"} <= keys
    at.toggle(key="trial_demo").set_value(True).run()
    assert any(b.label == "重設示範資料" for b in at.button)


def test_passcode_locks_after_five_wrong_tries(monkeypatch, keep_demo):
    import access
    monkeypatch.setattr(access, "is_local_request", lambda _headers: False)
    monkeypatch.setenv("MEALRADAR_PASSCODE", "test-only-code")   # 測試用的假通行碼
    at = AppTest.from_file(str(ROOT / "app.py"), default_timeout=60)
    at.query_params["diet"] = "none"
    at.run()
    for _ in range(5):
        at.text_input[0].input("wrong").run()
        at.button[0].click().run()
        assert "通行碼不對" in [e.value for e in at.error]
    at.text_input[0].input("test-only-code").run()
    at.button[0].click().run()
    assert any("嘗試太多次" in e.value for e in at.error)     # 鎖住時連正確的也不接受
    assert "authed" not in at.session_state
