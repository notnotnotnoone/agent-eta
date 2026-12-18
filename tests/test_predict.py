import subprocess
import sys
from pathlib import Path

from predict import SessionTracker, predict
from tests.helpers import assistant, text, tool, user, write_session

ROOT = Path(__file__).resolve().parents[1]


class Fake:
    def predict_full(self, examples):
        return [{
            "tokens": 1400.0,
            "low_tokens": 900.0,
            "high_tokens": 2200.0,
            "steps": 4.0,
            "status": "editing",
            "reason": "editing auth.ts, checks pending",
        }]


def test_live_turn(tmp_path):
    path = write_session(tmp_path, [user(0, "a"), assistant(5, [tool("Read", file_path="app.py")])])
    res = predict(path, "lite", Fake())
    assert res["eta_seconds"] > 0
    assert res["remaining_tokens"] == 1400
    assert res["remaining_steps"] == 4
    assert res["status"] == "editing"
    assert res["mode"] == "lite"
    assert res["eta_range"][0] <= res["eta_seconds"] <= res["eta_range"][1]


def test_finished_turn_is_zero(tmp_path):
    path = write_session(tmp_path, [user(0, "a"), assistant(5, [text("x")], stop="end_turn")])
    res = predict(path, "lite", Fake())
    assert res["eta_seconds"] == 0 and res["remaining_tokens"] == 0


def test_tracker_reports_large_deltas():
    tracker = SessionTracker()
    s1, d1 = tracker.update("t1", 60.0, 0)
    assert (s1, d1) == (60, 0)
    s2, d2 = tracker.update("t1", 64.0, 1)
    assert d2 == 0
    s3, d3 = tracker.update("t1", 104.0, 2)
    assert d3 == 40 and s3 > s2


def test_empty_file(tmp_path):
    path = write_session(tmp_path, [])
    run = subprocess.run([sys.executable, str(ROOT / "predict.py"), str(path)], capture_output=True, text=True)
    assert run.returncode == 1 and "no message" in run.stderr and "Traceback" not in run.stderr
