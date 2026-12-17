import subprocess
import sys
from pathlib import Path

from predict import predict
from tests.helpers import assistant, text, tool, user, write_session

ROOT = Path(__file__).resolve().parents[1]


class Fake:
    def predict(self, examples):
        return [142.4]


def test_live_turn(tmp_path):
    path = write_session(tmp_path, [user(0, "a"), assistant(5, [tool("Read")])])
    assert predict(path, "lite", Fake()) == {"eta_seconds": 142, "mode": "lite"}


def test_finished_turn_is_zero(tmp_path):
    path = write_session(tmp_path, [user(0, "a"), assistant(5, [text("x")], stop="end_turn")])
    assert predict(path, "lite", Fake())["eta_seconds"] == 0


def test_empty_file(tmp_path):
    path = write_session(tmp_path, [])
    run = subprocess.run([sys.executable, str(ROOT / "predict.py"), str(path)], capture_output=True, text=True)
    assert run.returncode == 1 and "no message" in run.stderr and "Traceback" not in run.stderr
