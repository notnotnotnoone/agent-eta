import pytest

from eta.evaluate import metrics
from eta.examples import Example
from eta.lite import LiteModel


def test_metrics():
    assert metrics([10, 20, 90], [10, 30, 30]) == {"mae_s": pytest.approx(70 / 3), "median_err_s": 10}


def test_stats_model_learns_and_reloads(tmp_path):
    examples = [Example("s", "", {"elapsed_s": 0, "steps": n, "errors": 0, "context_tokens": 0},
                        10.0 if n < 5 else 500.0) for n in range(10)] * 20
    model = LiteModel(None)
    model.fit(examples)
    model.save(tmp_path / "m.json")
    low, high = LiteModel.load(tmp_path / "m.json", None).predict([examples[0], examples[9]])
    assert low < 50 and high > 200
