import pytest

from eta.evaluate import evaluate_predictions, metrics
from eta.examples import Example
from eta.lite import LiteModel


def test_metrics():
    assert metrics([10, 20, 90], [10, 30, 30]) == {"mae_s": pytest.approx(70 / 3), "median_err_s": 10}


def test_evaluate_predictions_by_stage():
    exs = [
        Example("s", "", {}, target=100, target_steps=2, target_s=10, stage="cold_start"),
        Example("s", "", {}, target=50, target_steps=1, target_s=5, stage="late"),
    ]
    res = evaluate_predictions(exs, [120, 40], [3, 1], [12, 4])
    assert res["mae_tokens"] == 15.0
    assert res["mae_steps"] == 0.5
    assert set(res["by_stage"]) == {"cold_start", "late"}


def test_stats_model_learns_and_reloads(tmp_path):
    examples = [
        Example("s", "", {"elapsed_s": 0, "steps": n, "errors": 0, "context_tokens": 0},
                target=50.0 if n < 5 else 2000.0, target_steps=1.0 if n < 5 else 12.0)
        for n in range(10)
    ] * 20
    model = LiteModel(None)
    model.fit(examples)
    model.save(tmp_path / "m.json")
    loaded = LiteModel.load(tmp_path / "m.json", None)
    preds = loaded.predict_full([examples[0], examples[9]])
    assert preds[0]["tokens"] < 300 and preds[1]["tokens"] > 800
    assert preds[0]["steps"] < preds[1]["steps"]
    assert preds[0]["low_tokens"] <= preds[0]["tokens"] <= preds[0]["high_tokens"]
