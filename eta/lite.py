"""Lite mode: dual-head + quantile XGBoost over telemetry, AA model DNA, and cached embeddings."""
import hashlib
import json
import os
from pathlib import Path

import numpy as np
import xgboost

from eta.examples import Example

STAT_KEYS = (
    "elapsed_s",
    "steps",
    "errors",
    "context_tokens",
    "tokens_so_far",
    "subagent_steps",
    "todos_done",
    "todos_left",
    "analyzed_files",
    "prompt_chars",
    "narration_chars",
    "aa_intel",
    "aa_coding",
    "aa_tok_per_task",
    "aa_output_price",
)
EMBED_MODELS = {
    "bge": "BAAI/bge-small-en-v1.5",
    "jina": "jinaai/jina-embeddings-v2-small-en",
}
DEFAULT_EMBED = "bge"
_embedders: dict[str, object] = {}


def _fit_window(text: str, model_key: str) -> str:
    """Keep both prompt head and latest steps/telemetry inside 512-token models."""
    if model_key == "jina" or len(text) <= 1850:
        return text
    return text[:850] + "\n...\n" + text[-950:]


def text_embed(texts: list[str], model_key: str = DEFAULT_EMBED,
               cache_dir: Path | None = None) -> np.ndarray:
    """Embed texts with fastembed, optionally caching vectors on disk by SHA-256."""
    model_id = EMBED_MODELS.get(model_key, model_key)
    dim = 512 if "jina" in model_id else 384
    if not texts:
        return np.empty((0, dim), dtype=np.float32)

    prepped = [_fit_window(t, model_key) for t in texts]
    cached: dict[str, np.ndarray] = {}
    safe_name = model_key.replace("/", "_")
    cache_file = cache_dir / f"{safe_name}.npz" if cache_dir else None
    if cache_file and cache_file.exists():
        with np.load(cache_file) as z:
            cached = {k: z[k] for k in z.files}

    keys = [hashlib.sha256(f"{model_id}:{t}".encode("utf-8", errors="replace")).hexdigest()[:16] for t in prepped]
    missing_texts = []
    missing_keys = []
    seen_missing = set()
    for k, t in zip(keys, prepped):
        if k not in cached and k not in seen_missing:
            seen_missing.add(k)
            missing_keys.append(k)
            missing_texts.append(t)

    if missing_texts:
        if model_id not in _embedders:
            from fastembed import TextEmbedding
            _embedders[model_id] = TextEmbedding(model_id, threads=os.cpu_count() or 4)
        vecs = list(_embedders[model_id].embed(missing_texts, batch_size=32))
        for k, v in zip(missing_keys, vecs):
            cached[k] = np.asarray(v, dtype=np.float32)
        if cache_file:
            cache_file.parent.mkdir(parents=True, exist_ok=True)
            np.savez(cache_file, **cached)

    return np.vstack([cached[k] for k in keys]).astype(np.float32)


def jina_embed(texts: list[str], cache_dir: Path | None = None) -> np.ndarray:
    return text_embed(texts, model_key="jina", cache_dir=cache_dir)


def _train_booster(x: np.ndarray, y_raw: list[float], objective: str,
                   alpha: float | None = None, rounds: int = 350) -> xgboost.Booster:
    dmat = xgboost.DMatrix(x, label=np.log1p(np.maximum(y_raw, 0.0)))
    params = {
        "max_depth": 5,
        "eta": 0.03,
        "subsample": 0.8,
        "colsample_bytree": 0.5,
        "min_child_weight": 8,
        "objective": objective,
        "seed": 0,
    }
    if alpha is not None:
        params["quantile_alpha"] = alpha
    return xgboost.train(params, dmat, num_boost_round=rounds)


def _pred_booster(booster: xgboost.Booster, x: np.ndarray) -> np.ndarray:
    raw = booster.predict(xgboost.DMatrix(x))
    return np.maximum(np.expm1(raw), 0.0)


class LiteModel:
    def __init__(self, embed=None, embed_key: str = DEFAULT_EMBED):
        self.embed = embed
        self.embed_key = embed_key if embed is not None else "none"
        self.boosters: dict[str, xgboost.Booster] = {}

    def features(self, examples: list[Example]) -> np.ndarray:
        rows = np.array([[float(e.stats.get(k, 0.0)) for k in STAT_KEYS] for e in examples], dtype=np.float32)
        if self.embed is None:
            return rows
        return np.hstack([rows, self.embed([e.summary for e in examples])])

    def fit(self, examples: list[Example]) -> None:
        x = self.features(examples)
        y_tok = [e.target for e in examples]
        y_stp = [e.target_steps for e in examples]
        self.boosters = {
            "tok_mid": _train_booster(x, y_tok, "reg:absoluteerror"),
            "tok_low": _train_booster(x, y_tok, "reg:quantileerror", alpha=0.20, rounds=250),
            "tok_high": _train_booster(x, y_tok, "reg:quantileerror", alpha=0.80, rounds=250),
            "steps_mid": _train_booster(x, y_stp, "reg:absoluteerror"),
        }

    def predict_full(self, examples: list[Example]) -> list[dict]:
        x = self.features(examples)
        mid = _pred_booster(self.boosters["tok_mid"], x)
        low = _pred_booster(self.boosters["tok_low"], x) if "tok_low" in self.boosters else mid * 0.7
        high = _pred_booster(self.boosters["tok_high"], x) if "tok_high" in self.boosters else mid * 1.4
        steps = _pred_booster(self.boosters["steps_mid"], x) if "steps_mid" in self.boosters else np.zeros_like(mid)
        out = []
        for m, lo, hi, s in zip(mid, low, high, steps):
            lo_f = float(min(lo, m))
            hi_f = float(max(hi, m))
            out.append({
                "tokens": float(m),
                "low_tokens": lo_f,
                "high_tokens": hi_f,
                "steps": float(s),
            })
        return out

    def predict(self, examples: list[Example]) -> np.ndarray:
        return np.array([r["tokens"] for r in self.predict_full(examples)], dtype=np.float32)

    def save(self, path) -> None:
        payload = {
            "version": 2,
            "embed_key": self.embed_key,
            "stat_keys": list(STAT_KEYS),
            "boosters": {name: bytes(b.save_raw("json")).decode("utf-8") for name, b in self.boosters.items()},
        }
        Path(path).write_text(json.dumps(payload), encoding="utf-8")

    @classmethod
    def load(cls, path, embed=None):
        raw = json.loads(Path(path).read_text(encoding="utf-8"))
        embed_key = raw.get("embed_key", "jina") if isinstance(raw, dict) else "jina"
        if embed is None and embed_key != "none":
            embed = lambda texts: text_embed(texts, model_key=embed_key)
        model = cls(embed, embed_key=embed_key)
        if isinstance(raw, dict) and "boosters" in raw:
            for name, b_str in raw["boosters"].items():
                b = xgboost.Booster()
                b.load_model(bytearray(b_str.encode("utf-8")))
                model.boosters[name] = b
        else:
            b = xgboost.Booster()
            b.load_model(str(path))
            model.boosters["tok_mid"] = b
        return model
