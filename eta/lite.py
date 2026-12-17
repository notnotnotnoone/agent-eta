"""Lite mode: stats (and optionally a text embedding) fed to XGBoost."""
import numpy as np
import xgboost

from eta.examples import Example

STAT_KEYS = ("elapsed_s", "steps", "errors", "context_tokens")
EMBED_MODEL = "jinaai/jina-embeddings-v2-small-en"
_embedder = None


def jina_embed(texts: list[str]) -> np.ndarray:
    global _embedder
    if _embedder is None:
        from fastembed import TextEmbedding
        _embedder = TextEmbedding(EMBED_MODEL)
    return np.array(list(_embedder.embed(texts, batch_size=8)))


class LiteModel:
    def __init__(self, embed=None):
        self.embed = embed
        self.booster = None

    def features(self, examples: list[Example]) -> np.ndarray:
        rows = np.array([[e.stats[k] for k in STAT_KEYS] for e in examples], dtype=np.float32)
        if self.embed is None:
            return rows
        return np.hstack([rows, self.embed([e.summary for e in examples])])

    def fit(self, examples: list[Example]) -> None:
        data = xgboost.DMatrix(self.features(examples), label=np.log1p([e.target for e in examples]))
        params = {"max_depth": 4, "eta": 0.03, "subsample": 0.8, "colsample_bytree": 0.5,
                  "min_child_weight": 10, "objective": "reg:absoluteerror", "seed": 0}
        self.booster = xgboost.train(params, data, num_boost_round=300)

    def predict(self, examples: list[Example]) -> np.ndarray:
        raw = self.booster.predict(xgboost.DMatrix(self.features(examples)))
        return np.maximum(np.expm1(raw), 0)

    def save(self, path) -> None:
        self.booster.save_model(str(path))

    @classmethod
    def load(cls, path, embed=None):
        model = cls(embed)
        model.booster = xgboost.Booster()
        model.booster.load_model(str(path))
        return model
