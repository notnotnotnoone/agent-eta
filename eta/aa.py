"""Offline Artificial Analysis model metadata for model-agnostic ETA estimation.

Maps model identifiers across Claude, OpenAI/Codex, Gemini, DeepSeek, Kimi, GLM,
Qwen, Grok, MiniMax, and MiMo to continuous capability, verbosity, price, and
throughput priors so unseen future models generalize from their benchmark profile.
"""
from dataclasses import dataclass


@dataclass(frozen=True)
class ModelProfile:
    family: str
    aa_intel: float
    aa_coding: float
    aa_tok_per_task: float  # typical reasoning + output verbosity index (relative k-tokens/task)
    aa_output_price: float  # USD per 1M output tokens
    tok_per_s_prior: float  # conservative effective output tok/s prior


# Representative 2025-2026 Artificial Analysis benchmark priors + fallback family profiles.
# Exact versions normalize to the longest matching prefix below.
_PROFILES: list[tuple[str, ModelProfile]] = [
    # Anthropic Claude family
    ("claude-fable-5.2", ModelProfile("claude", 65.0, 64.0, 6.2, 25.0, 48.0)),
    ("claude-fable-5", ModelProfile("claude", 61.0, 60.0, 5.5, 20.0, 52.0)),
    ("claude-opus-5.5", ModelProfile("claude", 63.0, 62.0, 5.8, 25.0, 44.0)),
    ("claude-opus-5", ModelProfile("claude", 60.0, 59.0, 5.2, 20.0, 46.0)),
    ("claude-opus-4-8", ModelProfile("claude", 56.0, 55.0, 4.8, 15.0, 48.0)),
    ("claude-opus-4-7", ModelProfile("claude", 54.0, 53.0, 4.5, 15.0, 48.0)),
    ("claude-opus-4-6", ModelProfile("claude", 52.0, 51.0, 4.2, 15.0, 50.0)),
    ("claude-opus-4-5", ModelProfile("claude", 49.0, 48.0, 4.0, 15.0, 52.0)),
    ("claude-sonnet-5", ModelProfile("claude", 55.0, 54.0, 3.8, 15.0, 72.0)),
    ("claude-sonnet-4-6", ModelProfile("claude", 48.0, 47.0, 3.4, 15.0, 75.0)),
    ("claude-sonnet-4-5", ModelProfile("claude", 45.0, 44.0, 3.2, 15.0, 75.0)),
    ("claude-haiku-4-5", ModelProfile("claude", 36.0, 34.0, 2.0, 5.0, 130.0)),
    # OpenAI / Codex family
    ("gpt-6.3", ModelProfile("openai", 66.0, 65.0, 6.5, 30.0, 55.0)),
    ("gpt-6.2", ModelProfile("openai", 64.0, 63.0, 6.0, 25.0, 58.0)),
    ("gpt-6.1", ModelProfile("openai", 61.0, 60.0, 5.4, 20.0, 60.0)),
    ("gpt-6", ModelProfile("openai", 59.0, 58.0, 5.0, 20.0, 62.0)),
    ("gpt-5.6", ModelProfile("openai", 57.0, 56.0, 4.8, 15.0, 65.0)),
    ("gpt-5.5", ModelProfile("openai", 55.0, 54.0, 4.5, 14.0, 68.0)),
    ("gpt-5.3-codex", ModelProfile("openai", 52.0, 53.0, 4.2, 12.0, 78.0)),
    ("gpt-5.2", ModelProfile("openai", 50.0, 49.0, 4.0, 12.0, 75.0)),
    ("gpt-4.1", ModelProfile("openai", 40.0, 39.0, 2.6, 8.0, 95.0)),
    # Google Gemini family
    ("gemini-4-neon", ModelProfile("gemini", 62.0, 61.0, 5.0, 12.0, 85.0)),
    ("gemini-4-hydrogen", ModelProfile("gemini", 63.0, 62.0, 5.4, 15.0, 75.0)),
    ("gemini-4-carbon", ModelProfile("gemini", 58.0, 57.0, 4.2, 8.0, 110.0)),
    ("gemini-4-argon", ModelProfile("gemini", 52.0, 50.0, 3.4, 4.0, 135.0)),
    ("gemini-3.5-flash", ModelProfile("gemini", 47.0, 46.0, 2.8, 2.5, 160.0)),
    ("gemini-3.1-pro", ModelProfile("gemini", 54.0, 53.0, 4.4, 10.0, 80.0)),
    ("gemini-3-pro", ModelProfile("gemini", 50.0, 49.0, 4.0, 10.0, 82.0)),
    ("gemini-3-flash", ModelProfile("gemini", 42.0, 40.0, 2.4, 1.5, 165.0)),
    # Open-weight & other 2026 coding models
    ("deepseek-v4-pro", ModelProfile("deepseek", 56.0, 56.0, 5.2, 2.2, 70.0)),
    ("deepseek-v4-flash", ModelProfile("deepseek", 44.0, 44.0, 3.0, 0.6, 130.0)),
    ("deepseek-v3.2", ModelProfile("deepseek", 48.0, 48.0, 3.6, 1.1, 85.0)),
    ("kimi-k3", ModelProfile("kimi", 57.0, 56.0, 4.8, 3.0, 75.0)),
    ("kimi-k2.7", ModelProfile("kimi", 52.0, 52.0, 4.2, 2.5, 80.0)),
    ("kimi-k2.6", ModelProfile("kimi", 49.0, 49.0, 3.8, 2.2, 82.0)),
    ("kimi-k2.5", ModelProfile("kimi", 46.0, 46.0, 3.5, 2.0, 85.0)),
    ("glm-5.3", ModelProfile("glm", 53.0, 53.0, 4.0, 2.0, 85.0)),
    ("glm-5.2", ModelProfile("glm", 50.0, 50.0, 3.8, 1.8, 85.0)),
    ("qwen3.8-max", ModelProfile("qwen", 55.0, 54.0, 4.4, 2.5, 80.0)),
    ("grok-4.6", ModelProfile("grok", 56.0, 55.0, 4.5, 15.0, 75.0)),
    ("grok-4.5", ModelProfile("grok", 52.0, 51.0, 4.2, 12.0, 78.0)),
    ("minimax-m3", ModelProfile("minimax", 48.0, 47.0, 3.4, 1.5, 95.0)),
    ("mimo-v2.5", ModelProfile("mimo", 43.0, 42.0, 3.0, 1.0, 110.0)),
]

_FAMILY_DEFAULTS: dict[str, ModelProfile] = {
    "opus": ModelProfile("claude", 56.0, 55.0, 4.8, 18.0, 48.0),
    "fable": ModelProfile("claude", 62.0, 61.0, 5.6, 22.0, 50.0),
    "sonnet": ModelProfile("claude", 49.0, 48.0, 3.5, 15.0, 74.0),
    "haiku": ModelProfile("claude", 36.0, 34.0, 2.0, 5.0, 130.0),
    "codex": ModelProfile("openai", 54.0, 55.0, 4.4, 15.0, 72.0),
    "gpt": ModelProfile("openai", 54.0, 53.0, 4.4, 15.0, 70.0),
    "gemini": ModelProfile("gemini", 52.0, 51.0, 3.8, 6.0, 105.0),
    "deepseek": ModelProfile("deepseek", 50.0, 50.0, 4.0, 1.5, 85.0),
    "kimi": ModelProfile("kimi", 51.0, 50.0, 4.0, 2.4, 80.0),
    "glm": ModelProfile("glm", 50.0, 50.0, 3.8, 1.8, 85.0),
    "qwen": ModelProfile("qwen", 50.0, 49.0, 3.8, 2.0, 85.0),
    "grok": ModelProfile("grok", 53.0, 52.0, 4.2, 12.0, 78.0),
}

DEFAULT_PROFILE = ModelProfile("unknown", 50.0, 49.0, 3.8, 10.0, 70.0)


def normalize_model_id(model: str) -> str:
    raw = (model or "").strip().lower()
    if "/" in raw:
        raw = raw.split("/")[-1]
    if "@" in raw:
        raw = raw.split("@")[0]
    return raw.replace("_", "-")


def get_profile(model: str) -> ModelProfile:
    norm = normalize_model_id(model)
    norm_dots = norm.replace("-", ".")
    if not norm or norm in ("<synthetic>", "unknown", "auto-fastest"):
        return DEFAULT_PROFILE
    for prefix, profile in _PROFILES:
        if prefix in norm or prefix.replace("-", ".") in norm_dots:
            return profile
    for key, profile in _FAMILY_DEFAULTS.items():
        if key in norm:
            return profile
    return DEFAULT_PROFILE


def aa_stats(model: str) -> dict[str, float]:
    p = get_profile(model)
    return {
        "aa_intel": p.aa_intel,
        "aa_coding": p.aa_coding,
        "aa_tok_per_task": p.aa_tok_per_task,
        "aa_output_price": p.aa_output_price,
    }


def estimate_cost_usd(remaining_tokens: float, model: str) -> float:
    p = get_profile(model)
    return round(max(0.0, remaining_tokens) * p.aa_output_price / 1_000_000, 4)


def speed_comparison(model: str, remaining_tokens: float) -> str | None:
    """Short factual comparison against a fast model tier when running a heavy model."""
    p = get_profile(model)
    if p.tok_per_s_prior >= 110.0 or remaining_tokens < 200:
        return None
    fast_ref = 130.0  # Haiku/Flash class effective tok/s
    ratio = fast_ref / max(p.tok_per_s_prior, 1.0)
    if ratio < 1.3:
        return None
    return f"~{ratio:.1f}x faster on fast-tier"
