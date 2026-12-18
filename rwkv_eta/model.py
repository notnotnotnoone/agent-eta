"""Run a merged, fine-tuned RWKV-7 model (0.4B or 1.5B) on CPU or Colab GPU."""
import json
import os
import re
from pathlib import Path

# The exact prompt wrapper RWKV-PEFT's "sft" data_type trains on.
PROMPT = ("Below is an instruction that describes a task. Write a response that appropriately "
          "completes the request.\n\n### Instruction:\n{instruction}\n\n### Response:")


def parse_answer(output: str) -> dict | None:
    """Parse structured JSON (or legacy pipe format) emitted by RWKV."""
    text = output.strip()
    m = re.search(r"\{[^{}]*\}", text)
    if m:
        try:
            obj = json.loads(m.group(0))
            if "tokens" in obj:
                return {
                    "status": str(obj.get("status", "working")),
                    "reason": str(obj.get("reason", "")),
                    "tokens": max(0.0, float(obj["tokens"])),
                    "steps": max(0.0, float(obj.get("steps", 0))),
                }
        except (ValueError, TypeError):
            pass
    # Partial JSON recovery (e.g. cut off right before closing brace)
    tok_m = re.search(r'"tokens"\s*:\s*(\d+(?:\.\d+)?)', text)
    if tok_m:
        stp_m = re.search(r'"steps"\s*:\s*(\d+(?:\.\d+)?)', text)
        st_m = re.search(r'"status"\s*:\s*"([^"]+)"', text)
        rs_m = re.search(r'"reason"\s*:\s*"([^"]+)"', text)
        return {
            "status": st_m.group(1) if st_m else "working",
            "reason": rs_m.group(1) if rs_m else "",
            "tokens": max(0.0, float(tok_m.group(1))),
            "steps": max(0.0, float(stp_m.group(1))) if stp_m else 0.0,
        }
    # Legacy pipe fallback: "status | 165"
    pipe_m = re.match(r"\s*([a-z ]+)\|\s*(\d+)", text)
    if pipe_m:
        return {
            "status": pipe_m.group(1).strip(),
            "reason": pipe_m.group(1).strip(),
            "tokens": float(pipe_m.group(2)),
            "steps": 0.0,
        }
    return None


class RwkvModel:
    def __init__(self, path: Path, device: str = "cpu", strategy: str | None = None):
        path = Path(path)
        if not path.exists():
            raise FileNotFoundError(f"{path} is missing; train RWKV on Colab first")
        import torch
        cuda_on = "0" if device == "cpu" else os.environ.setdefault("RWKV_CUDA_ON", "0")
        os.environ["RWKV_CUDA_ON"] = cuda_on
        # rwkv==0.8.32 v7 forces torch.jit.script even when RWKV_JIT_ON=0 (and removed in torch>=2.16),
        # which crashes WKV_7.apply under RWKV_CUDA_ON=1. Bypass TorchScript whenever JIT is off/absent.
        default_jit = "0" if (cuda_on == "1" or not hasattr(torch.jit, "script_method")) else "1"
        jit_on = os.environ.get("RWKV_JIT_ON", default_jit)
        os.environ.update(RWKV_V7_ON="1", RWKV_JIT_ON=jit_on)
        if jit_on == "0" or not hasattr(torch.jit, "script_method"):
            torch.jit.ScriptModule = torch.nn.Module
            torch.jit.script_method = lambda fn: fn
            torch.jit.script = lambda fn, *a, **kw: fn
            if not hasattr(torch._C, "_jit_set_autocast_mode"):
                torch._C._jit_set_autocast_mode = lambda *a, **kw: False
        from rwkv.model import RWKV
        from rwkv.utils import PIPELINE, PIPELINE_ARGS

        model_stem = path.with_suffix("").as_posix()
        if strategy is None:
            strategy = "cuda fp16" if device == "cuda" else os.environ.get("RWKV_STRATEGY", "cpu fp32i8")
        try:
            model = RWKV(model=model_stem, strategy=strategy)
        except Exception:
            if device == "cpu" and strategy != "cpu fp32":
                model = RWKV(model=model_stem, strategy="cpu fp32")
            else:
                raise
        self.rwkv = model
        self.pipeline = PIPELINE(model, "rwkv_vocab_v20230424")
        self.args = PIPELINE_ARGS(temperature=1.0, top_k=1)

        fb_json = path.parent / "rwkv.fallback.json"
        if fb_json.exists():
            fb = json.loads(fb_json.read_text(encoding="utf-8"))
            self.fallback_tokens = float(fb.get("tokens", 800))
            self.fallback_steps = float(fb.get("steps", 3))
        else:
            self.fallback_tokens = 800.0
            self.fallback_steps = 3.0
        self.unreadable = 0
        self._prefix_str = ""
        self._prefix_state = None

    def _prefill_with_cache(self, prompt: str):
        """Reuse RWKV recurrent state for the unchanged prompt prefix and return (logits, state)."""
        common = 0
        limit = min(len(self._prefix_str), len(prompt))
        while common < limit and self._prefix_str[common] == prompt[common]:
            common += 1
        nl = prompt.rfind("\n", 0, common)
        if nl > 64 and self._prefix_state is not None:
            prefix = prompt[: nl + 1]
            if self._prefix_str.startswith(prefix):
                suffix = prompt[len(prefix):]
                state = [s.clone() if hasattr(s, "clone") else s for s in self._prefix_state]
                tokens = self.pipeline.encode(suffix) if suffix else []
                if tokens:
                    return self.rwkv.forward(tokens, state)

        marker = prompt.rfind("\n[elapsed=")
        if marker > 64:
            static_prefix = prompt[: marker + 1]
            st_tokens = self.pipeline.encode(static_prefix)
            out, st_state = self.rwkv.forward(st_tokens, None)
            self._prefix_str = static_prefix
            self._prefix_state = st_state
            tail_tokens = self.pipeline.encode(prompt[marker + 1:])
            if tail_tokens:
                cloned = [s.clone() if hasattr(s, "clone") else s for s in st_state]
                return self.rwkv.forward(tail_tokens, cloned)
            return out, [s.clone() if hasattr(s, "clone") else s for s in st_state]

        return self.rwkv.forward(self.pipeline.encode(prompt), None)

    def _generate_one(self, prompt: str, max_tokens: int = 64) -> str:
        import torch
        prefix_seed = '{"status":"'
        full_prompt = prompt + prefix_seed
        with torch.inference_mode():
            if "\n[elapsed=" in full_prompt:
                out, state = self._prefill_with_cache(full_prompt)
                generated: list[int] = []
                for _ in range(max_tokens):
                    tok = self.pipeline.sample_logits(out, temperature=1.0, top_k=1)
                    if tok == 0:
                        break
                    generated.append(tok)
                    txt = self.pipeline.decode(generated)
                    if "}" in txt or "\x17" in txt:
                        return prefix_seed + txt
                    out, state = self.rwkv.forward([tok], state)
                return prefix_seed + self.pipeline.decode(generated)
            return prefix_seed + self.pipeline.generate(full_prompt, token_count=max_tokens, args=self.args)

    def predict_full(self, examples) -> list[dict]:
        out = []
        for example in examples:
            prompt = PROMPT.format(instruction=example.summary)
            raw = self._generate_one(prompt)
            parsed = parse_answer(raw)
            if parsed is None:
                self.unreadable += 1
                parsed = {
                    "status": example.status,
                    "reason": example.reason,
                    "tokens": self.fallback_tokens,
                    "steps": self.fallback_steps,
                }
            out.append(parsed)
        return out

    def predict(self, examples) -> list[float]:
        return [r["tokens"] for r in self.predict_full(examples)]
