"""Run a merged, fine-tuned RWKV-7 file on the CPU.

Needs: pip install rwkv torch
"""
import os
import re
from pathlib import Path

# The template RWKV-PEFT's "sft" data type trains on. It must match exactly.
PROMPT = ("Below is an instruction that describes a task. Write a response that appropriately "
          "completes the request.\n\n### Instruction:\n{instruction}\n\n### Response:")


def parse_answer(output: str) -> float | None:
    match = re.match(r"\s*[a-z ]+\|\s*(\d+)", output)
    return float(match.group(1)) if match else None


class RwkvModel:
    def __init__(self, path: Path):
        path = Path(path)
        if not path.exists():
            raise FileNotFoundError(f"{path} is missing; the RWKV model has not been trained yet")
        os.environ.update(RWKV_V7_ON="1", RWKV_JIT_ON="1", RWKV_CUDA_ON="0")
        from rwkv.model import RWKV
        from rwkv.utils import PIPELINE, PIPELINE_ARGS

        self.pipeline = PIPELINE(RWKV(model=path.as_posix(), strategy="cpu fp32"), "rwkv_vocab_v20230424")
        self.args = PIPELINE_ARGS(temperature=1.0, top_k=1)
        fallback = path.with_suffix(".fallback")
        self.fallback = float(fallback.read_text()) if fallback.exists() else 60.0
        self.unreadable = 0

    def predict(self, examples) -> list[float]:
        out = []
        for example in examples:
            text = self.pipeline.generate(PROMPT.format(instruction=example.summary),
                                          token_count=16, args=self.args)
            seconds = parse_answer(text)
            if seconds is None:
                self.unreadable += 1
                seconds = self.fallback
            out.append(seconds)
        return out
