#!/usr/bin/env python3
"""Nsight Compute target: exactly one vLLM engine step, profiled in-process.

Replaces the HuggingFace-based dense/profile_ncu_target.py for the PPAM
roofline, so the profiled kernels are the ones vLLM runs during the energy
measurements.

vLLM 0.17 normally runs EngineCore in a subprocess, which a profiler window
opened here cannot reach.  VLLM_ENABLE_V1_MULTIPROCESSING=0 keeps the engine,
and at TP=1 the worker, in this process, so torch.cuda.profiler.start/stop
around engine.step() scopes `ncu --profile-from-start off` to one step.

Engine arguments follow dense/profile_decode.py, the paper's energy harness:
eager execution, trust_remote_code, language_model_only for Qwen3.5.  Nothing
here touches clocks or the power limit.  flash_attn_version=3 pins
FlashAttention-3 wherever vLLM's backend uses FlashAttention.

  prefill : one step that prefills BS prompts of SEQ_LEN tokens
  decode  : one decode step at a context of SEQ_LEN tokens (prompt of
            SEQ_LEN tokens, two unprofiled steps, then the profiled step)
"""
import os

os.environ["VLLM_ENABLE_V1_MULTIPROCESSING"] = "0"

import argparse
import random
import sys

sys.path.insert(0, "/hnvme/workspace/ihpc125h-model/dense")
import patch_qwen35  # noqa: F401  (same rope-validation fix as the energy harness)

import torch
from vllm import LLM, SamplingParams
from vllm.inputs import TokensPrompt


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True)
    ap.add_argument("--phase", choices=["prefill", "decode"], required=True)
    ap.add_argument("--seq-len", type=int, required=True)
    ap.add_argument("--batch-size", type=int, default=1)
    ap.add_argument("--no-fa3", action="store_true",
                    help="leave the FlashAttention version to vLLM's default")
    a = ap.parse_args()

    is_vlm = "qwen3.5" in a.model.lower() or "qwen3_5" in a.model.lower()
    kw = dict(
        model=a.model,
        enforce_eager=True,
        trust_remote_code=True,
        max_model_len=a.seq_len + 64,
        # Low enough that NCU's kernel replay does not save/restore a huge
        # KV pool; the models need < 10 GB.
        gpu_memory_utilization=0.35,
        # The whole prompt must land in a single step.
        max_num_batched_tokens=max(8192, a.seq_len * a.batch_size + 64),
        enable_prefix_caching=False,
        seed=0,
    )
    if is_vlm:
        kw["language_model_only"] = True
    if not a.no_fa3:
        kw["attention_config"] = {"flash_attn_version": 3}
    llm = LLM(**kw)
    eng = llm.llm_engine

    vocab = len(llm.get_tokenizer())
    rng = random.Random(0)

    def prompts():
        return [TokensPrompt(prompt_token_ids=[rng.randrange(1000, vocab - 1000)
                                               for _ in range(a.seq_len)])
                for _ in range(a.batch_size)]

    sp = SamplingParams(max_tokens=4, temperature=0.0, ignore_eos=True)

    # Warm-up with the same shapes, unprofiled.
    llm.generate(prompts(), sp, use_tqdm=False)

    for i, p in enumerate(prompts()):
        eng.add_request(f"req{i}", p, sp)
    unprofiled = 0 if a.phase == "prefill" else 2
    for _ in range(unprofiled):
        eng.step()

    torch.cuda.synchronize()
    torch.cuda.profiler.start()
    eng.step()
    torch.cuda.synchronize()
    torch.cuda.profiler.stop()

    while eng.has_unfinished_requests():
        eng.step()
    print(f"PROFILED_STEP_DONE phase={a.phase} seq={a.seq_len} bs={a.batch_size}",
          flush=True)


if __name__ == "__main__":
    main()
