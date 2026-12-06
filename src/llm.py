"""Prompts, vLLM inference and running a prompting strategy on a set of problems.

Gemma 3 has no separate system role, so instructions go into the user message.
The prompt text is intentionally in Ukrainian: the problems are in Ukrainian.
"""
from __future__ import annotations

import gc
import os
import time
from dataclasses import dataclass
from typing import Callable

import pandas as pd

from .answers import extract_answer, normalize_answer
from .config import RESULTS_DIR, SEED
from .evaluate import add_correctness, log_metrics, summarize

# ---------------------------------------------------------------- prompts

ANSWER_FORMAT_RULES = (
    "Вимоги до відповіді: лише число, без одиниць вимірювання і слів; "
    "десятковий дріб записуй через крапку (наприклад, 17.7); "
    "звичайний дріб записуй як a/b у нескоротному вигляді (наприклад, 9/10)."
)

COT_TEMPLATE = (
    "Розв'яжи математичну задачу для 5 класу. Міркуй крок за кроком і детально записуй кожне обчислення.\n"
    "У кінці напиши окремим рядком: «Відповідь: <число>».\n"
    f"{ANSWER_FORMAT_RULES}\n\n"
    "Задача: {problem}"
)


def build_cot(problem: str) -> list[dict]:
    """Baseline zero-shot chain-of-thought (as in the organizers' reference run)."""
    return [{"role": "user", "content": COT_TEMPLATE.format(problem=problem.strip())}]


# Strategy registry; zero-shot, few-shot, PoT etc. are added here in step 2.
STRATEGIES: dict[str, Callable[..., list[dict]]] = {
    "cot": build_cot,
}


def build_messages(strategy: str, problem: str, **kwargs) -> list[dict]:
    if strategy not in STRATEGIES:
        raise KeyError(f"Unknown strategy {strategy!r}. Available: {list(STRATEGIES)}")
    return STRATEGIES[strategy](problem, **kwargs)


# ---------------------------------------------------------------- vLLM

@dataclass
class Generation:
    texts: list[str]           # n completions for one prompt
    finish_reasons: list[str]  # "stop" or "length" (truncated by max_tokens)
    num_tokens: list[int]


def hf_login() -> None:
    """Logs in to Hugging Face with the token from .env (required for the gated Gemma model)."""
    token = os.getenv("HF_TOKEN")
    if token:
        from huggingface_hub import login

        login(token=token, add_to_git_credential=False)


def load_llm(
    model_id: str,
    *,
    dtype: str = "bfloat16",
    max_model_len: int = 4096,
    gpu_memory_utilization: float = 0.90,
    seed: int = SEED,
    text_only: bool = True,
    **kwargs,
):
    """Loads a model into vLLM. On an RTX 4090 we use bfloat16 (Gemma 3 can overflow in float16)."""
    from vllm import LLM

    hf_login()
    if text_only:
        # Gemma 3 is multimodal; disable images so that no memory is reserved for them.
        kwargs.setdefault("limit_mm_per_prompt", {"image": 0})
    return LLM(
        model=model_id,
        dtype=dtype,
        max_model_len=max_model_len,
        gpu_memory_utilization=gpu_memory_utilization,
        seed=seed,
        **kwargs,
    )


def generate(
    llm,
    conversations: list[list[dict]],
    *,
    temperature: float = 0.0,
    top_p: float = 1.0,
    max_tokens: int = 1024,
    n: int = 1,
    seed: int = SEED,
) -> list[Generation]:
    """Batched generation with the model's chat template. temperature=0 means greedy decoding."""
    from vllm import SamplingParams

    params = SamplingParams(temperature=temperature, top_p=top_p, max_tokens=max_tokens, n=n, seed=seed)
    outputs = llm.chat(conversations, sampling_params=params, use_tqdm=True)
    return [
        Generation(
            texts=[o.text for o in out.outputs],
            finish_reasons=[str(o.finish_reason) for o in out.outputs],
            num_tokens=[len(o.token_ids) for o in out.outputs],
        )
        for out in outputs
    ]


def with_model(model_id: str, fn: Callable, **load_kwargs):
    """Loads a model, runs fn(llm) and always frees the GPU afterwards.

    The only reference to llm lives inside this function, so the memory is actually released on exit
    and another model can be loaded right away. If memory is not released, restart the kernel.
    """
    llm = load_llm(model_id, **load_kwargs)
    try:
        return fn(llm)
    finally:
        try:
            llm.llm_engine.engine_core.shutdown()  # vLLM V1
        except Exception:
            pass
        del llm
        release_gpu()


def release_gpu() -> None:
    gc.collect()
    try:
        from vllm.distributed.parallel_state import destroy_distributed_environment, destroy_model_parallel

        destroy_model_parallel()
        destroy_distributed_environment()
    except Exception:
        pass
    try:
        import torch

        torch.cuda.empty_cache()
    except ImportError:
        pass


# ---------------------------------------------------------------- running a strategy

def run_prompting(
    llm,
    df: pd.DataFrame,
    *,
    model_key: str,
    strategy: str,
    split: str,
    temperature: float = 0.0,
    max_tokens: int = 1024,
    save: bool = True,
    **prompt_kwargs,
) -> pd.DataFrame:
    """Generates answers for df (columns id, problem, optionally answer, skill).

    Results are saved to results/prompting/{model_key}_{strategy}_{split}.csv;
    for a labeled set, metrics are appended to results/metrics.csv.
    """
    conversations = [build_messages(strategy, p, **prompt_kwargs) for p in df["problem"]]

    start = time.time()
    gens = generate(llm, conversations, temperature=temperature, max_tokens=max_tokens)
    seconds = time.time() - start

    out = pd.DataFrame({"id": df["id"].to_numpy()})
    if "skill" in df.columns:
        out["skill"] = df["skill"].to_numpy()
    out["raw_output"] = [g.texts[0] for g in gens]
    out["finish_reason"] = [g.finish_reasons[0] for g in gens]
    out["num_tokens"] = [g.num_tokens[0] for g in gens]
    out["pred"] = out["raw_output"].map(extract_answer)

    labeled = "answer" in df.columns
    if labeled:
        out["gold"] = df["answer"].map(normalize_answer).to_numpy()
        out = add_correctness(out)

    if save:
        path = RESULTS_DIR / "prompting" / f"{model_key}_{strategy}_{split}.csv"
        path.parent.mkdir(parents=True, exist_ok=True)
        out.to_csv(path, index=False)

    if labeled:
        log_metrics({
            "model": model_key,
            "strategy": strategy,
            "split": split,
            **summarize(out),
            "seconds": round(seconds, 1),
            "mean_tokens": round(float(out["num_tokens"].mean()), 1),
            "temperature": temperature,
            "max_tokens": max_tokens,
        })
    return out
