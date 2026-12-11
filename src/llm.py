"""Prompts, vLLM inference and running a prompting strategy on a set of problems.

Gemma 3 has no separate system role, so instructions go into the user message.
The prompt text is intentionally in Ukrainian: the problems are in Ukrainian.
"""
from __future__ import annotations

import gc
import json
import os
import time
from dataclasses import dataclass
from functools import partial
from typing import Callable

import pandas as pd

from .answers import execute_many, extract_answer, extract_code, normalize_answer
from .config import RESULTS_DIR, SEED
from .data import parse_json_list
from .evaluate import add_correctness, log_metrics, majority_vote, summarize

# ---------------------------------------------------------------- prompts

ANSWER_FORMAT_RULES = (
    "Вимоги до відповіді: лише число, без одиниць вимірювання і слів; "
    "десятковий дріб записуй через крапку (наприклад, 17.7); "
    "звичайний дріб записуй як a/b у нескоротному вигляді (наприклад, 9/10)."
)

ZERO_SHOT_INSTRUCTIONS = (
    "Розв'яжи математичну задачу для 5 класу. Не пиши розв'язання: напиши лише один рядок «Відповідь: <число>».\n"
    + ANSWER_FORMAT_RULES
)

COT_INSTRUCTIONS = (
    "Розв'яжи математичну задачу для 5 класу. Міркуй крок за кроком і детально записуй кожне обчислення.\n"
    "У кінці напиши окремим рядком: «Відповідь: <число>».\n"
    + ANSWER_FORMAT_RULES
)

POT_INSTRUCTIONS = (
    "Розв'яжи математичну задачу для 5 класу за допомогою програми на Python.\n"
    "Спершу коротко (1–3 речення) опиши план розв'язання, потім напиши один блок коду ```python``` "
    "з функцією solution(), яка повертає відповідь.\n"
    "Правила для коду:\n"
    "- усі обчислення виконуй у коді, нічого не рахуй подумки;\n"
    "- для звичайних дробів використовуй Fraction і повертай Fraction, якщо відповідь — звичайний дріб;\n"
    "- для десяткових дробів використовуй Decimal з рядка, наприклад Decimal(\"24.5\"), "
    "і повертай Decimal, якщо відповідь — десятковий дріб;\n"
    "- для округлення використовуй round_half_up(x, n), де n — кількість знаків після коми "
    "(n = -1 — до десятків, n = -2 — до сотень);\n"
    "- доступні модулі: math, fractions, decimal; нічого не друкуй і не читай із клавіатури;\n"
    "- повертай лише число, без одиниць вимірювання."
)

# Reference added by the *_ref strategies. Written after the error analysis in 03_error_analysis:
# unit relations (U-MASS), reading what is asked (F-REDUCE), school rounding (N-ROUND)
# and the answer format for dividing a whole number by 10/100/1000 (D-MUL10).
REFERENCE_UNITS = (
    "Довідка:\n"
    "- маса: 1 т = 10 ц = 1000 кг; 1 ц = 100 кг; 1 кг = 1000 г;\n"
    "- довжина: 1 км = 1000 м; 1 м = 10 дм = 100 см = 1000 мм; 1 дм = 10 см; 1 см = 10 мм;\n"
    "- час: 1 доба = 24 год; 1 год = 60 хв; 1 хв = 60 с;\n"
    "- площа: 1 м² = 100 дм² = 10 000 см²; 1 а = 100 м²; 1 га = 10 000 м²;\n"
    "- об'єм: 1 м³ = 1000 дм³; 1 дм³ = 1000 см³; 1 л = 1 дм³."
)
REFERENCE_RULES = (
    "Важливо:\n"
    "- уважно прочитай, що саме питають, і відповідай саме на це: якщо питають знаменник, чисельник, "
    "число, на яке скоротили дріб, або кількість, відповідь — одне число, а не дріб;\n"
    "- під час округлення цифру розряду збільшуємо на 1, якщо наступна цифра 5, 6, 7, 8 або 9."
)
REFERENCE_DIV_RULE = (
    "- якщо ціле число ділиш на 10, 100 або 1000, запиши відповідь нескоротним звичайним дробом "
    "(наприклад, 37 : 100 = 37/100, 250 : 1000 = 1/4); якщо ділиш десятковий дріб — десятковим дробом."
)
REFERENCE = f"{REFERENCE_UNITS}\n{REFERENCE_RULES}\n{REFERENCE_DIV_RULE}"
REFERENCE_NO_DIV = f"{REFERENCE_UNITS}\n{REFERENCE_RULES}"


# Hand-written demonstrations of the PoT format (own problems, not from the dataset):
# a decimal answer, a fraction answer and rounding of an integer.
POT_EXAMPLES = [
    (
        "Мама купила 3 кг яблук по 24,5 грн за кілограм і 2 кг груш по 31,8 грн за кілограм. "
        "Скільки гривень вона заплатила?",
        "План: знайдемо вартість яблук і груш окремо, а потім додамо їх.\n"
        "```python\nfrom decimal import Decimal\n\n\ndef solution():\n"
        "    apples = 3 * Decimal(\"24.5\")\n    pears = 2 * Decimal(\"31.8\")\n    return apples + pears\n```",
    ),
    (
        "Від стрічки відрізали спочатку 2/5 її довжини, а потім ще 1/4. Яку частину стрічки відрізали всього?",
        "План: додамо дві частини стрічки як звичайні дроби.\n"
        "```python\nfrom fractions import Fraction\n\n\ndef solution():\n"
        "    return Fraction(2, 5) + Fraction(1, 4)\n```",
    ),
    (
        "Округліть число 4 650 до тисяч.",
        "План: округлимо число до тисяч за шкільним правилом.\n"
        "```python\ndef solution():\n    return round_half_up(4650, -3)\n```",
    ),
]


def _user(content: str) -> dict:
    return {"role": "user", "content": content}


def _assistant(content: str) -> dict:
    return {"role": "assistant", "content": content}


def _problem(row: dict) -> str:
    return str(row["problem"]).strip()


def build_zero_shot(row: dict) -> list[dict]:
    """Answer only, no reasoning."""
    return [_user(f"{ZERO_SHOT_INSTRUCTIONS}\n\nЗадача: {_problem(row)}")]


def _with_reference(instructions: str, reference: str) -> str:
    return f"{instructions}\n{reference}" if reference else instructions


def build_cot(row: dict, reference: str = "") -> list[dict]:
    """Zero-shot chain-of-thought. Without reference it is the baseline (as in the organizers' reference run)."""
    return [_user(f"{_with_reference(COT_INSTRUCTIONS, reference)}\n\nЗадача: {_problem(row)}")]


class FewShotSelector:
    """Picks the k train problems most similar to the given one (TF-IDF over character n-grams).

    same_skill=True restricts the choice to problems of the same skill (test.csv has the skill column too).
    The pool must not contain validation problems.
    """

    def __init__(self, pool: pd.DataFrame, k: int = 4, same_skill: bool = False):
        from sklearn.feature_extraction.text import TfidfVectorizer

        self.pool = pool.reset_index(drop=True)
        self.k = k
        self.same_skill = same_skill and "skill" in self.pool.columns
        self.vectorizer = TfidfVectorizer(analyzer="char_wb", ngram_range=(3, 5), sublinear_tf=True)
        self.matrix = self.vectorizer.fit_transform(self.pool["problem"])

    def select(self, row: dict) -> list[dict]:
        sims = (self.matrix @ self.vectorizer.transform([_problem(row)]).T).toarray().ravel()
        if self.same_skill and row.get("skill") in set(self.pool["skill"]):
            sims[(self.pool["skill"] != row["skill"]).to_numpy()] = -1.0
        top = sims.argsort()[::-1][: self.k][::-1]  # the most similar example goes last, next to the question
        return self.pool.iloc[top].to_dict("records")


class SkillContext:
    """Per-skill information taken from train only: the topic title and the answer types seen for the skill.

    The answer types give a format hint ("the answer is a decimal") for skills where train shows a single type.
    """

    HINTS = {
        frozenset({"int"}): "Відповідь у задачах цієї теми — ціле число.",
        frozenset({"decimal"}): "Відповідь у задачах цієї теми — десятковий дріб: поверни Decimal.",
        frozenset({"decimal", "int"}): "Відповідь у задачах цієї теми — десятковий дріб або ціле число: рахуй з Decimal.",
        frozenset({"fraction"}): "Відповідь у задачах цієї теми — звичайний дріб: поверни Fraction.",
        frozenset({"fraction", "int"}): "Відповідь у задачах цієї теми — звичайний дріб або ціле число: рахуй з Fraction.",
    }

    def __init__(self, train: pd.DataFrame):
        from .answers import answer_kind

        self.titles = dict(zip(train["skill"], train.get("skill_title", train["skill"])))
        kinds = train.assign(kind=train["answer"].map(answer_kind)).groupby("skill")["kind"].agg(lambda k: frozenset(k.dropna()))
        self.kinds = kinds.to_dict()

    def topic(self, row: dict) -> str:
        title = row.get("skill_title") or self.titles.get(row.get("skill"))
        return f"Тема: {title}.\n" if title else ""

    def format_hint(self, row: dict) -> str:
        hint = self.HINTS.get(self.kinds.get(row.get("skill"), frozenset()))
        return f"{hint}\n" if hint else ""


def _demo_from_train(ex: dict) -> str:
    """train.csv has no written solutions: hint is a list of guiding hints and steps a list of intermediate results.
    The demonstration is built from both, followed by the canonical answer."""
    lines = [str(h).strip() for h in parse_json_list(ex.get("hint")) if str(h).strip()]
    steps = [str(x).strip() for x in parse_json_list(ex.get("steps")) if str(x).strip()]
    if steps:
        lines.append("Проміжні результати: " + "; ".join(steps) + ".")
    answer = normalize_answer(ex["answer"]) or ex["answer"]
    return "\n".join(lines + [f"Відповідь: {answer}"])


def build_few_shot_cot(row: dict, selector: FewShotSelector, context: SkillContext | None = None) -> list[dict]:
    """CoT with k similar solved train problems as previous chat turns.

    With a SkillContext the topic of the problem is added to the instructions (use with a same_skill selector).
    """
    topic = context.topic(row) if context else ""
    messages = []
    for i, ex in enumerate(selector.select(row)):
        prefix = f"{COT_INSTRUCTIONS}\n{topic}\n" if i == 0 else ""
        messages.append(_user(f"{prefix}Задача: {_problem(ex)}"))
        messages.append(_assistant(_demo_from_train(ex)))
    if not messages:
        return build_cot(row)
    messages.append(_user(f"Задача: {_problem(row)}"))
    return messages


def build_pot(row: dict, context: SkillContext | None = None, reference: str = "") -> list[dict]:
    """Program-of-Thought / tool use: the model writes solution(), we execute it.

    With a SkillContext the last turn also names the topic and the expected answer type.
    With a reference the instructions also include the reference block (units, rules).
    """
    messages = []
    for i, (ex_problem, ex_solution) in enumerate(POT_EXAMPLES):
        prefix = f"{_with_reference(POT_INSTRUCTIONS, reference)}\n\n" if i == 0 else ""
        messages.append(_user(f"{prefix}Задача: {ex_problem}"))
        messages.append(_assistant(ex_solution))
    extra = f"{context.topic(row)}{context.format_hint(row)}" if context else ""
    messages.append(_user(f"{extra}Задача: {_problem(row)}"))
    return messages


@dataclass(frozen=True)
class Strategy:
    build: Callable[..., list[dict]]
    mode: str        # "text": the answer is parsed from the text; "code": the answer comes from running the code
    max_tokens: int


# Skill-aware variants use the same builders with extra arguments (see 02_prompting):
#   few_shot_cot + FewShotSelector(same_skill=True) + context=SkillContext(train_part)  -> run name "skill_few_shot_cot"
#   pot + context=SkillContext(train_part)                                             -> run name "skill_pot"
STRATEGIES: dict[str, Strategy] = {
    "zero_shot": Strategy(build_zero_shot, "text", 64),
    "cot": Strategy(build_cot, "text", 1024),
    "few_shot_cot": Strategy(build_few_shot_cot, "text", 1024),
    "pot": Strategy(build_pot, "code", 1024),
    # CoT / PoT with the reference block (units, reading the question, rounding, division format)
    "cot_ref": Strategy(partial(build_cot, reference=REFERENCE), "text", 1024),
    "pot_ref": Strategy(partial(build_pot, reference=REFERENCE), "code", 1024),
}


def build_messages(strategy: str, row: dict, **kwargs) -> list[dict]:
    """Chat messages for one problem; row is a dict with problem and, if present, skill and skill_title."""
    if strategy not in STRATEGIES:
        raise KeyError(f"Unknown strategy {strategy!r}. Available: {list(STRATEGIES)}")
    return STRATEGIES[strategy].build(row, **kwargs)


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
    chat_template_kwargs: dict | None = None,
) -> list[Generation]:
    """Batched generation with the model's chat template. temperature=0 means greedy decoding.

    chat_template_kwargs go to the chat template, e.g. {"enable_thinking": False} for the Qwen3 teacher.
    """
    from vllm import SamplingParams

    params = SamplingParams(temperature=temperature, top_p=top_p, max_tokens=max_tokens, n=n, seed=seed)
    extra = {"chat_template_kwargs": chat_template_kwargs} if chat_template_kwargs else {}
    outputs = llm.chat(conversations, sampling_params=params, use_tqdm=True, **extra)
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

def answers_from_texts(texts: list[list[str]], mode: str) -> tuple[list[list], list[list]]:
    """Turns completions into answers. Returns (answers, errors), both shaped like texts."""
    if mode == "text":
        return [[extract_answer(t) for t in row] for row in texts], [[None] * len(row) for row in texts]
    flat = [extract_code(t) for row in texts for t in row]
    results = iter(execute_many(flat))
    answers, errors = [], []
    for row in texts:
        pairs = [next(results) for _ in row]
        answers.append([a for a, _ in pairs])
        errors.append([e for _, e in pairs])
    return answers, errors


def default_run_name(strategy: str, n_samples: int = 1, extra_samples: int = 0) -> str:
    if n_samples == 1 and not extra_samples:
        return strategy
    return f"{strategy}_sc{n_samples}" + (f"+{extra_samples}" if extra_samples else "")


def _finalize(out: pd.DataFrame, df: pd.DataFrame, samples: list[list], *, model_key: str, run_name: str,
              split: str, save: bool, log: dict) -> pd.DataFrame:
    """Adds votes and correctness, saves the run and logs metrics (for labeled data)."""
    votes = [majority_vote(s) for s in samples]
    out["samples"] = [json.dumps(s, ensure_ascii=False) for s in samples]
    out["n_used"] = [len(s) for s in samples]
    out["pred"] = [v[0] for v in votes]
    out["agreement"] = [round(v[1], 3) for v in votes]

    labeled = "answer" in df.columns
    if labeled:
        out["gold"] = df["answer"].map(normalize_answer).to_numpy()
        out = add_correctness(out)
    if save:
        path = RESULTS_DIR / "prompting" / f"{model_key}_{run_name}_{split}.csv"
        path.parent.mkdir(parents=True, exist_ok=True)
        out.to_csv(path, index=False)
    if labeled:
        log_metrics({"model": model_key, "run": run_name, "split": split, **summarize(out),
                     "mean_samples": round(float(out["n_used"].mean()), 2), **log})
    return out


def run_prompting(
    llm,
    df: pd.DataFrame,
    *,
    model_key: str,
    strategy: str,
    split: str,
    n_samples: int = 1,
    extra_samples: int = 0,
    temperature: float | None = None,
    max_tokens: int | None = None,
    run_name: str | None = None,
    save: bool = True,
    **prompt_kwargs,
) -> pd.DataFrame:
    """Generates answers for df (columns id, problem, optionally answer, skill).

    n_samples = 1 with temperature 0 is greedy decoding. n_samples > 1 is self-consistency (majority vote).
    extra_samples > 0 makes it adaptive: problems whose first n_samples answers are not unanimous get
    extra_samples more samples before voting.

    Results are saved to results/prompting/{model_key}_{run_name}_{split}.csv;
    for a labeled set, metrics are appended to results/metrics.csv.
    """
    spec = STRATEGIES[strategy]
    max_tokens = max_tokens or spec.max_tokens
    if temperature is None:
        temperature = 0.0 if n_samples == 1 else 0.7
    run_name = run_name or default_run_name(strategy, n_samples, extra_samples)
    conversations = [build_messages(strategy, row, **prompt_kwargs) for row in df.to_dict("records")]

    start = time.time()
    gens = generate(llm, conversations, temperature=temperature, max_tokens=max_tokens, n=n_samples)
    samples, errors = answers_from_texts([g.texts for g in gens], spec.mode)
    tokens = [sum(g.num_tokens) for g in gens]

    if extra_samples:
        unsure = [i for i, s in enumerate(samples) if s[0] is None or len(set(s)) > 1]
        if unsure:
            extra = generate(llm, [conversations[i] for i in unsure], temperature=temperature or 0.7,
                             max_tokens=max_tokens, n=extra_samples, seed=SEED + 1)
            extra_answers, extra_errors = answers_from_texts([g.texts for g in extra], spec.mode)
            for j, i in enumerate(unsure):
                samples[i] += extra_answers[j]
                errors[i] += extra_errors[j]
                tokens[i] += sum(extra[j].num_tokens)
    seconds = time.time() - start

    out = pd.DataFrame({"id": df["id"].to_numpy()})
    if "skill" in df.columns:
        out["skill"] = df["skill"].to_numpy()
    out["raw_output"] = [g.texts[0] for g in gens]
    out["finish_reason"] = [g.finish_reasons[0] for g in gens]
    out["num_tokens"] = tokens
    if spec.mode == "code":
        out["exec_error"] = [e[0] for e in errors]

    log = {
        "strategy": strategy,
        "n_samples": n_samples,
        "extra_samples": extra_samples,
        "temperature": temperature,
        "max_tokens": max_tokens,
        "seconds": round(seconds, 1),
        "mean_tokens": round(float(out["num_tokens"].mean()), 1),
    }
    if spec.mode == "code":
        flat_errors = [e for row in errors for e in row]
        log["exec_fail_rate"] = round(sum(e is not None for e in flat_errors) / len(flat_errors), 4)
    return _finalize(out, df, samples, model_key=model_key, run_name=run_name, split=split, save=save, log=log)


def combine_runs(runs: list[pd.DataFrame], df: pd.DataFrame, *, model_key: str, run_name: str, split: str,
                 save: bool = True) -> pd.DataFrame:
    """Majority vote over the samples of several runs of the same model (e.g. CoT and PoT samples)."""
    by_id = [r.set_index("id")["samples"].map(json.loads) for r in runs]
    samples = [sum((s[i] for s in by_id), []) for i in df["id"]]
    out = pd.DataFrame({"id": df["id"].to_numpy()})
    if "skill" in df.columns:
        out["skill"] = df["skill"].to_numpy()
    return _finalize(out, df, samples, model_key=model_key, run_name=run_name, split=split, save=save,
                     log={"strategy": "combined"})
