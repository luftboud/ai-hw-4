"""Fine-tuning: synthetic problems, distillation from a Qwen3 teacher, LoRA SFT and publishing.

The synthetic generators only label *training* data (new variants of train problems).
They are never applied to test problems: test answers always come from Gemma / MamayLM.
"""
from __future__ import annotations

import dataclasses
import json
import math
import random
import re
from dataclasses import dataclass, field
from decimal import ROUND_HALF_UP, Decimal
from fractions import Fraction
from pathlib import Path
from typing import Callable

import pandas as pd

from .answers import answer_kind, format_decimal, format_fraction, normalize_answer
from .config import DATA_DIR, ROOT, SEED
from .data import parse_json_list
from .llm import STRATEGIES, answers_from_texts, build_messages, generate, hf_login, release_gpu

# FP8 weights (~9 GB): the bf16 Qwen3-8B (~16 GB) does not fit on a 16 GB GPU next to the KV cache.
TEACHER_MODEL = "Qwen/Qwen3-8B-FP8"
SFT_DIR = DATA_DIR / "sft"
MODELS_DIR = ROOT / "models"


# ---------------------------------------------------------------- labelling functions for synthetic data
# Each one reads a problem statement of a known template and returns the canonical answer,
# or None if the template is not recognized. They are checked against the gold answers of train
# (check_labellers), and only train problems they label correctly are used as templates.

_NUM = r"\d+(?:[.,]\d+)?"


def _frac_value(token: str) -> Fraction:
    return Fraction(Decimal(token.replace(" ", "").replace(",", ".")))


_MASS_UNITS = {"т": 1_000_000, "ц": 100_000, "кг": 1000, "г": 1}
_MASS_WORDS = [(r"тонн", "т"), (r"центнер", "ц"), (r"кілограм", "кг"), (r"(?<!кіло)грам", "г")]


def label_mass(text: str) -> str | None:
    """U-MASS: "Запиши в центнерах: 16 т 3 ц." -> 163, "Переведи 50 ц у тонни." -> 5."""
    low = text.lower()
    if re.search(r"[+−×·<>]|більш|менш|порівня|разів", low):  # comparisons and arithmetic are other templates
        return None
    quantities = re.findall(rf"({_NUM})\s*(т|ц|кг|г)(?![а-яіїєґ'])", low)
    targets = {unit for pattern, unit in _MASS_WORDS if re.search(pattern, low)}
    if not quantities or len(targets) != 1:
        return None
    target = targets.pop()
    if len(quantities) == 2:  # "16 т 3 ц": the second unit is smaller and its amount fits into one bigger unit
        (_, big), (small_amount, small) = quantities
        if _MASS_UNITS[small] >= _MASS_UNITS[big] or _frac_value(small_amount) >= _MASS_UNITS[big] // _MASS_UNITS[small]:
            return None
    elif len(quantities) > 2:
        return None
    grams = sum(_frac_value(q) * _MASS_UNITS[u] for q, u in quantities)
    value = grams / _MASS_UNITS[target]
    if value.denominator != 1 and 10 ** 6 % value.denominator:
        return None
    return format_fraction(value) if value.denominator == 1 else format_decimal(Decimal(value.numerator) / value.denominator)


def label_reduce(text: str) -> str | None:
    """F-REDUCE: the greatest number to reduce by, the numerator/denominator after reducing, or the reduced fraction."""
    fractions = re.findall(r"(\d+)\s*/\s*(\d+)", text)
    if len(fractions) != 1:
        return None
    a, b = map(int, fractions[0])
    if b == 0 or math.gcd(a, b) == 1:
        return None
    g, low = math.gcd(a, b), text.lower()
    if "найбільш" in low and "число" in low:
        return str(g)
    if "знаменник" in low:
        return str(b // g)
    if "чисельник" in low:
        return str(a // g)
    if "скорот" in low:
        return format_fraction(Fraction(a, b))
    return None


_PLACES = [
    ("сотень тисяч", Decimal(100_000)), ("десятків тисяч", Decimal(10_000)), ("мільйонів", Decimal(1_000_000)),
    ("тисячних", Decimal("0.001")), ("сотих", Decimal("0.01")), ("десятих", Decimal("0.1")),
    ("тисяч", Decimal(1000)), ("сотень", Decimal(100)), ("десятків", Decimal(10)), ("одиниць", Decimal(1)),
]


def label_round(text: str) -> str | None:
    """N-ROUND: school rounding (half up) of a single number to the named place."""
    low = text.lower()
    place = re.search(r"до\s+(" + "|".join(name for name, _ in _PLACES) + ")", low)
    numbers = re.findall(r"\d{1,3}(?:[  ]\d{3})+(?:[.,]\d+)?|\d+(?:[.,]\d+)?", text)
    if not place or len(numbers) != 1:
        return None
    step = dict(_PLACES)[place.group(1)]
    value = Decimal(numbers[0].replace(" ", "").replace(" ", "").replace(",", "."))
    return format_decimal((value / step).quantize(Decimal(1), rounding=ROUND_HALF_UP) * step)


def label_divtest(text: str) -> str | None:
    """N-DIVTEST: "Скільки з чисел 810, 113, ... діляться на 9?" -> how many of them."""
    m = re.search(r"скільки\s+з\s+чисел\s+([\d\s,]+?)\s+(не\s+)?діл\w*\s+на\s+(\d+)(?:\s*,?\s*(?:і|та)\s+на\s+(\d+))?",
                  text.lower())
    if not m:
        return None
    numbers = [int(x) for x in re.findall(r"\d+", m.group(1))]
    divisors = [int(d) for d in (m.group(3), m.group(4)) if d]
    if len(numbers) < 2 or 0 in divisors:
        return None
    count = sum(all(n % d == 0 for d in divisors) for n in numbers)
    return str(len(numbers) - count if m.group(2) else count)


_POWERS_OF_TEN = {"10", "100", "1000", "10000", "0,1", "0,01", "0,001", "0.1", "0.01", "0.001"}


def label_mul10(text: str) -> str | None:
    """D-MUL10: one multiplication or division by 10, 100, 1000 (or 0.1, 0.01, 0.001).

    The answer format follows the dataset: a whole number divided by 10/100/1000 is a fraction (926 : 1000 = 463/500),
    otherwise a decimal. check_labellers shows whether this holds on train.
    """
    m = re.fullmatch(rf"\s*(?:обчисли(?:ть)?\s*:?)?\s*({_NUM})\s*([:·×*⋅∙x])\s*({_NUM})\s*[.=?]?\s*", text.lower())
    if not m:
        return None
    left, op, right = m.groups()
    if right not in _POWERS_OF_TEN and left not in _POWERS_OF_TEN:
        return None
    a, b = _frac_value(left), _frac_value(right)
    if op == ":":
        if b == 0:
            return None
        value = a / b
    else:
        value = a * b
    if value.denominator == 1:
        return str(value.numerator)
    if op == ":" and re.fullmatch(r"\d+", left):
        return format_fraction(value)
    return format_decimal(Decimal(value.numerator) / value.denominator)


@dataclass(frozen=True)
class SkillSpec:
    label: Callable[[str], str | None]
    keep: Callable[[str, re.Match], bool] = field(default=lambda text, m: False)  # numbers that must not change
    perturb: Callable[[str, random.Random], str] | None = None  # custom number replacement for this skill


def _perturb_reduce(text: str, rng: random.Random) -> str:
    """A new reducible fraction a/b with the same number of digits and the same order (proper / improper)."""
    m = re.search(r"(\d+)(\s*/\s*)(\d+)", text)
    a, b = int(m.group(1)), int(m.group(3))
    la, lb = len(m.group(1)), len(m.group(3))
    for _ in range(1000):
        g = rng.choice([2, 2, 3, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15, 16, 18, 20, 24, 25])
        x = rng.randint(1, max(1, (10 ** la - 1) // g))
        y = rng.randint(1, max(1, (10 ** lb - 1) // g))
        na, nb = x * g, y * g
        if (math.gcd(x, y) == 1 and len(str(na)) == la and len(str(nb)) == lb
                and (na < nb) == (a < b) and (na, nb) != (a, b)):
            return f"{text[:m.start()]}{na}{m.group(2)}{nb}{text[m.end():]}"
    return text


def _perturb_divtest(text: str, rng: random.Random) -> str:
    """New numbers in the list; about a third of them are made divisible, so the answers are not almost always 0."""
    m = re.search(r"(чисел\s+)([\d\s,]+?)(\s+(?:не\s+)?діл\w*\s+на\s+(\d+)(?:\s*,?\s*(?:і|та)\s+на\s+(\d+))?)",
                  text, re.IGNORECASE)
    if not m:
        return text
    step = math.lcm(*(int(d) for d in (m.group(4), m.group(5)) if d))

    def new_number(token: re.Match) -> str:
        n = int(_random_like(token.group(0), rng))
        if rng.random() < 0.35 and n - n % step >= 10 ** (len(token.group(0)) - 1):
            n -= n % step
        return str(n)

    return text[:m.start(2)] + re.sub(r"\d+", new_number, m.group(2)) + text[m.end(2):]


SPECS: dict[str, SkillSpec] = {
    "U-MASS": SkillSpec(label_mass),
    "F-REDUCE": SkillSpec(label_reduce, perturb=_perturb_reduce),
    "N-ROUND": SkillSpec(label_round),
    "N-DIVTEST": SkillSpec(label_divtest, perturb=_perturb_divtest),
    "D-MUL10": SkillSpec(label_mul10, keep=lambda text, m: m.group(0) in _POWERS_OF_TEN),
}


def check_labellers(train: pd.DataFrame, specs: dict[str, SkillSpec] = SPECS) -> pd.DataFrame:
    """For each skill: share of train problems with a recognized template and agreement with the gold answer there."""
    rows = []
    for skill, spec in specs.items():
        part = train[train["skill"] == skill]
        labels = part["problem"].map(spec.label)
        recognized = labels.notna()
        agree = labels[recognized] == part.loc[recognized, "answer"].map(normalize_answer)
        rows.append({"skill": skill, "n_train": len(part), "recognized": recognized.mean(),
                     "agree": agree.mean() if len(agree) else float("nan"), "usable_templates": int(agree.sum())})
    return pd.DataFrame(rows).set_index("skill").round(3)


# ---------------------------------------------------------------- synthetic problems: new numbers in train templates

_ANY_NUMBER = re.compile(r"(?<![\d.,])(?:\d{1,3}(?:[  ]\d{3})+|\d+)(?:[.,]\d+)?(?![\d])")


def _random_digits(n: int, rng: random.Random) -> str:
    return str(rng.randint(1, 9)) if n == 1 else str(rng.randint(10 ** (n - 1), 10 ** n - 1))


def _random_like(token: str, rng: random.Random) -> str:
    """A random number of the same shape: digits before/after the separator, digit grouping."""
    sep = next((c for c in ",." if c in token), None)
    whole, frac = (token.split(sep) if sep else (token, ""))
    grouped = " " in whole or " " in whole
    digits = re.sub(r"\D", "", whole)
    new_whole = "0" if digits == "0" else _random_digits(len(digits), rng)
    if grouped:
        new_whole = f"{int(new_whole):,}".replace(",", " ")
    if not sep:
        return new_whole
    new_frac = str(rng.randint(1, 10 ** len(frac) - 1)).zfill(len(frac))
    while new_frac.endswith("0"):
        new_frac = str(rng.randint(1, 10 ** len(frac) - 1)).zfill(len(frac))
    return f"{new_whole}{sep}{new_frac}"


def perturb_numbers(text: str, spec: SkillSpec, rng: random.Random) -> str:
    if spec.perturb:
        return spec.perturb(text, rng)
    return _ANY_NUMBER.sub(lambda m: m.group(0) if spec.keep(text, m) else _random_like(m.group(0), rng), text)


def make_synthetic(
    source: pd.DataFrame,
    n_per_skill: int | dict[str, int],
    *,
    specs: dict[str, SkillSpec] = SPECS,
    exclude_problems: set[str] = frozenset(),
    seed: int = SEED,
) -> pd.DataFrame:
    """New problems from train templates: same wording, new numbers, answer from the labelling function.

    Only templates whose label matches the gold answer are used, and the new answer must be of the same kind
    (integer / decimal / fraction) as the original one, so the answer-format conventions of the dataset are kept.
    """
    rng = random.Random(seed)
    seen = set(exclude_problems) | set(source["problem"])
    out = []
    for skill, spec in specs.items():
        target = n_per_skill.get(skill, 0) if isinstance(n_per_skill, dict) else n_per_skill
        part = source[source["skill"] == skill]
        templates = [r for r in part.to_dict("records") if spec.label(r["problem"]) == normalize_answer(r["answer"])]
        made, tries = 0, 0
        while templates and made < target and tries < target * 100:
            tries += 1
            src = rng.choice(templates)
            problem = perturb_numbers(src["problem"], spec, rng)
            answer = spec.label(problem)
            if answer is None or problem in seen or answer_kind(answer) != answer_kind(src["answer"]):
                continue
            seen.add(problem)
            out.append({"id": f"syn-{skill}-{made:04d}", "skill": skill, "skill_title": src.get("skill_title"),
                        "problem": problem, "answer": answer, "template_id": src["id"]})
            made += 1
    return pd.DataFrame(out)


# ---------------------------------------------------------------- teacher (Qwen3, used only to write solutions)

_THINK = re.compile(r"<think>.*?</think>\s*", re.DOTALL)


def division_rule_holds(train: pd.DataFrame) -> bool:
    """True if on train a whole number divided by 10/100/1000 never has a decimal answer (the rule in REFERENCE)."""
    div = train[train["problem"].str.contains(r"\d\s*:\s*(?:10|100|1000)\b")]
    whole = div["problem"].str.contains(r"(?<![\d,.])\d+\s*:\s*(?:10|100|1000)\b")
    return not (whole & (div["answer"].map(answer_kind) == "decimal")).any()


def _add_hint(messages: list[dict], hints: list[str]) -> list[dict]:
    if not hints:
        return messages
    last = dict(messages[-1], content=messages[-1]["content"] + "\n\nПідказка: " + " ".join(map(str, hints)))
    return messages[:-1] + [last]


def teacher_samples(
    llm,
    problems: pd.DataFrame,
    strategies: list[str],
    *,
    reference: str,
    n: int = 4,
    temperature: float = 0.7,
    top_p: float = 0.8,
    with_hints: bool = False,
    seed: int = SEED,
) -> pd.DataFrame:
    """The teacher solves problems with the student's own prompts; returns one row per sample with its correctness.

    with_hints adds the train hints to the teacher's prompt (for problems it failed without them).
    The SFT example is still built from the prompt without hints, exactly as the student sees it at inference.
    """
    rows = problems.to_dict("records")
    out = []
    for strategy in strategies:
        conversations = [build_messages(strategy, r, reference=reference) for r in rows]
        if with_hints:
            conversations = [_add_hint(c, parse_json_list(r.get("hint"))) for c, r in zip(conversations, rows)]
        gens = generate(llm, conversations, temperature=temperature, top_p=top_p, n=n, seed=seed,
                        max_tokens=STRATEGIES[strategy].max_tokens, chat_template_kwargs={"enable_thinking": False})
        texts = [[_THINK.sub("", t).strip() for t in g.texts] for g in gens]
        answers, errors = answers_from_texts(texts, STRATEGIES[strategy].mode)
        for r, g, ts, ans, errs in zip(rows, gens, texts, answers, errors):
            gold = normalize_answer(r["answer"])
            for i, (text, a, err, finish) in enumerate(zip(ts, ans, errs, g.finish_reasons)):
                pred = normalize_answer(a)
                out.append({"id": r["id"], "skill": r.get("skill"), "source": r.get("source", "train"),
                            "strategy": strategy, "hinted": with_hints, "sample": i, "text": text, "pred": pred,
                            "correct": pred is not None and pred == gold, "truncated": finish == "length",
                            "exec_error": err})
    return pd.DataFrame(out)


# ---------------------------------------------------------------- SFT dataset

def build_sft_records(
    samples: pd.DataFrame,
    problems: pd.DataFrame,
    *,
    reference: str,
    max_per_strategy: int = 1,
    seed: int = SEED,
) -> list[dict]:
    """Prompt-completion records: the student's prompt and one verified teacher solution.

    Up to max_per_strategy distinct correct solutions per problem and strategy.
    """
    ok = samples[samples["correct"] & ~samples["truncated"]].drop_duplicates(["id", "strategy", "text"])
    ok = ok.sample(frac=1.0, random_state=seed).groupby(["id", "strategy"], sort=False).head(max_per_strategy)
    by_id = problems.set_index("id", drop=False).to_dict("index")
    records = []
    for s in ok.sort_values(["id", "strategy"]).to_dict("records"):
        row = by_id[s["id"]]
        records.append({
            "prompt": build_messages(s["strategy"], row, reference=reference),
            "completion": [{"role": "assistant", "content": s["text"]}],
            "id": s["id"], "skill": s["skill"], "source": s["source"], "strategy": s["strategy"],
            "problem": row["problem"],
        })
    return records


def save_jsonl(records: list[dict], path: Path) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", encoding="utf-8") as f:
        for r in records:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")
    return path


def load_jsonl(path: Path) -> list[dict]:
    with open(path, encoding="utf-8") as f:
        return [json.loads(line) for line in f if line.strip()]


def check_no_leakage(records: list[dict], val: pd.DataFrame, test: pd.DataFrame) -> None:
    """Raises if a validation id, or a validation / test statement, is in the training records."""
    ids = {r["id"] for r in records}
    problems = {r["problem"].strip() for r in records}
    leaked_ids = ids & set(val["id"])
    leaked_text = problems & (set(val["problem"].str.strip()) | set(test["problem"].str.strip()))
    if leaked_ids or leaked_text:
        raise ValueError(f"Leakage: {len(leaked_ids)} val ids, {len(leaked_text)} val/test statements in SFT data.")
    print(f"No leakage: {len(records)} records, none from val or test.")


def sequence_lengths(records: list[dict], model_id: str) -> pd.Series:
    """Token length of prompt + completion with the student's chat template."""
    from transformers import AutoTokenizer

    hf_login()
    tok = AutoTokenizer.from_pretrained(model_id)
    # tokenize=False + a separate tokenizer call: with tokenize=True newer transformers return a dict, not a list of ids.
    texts = [tok.apply_chat_template(r["prompt"] + r["completion"], tokenize=False) for r in records]
    return pd.Series([len(tok(t, add_special_tokens=False)["input_ids"]) for t in texts])


# ---------------------------------------------------------------- LoRA SFT

def _is_multimodal(model_id: str) -> bool:
    from transformers import AutoConfig

    return hasattr(AutoConfig.from_pretrained(model_id), "vision_config")


def load_hf_model(model_id: str):
    """bf16 model on GPU 0. Gemma 3 4B checkpoints are multimodal, so they are loaded with their vision tower."""
    import torch
    import transformers
    from transformers import AutoModelForCausalLM, AutoModelForImageTextToText

    cls = AutoModelForImageTextToText if _is_multimodal(model_id) else AutoModelForCausalLM
    major, minor = (int(x) for x in transformers.__version__.split(".")[:2])
    dtype_arg = "dtype" if (major, minor) >= (4, 56) else "torch_dtype"
    # Gemma 3 is recommended to be trained with eager attention.
    return cls.from_pretrained(model_id, attn_implementation="eager", device_map={"": 0}, **{dtype_arg: torch.bfloat16})


def _lora_targets(model_id: str):
    names = "q_proj|k_proj|v_proj|o_proj|gate_proj|up_proj|down_proj"
    if _is_multimodal(model_id):  # only the language model, not the vision tower
        return rf".*language_model.*\.({names})"
    return names.split("|")


@dataclass
class TrainConfig:
    epochs: float = 2
    learning_rate: float = 1e-4
    lora_r: int = 16
    lora_alpha: int = 32
    lora_dropout: float = 0.05
    batch_size: int = 1           # 16 GB GPU and Gemma's 262k vocabulary (large logits): one sequence per step
    grad_accum: int = 16
    max_length: int = 2048
    warmup_ratio: float = 0.03
    seed: int = SEED


def train_lora(base_model_id: str, records_path: Path, output_dir: Path, cfg: TrainConfig = TrainConfig()) -> Path:
    """LoRA SFT with TRL on prompt-completion records; the loss is computed on the completion only.

    Saves the adapter to output_dir/adapter and the training log to output_dir/log_history.csv.
    """
    import torch
    from datasets import load_dataset
    from peft import LoraConfig
    from transformers import AutoTokenizer
    from trl import SFTConfig, SFTTrainer

    if cfg.max_length < 512:
        raise ValueError(f"max_length={cfg.max_length} is too small: examples would be truncated.")
    hf_login()
    output_dir = Path(output_dir)
    dataset = load_dataset("json", data_files=str(records_path), split="train")
    dataset = dataset.select_columns(["prompt", "completion"]).shuffle(seed=cfg.seed)
    tokenizer = AutoTokenizer.from_pretrained(base_model_id)
    model = load_hf_model(base_model_id)

    # Warmup as a number of steps: newer transformers removed warmup_ratio.
    total_steps = math.ceil(len(dataset) / (cfg.batch_size * cfg.grad_accum) * cfg.epochs)
    options = dict(
        output_dir=str(output_dir),
        num_train_epochs=cfg.epochs,
        per_device_train_batch_size=cfg.batch_size,
        gradient_accumulation_steps=cfg.grad_accum,
        learning_rate=cfg.learning_rate,
        lr_scheduler_type="cosine",
        warmup_steps=max(1, round(cfg.warmup_ratio * total_steps)),
        max_length=cfg.max_length,
        completion_only_loss=True,
        bf16=True,
        gradient_checkpointing=True,
        gradient_checkpointing_kwargs={"use_reentrant": False},
        logging_steps=10,
        save_strategy="no",
        report_to="none",
        seed=cfg.seed,
    )
    # Options this TRL / transformers version does not know are dropped (with a message) instead of failing.
    known = {f.name for f in dataclasses.fields(SFTConfig)}
    dropped = sorted(set(options) - known)
    if dropped:
        print("SFTConfig: unsupported options dropped:", dropped)
    args = SFTConfig(**{k: v for k, v in options.items() if k in known})
    print(f"Training: {len(dataset)} examples, {total_steps} optimizer steps")
    peft_config = LoraConfig(r=cfg.lora_r, lora_alpha=cfg.lora_alpha, lora_dropout=cfg.lora_dropout,
                             target_modules=_lora_targets(base_model_id), task_type="CAUSAL_LM")
    trainer = SFTTrainer(model=model, args=args, train_dataset=dataset, processing_class=tokenizer,
                         peft_config=peft_config)
    if _is_multimodal(base_model_id):
        # Text-only batches: token type 0 (text) everywhere, as the multimodal forward expects during training.
        collate = trainer.data_collator

        def collate_text(features):
            batch = collate(features)
            batch["token_type_ids"] = torch.zeros_like(batch["input_ids"])
            return batch

        trainer.data_collator = collate_text
    trainer.model.print_trainable_parameters()
    trainer.train()

    adapter_dir = output_dir / "adapter"
    trainer.model.save_pretrained(adapter_dir)
    tokenizer.save_pretrained(adapter_dir)
    pd.DataFrame(trainer.state.log_history).to_csv(output_dir / "log_history.csv", index=False)
    del trainer, model
    release_gpu()
    return adapter_dir


def merge_adapter(base_model_id: str, adapter_dir: Path, out_dir: Path) -> Path:
    """Merges the LoRA adapter into the base weights (bf16) so that vLLM can load the model directly."""
    from peft import PeftModel
    from transformers import AutoProcessor, AutoTokenizer

    hf_login()
    model = PeftModel.from_pretrained(load_hf_model(base_model_id), str(adapter_dir)).merge_and_unload()
    model.save_pretrained(out_dir, safe_serialization=True)
    AutoTokenizer.from_pretrained(base_model_id).save_pretrained(out_dir)
    if _is_multimodal(base_model_id):
        AutoProcessor.from_pretrained(base_model_id).save_pretrained(out_dir)
    del model
    release_gpu()
    return Path(out_dir)


# ---------------------------------------------------------------- Hugging Face

def model_card(
    *,
    base_model_id: str,
    teacher_id: str,
    data_stats: dict,
    cfg: TrainConfig,
    results: pd.DataFrame,
    prompts: str,
) -> str:
    """A model card with metadata, data, training setup and evaluation. Edit the text before publishing if needed."""
    header = "| " + " | ".join(["model", *results.columns]) + " |\n|" + "---|" * (len(results.columns) + 1) + "\n"
    body = "".join("| " + " | ".join([str(i), *(f"{v:.4f}" if isinstance(v, float) else str(v) for v in row)]) + " |\n"
                   for i, row in results.iterrows())
    stats = "\n".join(f"- {k}: {v}" for k, v in data_stats.items())
    return f"""---
base_model: {base_model_id}
library_name: transformers
license: gemma
language:
- uk
pipeline_tag: text-generation
tags:
- math
- education
- lora
- sft
- distillation
---

# {base_model_id.split('/')[-1]} fine-tuned for Ukrainian 5th-grade math

LoRA SFT (merged into the base weights) of [{base_model_id}](https://huggingface.co/{base_model_id})
for the UCU AI 2026 homework "Ukrainian School Math with Small LLMs".

## Training data

- Problems: the competition train split **without** the validation problems, plus synthetic variants
  of train problems (same wording, new numbers) for the weakest skills.
- Solutions: written by the teacher [{teacher_id}](https://huggingface.co/{teacher_id}) (thinking mode off)
  with the same prompts the student uses at inference; only solutions whose answer matches the gold answer are kept
  (for code solutions, the executed code must return it).
{stats}

## Training

LoRA r={cfg.lora_r}, alpha={cfg.lora_alpha}, dropout={cfg.lora_dropout}, on the attention and MLP projections of the
language model; {cfg.epochs} epochs, learning rate {cfg.learning_rate}, cosine schedule, effective batch
{cfg.batch_size * cfg.grad_accum}, max length {cfg.max_length}, bf16, loss on the completion only.

## Inference

{prompts}

## Evaluation

Accuracy (exact match of the canonical answer) on the fixed 400-problem validation split and on held-out synthetic
problems:

{header}{body}
## Limitations

Trained only for short Ukrainian school problems with a single numeric answer. Answers can still be wrong;
code solutions must be executed in a sandbox.
"""


def publish_model(model_dir: Path, repo_id: str, card: str, private: bool = False) -> str:
    """Writes README.md (the model card) and uploads the folder to the Hugging Face Hub."""
    from huggingface_hub import HfApi

    hf_login()
    Path(model_dir, "README.md").write_text(card, encoding="utf-8")
    api = HfApi()
    api.create_repo(repo_id, private=private, exist_ok=True)
    api.upload_folder(folder_path=str(model_dir), repo_id=repo_id, commit_message="Upload fine-tuned model")
    return f"https://huggingface.co/{repo_id}"
