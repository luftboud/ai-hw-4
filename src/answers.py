"""Answer handling: extraction from model output and conversion to the competition's canonical format.

Canonical format:
  * an integer without spaces or separators: 1220;
  * a decimal with a dot and no trailing zeros: 17.7, 3.5;
  * a fraction a/b in lowest terms: 9/10 (an integer if b = 1).

Normalization only changes how a number is written and keeps its type: 0.5 stays 0.5, 1/2 stays 1/2.
The answer type is chosen by the model, not by this code.
A comma is always treated as the decimal separator (Ukrainian notation, as in train.csv), a space as a thousands separator.
"""
from __future__ import annotations

import json
import math
import re
import subprocess
import sys
import tempfile
from concurrent.futures import ThreadPoolExecutor
from decimal import Decimal, InvalidOperation
from fractions import Fraction

_MINUS_TRANSLATION = str.maketrans({"\u2212": "-", "\u2013": "-", "\u2014": "-"})
_SPACES = re.compile(r"[\s\u00a0\u202f\u2009\u2007]+")
_LATEX_FRAC = re.compile(r"\\[dt]?frac\s*\{\s*([^{}]+?)\s*\}\s*\{\s*([^{}]+?)\s*\}")
_LATEX_TEXT = re.compile(r"\\(?:text|mathrm|mathbf|textbf)\s*\{([^{}]*)\}")

_RE_INT = re.compile(r"[+-]?\d+")
_RE_DEC = re.compile(r"[+-]?(?:\d+[.,]\d*|[.,]\d+)")
_RE_FRAC = re.compile(r"([+-]?\d+)/(\d+)")
_RE_MIXED = re.compile(r"([+-]?\d+) (\d+)/(\d+)")
_RE_GROUPED = re.compile(r"[+-]?\d{1,3}(?: \d{3})+(?:[.,]\d+)?")


def latex_to_plain(text: str) -> str:
    """Simplifies LaTeX number notation: \\frac{a}{b} -> a/b, 17{,}7 -> 17,7, 1\\,220 -> 1 220."""
    text = _LATEX_TEXT.sub(r"\1", text)
    text = _LATEX_FRAC.sub(r"\1/\2", text)
    text = text.replace("{,}", ",").replace("{.}", ".")
    text = text.replace("\\,", " ").replace("\\ ", " ").replace("\\!", "")
    return text.replace("$", "")


def _clean(s: str) -> str:
    s = latex_to_plain(s).translate(_MINUS_TRANSLATION)
    s = s.replace("*", "").strip()
    s = _SPACES.sub(" ", s)
    s = re.sub(r"\s*/\s*", "/", s)
    s = s.rstrip(".;: ")  # sentence-final period: "12." -> "12"
    return s.strip()


def format_fraction(value: Fraction) -> str:
    if value.denominator == 1:
        return str(value.numerator)
    return f"{value.numerator}/{value.denominator}"


def format_decimal(value: Decimal) -> str | None:
    if not value.is_finite():
        return None
    if value == 0:
        return "0"
    s = format(value.normalize(), "f")
    if "." in s:
        s = s.rstrip("0").rstrip(".")
    return s


def normalize_answer(raw) -> str | None:
    """Returns a canonical string, or None if the input is not a single number."""
    if raw is None or isinstance(raw, bool):
        return None
    if isinstance(raw, int):
        return str(raw)
    if isinstance(raw, Fraction):
        return format_fraction(raw)
    if isinstance(raw, Decimal):
        return format_decimal(raw)
    if isinstance(raw, float):
        return format_decimal(Decimal(repr(raw))) if math.isfinite(raw) else None

    s = _clean(str(raw))
    if not s:
        return None

    m = _RE_MIXED.fullmatch(s)
    if m:  # mixed number "2 1/3" -> 7/3
        whole, num, den = int(m.group(1)), int(m.group(2)), int(m.group(3))
        if den == 0:
            return None
        sign = -1 if m.group(1).startswith("-") else 1
        return format_fraction(sign * (abs(whole) + Fraction(num, den)))

    if _RE_GROUPED.fullmatch(s):  # "1 220" -> "1220"
        s = s.replace(" ", "")

    m = _RE_FRAC.fullmatch(s)
    if m:
        den = int(m.group(2))
        return None if den == 0 else format_fraction(Fraction(int(m.group(1)), den))
    if _RE_INT.fullmatch(s):
        return str(int(s))
    if _RE_DEC.fullmatch(s):
        try:
            return format_decimal(Decimal(s.replace(",", ".")))
        except InvalidOperation:
            return None
    return None


def value_of(answer) -> Fraction | None:
    """Exact value of an answer (to analyze "right value, wrong format" cases)."""
    canon = normalize_answer(answer)
    return None if canon is None else Fraction(canon)


def answer_kind(answer) -> str | None:
    canon = normalize_answer(answer)
    if canon is None:
        return None
    if "/" in canon:
        return "fraction"
    if "." in canon:
        return "decimal"
    return "int"


# ---------------------------------------------------------------- extraction from model output

_ANSWER_MARKER = re.compile(r"(?:відповідь|answer)\s*[:：\-—–]?", re.IGNORECASE)
_BOXED = re.compile(r"\\boxed\s*\{([^{}]*)\}")

# Order matters: longer forms first (mixed number, fraction, number with space thousands separators).
# The answer marker matches both Ukrainian «Відповідь» and English «Answer».
_NUMBER = re.compile(
    r"""
    (?<![\w.,/])
    (?:
        [+\-\u2212]?\d+[ \u00a0]\d+\s*/\s*\d+                     # mixed number: 2 1/3
      | [+\-\u2212]?\d+\s*/\s*\d+                                 # fraction: 9/10
      | [+\-\u2212]?\d{1,3}(?:[ \u00a0\u202f]\d{3})+(?:[.,]\d+)?  # space thousands separators: 1 220
      | [+\-\u2212]?\d+(?:[.,]\d+)?                               # integer or decimal
    )
    (?![\d/])
    """,
    re.VERBOSE,
)


def _first_number(fragment: str) -> str | None:
    for match in _NUMBER.finditer(fragment):
        value = normalize_answer(match.group())
        if value is not None:
            return value
    return None


def extract_answer(text: str | None, fallback_last_number: bool = True) -> str | None:
    """Looks for the answer in this order:

    1. the last \\boxed{...};
    2. the first number after the last «Відповідь:» ("Answer:") marker;
    3. (optionally) the last number in the whole text.
    Returns a canonical string or None.
    """
    if not text:
        return None
    t = latex_to_plain(text)  # convert \frac{a}{b} -> a/b first so that \boxed{...} has no nested braces
    t = _BOXED.sub(lambda m: f" Відповідь: {m.group(1)}\n", t).replace("*", "")

    for marker in reversed(list(_ANSWER_MARKER.finditer(t))):
        tail = t[marker.end():].lstrip()
        first_line = tail.split("\n", 1)[0]
        value = _first_number(first_line)
        if value is not None:
            return value

    if fallback_last_number:
        numbers = list(_NUMBER.finditer(t))
        for match in reversed(numbers):
            value = normalize_answer(match.group())
            if value is not None:
                return value
    return None


# ---------------------------------------------------------------- code execution (Program-of-Thought)
#
# The model writes a Python function solution(); we run it in a separate process and turn the returned
# value into a canonical answer. The model chooses the answer type: Fraction -> a/b, Decimal/float -> decimal,
# int -> integer. The sandbox only provides math/fractions/decimal and a school-style rounding helper.

_CODE_BLOCK = re.compile(r"```(?:python|py)?[ \t]*\n(.*?)```", re.DOTALL | re.IGNORECASE)
_BLOCKED = re.compile(
    r"\b(?:import\s+(?:os|sys|subprocess|shutil|socket|pathlib|requests|urllib)|from\s+(?:os|sys|subprocess|shutil|socket|pathlib)\b"
    r"|__import__|open\s*\(|eval\s*\(|exec\s*\(|input\s*\()"
)

_SANDBOX = r'''
import contextlib, decimal, fractions, io, json, math, sys
from decimal import Decimal, ROUND_HALF_UP
from fractions import Fraction

try:  # memory and CPU limits (Linux/WSL); set here rather than via preexec_fn, which is unsafe with threads
    import resource
    resource.setrlimit(resource.RLIMIT_AS, (1 << 30, 1 << 30))
    resource.setrlimit(resource.RLIMIT_CPU, (10, 10))
except Exception:
    pass

decimal.getcontext().rounding = ROUND_HALF_UP  # school rounding for round(Decimal) and quantize
fractions.gcd = math.gcd  # removed in Python 3.9, but models still write "from fractions import gcd"


def round_half_up(x, ndigits=0):
    """School rounding: ndigits digits after the point (negative: to tens, hundreds, ...)."""
    if isinstance(x, Fraction):
        d = Decimal(x.numerator) / Decimal(x.denominator)
    else:
        d = x if isinstance(x, Decimal) else Decimal(str(x))
    r = d.quantize(Decimal(1).scaleb(-ndigits), rounding=ROUND_HALF_UP)
    return int(r) if ndigits <= 0 else r


# The prompt says round_half_up is available; models sometimes still import it from math or decimal.
math.round_half_up = decimal.round_half_up = round_half_up


code = sys.stdin.read()
ns = {"__name__": "__main__", "math": math, "fractions": fractions, "decimal": decimal,
      "Fraction": Fraction, "Decimal": Decimal, "ROUND_HALF_UP": ROUND_HALF_UP, "round_half_up": round_half_up}
buf = io.StringIO()
with contextlib.redirect_stdout(buf):
    exec(compile(code, "<model>", "exec"), ns)
    fn = ns.get("solution")
    res = fn() if callable(fn) else None
if res is None:  # no solution(): fall back to the last printed line
    lines = [l.strip() for l in buf.getvalue().splitlines() if l.strip()]
    res = lines[-1] if lines else None

if res is None or isinstance(res, bool):
    out = ("N", "")
elif isinstance(res, int):
    out = ("I", str(res))
elif isinstance(res, Fraction):
    out = ("F", f"{res.numerator}/{res.denominator}")
elif isinstance(res, Decimal):
    out = ("D", str(res))
elif isinstance(res, float):
    out = ("R", repr(res))
else:
    out = ("S", str(res))
print(json.dumps({"tag": out[0], "value": out[1]}))
'''


def extract_code(text: str | None) -> str | None:
    """Returns the last ```python``` block, or the text from `def solution` onwards."""
    if not text:
        return None
    blocks = _CODE_BLOCK.findall(text)
    if blocks:
        return blocks[-1].strip()
    start = text.find("def solution")
    return text[start:].strip() if start >= 0 else None


def _to_canonical(tag: str, value: str) -> str | None:
    if tag in ("I", "F", "S"):
        return normalize_answer(value)
    if tag == "D":
        return format_decimal(Decimal(value))
    if tag == "R":  # float: drop binary noise such as 0.30000000000000004
        f = float(value)
        return format_decimal(Decimal(repr(round(f, 9)))) if math.isfinite(f) else None
    return None


def execute_code(code: str | None, timeout: float = 5.0) -> tuple[str | None, str | None]:
    """Runs model code in a separate process. Returns (canonical answer, error message)."""
    if not code:
        return None, "no code"
    if _BLOCKED.search(code):
        return None, "blocked"
    with tempfile.TemporaryDirectory() as tmp:
        try:
            proc = subprocess.run(
                [sys.executable, "-I", "-c", _SANDBOX],
                input=code,
                capture_output=True,
                text=True,
                timeout=timeout,
                cwd=tmp,
            )
        except subprocess.TimeoutExpired:
            return None, "timeout"
    if proc.returncode != 0:
        last = proc.stderr.strip().splitlines()[-1:] or ["unknown error"]
        return None, last[0][:200]
    try:
        result = json.loads(proc.stdout.strip().splitlines()[-1])
        answer = _to_canonical(result["tag"], result["value"])
    except (ValueError, KeyError, IndexError, InvalidOperation):
        return None, "bad output"
    return answer, None if answer is not None else f"not a number: {result['value'][:50]!r}"


def execute_many(codes: list[str | None], timeout: float = 5.0, workers: int = 16) -> list[tuple[str | None, str | None]]:
    """Runs many snippets in parallel; identical snippets are executed once."""
    unique = list(dict.fromkeys(c for c in codes if c))
    with ThreadPoolExecutor(max_workers=workers) as pool:
        results = dict(zip(unique, pool.map(lambda c: execute_code(c, timeout), unique)))
    return [results[c] if c else (None, "no code") for c in codes]
