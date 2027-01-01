"""What the five tests share: the 12 kinds of work, the files, the scores."""
import csv
import json
import random
from pathlib import Path

HERE = Path(__file__).resolve().parent
DATA, RESULTS = HERE / "data", HERE / "results"

# The job a U.S. employer files on the visa form has an occupation code. These are the official names behind each kind.
KINDS = {
    "Software": "software developers, computer programmers, software testers",
    "Systems analyst": "computer systems analysts",
    "Data scientist": "data scientists",
    "BI analyst": "business intelligence analysts",
    "Database": "database administrators and database architects",
    "Project management": "project management specialists, IT project managers",
    "Operations research": "operations research analysts",
    "Management analyst": "management analysts",
    "Financial analyst": "financial and investment analysts",
    "Market research": "market research analysts and marketing specialists",
    "Logistics": "logisticians",
    "Other": "any other occupation",
}
CODES = {"15-1252": "Software", "15-1251": "Software", "15-1253": "Software", "15-2051.01": "BI analyst", "15-2051": "Data scientist",
         "15-2031": "Operations research", "15-1211": "Systems analyst", "15-1242": "Database", "15-1243": "Database",
         "13-1111": "Management analyst", "13-1161": "Market research", "13-2051": "Financial analyst", "13-1081": "Logistics",
         "13-1082": "Project management", "15-1299.09": "Project management"}


def group(code):
    """Occupation code -> kind of work. A detailed code such as 15-2051.01 wins over 15-2051."""
    code = code.strip()
    base, _, detail = code.partition(".")
    if code in CODES:
        return CODES[code]
    return CODES.get(base, "Other") if detail in ("", "00") or base == "13-1081" else "Other"


def rows(name):
    with open(DATA / name, encoding="utf-8", newline="") as f:
        return list(csv.DictReader(f))


def train_titles():
    """[(title, kind, filings)], the most common pairs first."""
    return [(r["title"], r["kind"], int(r["filings"])) for r in rows("train.csv")]


def one_kind_each():
    """{title: the kind most filings with that title have}"""
    best = {}
    for title, kind, _ in train_titles():
        best.setdefault(title, kind)
    return best


def test_filings():
    return [(r["title"], r["kind"], r["seen"] == "true") for r in rows("test.csv")]


def accuracy(truth, guess):
    return sum(a == b for a, b in zip(truth, guess, strict=True)) / len(truth)


def margin(p, n):
    """Half of a 95% range for a share p measured on n cases."""
    return 1.96 * (p * (1 - p) / n) ** 0.5


def shuffled(things, seed):
    things = list(things)
    random.Random(seed).shuffle(things)
    return things


def save(name, what):
    RESULTS.mkdir(exist_ok=True)
    (RESULTS / f"{name}.json").write_text(json.dumps(what, indent=1, ensure_ascii=False) + "\n", encoding="utf-8")


def load(name):
    return json.loads((RESULTS / f"{name}.json").read_text(encoding="utf-8"))
