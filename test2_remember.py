"""Test 2. Is a forecast a forecast when the model has seen the answer before?

First with a random forest: test months picked at random against test months that come later.
Then with the AI models: U.S. retail sales under their real name, the same numbers in disguise, and no numbers at all.
"""
import random
from statistics import mean, median

import numpy as np
from sklearn.ensemble import RandomForestRegressor
from sklearn.model_selection import KFold

from common import rows, save
from local import ask, field, models

MONTHS = "January February March April May June July August September October November December".split()
HISTORY, FIRST_ASKED = 36, 2012
NUMBER = {"type": "object", "properties": {"sales": {"type": "number"}}, "required": ["sales"]}


def sales():
    """[(year, month 0-11, billions)], not adjusted for the season"""
    return [(int(r["observation_date"][:4]), int(r["observation_date"][5:7]) - 1, float(r["RSAFSNA"]) / 1000) for r in rows("retail.csv") if r["RSAFSNA"]]


def off(truth, guess):
    return abs(guess - truth) / truth * 100


def forest_part(data):
    value = np.array([v for *_, v in data])
    at = np.arange(13, len(data))
    X = np.array([[value[i - 1], value[i - 2], value[i - 3], value[i - 12], value[i - 13], data[i][1], data[i][0]] for i in at])
    y, year = value[at], np.array([data[i][0] for i in at])
    grow = lambda X, y: RandomForestRegressor(300, random_state=0, n_jobs=-1).fit(X, y)
    shuffled = np.empty(len(y))
    for fit, test in KFold(5, shuffle=True, random_state=0).split(X):
        shuffled[test] = grow(X[fit], y[fit]).predict(X[test])
    late = year >= FIRST_ASKED
    later = np.concatenate([grow(X[year < Y], y[year < Y]).predict(X[year == Y]) for Y in range(FIRST_ASKED, year.max() + 1)])
    rule = X[late, 3] * X[late, 0] / X[late, 4]        # the same month last year, times how much last month grew in a year
    wrong = lambda guess, part: round(float(np.mean(np.abs(guess - y[part]) / y[part])) * 100, 2)
    by_year = {int(Y): [wrong(shuffled[year == Y], year == Y), wrong(later[year[late] == Y], year == Y)] for Y in range(FIRST_ASKED, year.max() + 1)}
    return {"random months": wrong(shuffled[late], late), "later months": wrong(later, late), "simple rule": wrong(rule, late), "by_year": by_year}


def prompts(data):
    named, hidden, blank, truth = {}, {}, {}, {}
    for i, (year, month, value) in enumerate(data):
        if year < FIRST_ASKED:
            continue
        key, past = f"{year}-{month + 1:02}", data[i - HISTORY:i]
        size = random.Random(key).uniform(0.15, 0.85)
        truth[key] = {"named": value, "hidden": value * size, "blank": value}
        named[key] = ("U.S. retail and food services sales, not adjusted for the season, in billions of dollars:\n"
                      + "\n".join(f"{MONTHS[m]} {y}: {v:.1f}" for y, m, v in past) + f"\n\nWhat were they in {MONTHS[month]} {year}?")
        hidden[key] = ("Sales of a company, in thousands of dollars:\n"
                       + "\n".join(f"{MONTHS[m]}, year {n // 12 + 1}: {v * size:.1f}" for n, (_, m, v) in enumerate(past)) + f"\n\nWhat were they in {MONTHS[month]}, year {HISTORY // 12 + 1}?")
        blank[key] = f"U.S. retail and food services sales, not adjusted for the season, in {MONTHS[month]} {year}: how many billions of dollars?"
    return {"named": named, "hidden": hidden, "blank": blank}, truth


def main():
    data = sales()
    out = {"last": f"{data[-1][0]}-{data[-1][1] + 1:02}", "forest": forest_part(data), "models": {}}
    print(out["forest"], flush=True)
    asks, truth = prompts(data)
    system = 'You give one number, your best estimate, even if you have to guess. Answer in JSON: {"sales": your number}'
    out["months"] = list(truth)
    for name in models():
        try:
            miss = {}
            for way, texts in asks.items():
                got = ask(f"sales_{way}", name, system, texts, NUMBER, 40)
                miss[way] = [round(off(truth[k][way], v), 2) if isinstance(v := field(a, "sales"), (int, float)) else None for k, a in got.items()]
            out["models"][name] = miss
            print(name, {w: (round(median(x for x in m if x is not None), 1), round(mean(x is not None and x <= 1 for x in m), 2)) for w, m in miss.items()}, flush=True)
        except Exception as e:
            print("skipped", name, type(e).__name__, e, flush=True)
    save("2_remember", out)


if __name__ == "__main__":
    main()
