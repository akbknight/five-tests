"""Test 4. How many labeled examples is a ready-made AI model worth?

Every chat model on this laptop sorts the job titles of 4,000 later filings, from the title alone. Two small models learn the same job
from 100 to 226,600 labeled filings. Where the small one catches up is what the big one is worth.
"""
import math
import random
from collections import Counter

from common import accuracy, margin, save, test_filings, train_titles
from local import models, sort_titles
from words import fit, forest, logistic

SIZES = [100, 300, 1000, 3000, 10_000, 30_000, 100_000]


def draw(pairs, size, seed):
    """A random sample of filings, as [(title, kind)] with how often each came up."""
    picked = random.Random(seed).sample(range(sum(n for *_, n in pairs)), size)
    picked.sort()
    out, end, i = Counter(), 0, 0
    for title, kind, n in pairs:
        end += n
        while i < size and picked[i] < end:
            out[title, kind] += 1
            i += 1
    return out


def learn(make, sample):
    titles, kinds = zip(*sample)
    return fit(make(len(titles)), titles, kinds, list(sample.values()))


def caught_up(curve, level):
    """The number of filings where the curve reaches the level, read off between two points on a log scale."""
    points = [(n, sum(v) / len(v)) for n, v in curve]
    for (n0, a0), (n1, a1) in zip(points, points[1:]):
        if a0 < level <= a1:
            return round(10 ** (math.log10(n0) + (level - a0) / (a1 - a0) * (math.log10(n1) - math.log10(n0))))
    return points[0][0] if level <= points[0][1] else None


def main():
    pairs, test = train_titles(), test_filings()
    titles, truth, seen = zip(*test)
    everything = Counter({(t, k): n for t, k, n in pairs})
    out = {"test": len(test), "new": seen.count(False), "margin": round(margin(0.75, len(test)), 3), "curves": {}, "models": {}}
    for name, make, sizes in (("Logistic regression", logistic, [*SIZES, None]), ("Random forest", forest, SIZES[:6])):
        curve = []
        for size in sizes:
            runs = 1 if size is None or size > 30_000 else 3 if size > 3000 else 5
            if name == "Random forest": runs = min(runs, 3)
            later, own = [], []
            for seed in range(runs):
                sample = everything if size is None else draw(pairs, size, seed)
                model = learn(make, sample)
                later.append(round(accuracy(truth, model.predict(titles)), 4))
                own.append(round(sum(n for ((t, k), n), g in zip(sample.items(), model.predict([t for t, _ in sample])) if g == k) / sum(sample.values()), 4))
            curve.append([size or sum(everything.values()), later, own])
            print(name, *curve[-1], flush=True)
        out["curves"][name] = curve
    line = [(n, v) for n, v, _ in out["curves"]["Logistic regression"]]
    for name, about in models().items():
        try:
            kinds = sort_titles(name, titles)
        except Exception as e:
            print("skipped", name, type(e).__name__, e, flush=True)
            continue
        guess = [kinds[t] for t in titles]
        level = accuracy(truth, guess)
        out["models"][name] = {**about, "accuracy": round(level, 4), "new": round(accuracy([k for k, s in zip(truth, seen) if not s], [g for g, s in zip(guess, seen) if not s]), 4),
                               "worth": caught_up(line, level), "no answer": guess.count(None)}
        print(name, out["models"][name], flush=True)
    save("4_worth", out)


if __name__ == "__main__":
    main()
