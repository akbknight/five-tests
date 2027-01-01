"""Test 5. No labels? Let a local AI model write them, then train a small net on what it wrote.

The 5,000 most common job titles get a kind from the AI model. The same net learns once from those and once from what the employers filed.
"""
import time

import numpy as np

from common import KINDS, accuracy, margin, one_kind_each, save, shuffled, test_filings, train_titles
from local import ask, sort_titles, SORT, pick
from net import Net
from words import reader

TEACHER = "qwen3:8b"                    # picked before I saw any score
SIZES, RUNS = [500, 1000, 2000, 5000], 3


def main():
    order = list(KINDS)
    filed = one_kind_each()
    common = most_common()[:5000]
    test = test_filings()
    titles, truth, _ = zip(*test)
    taught = sort_titles(TEACHER, common)
    common = [t for t in common if taught[t]]
    teacher = sort_titles(TEACHER, titles)
    out = {"teacher": TEACHER, "test": len(test), "margin": round(margin(0.75, len(test)), 3), "labels right": round(accuracy([filed[t] for t in common], [taught[t] for t in common]), 4),
           "teacher score": round(accuracy(truth, [teacher[t] for t in titles]), 4), "students": {"the AI model's labels": [], "the filed labels": []}}
    for size in SIZES:
        for name, labels in (("the AI model's labels", taught), ("the filed labels", filed)):
            scores = []
            for run in range(RUNS):
                picked = shuffled(common, run)[:size]
                read = reader(size)
                X = read.fit_transform(picked).astype(np.float32).tocsr()
                net = Net(X.shape[1], 64, len(order), run).fit(X, np.array([order.index(labels[t]) for t in picked]), seed=run)
                scores.append(round(accuracy(truth, [order[i] for i in net.predict(read.transform(titles).astype(np.float32))]), 4))
            out["students"][name].append([size, scores])
            print(size, name, scores, flush=True)
    start = time.perf_counter()
    for _ in range(5):
        net.predict(read.transform(titles).astype(np.float32))
    out["student titles a second"] = round(5 * len(titles) / (time.perf_counter() - start))
    asked = ask("titles", TEACHER, SORT, {t: f"Job title: {t}" for t in dict.fromkeys(titles)}, pick(KINDS))
    out["teacher titles a second"] = round(len(asked) / sum(a["s"] for a in asked.values()), 1)
    out["student weights"], out["seconds to label"] = int(sum(v.size for v in net.p.values())), round(sum(a["s"] for a in ask("titles", TEACHER, SORT, {t: f"Job title: {t}" for t in common}, pick(KINDS)).values()))
    save("5_student", out)


def most_common():
    """Titles, the one with the most filings first."""
    count = {}
    for title, _, n in train_titles():
        count[title] = count.get(title, 0) + n
    return sorted(count, key=lambda t: (-count[t], t))


if __name__ == "__main__":
    main()
