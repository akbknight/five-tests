"""Test 1. Some of the test answers slip into the training data. How much better does each method look?

10,000 different job titles are split 60/20/20. Then a part of the test titles is copied into the training part, answers included.
"""
from common import accuracy, margin, one_kind_each, save, shuffled
from local import KINDS, SORT, ask, field, pick, sort_titles, vectors
from words import fit, logistic

MODEL = "qwen3:8b"                      # picked before I saw any score
SHARES = [0, 0.01, 0.05, 0.1, 0.2, 0.5]
LIKE = 5


def main():
    kind = one_kind_each()
    titles = shuffled(sorted(kind), 23)[:10_000]
    train, check, test = titles[:6000], titles[6000:8000], titles[8000:]
    answers = [kind[t] for t in test]

    score = lambda C: accuracy([kind[t] for t in check], fit(logistic(len(train), C), train, [kind[t] for t in train]).predict(check))
    tried = {C: round(score(C), 4) for C in (0.3, 1, 3, 10, 30)}
    C = max(tried, key=tried.get)

    row = dict(zip(titles, vectors(titles)))
    import numpy as np
    out = {"model": MODEL, "titles": len(titles), "test": len(test), "C": C, "tried": tried, "shares": SHARES, "looks": {}}
    looks = out["looks"]
    plain = sort_titles(MODEL, test)
    looks["The AI model, title only"] = [accuracy(answers, [plain[t] for t in test])] * len(SHARES)
    for share in SHARES:
        known = train + test[:round(share * len(test))]
        near = np.stack([row[t] for t in test]) @ np.stack([row[t] for t in known]).T
        best = np.argsort(-near, axis=1, kind="stable")[:, :LIKE]
        looks.setdefault("Copy the most similar title", []).append(accuracy(answers, [kind[known[b[0]]] for b in best]))
        looks.setdefault("Logistic regression", []).append(accuracy(answers, fit(logistic(len(known), C), known, [kind[t] for t in known]).predict(test)))
        prompts = {}
        for t, b in zip(test, best):
            examples = "\n".join(f"- {known[i]}: {kind[known[i]]}" for i in b)
            prompts[t + " <- " + " | ".join(known[i] for i in b)] = f"Similar titles and what they were filed as:\n{examples}\n\nJob title: {t}"
        got = ask("similar", MODEL, SORT, prompts, pick(KINDS))
        looks.setdefault("The AI model with five similar titles", []).append(accuracy(answers, [field(a, "kind") for a in got.values()]))
        print(share, {k: round(v[len(looks["Logistic regression"]) - 1], 3) for k, v in looks.items()}, flush=True)
    out["looks"] = {k: [round(x, 4) for x in v] for k, v in looks.items()}
    out["margin"] = round(margin(0.75, len(test)), 3)
    save("1_leak", out)


if __name__ == "__main__":
    main()
