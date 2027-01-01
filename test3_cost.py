"""Test 3. What does one answer cost? Seconds and power of the runs from test 4."""
import json
import time

from common import load, save, test_filings
from local import SAVED, Card, ask, SORT, pick, stand_aside, KINDS

PRICE = 0.194      # dollars per kilowatt hour, U.S. cities, November 2026 (Bureau of Labor Statistics, FRED series APU000072610)


def main():
    titles = list(dict.fromkeys(t for t, *_ in test_filings()))
    stand_aside()
    time.sleep(20)                                     # the card needs a moment to calm down
    with Card() as card:
        time.sleep(20)
    out = {"price": PRICE, "titles": len(titles), "idle": card.mean(), "models": {}}
    log = [json.loads(line) for line in (SAVED / "card.jsonl").read_text(encoding="utf-8").splitlines()]
    for name, about in load("4_worth")["models"].items():
        got = ask("titles", name, SORT, {t: f"Job title: {t}" for t in titles}, pick(KINDS))
        runs = [r for r in log if r["job"] == "titles" and r["model"] == name and r["watts"]]
        watts = sum(r["watts"] * r["seconds"] for r in runs) / sum(r["seconds"] for r in runs) if runs else None
        wall = sum(r["seconds"] for r in runs) / sum(r["asked"] for r in runs) if runs else None
        own = sum(a["s"] for a in got.values()) / len(got)
        if wall and wall > own + 0.2:                  # the way there and back takes about 0.06 seconds
            print(f"  {name}: something else used the card in between, ask it again", flush=True)
        out["models"][name] = {"accuracy": about["accuracy"], "seconds": round(wall, 4) if wall else None, "watts": round(watts, 1) if watts else None,
                               "joules": round(watts * wall, 2) if wall else None, "dollars per million": round(watts * wall / 3.6e6 * PRICE * 1e6, 2) if wall else None,
                               "read": round(sum(a["read"] or 0 for a in got.values()) / len(got)), "wrote": round(sum(a["wrote"] or 0 for a in got.values()) / len(got), 1)}
        print(name, out["models"][name], flush=True)
    save("3_cost", out)


if __name__ == "__main__":
    main()
