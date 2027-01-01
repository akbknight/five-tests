"""The sentences on the page and in the README have to match the results.  python -m pytest -q"""
import re
import sys
from pathlib import Path
from statistics import mean, median

HERE = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(HERE))
from page import NAMES, numbers

R = numbers()
PAGE = re.sub(r"\s+", " ", (HERE / "src/page.html").read_text(encoding="utf-8"))
README = (HERE / "README.md").read_text(encoding="utf-8")
pct = lambda v: f"{v * 100:.1f}%"


def says(*parts, readme=True):
    for part in parts:
        assert part in PAGE, part
        assert not readme or part in README, part


def test_worth():
    models, curve = R["4_worth"]["models"], {n: mean(v) for n, v, _ in R["4_worth"]["curves"]["Logistic regression"]}
    best = max(models, key=lambda m: models[m]["accuracy"])
    assert NAMES[best] == "Gemma 4 E4B" and len(models) == 10 and round(models[best]["worth"], -1) == 330
    assert curve[300] < models[best]["accuracy"] < curve[1000]
    says(pct(models[best]["accuracy"]), "about 330", pct(curve[226600]), "226,600")
    own = {n: (mean(v), mean(o)) for n, v, o in R["4_worth"]["curves"]["Random forest"]}[100]
    says(f"{own[1]:.0%} there and {own[0]:.0%} on later ones", readme=False)


def test_cost():
    cost = [m["dollars per million"] for m in R["3_cost"]["models"].values()]
    watts = [m["watts"] for m in R["3_cost"]["models"].values()]
    says(f"${min(cost):.2f} to ${max(cost):.2f}")
    says(f"{min(watts):.0f} to {max(watts):.0f} watts", f"{R['3_cost']['price'] * 100:.1f} cents", readme=False)


def test_student():
    s = R["5_student"]
    says(pct(mean(s["students"]["the AI model's labels"][-1][1])), pct(s["teacher score"]), pct(mean(s["students"]["the filed labels"][-1][1])), f"{s['student titles a second']:,} titles a second")
    assert round(s["teacher titles a second"]) == 8 and round(s["seconds to label"] / 60) == 11


def test_remember():
    t = R["2_remember"]
    blank = lambda year: median(v for v, m in zip(t["models"]["llama3.1:8b"]["blank"], t["months"]) if m.startswith(str(year)))
    assert all(blank(y) < 5 for y in range(2012, 2020)) and all(blank(y) > 15 for y in range(2020, 2027))
    named, hidden = ({m: mean(v[way]) for m, v in t["models"].items()} for way in ("named", "hidden"))
    assert sum(hidden[m] < named[m] for m in named) == 9 and len(named) == 10 and len(t["months"]) == 179
    says(f"from {named['qwen3:8b']:.1f}% off to {hidden['qwen3:8b']:.1f}%", f"{t['forest']['simple rule']:.1f}% off", readme=False)
    assert min([*named.values(), *hidden.values()]) > t["forest"]["simple rule"]
    says(f"{t['forest']['random months']:.1f}% off", f"it's {t['forest']['later months']:.1f}% off", readme=False)


def test_leak():
    t, at = R["1_leak"], R["1_leak"]["shares"].index
    gain = lambda name, share: round((t["looks"][name][at(share)] - t["looks"][name][at(0)]) * 100)
    assert gain("Logistic regression", 0.1) == 1 and gain("The AI model with five similar titles", 0.1) == 3
    copy = t["looks"]["Copy the most similar title"]
    says(f"from {copy[at(0)] * 100 + 1e-9:.0f}% to {copy[at(0.5)] * 100:.0f}%", readme=False)
