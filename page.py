"""Puts the results and the words into index.html.  python page.py"""
import json
import re
from pathlib import Path

from common import HERE, RESULTS

NAMES = {"qwen3:4b-instruct-2507-q4_K_M": "Qwen3 4B", "qwen3:8b": "Qwen3 8B", "qwen3.5:4b-q4_K_M": "Qwen 3.5 4B", "qwen3.5:9b": "Qwen 3.5 9B", "qwen2.5-coder:7b": "Qwen 2.5 Coder 7B",
         "llama3.1:8b": "Llama 3.1 8B", "gemma4:e4b-it-qat": "Gemma 4 E4B", "mimo-v2.6:9b": "MiMo 2.6 9B",
         "nemotron-3-nano:4b": "Nemotron 3 Nano 4B", "nemotron-3.5-bolt:e2b-q4_K_M": "Nemotron 3.5 Bolt 2B"}
# msi-qwen is Qwen 3.5 4B under a second name, and deepseek-r1 never got to an answer
LEFT_OUT = {"msi-qwen:latest", "deepseek-r1:8b"}


def numbers():
    """All results, without the two models that aren't shown."""
    results = {p.stem: json.loads(p.read_text(encoding="utf-8")) for p in sorted(RESULTS.glob("*.json"))}
    for test in ("2_remember", "3_cost", "4_worth"):
        results[test]["models"] = {m: v for m, v in results[test]["models"].items() if m not in LEFT_OUT}
        assert set(results[test]["models"]) == set(NAMES), set(results[test]["models"]) ^ set(NAMES)
    del results["0_laptop"]
    return results


def main():
    results = numbers()
    results["names"] = NAMES
    results["show"] = {"memory": "llama3.1:8b"}      # the one where you see it best, the others are in the list
    words = (HERE / "src/page.html").read_text(encoding="utf-8")
    page = words.replace("{{numbers}}", json.dumps(results, separators=(",", ":")).replace("</", "<\\/")).replace("{{css}}", (HERE / "src/page.css").read_text(encoding="utf-8")).replace("{{js}}", (HERE / "src/page.js").read_text(encoding="utf-8"))
    left = re.findall(r"\{\{\w+\}\}", page)
    assert not left, left
    (HERE / "index.html").write_text(page, encoding="utf-8", newline="\n")
    print("index.html", len(page) // 1024, "kB")


if __name__ == "__main__":
    main()
