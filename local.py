"""Asks the AI models on this computer, through Ollama. Every answer is saved, so a run can be stopped and started again."""
import json
import re
import subprocess
import threading
import time
import urllib.error
import urllib.request

from common import HERE, KINDS

URL = "http://127.0.0.1:11434"
SAVED = HERE / "answers"
NOT_FOR_TEXT = re.compile(r"embed|ocr|moondream|-vl")   # models for search and for pictures


def post(path, body, timeout=900):
    ask = urllib.request.Request(URL + path, json.dumps(body).encode(), {"Content-Type": "application/json"})
    with urllib.request.urlopen(ask, timeout=timeout) as answer:
        return json.load(answer)


def models():
    """The chat models that fit on the card, smallest first: {name: {"gb": .., "size": "8.2B", "bits": "Q4_K_M"}}"""
    with urllib.request.urlopen(URL + "/api/tags", timeout=30) as answer:
        found = json.load(answer)["models"]
    fit = [m for m in found if m["size"] < 7.5e9 and not NOT_FOR_TEXT.search(m["name"])]
    return {m["name"]: {"gb": round(m["size"] / 1e9, 1), "size": m["details"].get("parameter_size"), "bits": m["details"].get("quantization_level")}
            for m in sorted(fit, key=lambda m: m["size"])}


def loaded():
    """The models on the card right now, and until when Ollama keeps each one."""
    with urllib.request.urlopen(URL + "/api/ps", timeout=30) as answer:
        return {m["name"]: m.get("expires_at") for m in json.load(answer).get("models") or []}


IDLE = {}          # other models that still sit on the card but had nothing to do


def others(model):
    return {name: until for name, until in loaded().items() if name != model and "embed" not in name}


def busy(model):
    """Models of another program that did something since we last looked."""
    return any(IDLE.get(name) != until for name, until in others(model).items())


def stand_aside(model="", quiet=60):
    """Another program on this laptop may need the card for its own model. Wait until that model had nothing to do for a minute."""
    last, since = {}, time.time()
    while now := others(model):
        if now != last:
            last, since = now, time.time()
        elif time.time() - since > quiet:
            break
        time.sleep(3)
    IDLE.clear()
    IDLE.update(last)


def about():
    """What this ran on: the card, Ollama's version and the settings that each model comes with."""
    out = {"models": {}}
    try:
        line = subprocess.run(["nvidia-smi", "--query-gpu=name,driver_version,memory.total,power.limit", "--format=csv,noheader"], capture_output=True, text=True, timeout=10).stdout
        out["card"] = line.strip().splitlines()[0]
    except (OSError, IndexError, subprocess.TimeoutExpired):
        out["card"] = None
    with urllib.request.urlopen(URL + "/api/version", timeout=30) as answer:
        out["ollama"] = json.load(answer)["version"]
    for name, facts in models().items():
        d = post("/api/show", {"model": name})
        came_from = re.search(r"^FROM (.+)$", d.get("modelfile", ""), re.M)
        out["models"][name] = {**facts, "family": d["details"].get("family"), "from": came_from[1].split("\\")[-1][:60] if came_from else None,
                               "settings": d.get("parameters"), "system": (d.get("system") or "")[:300], "can": d.get("capabilities")}
    return out


class Card(threading.Thread):
    """Reads the watts of the graphics card twice a second while something runs."""

    def __init__(self):
        super().__init__(daemon=True)
        self.watts, self.on, self.mine = [], True, True

    def run(self):
        while self.on:
            try:
                out = subprocess.run(["nvidia-smi", "--query-gpu=power.draw", "--format=csv,noheader,nounits"], capture_output=True, text=True, timeout=5).stdout
                if self.mine:
                    self.watts.append(float(out.splitlines()[0]))
            except (OSError, ValueError, IndexError, subprocess.TimeoutExpired):
                pass
            time.sleep(0.5)

    def __enter__(self):
        self.start()
        return self

    def __exit__(self, *_):
        self.on = False
        self.join(6)

    def mean(self):
        return round(sum(self.watts) / len(self.watts), 1) if self.watts else None


def one(model, system, prompt, schema, tokens):
    body = {"model": model, "stream": False, "think": False, "format": schema, "keep_alive": "20m",
            "messages": [{"role": "system", "content": system}, {"role": "user", "content": prompt}],
            "options": {"temperature": 0, "seed": 1, "num_ctx": 4096, "num_predict": tokens}}
    try:
        d = post("/api/chat", body)
    except urllib.error.HTTPError as e:
        if e.code != 400:
            raise
        body.pop("think")                                # some models don't know that switch
        d = post("/api/chat", body)
    return {"a": d["message"]["content"], "t": round(time.time()), "s": round((d["total_duration"] - d.get("load_duration", 0)) / 1e9, 4), "read": d.get("prompt_eval_count"), "wrote": d.get("eval_count")}


def ask(job, model, system, prompts, schema, tokens=32):
    """prompts: {key: text}. Gives {key: answer} back and keeps answers/<job>.<model>.jsonl."""
    SAVED.mkdir(exist_ok=True)
    file = SAVED / f"{job}.{re.sub(r'[^A-Za-z0-9.-]', '_', model)}.jsonl"
    done = {}
    if file.exists():
        for line in file.read_text(encoding="utf-8").splitlines():
            row = json.loads(line)
            done[row["k"]] = row
    todo = [k for k in prompts if k not in done]
    if todo:
        stand_aside(model)
        one(model, system, prompts[todo[0]], schema, tokens)   # loads the model, not counted
        start, waited = time.time(), 0
        with Card() as card, file.open("a", encoding="utf-8") as out:
            for i, k in enumerate(todo, 1):
                if busy(model):
                    print("  another program uses the card, waiting", flush=True)
                    card.mine, before = False, time.time()
                    stand_aside(model)
                    one(model, system, prompts[k], schema, tokens)
                    card.mine, waited = True, waited + time.time() - before
                done[k] = {"k": k, **one(model, system, prompts[k], schema, tokens)}
                out.write(json.dumps(done[k], ensure_ascii=False) + "\n")
                if i % 200 == 0 or i == len(todo):
                    out.flush()
                    print(f"  {job}  {model}  {i}/{len(todo)}  {(time.time() - start) / i:.2f} s each", flush=True)
        with (SAVED / "card.jsonl").open("a", encoding="utf-8") as log:
            log.write(json.dumps({"job": job, "model": model, "asked": len(todo), "seconds": round(time.time() - start - waited, 1), "waited": round(waited), "watts": card.mean()}) + "\n")
        post("/api/generate", {"model": model, "keep_alive": 0})     # frees the card
    return {k: done[k] for k in prompts}


def pick(kinds):
    """An answer that has to be one of these words."""
    return {"type": "object", "properties": {"kind": {"type": "string", "enum": list(kinds)}}, "required": ["kind"]}


def field(answer, name):
    try:
        return json.loads(answer["a"])[name]
    except (ValueError, KeyError, TypeError):
        return None


def vectors(texts, model="qwen3-embedding:0.6b", batch=128):
    """One row of numbers per text, length 1, so that similar texts have a large dot product."""
    import numpy as np
    file = SAVED / f"vectors.{re.sub(r'[^A-Za-z0-9.-]', '_', model)}.npz"
    SAVED.mkdir(exist_ok=True)
    have = dict(zip(*(lambda z: (z["texts"].tolist(), z["rows"]))(np.load(file)))) if file.exists() else {}
    need = [t for t in dict.fromkeys(texts) if t not in have]
    for i in range(0, len(need), batch):
        part = need[i:i + batch]
        got = np.array(post("/api/embed", {"model": model, "input": part, "keep_alive": "10m"})["embeddings"], dtype=np.float32)
        have.update(zip(part, got / np.linalg.norm(got, axis=1, keepdims=True)))
    if need:
        np.savez(file, texts=np.array(list(have)), rows=np.stack(list(have.values())))
    return np.stack([have[t] for t in texts])


SORT = ("You sort job titles from U.S. work visa filings by the occupation the employer filed. Pick the one kind that fits best:\n"
        + "\n".join(f"- {kind}: {names}" for kind, names in KINDS.items())
        + '\n\nAnswer in JSON with the name of the kind: {"kind": "..."}')      # without this line one answer in four came back empty


def sort_titles(model, titles):
    """{title: kind}, from the title alone. None when the answer was no use."""
    got = ask("titles", model, SORT, {t: f"Job title: {t}" for t in dict.fromkeys(titles)}, pick(KINDS))
    return {t: field(a, "kind") for t, a in got.items()}
