/* Draws the charts from the numbers page.py puts in the page. */
(function () {
  "use strict";
  const R = JSON.parse(document.getElementById("numbers").textContent), $ = (id) => document.getElementById(id);
  const mean = (v) => v.reduce((a, b) => a + b, 0) / v.length;
  const pct = (v) => (v * 100).toFixed(1) + "%", whole = (v) => Math.round(v * 100) + "%", n0 = (v) => v.toLocaleString("en-US");
  const narrow = matchMedia("(max-width: 640px)").matches;             // fewer labels under a chart on a phone
  const short = (name) => R.names[name] || name;
  const nums = (host, cols, rows) => {
    const d = GB.el("details", "nums", "<summary>The numbers</summary>"), box = GB.el("div", "scroll"), t = GB.el("table");
    GB.table(t, cols, rows); box.append(t); d.append(box); host.after(d);
  };
  const keys = (host, series) => { host.innerHTML = series.map((s) => `<span style="--k:${s.color}${s.dash ? ";--s:dashed" : ""}">${GB.esc(s.name)}</span>`).join(""); };

  // 1. leak
  const leak = R["1_leak"], look = Object.entries(leak.looks), hue = ["var(--grey)", "var(--c4)", "var(--c2)", "var(--red)"];
  const s1 = look.map(([name, v], i) => ({ name, values: v, color: hue[i], dots: true, width: 3 }));
  GB.lineChart($("leak"), { x: leak.shares.map((s) => whole(s) + " leaked"), series: s1, y: { min: 0.5, max: 1, step: 0.05, every: 2, fmt: whole }, ticks: leak.shares.map((s, i) => ({ i, label: whole(s) })), height: 380,
    label: "Score on the test titles against the share of them that slipped into the training part", tip: (i) => `<b>${whole(leak.shares[i])} leaked</b>` + s1.map((s) => `<br>${GB.esc(s.name)} ${pct(s.values[i])}`).join("") });
  keys($("leak-keys"), s1);
  nums($("leak-keys"), [{ name: "Leaked" }, ...s1.map((s) => ({ name: s.name, right: true }))], leak.shares.map((x, i) => [whole(x), ...s1.map((s) => pct(s.values[i]))]));

  // 2. remember
  const mem = R["2_remember"], years = [...new Set(mem.months.map((m) => m.slice(0, 4)))];
  const middle = (v) => { const a = v.filter((x) => x !== null).sort((p, q) => p - q); return a.length ? (a[(a.length - 1) >> 1] + a[a.length >> 1]) / 2 : null; };
  const byYear = (miss) => years.map((y) => middle(miss.filter((_, i) => mem.months[i].startsWith(y))));
  const paintMemory = (name) => {
    const m = mem.models[name], top = 20, cut = (v) => v.map((x) => (x === null ? null : Math.min(x, top)));
    const s = [{ name: "No numbers given", values: byYear(m.blank), color: "var(--red)" }, { name: "36 months, real name", values: byYear(m.named), color: "var(--c1)" }, { name: "36 months, in disguise", values: byYear(m.hidden), color: "var(--c2)" }];
    GB.lineChart($("memory"), { x: years, series: s.map((q) => ({ ...q, values: cut(q.values), dots: true })), y: { min: 0, max: top, step: 2, every: 2, fmt: (v) => v + "%", zero: true }, ticks: years.map((y, i) => ({ i, label: y })).filter((t) => t.i % (narrow ? 4 : 2) === 0),
      height: 340, label: `Middle miss of ${short(name)} by year`, tip: (i) => `<b>${years[i]}</b>` + s.map((q) => `<br>${q.name} ${q.values[i] === null ? "no answer" : q.values[i].toFixed(1) + "% off"}`).join("") });
    keys($("memory-keys"), s);
  };
  const pick = $("memory-model");
  pick.innerHTML = Object.keys(mem.models).map((m) => `<option value="${GB.esc(m)}">${GB.esc(short(m))}</option>`).join("");
  pick.value = R.show.memory; pick.addEventListener("change", () => paintMemory(pick.value)); paintMemory(pick.value);

  // 3. cost
  const cost = Object.entries(R["3_cost"].models).sort((a, b) => a[1].seconds - b[1].seconds);
  GB.table($("cost"), [{ name: "Model" }, { name: "Titles a minute", right: true }, { name: "Watts", right: true }, { name: "Power for a million titles", right: true }, { name: "Right", right: true }],
    cost.map(([m, c]) => [short(m), n0(Math.round(60 / c.seconds)), Math.round(c.watts), "$" + c["dollars per million"].toFixed(2), pct(c.accuracy)]));

  // 4. worth
  const worth = R["4_worth"], lr = worth.curves["Logistic regression"], rf = worth.curves["Random forest"], pad = (v) => lr.map((_, i) => (i < v.length ? v[i] : null));
  const ranked = Object.entries(worth.models).sort((a, b) => b[1].accuracy - a[1].accuracy), [best, top] = ranked[0];
  const s4 = [{ name: `${short(best)}, no examples`, values: lr.map(() => top.accuracy), color: "var(--c1)" }, { name: "Logistic regression", values: lr.map((r) => mean(r[1])), color: "var(--c2)" }, { name: "Random forest", values: pad(rf.map((r) => mean(r[1]))), color: "var(--c4)" }, { name: "Random forest on the filings it learned from", values: pad(rf.map((r) => mean(r[2]))), color: "var(--c4)", dash: "6 7" }];
  const kilo = (n) => (n >= 1000 ? Math.round(n / 1000) + "k" : String(n));
  GB.lineChart($("worth"), { x: lr.map((r) => n0(r[0]) + " filings"), series: s4.map((s, i) => ({ ...s, dots: i > 0 && !s.dash })), y: { min: 0.5, max: 1, step: 0.05, every: 2, fmt: whole }, ticks: lr.map((r, i) => ({ i, label: kilo(r[0]) })).filter((t) => !narrow || [0, 2, 4, lr.length - 1].includes(t.i)), height: 380, label: "Share of later filings sorted right against the number of labeled filings a model learned from" });
  keys($("worth-keys"), s4);
  GB.table($("models"), [{ name: "AI model, no examples" }, { name: "Size", right: true }, { name: "Right", right: true }, { name: "Filings to match it", right: true }],
    ranked.map(([m, r]) => [short(m), r.gb.toFixed(1) + " GB", pct(r.accuracy), r.worth === null ? "more than all" : r.worth <= 100 ? "under 100" : "about " + n0(Number(r.worth.toPrecision(2)))]));

  // 5. student
  const st = R["5_student"], a = st.students["the AI model's labels"], f = st.students["the filed labels"];
  const s5 = [{ name: `Small net, taught by ${short(st.teacher)}`, values: a.map((r) => mean(r[1])), color: "var(--red)" }, { name: "Small net, taught with the filed labels", values: f.map((r) => mean(r[1])), color: "var(--c2)" }, { name: `${short(st.teacher)} itself`, values: a.map(() => st["teacher score"]), color: "var(--grey)", dash: "6 7" }];
  const lo = Math.floor(Math.min(...s5.flatMap((s) => s.values)) * 20) / 20 - 0.05;
  GB.lineChart($("student"), { x: a.map((r) => n0(r[0]) + " titles"), series: s5.map((s) => ({ ...s, dots: !s.dash })), y: { min: Math.max(0, lo), max: 0.85, step: 0.05, every: 1, fmt: whole }, ticks: a.map((r, i) => ({ i, label: n0(r[0]) })), height: 340, label: "Share of later filings sorted right against the number of titles in the lesson" });
  keys($("student-keys"), s5);
})();
