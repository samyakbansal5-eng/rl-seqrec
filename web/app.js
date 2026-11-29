let D, S = 1.0, K = 5, U = 0, playing = true, timer = null, t = 0;
const SVALS = [0.0, 0.5, 1.0], KVALS = [1, 3, 5];
const key = (s, k) => `${s.toFixed(1)}|${k}`;
const $ = (id) => document.getElementById(id);
const SIDES = [["supervised", "Supervised", "predicts the next click"], ["rl", "RL (MNL-Q)", "plans the whole session"]];
const HINT = { 0: "s = 0: nothing the viewer clicks changes their future, so the supervised policy is optimal (Proposition 2). RL should not win.",
  0.5: "s = 0.5: clickbait lowers satisfaction and can make the viewer leave. Long-term planning starts to pay off.",
  1: "s = 1: strong long-term effects. Clickbait quickly drives the viewer away." };

function hue(title) { let h = 0; for (const c of title) h = (h * 31 + c.charCodeAt(0)) % 360; return h; }
function poster(i, clicked, anyClick) {
  const it = D.items[i], h = hue(it.t);
  const d = document.createElement("div");
  d.className = "poster" + (it.junk ? " junk" : "") + (clicked ? " clicked" : "") + (anyClick && !clicked ? " dim" : "");
  d.style.background = `linear-gradient(160deg,hsl(${h} 55% 30%),hsl(${(h + 40) % 360} 60% 10%))`;
  if (it.junk) d.style.backgroundImage += ",repeating-linear-gradient(135deg,#0000 0 10px,#00000040 10px 20px)";
  d.innerHTML = `<span class="rt">★ ${it.r.toFixed(1)}</span>${it.junk ? '<span class="bad">CLICKBAIT</span>' : ""}` +
    `<div class="t">${it.t}</div><div class="g">${it.g.slice(0, 2).join(" · ")}</div>`;
  return d;
}
function trace(side) { return D.traces[key(S, K)][side][U]; }
function build() {
  for (const [id, name, sub] of SIDES) {
    $("scr-" + id).className = "screen" + (id === "rl" ? " rl" : "");
    $("scr-" + id).innerHTML = `<div class="over" id="over-${id}"></div>
      <div class="shead"><h3>${name}</h3><span class="tag">${sub}</span></div>
      <div class="rowtitle" id="rt-${id}">Top picks for you</div><div class="slate" id="sl-${id}"></div>
      <div class="status" id="st-${id}"></div>
      <div class="mlab"><span>Viewer satisfaction</span><span id="sv-${id}"></span></div>
      <div class="meter"><i id="mt-${id}" style="width:60%"></i></div><canvas id="cv-${id}" width="600" height="70"></canvas>
      <div class="stats"><div class="stat"><b id="c-${id}">0</b><span>clicks</span></div><div class="stat"><b id="l-${id}">0</b><span>steps watched</span></div>
      <div class="stat"><b id="j-${id}">0</b><span>clickbait clicks</span></div><div class="stat"><b id="p-${id}">–</b><span>click prob. now</span></div></div>`;
  }
}
function spark(id, tr, upto) {
  const cv = $("cv-" + id), ctx = cv.getContext("2d"), w = cv.width, h = cv.height;
  ctx.clearRect(0, 0, w, h); ctx.strokeStyle = "#444"; ctx.strokeRect(0.5, 0.5, w - 1, h - 1);
  const n = Math.max(tr.length, 8), x = (i) => 10 + (w - 20) * i / (n - 1), y = (v) => h - 8 - (h - 16) * v;
  ctx.strokeStyle = "#e50914"; ctx.lineWidth = 2; ctx.beginPath();
  for (let i = 0; i < upto; i++) { const px = x(i), py = y(tr[i].sigma); i ? ctx.lineTo(px, py) : ctx.moveTo(px, py); }
  ctx.stroke();
  for (let i = 0; i < upto; i++) if (tr[i].clicked >= 0 && D.items[tr[i].clicked].junk) { ctx.fillStyle = "#f5a524"; ctx.beginPath(); ctx.arc(x(i), y(tr[i].sigma), 4, 0, 7); ctx.fill(); }
}
function render() {
  const res = {};
  for (const [id] of SIDES) {
    const tr = trace(id), n = Math.min(t, tr.length), cur = tr[Math.max(n - 1, 0)];
    const sl = $("sl-" + id); sl.innerHTML = "";
    const over = $("over-" + id); over.classList.remove("show");
    let clicks = 0, junk = 0;
    for (let i = 0; i < n; i++) if (tr[i].clicked >= 0) { clicks++; if (D.items[tr[i].clicked].junk) junk++; }
    res[id] = { clicks, junk, len: tr.length, done: t >= tr.length };
    if (n === 0) { $("st-" + id).textContent = "Press play"; }
    else {
      for (const i of cur.slate) sl.appendChild(poster(i, i === cur.clicked, cur.clicked >= 0));
      const st = $("st-" + id);
      if (cur.clicked >= 0) { const j = D.items[cur.clicked].junk; st.innerHTML = `<span class="${j ? "bad" : "ok"}">Clicked: ${D.items[cur.clicked].t}${j ? " (clickbait)" : ""}</span>`; }
      else st.innerHTML = `<span class="no">Viewer scrolled past</span>`;
      if (cur.left || n === tr.length) st.innerHTML += ` <span class="gone">· viewer ${cur.left ? "left the app" : "hit the session cap"}</span>`;
      $("mt-" + id).style.width = (cur.sigma * 100) + "%"; $("sv-" + id).textContent = (cur.sigma * 100).toFixed(0) + "%";
      $("p-" + id).textContent = cur.p.toFixed(2);
    }
    $("c-" + id).textContent = clicks; $("l-" + id).textContent = n; $("j-" + id).textContent = junk;
    spark(id, tr, n);
    if (t > tr.length) { over.innerHTML = `Viewer left after ${tr.length} step${tr.length===1?"":"s"}<small>${clicks} click${clicks===1?"":"s"} · ${junk} clickbait</small>`; over.classList.add("show"); }
  }
  const v = $("verdict"), a = res.supervised, b = res.rl;
  if (a.done && b.done && t > Math.max(a.len, b.len)) {
    const dc = b.clicks - a.clicks, dl = b.len - a.len;
    v.innerHTML = `<b>Result for this viewer:</b> supervised got ${a.clicks} click${a.clicks===1?"":"s"} over ${a.len} step${a.len===1?"":"s"} (${a.junk} clickbait); RL got ${b.clicks} clicks over ${b.len} steps (${b.junk} clickbait). ` +
      (dc > 0 ? `RL wins by ${dc} click${dc > 1 ? "s" : ""}` : dc < 0 ? `Supervised wins by ${-dc} click${dc < -1 ? "s" : ""}` : "It is a tie on clicks") + `, and kept the viewer ${dl >= 0 ? dl + " steps longer" : (-dl) + " steps shorter"}. One viewer is anecdote; see the averages below.`;
    v.classList.add("show");
  } else v.classList.remove("show");
}
function tick() {
  const mx = Math.max(trace("supervised").length, trace("rl").length) + 1;
  if (t < mx) { t++; render(); } else { playing = false; $("play").textContent = "Replay"; clearInterval(timer); }
}
function schedule() { clearInterval(timer); if (playing) timer = setInterval(tick, +$("speed").value); }
function restart() { t = 0; playing = true; $("play").textContent = "Pause"; render(); schedule(); }
function pills(id, vals, cur, fmt, on) {
  const el = $(id); el.innerHTML = "";
  vals.forEach((v) => { const b = document.createElement("button"); b.className = "pill" + (v === cur ? " on" : ""); b.textContent = fmt(v);
    b.onclick = () => { on(v); }; el.appendChild(b); });
}
function controls() {
  pills("pill-s", SVALS, S, (v) => v.toFixed(1), (v) => { S = v; update(); });
  pills("pill-k", KVALS, K, (v) => v, (v) => { K = v; update(); });
  pills("pill-u", D.users.map((_, i) => i), U, (i) => "Viewer " + (i + 1), (i) => { U = i; update(); });
  $("hint").textContent = HINT[S];
}
function avg() {
  const a = D.avg[key(S, K)];
  $("avg-sub").textContent = `Slate size K = ${K}, long-term effect strength s = ${S.toFixed(1)}. Bars are means over 300 held-out viewers.`;
  const defs = [["clicks", "return", "Clicks per session (higher is better)"], ["length", "length", "Session length in steps (higher is better)"],
    ["junk", "junk_clicks", "Clickbait clicks per session (lower is better)"], ["ctr", "ctr_first", "First-slate click probability (short-term)"]];
  $("avg-bars").innerHTML = defs.map(([, m, title]) => { const mx = Math.max(a.supervised[m], a.rl[m]) * 1.05 || 1;
    return `<div class="bar"><h4>${title}</h4>` + SIDES.map(([id, nm]) => `<div class="brow"><span>${nm}</span><div class="btrack"><i class="${id === "rl" ? "rl" : ""}" style="width:${100 * a[id][m] / mx}%"></i></div><b>${a[id][m].toFixed(2)}</b></div>`).join("") + "</div>"; }).join("");
}
function heat() {
  const ss = ["0.0", "0.25", "0.5", "1.0"], ks = [1, 3, 5], h = $("heat"); h.innerHTML = "";
  const hd = (txt) => { const d = document.createElement("div"); d.className = "hc hd"; d.textContent = txt; h.appendChild(d); };
  hd(""); ss.forEach((s) => hd("s = " + s));
  ks.forEach((k) => { hd("K = " + k); ss.forEach((s) => {
    const r = D.regime[`${s}|${k}`], g = 100 * r.reduce((z, x) => z + x.mnlq.return / x.supervised.return - 1, 0) / r.length;
    const c = document.createElement("div"); c.className = "hc" + (+s === S && k === K ? " sel" : ""); c.textContent = (g >= 0 ? "+" : "") + g.toFixed(0) + "%";
    const a = Math.min(Math.abs(g) / 50, 1); c.style.background = g >= 0 ? `rgba(70,140,255,${0.15 + 0.85 * a})` : `rgba(229,9,20,${0.15 + 0.85 * a})`;
    if (SVALS.includes(+s)) c.onclick = () => { S = +s; K = k; update(); document.getElementById("live").scrollIntoView(); };
    else c.style.cursor = "default";
    h.appendChild(c); }); });
}
function update() { controls(); avg(); heat(); build(); restart(); }
fetch("data.json").then((r) => r.json()).then((d) => {
  D = d;
  $("play").onclick = () => { if ($("play").textContent === "Replay") return restart(); playing = !playing; $("play").textContent = playing ? "Pause" : "Play"; schedule(); };
  $("step").onclick = () => { playing = false; $("play").textContent = "Play"; clearInterval(timer); tick(); };
  $("restart").onclick = restart; $("speed").onchange = schedule;
  update();
});
