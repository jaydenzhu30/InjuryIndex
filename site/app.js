// Reads data/players.json (written by src/export.py) and draws the board.
const state = { players: [], sort: "risk", desc: true, showAll: false, open: null };
const PAGE = 25;

const fmtDate = (iso) => new Date(iso + "T00:00:00").toLocaleDateString("en-AU",
  { day: "numeric", month: "short", year: "numeric" });
const esc = (s) => String(s).replace(/[&<>"]/g, (c) => ({ "&": "&amp;", "<": "&lt;", ">": "&gt;", '"': "&quot;" }[c]));
const setAll = (sel, text) => document.querySelectorAll(sel).forEach((el) => (el.textContent = text));

fetch("data/players.json")
  .then((r) => r.json())
  .then((data) => {
    state.players = data.players;
    state.league = data.league_average_risk;
    const top = data.players[0];
    setAll("[data-season]", data.season);
    setAll("[data-through]", fmtDate(data.data_through));
    setAll("[data-generated]", data.generated);
    setAll("[data-league]", data.league_average_risk.toFixed(1) + "%");
    setAll("[data-count]", data.players.length);
    setAll("[data-top-risk]", top.risk.toFixed(1) + "%");
    setAll("[data-top-name]", `${top.name}, ${top.team}`);

    const teams = [...new Set(data.players.map((p) => p.team))].sort();
    document.getElementById("team").insertAdjacentHTML("beforeend",
      teams.map((t) => `<option>${esc(t)}</option>`).join(""));
    const m = location.hash.match(/^#player-(\d+)$/);   // shareable link to one player
    if (m) state.open = Number(m[1]);
    render();
  })
  .catch(() => {
    document.getElementById("rows").innerHTML =
      `<tr><td colspan="6">Couldn't load data/players.json. If you opened this file directly,
       run <code>python -m http.server</code> in the site folder and open http://localhost:8000.</td></tr>`;
  });

function filtered() {
  const q = document.getElementById("search").value.trim().toLowerCase()
    .normalize("NFD").replace(/[\u0300-\u036f]/g, "");
  const team = document.getElementById("team").value;
  let list = state.players.filter((p) =>
    (!team || p.team === team) &&
    (!q || p.name.toLowerCase().normalize("NFD").replace(/[\u0300-\u036f]/g, "").includes(q)));
  const k = state.sort;
  list.sort((a, b) => (a[k] < b[k] ? -1 : a[k] > b[k] ? 1 : 0) * (state.desc ? -1 : 1));
  return list;
}

function render() {
  const list = filtered();
  const searching = document.getElementById("search").value || document.getElementById("team").value;
  const shown = state.showAll || searching ? list : list.slice(0, PAGE);
  const max = Math.max(...state.players.map((p) => p.risk));
  document.getElementById("rows").innerHTML = shown.map((p, i) => {
    const up = p.drivers.find((d) => d.effect > 0);
    const row = `
      <tr class="player${state.open === p.id ? " open" : ""}" data-id="${p.id}">
        <td class="num">${i + 1}</td>
        <td><span class="name">${esc(p.name)}</span>${p.status ? ` <span class="status s-${p.status.status.toLowerCase()}" title="${esc(p.status.reason)} (report ${p.status.date})">${esc(p.status.status)}</span>` : ""}</td>
        <td class="team hide-sm">${esc(p.team)}</td>
        <td class="num"><span class="risk-cell">${p.risk.toFixed(1)}%
          <span class="bar"><i style="width:${(p.risk / max) * 100}%"></i></span></span></td>
        <td class="num hide-sm">${(p.risk / state.league).toFixed(1)}×</td>
        <td class="factor hide-sm">${up ? esc(up.feature) : "—"}</td>
      </tr>`;
    return state.open === p.id ? row + detail(p) : row;
  }).join("");
  const more = document.getElementById("more");
  more.hidden = searching || list.length <= PAGE;
  more.textContent = state.showAll ? "Show top 25" : `Show all ${list.length} players`;
}

function detail(p) {
  const maxEffect = Math.max(...p.drivers.map((d) => Math.abs(d.effect)), 0.01);
  const drivers = p.drivers.map((d) => `
    <li><span>${esc(d.feature)} <span class="team">${d.effect > 0 ? "raises" : "lowers"} risk</span></span>
      <span class="dbar ${d.effect > 0 ? "up" : "down"}"><i style="width:${(Math.abs(d.effect) / maxEffect) * 100}%"></i></span></li>`).join("");
  const injuries = p.injuries.length
    ? p.injuries.map((j) => `<li><time>${fmtDate(j.date)}</time>${esc(j.desc)}</li>`).join("")
    : "<li>No injuries on record.</li>";
  return `
    <tr class="detail"><td colspan="6"><div class="detail-grid">
      <div><h4>What's driving it, compared with an average player</h4><ul class="drivers">${drivers}</ul></div>
      <div><h4>Recent workload</h4>
        <dl class="facts">
          <dt>Age</dt><dd>${p.age ?? "—"}</dd>
          <dt>Minutes, last 7</dt><dd>${p.mins_avg_7}</dd>
          <dt>Days of rest</dt><dd>${p.days_rest ?? "—"}</dd>
          <dt>Injuries, past year</dt><dd>${p.injuries_365d}</dd>
          <dt>Riskier than</dt><dd>${p.percentile}% of players</dd>
        </dl>
      </div>
      <div><h4>Injury history</h4><ul class="injuries">${injuries}</ul></div>
    </div>${riskChart(p.risk_history)}</td></tr>`;
}

function riskChart(points) {
  if (!points || points.length < 2) return "";
  const small = window.innerWidth < 640;                           // phones get a narrower drawing
  const W = small ? 360 : 760, H = small ? 190 : 200, L = 44, R = 12, T = 12, B = 30;
  const peak = Math.max(...points.map((q) => q.risk), state.league) * 1.1;
  const top = Math.max(10, Math.ceil(peak / 10) * 10);               // 10, 20, 30... so ticks are round
  const x = (i) => L + (i / (points.length - 1)) * (W - L - R);
  const y = (v) => T + (1 - v / top) * (H - T - B);
  const ticks = [0, top / 2, top].map((v) => `
    <line class="grid" x1="${L}" x2="${W - R}" y1="${y(v)}" y2="${y(v)}"/>
    <text class="axis" x="${L - 8}" y="${y(v) + 4}" text-anchor="end">${v}%</text>`).join("");
  const mid = Math.floor((points.length - 1) / 2);
  const dates = [0, mid, points.length - 1].map((i, k) => `
    <text class="axis" x="${x(i)}" y="${H - 8}" text-anchor="${["start", "middle", "end"][k]}">${fmtShort(points[i].date)}</text>`).join("");
  const line = points.map((q, i) => `${x(i).toFixed(1)},${y(q.risk).toFixed(1)}`).join(" ");
  const dots = points.map((q, i) => {
    const what = q.injured === 1 ? "Injury absence began within 7 days"
      : q.injured === 0 ? "No new injury within 7 days" : "7-day window still open";
    const tip = `${fmtDate(q.date)} · ${q.risk.toFixed(1)}%${q.live ? "" : " (recalculated)"} · played ${q.mins} min · ${what}`;
    return `<circle class="dot${q.injured === 1 ? " hit" : ""}${q.live ? "" : " recalc"}" cx="${x(i).toFixed(1)}" cy="${y(q.risk).toFixed(1)}"
      r="${q.injured === 1 ? 5 : 3.5}" tabindex="0" data-tip="${esc(tip)}"><title>${esc(tip)}</title></circle>`;
  }).join("");
  return `<figure class="risk-chart">
    <figcaption><h4>Risk at each game this season</h4>
      <span class="key"><i class="k-dot"></i>as shown that day <i class="k-recalc"></i>recalculated <i class="k-hit"></i>injury within 7 days <i class="k-avg"></i>league avg</span></figcaption>
    <svg viewBox="0 0 ${W} ${H}" role="img" aria-label="Injury risk at each of ${points.length} games this season">
      ${ticks}${dates}
      <line class="avg" x1="${L}" x2="${W - R}" y1="${y(state.league)}" y2="${y(state.league)}"/>
      <polyline class="risk-line" points="${line}"/>
      ${dots}
    </svg>
    <p class="chart-note">Filled dots are the risk this site published after that game. Hollow dots are games from before daily records began, recalculated with today's model.</p>
  </figure>`;
}

const fmtShort = (iso) => new Date(iso + "T00:00:00").toLocaleDateString("en-AU", { day: "numeric", month: "short" });

// Hover (or keyboard focus) on a dot shows its numbers.
const tipEl = document.createElement("div");
tipEl.className = "chart-tip";
tipEl.hidden = true;
document.body.appendChild(tipEl);
function showTip(e) {
  const dot = e.target.closest("circle[data-tip]");
  if (!dot) return;
  tipEl.textContent = dot.dataset.tip;
  tipEl.hidden = false;
  const b = dot.getBoundingClientRect();
  tipEl.style.left = `${Math.min(window.scrollX + b.left + b.width / 2, window.scrollX + document.documentElement.clientWidth - tipEl.offsetWidth / 2 - 8)}px`;
  tipEl.style.top = `${window.scrollY + b.top - 10}px`;
}
const hideTip = (e) => { if (e.target.closest("circle[data-tip]")) tipEl.hidden = true; };
const rowsEl = document.getElementById("rows");
rowsEl.addEventListener("mouseover", showTip);
rowsEl.addEventListener("focusin", showTip);
rowsEl.addEventListener("mouseout", hideTip);
rowsEl.addEventListener("focusout", hideTip);

document.getElementById("rows").addEventListener("click", (e) => {
  const tr = e.target.closest("tr.player");
  if (!tr) return;
  const id = Number(tr.dataset.id);
  state.open = state.open === id ? null : id;
  history.replaceState(null, "", state.open ? `#player-${id}` : location.pathname);
  render();
});
document.querySelectorAll("th[data-sort]").forEach((th) => th.addEventListener("click", () => {
  const k = th.dataset.sort;
  state.desc = state.sort === k ? !state.desc : k === "risk";
  state.sort = k;
  document.querySelectorAll("th[data-sort]").forEach((x) => x.classList.toggle("sorted", x === th));
  render();
}));
document.getElementById("search").addEventListener("input", render);
document.getElementById("team").addEventListener("change", render);
document.getElementById("more").addEventListener("click", () => { state.showAll = !state.showAll; render(); });

// ---------- The lines (data/lines.json, written by src/lines.py) ----------
const linesState = { players: [], showAll: false, open: null };
const cents = (c) => `${c.toFixed(1)}¢`;
const priceCell = (c, odds) => `<td class="num">${cents(c)} <span class="odds">(${odds.toFixed(2)})</span></td>`;
const mainLine = (m) => m.lines.find((l) => l.line === m.main);

fetch("data/lines.json")
  .then((r) => (r.ok ? r.json() : Promise.reject()))
  .then((data) => {
    linesState.players = data.players.sort((a, b) => b.risk_7d - a.risk_7d);
    const specials = linesState.players.filter((p) => p.injured_7d);
    document.getElementById("specials").innerHTML = specials.map((p) => `
      <tr><td><span class="name">${esc(p.name)}</span></td><td class="team hide-sm">${esc(p.team)}</td>
        <td class="num">${p.injured_7d.fair.toFixed(1)}%</td>${priceCell(p.injured_7d.ask, p.injured_7d.odds)}</tr>`).join("");
    renderSeasonLines();
  })
  .catch(() => { document.getElementById("lines").hidden = true; });   // no lines yet: hide the section

function renderSeasonLines() {
  const list = linesState.showAll ? linesState.players : linesState.players.slice(0, PAGE);
  document.getElementById("season-lines").innerHTML = list.map((p) => {
    const g = mainLine(p.games_missed), n = mainLine(p.new_injuries);
    const row = `
      <tr class="player${linesState.open === p.id ? " open" : ""}" data-id="${p.id}">
        <td><span class="name">${esc(p.name)}</span></td><td class="num">${p.games_left}</td>
        <td class="num">${g.line}</td>${priceCell(g.ask, g.odds_yes)}${priceCell(100 - g.bid, g.odds_no)}
        <td class="num hide-sm">${n.line}</td>
        <td class="num hide-sm">${cents(n.ask)}</td><td class="num hide-sm">${cents(100 - n.bid)}</td>
      </tr>`;
    if (linesState.open !== p.id) return row;
    const alts = p.games_missed.lines.map((l) => `
      <tr><td>${l.line === p.games_missed.main ? "<strong>" + l.line + "</strong>" : l.line}</td>
        ${priceCell(l.ask, l.odds_yes)}${priceCell(100 - l.bid, l.odds_no)}</tr>`).join("");
    return row + `<tr class="detail"><td colspan="8"><div class="alt-lines">
      <h4>Games missed: alternate lines · expected ${p.expected_games_missed} games</h4>
      <table class="agate"><thead><tr><th>Line</th><th class="num">Over</th><th class="num">Under</th></tr></thead>
      <tbody>${alts}</tbody></table></div></td></tr>`;
  }).join("");
  const more = document.getElementById("more-lines");
  more.hidden = linesState.players.length <= PAGE;
  more.textContent = linesState.showAll ? "Show top 25" : `Show all ${linesState.players.length} players`;
}

document.getElementById("season-lines").addEventListener("click", (e) => {
  const tr = e.target.closest("tr.player");
  if (!tr) return;
  const id = Number(tr.dataset.id);
  linesState.open = linesState.open === id ? null : id;
  renderSeasonLines();
});
document.getElementById("more-lines").addEventListener("click", () => {
  linesState.showAll = !linesState.showAll;
  renderSeasonLines();
});
