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
        <td><span class="name">${esc(p.name)}</span></td>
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
        ${spark(p.minutes_history)}
      </div>
      <div><h4>Injury history</h4><ul class="injuries">${injuries}</ul></div>
    </div></td></tr>`;
}

function spark(values) {
  if (!values.length) return "";
  const w = 220, h = 44, max = 48;
  const step = w / Math.max(values.length - 1, 1);
  const pts = values.map((v, i) => `${(i * step).toFixed(1)},${(h - (v / max) * h).toFixed(1)}`).join(" ");
  return `<svg class="spark" width="${w}" height="${h + 16}" role="img" aria-label="Minutes in last ${values.length} games">
    <line class="spark-base" x1="0" y1="${h}" x2="${w}" y2="${h}"/>
    <polyline points="${pts}" fill="none" stroke="currentColor" stroke-width="1.5"/>
    <text x="0" y="${h + 14}" font-size="11" class="spark-label">minutes, last ${values.length} games</text>
  </svg>`;
}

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
