// InjuryIndex Markets: play-money trading on the model's injury lines.
// Prices come from data/lines.json (written by src/lines.py). When Supabase is configured
// (config.js), the same markets are traded through database functions that check every
// balance and limit; the browser can't change balances itself.

const cfg = window.INJURYINDEX_CONFIG || {};
const LIVE = Boolean(cfg.supabaseUrl && cfg.supabaseAnonKey);
const PAGE = 40;
const KIND = {
  injured_7d: { label: "Injured in the next 7 days", yes: "Yes", no: null, prefix: "7d" },
  games_missed: { label: "Games missed, rest of season", yes: "Over", no: "Under", prefix: "gm" },
  new_injuries: { label: "New injuries, rest of season", yes: "Over", no: "Under", prefix: "inj" },
};

const $ = (s, el = document) => el.querySelector(s);
const esc = (s) => String(s ?? "").replace(/[&<>"']/g, (c) => ({ "&": "&amp;", "<": "&lt;", ">": "&gt;", '"': "&quot;", "'": "&#39;" }[c]));
const coins = (n) => Math.round(n).toLocaleString("en-US");
const cents = (n) => `${(+n).toFixed(1)}¢`;
const odds = (price) => (100 / price).toFixed(2);

const state = {
  lines: null, markets: new Map(), byPlayer: new Map(),
  sb: null, user: null, profile: null, positions: [],
  tab: "specials", query: "", team: "", sort: "risk", shown: PAGE, expanded: new Set(),
  sel: null,                    // { market, side }
};

// ---------- data ----------
function openingDay(lines) {
  const d = new Date(lines.data_through.slice(0, 10) + "T00:00:00Z");
  d.setUTCDate(d.getUTCDate() + 1);
  return d.toISOString().slice(0, 10);
}

function marketsFromLines(lines) {
  // Same ids and prices as src/publish_markets.py writes to the database.
  const day = openingDay(lines), season = lines.season.slice(0, 4);
  const out = new Map();
  for (const p of lines.players) {
    const base = { player_id: p.id, player_name: p.name, team: p.team, status: "open", opened_on: day };
    if (p.injured_7d) {
      const y = p.injured_7d;
      const id = `7d-${p.id}-${day}`;
      out.set(id, { ...base, id, kind: "injured_7d", line: null, fair: y.fair, ask: y.ask,
        bid: y.bid ?? Math.max(0.1, y.ask - 6), allow_no: false });
    }
    for (const kind of ["games_missed", "new_injuries"]) {
      for (const l of p[kind].lines) {
        const id = `${KIND[kind].prefix}-${season}-${day}-${p.id}-${l.line.toFixed(1)}`;
        out.set(id, { ...base, id, kind, line: l.line, fair: l.fair, bid: l.bid, ask: l.ask, allow_no: true });
      }
    }
  }
  return out;
}

async function loadLines() {
  const r = await fetch("data/lines.json", { cache: "no-cache" });
  if (!r.ok) throw new Error("Couldn't load today's lines");
  state.lines = await r.json();
  state.byPlayer = new Map(state.lines.players.map((p) => [p.id, p]));
  state.markets = marketsFromLines(state.lines);
  document.querySelectorAll("[data-generated]").forEach((el) => (el.textContent = state.lines.generated + " UTC"));
  document.querySelectorAll("[data-season]").forEach((el) => (el.textContent = state.lines.season));
}

async function loadLiveMarkets() {
  // The database is the source of truth for what's tradable and at what price.
  const live = new Map();
  for (let from = 0; ; from += 1000) {
    const { data, error } = await state.sb.from("markets").select("*").eq("status", "open").range(from, from + 999);
    if (error) throw error;
    data.forEach((m) => live.set(m.id, m));
    if (data.length < 1000) break;
  }
  if (live.size) {
    for (const [id, m] of state.markets) {
      const db = live.get(id);
      if (db) state.markets.set(id, { ...m, ...db, line: db.line == null ? null : +db.line, bid: +db.bid, ask: +db.ask });
      else state.markets.set(id, { ...m, status: "pending" });
    }
  } else {
    // Today's prices haven't been published yet: show them, but don't allow trades.
    for (const m of state.markets.values()) m.status = "pending";
  }
}

async function loadAccount() {
  if (!state.sb) return;
  const { data: { session } } = await state.sb.auth.getSession();
  state.user = session?.user || null;
  if (!state.user) { state.profile = null; state.positions = []; return; }
  const [{ data: prof }, { data: pos }] = await Promise.all([
    state.sb.from("profiles").select("*").eq("user_id", state.user.id).maybeSingle(),
    state.sb.from("positions").select("*, markets(*)").eq("user_id", state.user.id),
  ]);
  state.profile = prof;
  state.positions = (pos || []).filter((p) => p.qty > 0 || p.payout != null);
}

const held = (marketId, side) => state.positions.find((p) => p.market_id === marketId && p.side === side && p.qty > 0);

// ---------- pricing helpers ----------
function buyPrice(m, side) { return side === "yes" ? +m.ask : 100 - +m.bid; }
function sellPrice(m, side) { return side === "yes" ? +m.bid : 100 - +m.ask; }
function sideLabel(m, side) { return side === "yes" ? KIND[m.kind].yes : KIND[m.kind].no; }
function title(m, side) {
  if (m.kind === "injured_7d") return `${m.player_name} to start an injury absence in the next 7 days`;
  const what = m.kind === "games_missed" ? "games missed" : "new injuries";
  return `${m.player_name} ${side ? sideLabel(m, side).toLowerCase() + " " : ""}${(+m.line).toFixed(1)} ${what}`;
}

function priceButton(m, side, compact = false) {
  const p = buyPrice(m, side);
  const on = state.sel && state.sel.market.id === m.id && state.sel.side === side ? " on" : "";
  const label = compact ? sideLabel(m, side) : `${sideLabel(m, side)}`;
  return `<button type="button" class="px ${side}${on}" data-market="${esc(m.id)}" data-side="${side}"
    aria-label="Buy ${esc(label)} on ${esc(title(m))} at ${cents(p)}">
    <span class="lab">${esc(label)}</span><span class="p">${cents(p)}</span><span class="o">${odds(p)}</span></button>`;
}

// ---------- rendering ----------
function render() {
  document.querySelectorAll(".tab").forEach((t) => t.setAttribute("aria-selected", String(t.dataset.tab === state.tab)));
  const panel = $("#panel");
  if (!state.lines) { panel.innerHTML = `<div class="empty">Loading today's lines…</div>`; return; }
  if (state.tab === "specials") panel.innerHTML = renderSpecials();
  else if (state.tab === "portfolio") panel.innerHTML = renderPortfolio();
  else if (state.tab === "leaderboard") { panel.innerHTML = `<div class="empty">Loading the leaderboard…</div>`; renderLeaderboard(); }
  else panel.innerHTML = renderOverUnder(state.tab);
  renderAccount();
}

function renderSpecials() {
  const ms = [...state.markets.values()].filter((m) => m.kind === "injured_7d")
    .sort((a, b) => b.fair - a.fair);
  if (!ms.length) return `<div class="empty">No 7-day specials today.</div>`;
  return `<p class="blurb">The ${ms.length} healthy players the model rates most likely to start a new injury
    absence in the next 7 days. Yes only, like a sportsbook special: if he does, each contract pays 100 coins.</p>
    <div class="cards">${ms.map((m) => {
      const p = state.byPlayer.get(m.player_id);
      return `<article class="card"><div><div class="nm">${esc(m.player_name)}</div><div class="tm">${esc(m.team)}</div></div>
        <div class="meter" aria-hidden="true"><i style="width:${Math.min(100, m.fair * 2)}%"></i></div>
        <div class="row"><span>Model risk</span><b>${m.fair.toFixed(1)}%</b></div>
        <div class="row"><span>Games left</span><b>${p ? p.games_left : "—"}</b></div>
        ${priceButton(m, "yes")}${holdingNote(m)}</article>`;
    }).join("")}</div>`;
}

function holdingNote(m) {
  const hs = ["yes", "no"].map((s) => held(m.id, s)).filter(Boolean);
  return hs.map((h) => `<div class="row"><span>You hold</span><b>${h.qty} ${esc(sideLabel(m, h.side))}</b></div>`).join("");
}

function renderOverUnder(kind) {
  const what = kind === "games_missed" ? "games missed" : "new injury absences";
  let players = state.lines.players.filter((p) => p[kind].lines.length);
  const q = state.query.trim().toLowerCase();
  if (q) players = players.filter((p) => p.name.toLowerCase().includes(q) || p.team.toLowerCase().includes(q));
  if (state.team) players = players.filter((p) => p.team === state.team);
  const sorters = {
    risk: (a, b) => b.risk_7d - a.risk_7d,
    line: (a, b) => b[kind].main - a[kind].main,
    name: (a, b) => a.name.localeCompare(b.name),
  };
  players.sort(sorters[state.sort]);
  const teams = [...new Set(state.lines.players.map((p) => p.team))].sort();
  const season = state.lines.season;
  const rows = players.slice(0, state.shown).map((p) => {
    const day = openingDay(state.lines);
    const id = (line) => `${KIND[kind].prefix}-${season.slice(0, 4)}-${day}-${p.id}-${line.toFixed(1)}`;
    const main = state.markets.get(id(p[kind].main));
    const open = state.expanded.has(p.id);
    const alts = open ? p[kind].lines.filter((l) => l.line !== p[kind].main).map((l) => {
      const m = state.markets.get(id(l.line));
      return `<tr class="alt"><td></td><td class="line-cell">${l.line.toFixed(1)}</td>
        <td><div class="pair">${priceButton(m, "yes", true)}${priceButton(m, "no", true)}</div></td><td></td></tr>`;
    }).join("") : "";
    return `<tr><td class="player"><b>${esc(p.name)}</b><small>${esc(p.team)} · ${p.games_left} games left · model avg ${kind === "games_missed" ? p.expected_games_missed : "—"}</small></td>
      <td class="line-cell">${p[kind].main.toFixed(1)}</td>
      <td><div class="pair">${priceButton(main, "yes", true)}${priceButton(main, "no", true)}</div></td>
      <td><button type="button" class="expand" data-expand="${p.id}" aria-expanded="${open}"
        aria-label="${open ? "Hide" : "Show"} alternate lines for ${esc(p.name)}">${open ? "−" : "+"}</button></td></tr>${alts}`;
  }).join("");
  return `<p class="blurb">Over/Under on ${what} from ${openingDay(state.lines)} to the end of the ${season} regular season,
    from 5,000 simulated seasons per player. Press + for alternate lines.</p>
    <div class="controls">
      <input type="search" id="q" placeholder="Search player or team" value="${esc(state.query)}" aria-label="Search player or team">
      <select id="team" aria-label="Team"><option value="">All teams</option>${teams.map((t) =>
        `<option${t === state.team ? " selected" : ""}>${esc(t)}</option>`).join("")}</select>
      <select id="sort" aria-label="Sort by">
        <option value="risk"${state.sort === "risk" ? " selected" : ""}>Sort: highest risk</option>
        <option value="line"${state.sort === "line" ? " selected" : ""}>Sort: biggest line</option>
        <option value="name"${state.sort === "name" ? " selected" : ""}>Sort: name</option></select>
    </div>
    <div class="scroll"><table class="mk"><thead><tr><th>Player</th><th style="text-align:center">Line</th>
      <th class="num">Buy · price · odds</th><th></th></tr></thead><tbody>${rows ||
      `<tr><td colspan="4" class="empty">No players match.</td></tr>`}</tbody></table></div>
    ${players.length > state.shown ? `<p><button class="btn" type="button" id="more">Show more (${players.length - state.shown} left)</button></p>` : ""}`;
}

function renderPortfolio() {
  if (!LIVE) return `<div class="empty">Accounts aren't switched on yet. Prices are shown read-only for now.</div>`;
  if (!state.user) return `<div class="empty">Sign in or create an account to get 1,000 play coins and start trading.
    <p><button class="btn buy" type="button" data-open-auth="signup">Create account</button></p></div>`;
  const open = state.positions.filter((p) => p.qty > 0 && p.markets && p.markets.status !== "settled");
  const settled = state.positions.filter((p) => p.payout != null);
  const value = open.reduce((s, p) => s + p.qty * sellPrice(p.markets, p.side), 0);
  const bal = +(state.profile?.balance ?? 0);
  const refill = bal < 10 && !open.length;
  const row = (p) => {
    const m = p.markets, now = p.qty * sellPrice(m, p.side), pl = now - +p.cost;
    const tradable = m.status === "open";
    return `<tr><td class="player"><b>${esc(title(m))}</b><small>${esc(KIND[m.kind].label)} · opened ${esc(m.opened_on)}</small></td>
      <td><span class="pill ${p.side}">${esc(sideLabel(m, p.side))}</span></td>
      <td class="num">${p.qty}</td><td class="num">${cents(+p.cost / p.qty)}</td>
      <td class="num">${coins(now)}</td><td class="num ${pl >= 0 ? "up" : "down"}">${pl >= 0 ? "+" : ""}${coins(pl)}</td>
      <td>${tradable ? `<button class="btn ghost" type="button" data-market="${esc(m.id)}" data-side="${p.side}" data-sell="1">Sell</button>`
        : `<small class="who">${m.status === "closed" ? "awaiting result" : ""}</small>`}</td></tr>`;
  };
  return `<div class="summary">
      <div class="stat"><span>Coins</span><b>${coins(bal)}</b></div>
      <div class="stat"><span>Open positions (sell value)</span><b>${coins(value)}</b></div>
      <div class="stat"><span>Net worth</span><b>${coins(bal + value)}</b></div>
      <div class="stat"><span>Refills used</span><b>${state.profile?.refills ?? 0}</b></div>
    </div>
    ${refill ? `<p class="notice">Out of coins? <button class="btn buy" type="button" id="refill">Refill to 500</button></p>` :
      bal < 10 ? `<p class="notice">You're nearly out of coins. A refill to 500 unlocks once your open positions settle.</p>` : ""}
    <h3 class="section-title">Open positions</h3>
    ${open.length ? `<div class="scroll"><table class="mk"><thead><tr><th>Market</th><th>Side</th><th class="num">Qty</th>
      <th class="num">Avg price</th><th class="num">Value now</th><th class="num">P/L</th><th></th></tr></thead>
      <tbody>${open.map(row).join("")}</tbody></table></div>` : `<div class="empty">No open positions. Pick a price to start.</div>`}
    <h3 class="section-title">Settled</h3>
    ${settled.length ? `<div class="scroll"><table class="mk"><thead><tr><th>Market</th><th>Side</th><th>Result</th><th class="num">Paid</th></tr></thead>
      <tbody>${settled.map((p) => `<tr><td class="player"><b>${esc(title(p.markets))}</b></td>
        <td><span class="pill ${p.side}">${esc(sideLabel(p.markets, p.side))}</span></td>
        <td>${+p.payout > 0 ? "Won" : "Lost"}</td><td class="num">${coins(+p.payout)}</td></tr>`).join("")}</tbody></table></div>`
      : `<div class="empty">Nothing settled yet. 7-day markets settle about 8 days after they open.</div>`}`;
}

async function renderLeaderboard() {
  const panel = $("#panel");
  if (!LIVE) { panel.innerHTML = `<div class="empty">The leaderboard starts once accounts are switched on.</div>`; return; }
  const { data, error } = await state.sb.rpc("leaderboard");
  if (state.tab !== "leaderboard") return;
  if (error) { panel.innerHTML = `<div class="empty">Couldn't load the leaderboard.</div>`; return; }
  const me = state.profile?.username;
  panel.innerHTML = `<p class="blurb">Net worth = coins plus open positions at the price we'd buy them back. Everyone starts with 1,000.</p>
    <div class="scroll"><table class="mk"><thead><tr><th class="num">#</th><th>Trader</th><th class="num">Net worth</th><th class="num">Refills</th></tr></thead>
    <tbody>${(data || []).map((r, i) => `<tr class="${r.username === me ? "me" : ""}"><td class="num">${i + 1}</td>
      <td>${esc(r.username)}</td><td class="num">${coins(+r.net_worth)}</td><td class="num">${r.refills}</td></tr>`).join("") ||
      `<tr><td colspan="4" class="empty">No traders yet. Be the first.</td></tr>`}</tbody></table></div>`;
}

function renderAccount() {
  const el = $("#account");
  if (!LIVE) { el.innerHTML = `<span class="who">Trading opens soon</span>`; return; }
  if (!state.user) {
    el.innerHTML = `<button class="btn ghost" type="button" data-open-auth="signin">Sign in</button>
      <button class="btn buy" type="button" data-open-auth="signup">Create account</button>`;
    return;
  }
  el.innerHTML = `<span class="who">${esc(state.profile?.username || "")}</span>
    <span class="balance" aria-label="Balance">${coins(state.profile?.balance ?? 0)}<small>coins</small></span>
    <button class="btn ghost" type="button" id="signout">Sign out</button>`;
}

// ---------- trade ticket ----------
function openTicket(marketId, side) {
  const m = state.markets.get(marketId) || state.positions.find((p) => p.market_id === marketId)?.markets;
  if (!m) return;
  state.sel = { market: m, side };
  $("#ticket-empty").hidden = true;
  $("#ticket-form").hidden = false;
  $("#t-kind").textContent = KIND[m.kind].label;
  $("#t-title").textContent = title(m);
  const sides = m.allow_no ? ["yes", "no"] : ["yes"];
  $("#t-sides").innerHTML = sides.map((s) => {
    const p = buyPrice(m, s);
    return `<button type="button" role="radio" aria-checked="${s === side}" class="px ${s}${s === side ? " on" : ""}" data-pick="${s}">
      <span class="lab">${esc(sideLabel(m, s))}</span><span class="p">${cents(p)}</span><span class="o">${odds(p)}</span></button>`;
  }).join("");
  $("#t-msg").textContent = "";
  $("#t-msg").className = "t-msg";
  updateTicket();
  document.querySelectorAll(".px.on").forEach((b) => !b.closest("#t-sides") && b.classList.remove("on"));
  document.querySelectorAll(`.px[data-market="${CSS.escape(m.id)}"][data-side="${side}"]`).forEach((b) => b.classList.add("on"));
  if (window.matchMedia("(max-width: 860px)").matches) $("#ticket").scrollIntoView({ behavior: "smooth" });
}

function qty() {
  const n = Math.floor(+$("#t-qty").value);
  return Number.isFinite(n) ? Math.min(100, Math.max(1, n)) : 1;
}

function updateTicket() {
  if (!state.sel) return;
  const { market: m, side } = state.sel, n = qty(), p = buyPrice(m, side);
  $("#t-price").textContent = `${cents(p)} · ${odds(p)}`;
  $("#t-cost").textContent = `${coins(p * n)} coins`;
  $("#t-payout").textContent = `${coins(100 * n)} coins`;
  $("#t-profit").textContent = `+${coins((100 - p) * n)} coins`;
  const buy = $("#t-buy");
  buy.textContent = `Buy ${n} ${sideLabel(m, side)} · ${coins(p * n)} coins`;
  buy.classList.toggle("no", side === "no");
  const tradable = m.status === "open";
  buy.disabled = !tradable;
  if (!LIVE) buy.textContent = "Trading opens soon";
  else if (m.status === "pending") buy.textContent = "Today's prices open shortly";
  else if (!tradable) buy.textContent = "This market is closed";
  const h = held(m.id, side);
  $("#t-holding").hidden = !h;
  if (h) {
    const sp = sellPrice(m, side);
    $("#t-held").textContent = `You hold ${h.qty} · sell at ${cents(sp)}`;
    $("#t-sell").textContent = `Sell ${Math.min(n, h.qty)} · ${coins(sp * Math.min(n, h.qty))} coins`;
    $("#t-sell").disabled = !tradable;
  }
}

function ticketMessage(text, ok) {
  const el = $("#t-msg");
  el.textContent = text;
  el.className = `t-msg ${ok ? "ok" : "err"}`;
}

async function trade(sell) {
  if (!LIVE || !state.sel) return;
  if (!state.user) { openAuth("signup"); return; }
  const { market: m, side } = state.sel;
  let n = qty();
  if (sell) n = -Math.min(n, held(m.id, side)?.qty || 0);
  const btn = sell ? $("#t-sell") : $("#t-buy");
  btn.disabled = true;
  const { error } = await state.sb.rpc("trade", { p_market: m.id, p_side: side, p_qty: n });
  if (error) { ticketMessage(cleanError(error), false); btn.disabled = false; return; }
  await loadAccount();
  ticketMessage(sell ? `Sold ${-n}.` : `Bought ${n} ${sideLabel(m, side)}.`, true);
  render();
  updateTicket();
}

function cleanError(e) { return (e?.message || "Something went wrong").replace(/^.*?:\s(?=[A-Z])/, ""); }

// ---------- auth ----------
let authMode = "signin";
function openAuth(mode) {
  authMode = mode;
  document.querySelectorAll(".auth-tabs button").forEach((b) => b.setAttribute("aria-selected", String(b.dataset.mode === mode)));
  $("#a-username-row").hidden = mode !== "signup";
  $("#a-username").required = mode === "signup";
  $("#a-password").autocomplete = mode === "signup" ? "new-password" : "current-password";
  $("#a-submit").textContent = mode === "signup" ? "Create account" : "Sign in";
  $("#a-note").textContent = mode === "signup" ? "New accounts start with 1,000 coins. Play money only." : "Welcome back.";
  $("#a-msg").textContent = "";
  const d = $("#auth");
  if (!d.open) d.showModal();
  (mode === "signup" ? $("#a-email") : $("#a-email")).focus();
}

async function submitAuth(e) {
  e.preventDefault();
  const email = $("#a-email").value.trim(), password = $("#a-password").value;
  const msg = $("#a-msg");
  msg.className = "t-msg";
  msg.textContent = authMode === "signup" ? "Creating your account…" : "Signing in…";
  let res;
  if (authMode === "signup") {
    const username = $("#a-username").value.trim();
    if (!/^[A-Za-z0-9_]{3,20}$/.test(username)) { msg.className = "t-msg err"; msg.textContent = "Usernames are 3–20 letters, numbers or _."; return; }
    res = await state.sb.auth.signUp({ email, password, options: { data: { username } } });
    if (!res.error && !res.data.session) {
      msg.className = "t-msg ok";
      msg.textContent = "Check your email for a link to confirm your account, then sign in.";
      return;
    }
  } else {
    res = await state.sb.auth.signInWithPassword({ email, password });
  }
  if (res.error) { msg.className = "t-msg err"; msg.textContent = res.error.message; return; }
  $("#auth").close();
  await loadAccount();
  render();
  updateTicket();
}

// ---------- events ----------
function wire() {
  document.addEventListener("click", async (e) => {
    const t = e.target.closest("button");
    if (!t) return;
    if (t.classList.contains("tab")) { state.tab = t.dataset.tab; state.shown = PAGE; render(); return; }
    if (t.dataset.pick) { openTicket(state.sel.market.id, t.dataset.pick); return; }
    if (t.dataset.market) { openTicket(t.dataset.market, t.dataset.side); return; }
    if (t.dataset.expand) {
      const id = +t.dataset.expand;
      state.expanded.has(id) ? state.expanded.delete(id) : state.expanded.add(id);
      render(); return;
    }
    if (t.dataset.openAuth) { openAuth(t.dataset.openAuth); return; }
    if (t.dataset.mode) { openAuth(t.dataset.mode); return; }
    if (t.dataset.step) { $("#t-qty").value = qty() + +t.dataset.step; updateTicket(); return; }
    switch (t.id) {
      case "more": state.shown += PAGE; render(); break;
      case "t-close": state.sel = null; $("#ticket-form").hidden = true; $("#ticket-empty").hidden = false;
        document.querySelectorAll(".px.on").forEach((b) => b.classList.remove("on")); break;
      case "t-sell": trade(true); break;
      case "a-cancel": $("#auth").close(); break;
      case "signout": await state.sb.auth.signOut(); await loadAccount(); render(); updateTicket(); break;
      case "refill": {
        const { error } = await state.sb.rpc("claim_refill");
        if (error) alertNotice(cleanError(error)); else { await loadAccount(); render(); }
        break;
      }
    }
  });
  $("#ticket-form").addEventListener("submit", (e) => { e.preventDefault(); trade(false); });
  $("#t-qty").addEventListener("input", updateTicket);
  $("#auth-form").addEventListener("submit", submitAuth);
  document.addEventListener("input", (e) => {
    if (e.target.id === "q") {
      state.query = e.target.value; state.shown = PAGE;
      const pos = e.target.selectionStart;
      render();
      const q = $("#q"); q.focus(); q.setSelectionRange(pos, pos);
    }
  });
  document.addEventListener("change", (e) => {
    if (e.target.id === "team") { state.team = e.target.value; state.shown = PAGE; render(); }
    if (e.target.id === "sort") { state.sort = e.target.value; render(); }
  });
}

function alertNotice(text) {
  const n = $("#notice");
  n.textContent = text;
  n.hidden = false;
}

async function main() {
  wire();
  render();
  try {
    await loadLines();
    if (LIVE) {
      const { createClient } = await import("https://cdn.jsdelivr.net/npm/@supabase/supabase-js@2/+esm");
      state.sb = createClient(cfg.supabaseUrl, cfg.supabaseAnonKey);
      state.sb.auth.onAuthStateChange((event) => {
        if (event === "SIGNED_IN" || event === "SIGNED_OUT") loadAccount().then(() => { render(); updateTicket(); });
      });
      await Promise.all([loadLiveMarkets(), loadAccount()]);
    } else {
      for (const m of state.markets.values()) m.status = "preview";
      alertNotice("Preview: prices update daily from the model. Accounts and trading switch on soon.");
    }
  } catch (err) {
    alertNotice(err.message || "Couldn't load the markets.");
  }
  render();
}

main();
