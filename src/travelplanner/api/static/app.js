// Multi-Agent Travel Planner UI: streams agent activity over SSE and renders the itinerary.

const $ = (s) => document.querySelector(s);
const DAY_COLORS = ["#2563eb", "#059669", "#ea580c", "#7c3aed", "#db2777", "#0891b2", "#ca8a04", "#4f46e5"];
const AGENT_LABEL = { supervisor: "Supervisor", flights: "Flights", places: "Places", routes: "Routes", synthesizer: "Synthesizer" };
const TOOL_LABEL = {
  "kiwi.search-flight": "Kiwi MCP · search-flight",
  "google.places.searchText": "Google Places · searchText",
  "google.routes.computeRouteMatrix": "Google Routes · computeRouteMatrix",
  "google.routes.computeRoutes": "Google Routes · computeRoutes",
};
let map, mapLayers = [], clockTimer, t0;

// ------------------------------------------------------------------------------------- helpers
const esc = (s) => String(s ?? "").replace(/[&<>"']/g, (c) => ({ "&": "&amp;", "<": "&lt;", ">": "&gt;", '"': "&quot;", "'": "&#39;" }[c]));
const money = (v, cur) => new Intl.NumberFormat("en-IN", { style: "currency", currency: cur || "INR", maximumFractionDigits: 0 }).format(v || 0);
const mins = (s) => { const m = Math.round(s / 60); return m >= 60 ? `${Math.floor(m / 60)} h ${m % 60} min` : `${m} min`; };
const hours = (s) => `${Math.floor(s / 3600)}h ${Math.round((s % 3600) / 60)}m`;
const time = (iso) => iso ? iso.slice(11, 16) : "";
const dateFmt = (iso, opts = { day: "numeric", month: "short" }) => new Date(iso).toLocaleDateString("en-GB", opts);
const lat = (s) => s >= 2 ? `${s.toFixed(1)} s` : `${Math.round(s * 1000)} ms`;
const stars = (r) => r ? "★".repeat(Math.round(r)) + "☆".repeat(5 - Math.round(r)) : "";

function decodePolyline(str) {
  let index = 0, lat = 0, lng = 0; const coords = [];
  while (index < str.length) {
    for (const which of [0, 1]) {
      let shift = 0, result = 0, b;
      do { b = str.charCodeAt(index++) - 63; result |= (b & 0x1f) << shift; shift += 5; } while (b >= 0x20);
      const d = result & 1 ? ~(result >> 1) : result >> 1;
      if (which === 0) lat += d; else lng += d;
    }
    coords.push([lat / 1e5, lng / 1e5]);
  }
  return coords;
}

// ------------------------------------------------------------------------------------- navigation
document.querySelectorAll(".tab").forEach((b) => b.addEventListener("click", () => {
  document.querySelectorAll(".tab").forEach((x) => x.classList.toggle("active", x === b));
  document.querySelectorAll(".view").forEach((v) => v.classList.toggle("active", v.id === `view-${b.dataset.view}`));
  if (b.dataset.view === "evaluation") loadEval();
  if (b.dataset.view === "architecture") loadGraph();
  if (b.dataset.view === "planner" && map) setTimeout(() => map.invalidateSize(), 50);
}));

// ------------------------------------------------------------------------------------- boot
async function boot() {
  try {
    const h = await (await fetch("/api/health")).json();
    const llm = h.backends.llm.startsWith("gemini") ? h.backends.llm.replace("gemini:", "") : "scripted agents";
    $("#mode").textContent = h.mode === "live" ? `Live · ${llm}` : h.mode === "hybrid" ? `Hybrid · ${llm}` : "Offline benchmark mode";
    $("#mode").classList.toggle("offline", h.mode !== "live");
    $("#mode").title = Object.entries(h.backends).map(([k, v]) => `${k}: ${v}`).join("\n");
  } catch { $("#mode").textContent = "API unavailable"; }
  const ex = await (await fetch("/api/examples")).json();
  $("#examples").innerHTML = ex.map((q, i) => `<button data-i="${i}">${esc(q.split(",")[0].slice(0, 46))}…</button>`).join("");
  $("#examples").querySelectorAll("button").forEach((b) => b.addEventListener("click", () => { $("#query").value = ex[b.dataset.i]; }));
  $("#query").value = ex[0];
  const auto = new URLSearchParams(location.search).get("q");
  if (auto) { $("#query").value = auto; plan(); }
}

// ------------------------------------------------------------------------------------- run
function plan() {
  const q = $("#query").value.trim();
  if (q.length < 8) return;
  $("#go").disabled = true;
  $("#trace").innerHTML = "";
  t0 = performance.now();
  clearInterval(clockTimer);
  clockTimer = setInterval(() => { $("#clock").textContent = `${((performance.now() - t0) / 1000).toFixed(1)} s`; }, 100);
  const es = new EventSource(`/api/plan/stream?q=${encodeURIComponent(q)}`);
  es.addEventListener("trace", (e) => addTrace(JSON.parse(e.data)));
  es.addEventListener("result", (e) => {
    es.close(); clearInterval(clockTimer); $("#go").disabled = false;
    const r = JSON.parse(e.data);
    $("#clock").textContent = `${r.metrics.latency_s.toFixed(1)} s`;
    if (r.error || !r.itinerary) { addTrace({ agent: "supervisor", kind: "error", name: "run", detail: r.error || "no itinerary" }); return; }
    render(r);
  });
  es.onerror = () => { es.close(); clearInterval(clockTimer); $("#go").disabled = false; };
}
$("#go").addEventListener("click", plan);
$("#query").addEventListener("keydown", (e) => { if (e.key === "Enter" && (e.metaKey || e.ctrlKey)) plan(); });

function addTrace(ev) {
  if (ev.kind === "tool_start" || ev.kind === "node_start" && ev.name === "review") return;
  let what = "", cls = "";
  if (ev.kind === "node_start") what = `${AGENT_LABEL[ev.agent] || ev.agent} started`;
  else if (ev.kind === "node_end") what = `${AGENT_LABEL[ev.agent] || ev.agent} finished`;
  else if (ev.kind === "tool_end") { what = `${TOOL_LABEL[ev.name] || ev.name}<small>${esc(ev.detail || "")}</small>`; cls = "tool"; }
  else if (ev.kind === "llm") what = `${ev.agent === "supervisor" ? "Gemini · structured plan" : "Gemini decides"}<small>${esc(ev.detail || "")}</small>`;
  else if (ev.kind === "info") what = `${esc(ev.name)}<small>${esc(ev.detail || "")}</small>`;
  else if (ev.kind === "error") what = `<span style="color:#b91c1c">${esc(ev.name)} failed</span><small>${esc(ev.detail || "")}</small>`;
  if (!what) return;
  if ($("#mode").classList.contains("offline")) what = what.replace("Gemini · structured plan", "Structured plan").replace("Gemini decides", "Agent decides");
  const li = document.createElement("li");
  li.className = cls;
  li.innerHTML = `<i class="dot ${ev.agent}"></i><div class="what">${what}</div><span class="ms">${ev.duration_ms != null ? Math.round(ev.duration_ms) + " ms" : (ev.t_ms / 1000).toFixed(2) + " s"}</span>`;
  $("#trace").appendChild(li);
  $("#trace").scrollTop = $("#trace").scrollHeight;
}

// ------------------------------------------------------------------------------------- render
function render(r) {
  const it = r.itinerary, req = it.request, n = it.narrative || {};
  $("#empty").hidden = true; $("#result").hidden = false;
  $("#r-route").textContent = `${req.origin ? req.origin + " → " : ""}${req.destination} · ${dateFmt(req.depart_date)} – ${dateFmt(req.return_date, { day: "numeric", month: "short", year: "numeric" })}`;
  $("#r-title").textContent = n.title || `${req.destination} trip`;
  $("#r-summary").textContent = n.summary || "";
  const who = `${req.adults} adult${req.adults > 1 ? "s" : ""}${req.children ? ` · ${req.children} child${req.children > 1 ? "ren" : ""}` : ""}`;
  $("#r-chips").innerHTML = [`${req.nights} nights`, who, `${req.pace} pace`, req.travel_mode.toLowerCase(), ...(req.interests || [])]
    .map((c) => `<span class="chip">${esc(c)}</span>`).join("");

  const c = it.cost, m = r.metrics;
  $("#k-total").textContent = money(c.total, c.currency);
  const pct = c.budget ? Math.min(100, (c.total / c.budget) * 100) : 0;
  $("#k-bar").style.width = c.budget ? `${pct}%` : "0";
  $("#k-bar").classList.toggle("over", c.within_budget === false);
  $("#k-budget").textContent = c.budget ? `${Math.round((c.total / c.budget) * 100)}% of ${money(c.budget, c.currency)} budget` : "no budget given";
  $("#k-latency").textContent = `${m.latency_s.toFixed(1)} s`;
  $("#k-llm").textContent = `${m.llm_calls} model calls`;
  $("#k-tools").textContent = m.tool_calls;
  $("#k-tools-split").textContent = Object.entries(m.tool_calls_by_agent).map(([a, v]) => `${AGENT_LABEL[a] || a} ${v}`).join(" · ");
  $("#k-ground").textContent = `${Math.round(r.grounding.rate * 100)}%`;

  renderFlight(it); renderStay(it); renderMap(it); renderDays(it);
  $("#highlights").innerHTML = (n.highlights || []).map((h) => `<li>${esc(h)}</li>`).join("");
  $("#tips").innerHTML = (n.tips || []).map((h) => `<li>${esc(h)}</li>`).join("");
  $("#costs").innerHTML = [["Flights", c.flights], ["Lodging", c.lodging], ["Food, transport & entry (est.)", c.daily_spend]]
    .map(([k, v]) => `<div class="row"><span>${k}</span><b>${money(v, c.currency)}</b></div>`).join("")
    + `<div class="row total"><span>Total</span><span>${money(c.total, c.currency)}</span></div>`
    + (c.budget ? `<div class="row"><span>Budget</span><span>${money(c.budget, c.currency)}</span></div>` : "");
}

function legHtml(leg, label) {
  const segs = leg.segments || [];
  const airlines = [...new Set(segs.map((s) => s.carrier_name || s.carrier))].join(", ");
  return `<div class="leg">
    <div><div class="t">${time(leg.departure_time)}</div><div class="c">${esc(leg.route[0])} · ${dateFmt(leg.departure_time)}</div></div>
    <div class="mid">${label} · ${hours(leg.duration_s)}<div class="line"></div>${leg.stops ? `${leg.stops} stop via ${esc(leg.route.slice(1, -1).join(", "))}` : "Direct"} · ${esc(airlines)}</div>
    <div style="text-align:right"><div class="t">${time(leg.arrival_time)}</div><div class="c">${esc(leg.route[leg.route.length - 1])}</div></div>
  </div>`;
}

function renderFlight(it) {
  const f = it.flight, el = $("#flight-card");
  if (!f) { el.innerHTML = `<div class="section-title"><h3>Flights</h3><span class="badge">not needed</span></div><p class="muted">No flight leg in this request.</p>`; return; }
  el.innerHTML = `<div class="section-title"><h3>Flights</h3><span class="badge">Kiwi.com via MCP</span></div>
    ${legHtml(f.outbound, "Outbound")}${f.inbound ? legHtml(f.inbound, "Return") : ""}
    <div class="price-row"><div><div class="price">${money(f.price, f.currency)}</div><small class="muted">all travellers${f.checked_bags ? ` · ${f.checked_bags} checked bag(s)` : ""}</small></div>
    ${f.booking_url ? `<a class="btn" href="${esc(f.booking_url)}" target="_blank" rel="noopener">Book on Kiwi.com ↗</a>` : ""}</div>
    ${it.flight_alternatives.length ? `<div class="alts">${it.flight_alternatives.map((a) =>
      `<div><span>Alternative · ${esc(a.outbound.route.join(" → "))} · ${a.outbound.stops ? a.outbound.stops + " stop" : "direct"} · ${hours(a.outbound.duration_s)} each way</span><b>${money(a.price, a.currency)}</b></div>`).join("")}</div>` : ""}`;
}

function renderStay(it) {
  const h = it.lodging, el = $("#stay-card"), req = it.request;
  if (!h) { el.innerHTML = `<h3>Stay</h3><p class="muted">No lodging selected.</p>`; return; }
  const rooms = Math.ceil((req.adults + req.children) / 2);
  el.innerHTML = `<div class="section-title"><h3>Stay</h3><span class="badge green">Google Places</span></div>
    <div class="stay-name">${esc(h.name)}</div>
    <div class="muted"><span class="stars">${stars(h.rating)}</span> ${h.rating ?? ""} · ${(h.rating_count || 0).toLocaleString()} reviews</div>
    <div class="muted" style="margin-top:4px">${esc(h.address || "")}</div>
    <div class="facts">
      <div class="fact"><span>Per night</span><b>${money(h.nightly_price, it.cost.currency)}</b></div>
      <div class="fact"><span>Nights × rooms</span><b>${req.nights} × ${rooms}</b></div>
      <div class="fact"><span>Lodging total</span><b>${money(it.cost.lodging, it.cost.currency)}</b></div>
      <div class="fact"><span>Price level</span><b>${h.price_level != null ? "₹".repeat(Math.max(1, h.price_level)) : "n/a"}</b></div>
    </div>
    ${h.maps_url ? `<div style="margin-top:12px"><a href="${esc(h.maps_url)}" target="_blank" rel="noopener">Open in Google Maps ↗</a></div>` : ""}
    ${it.lodging_alternatives.length ? `<div class="alts">${it.lodging_alternatives.map((a) =>
      `<div><span>${esc(a.name)} · ${a.rating ?? ""}★</span><b>${money(a.nightly_price, it.cost.currency)}/night</b></div>`).join("")}</div>` : ""}`;
}

function renderMap(it) {
  if (!map) {
    map = L.map("map", { scrollWheelZoom: false });
    const esri = "https://server.arcgisonline.com/ArcGIS/rest/services/Canvas";
    L.tileLayer(`${esri}/World_Light_Gray_Base/MapServer/tile/{z}/{y}/{x}`, {
      attribution: "Tiles © Esri, HERE, Garmin, © OpenStreetMap contributors", maxZoom: 16 }).addTo(map);
    L.tileLayer(`${esri}/World_Light_Gray_Reference/MapServer/tile/{z}/{y}/{x}`, { maxZoom: 16 }).addTo(map);
  }
  mapLayers.forEach((l) => map.removeLayer(l)); mapLayers = [];
  const bounds = [];
  const h = it.lodging;
  if (h) {
    const home = L.marker([h.lat, h.lon], { icon: L.divIcon({ className: "", html: `<div class="pin home">⌂</div>`, iconSize: [26, 26] }) })
      .bindPopup(`<b>${esc(h.name)}</b><br>Your stay`).addTo(map);
    mapLayers.push(home); bounds.push([h.lat, h.lon]);
  }
  it.days.forEach((d, i) => {
    const color = DAY_COLORS[i % DAY_COLORS.length];
    d.legs.forEach((leg) => {
      const pts = leg.polyline ? decodePolyline(leg.polyline) : [];
      if (pts.length) mapLayers.push(L.polyline(pts, { color, weight: 4, opacity: .85 }).addTo(map));
    });
    d.stops.forEach((sid, j) => {
      const p = it.places[sid]; if (!p) return;
      const mk = L.marker([p.lat, p.lon], { icon: L.divIcon({ className: "", html: `<div class="pin" style="background:${color}">${j + 1}</div>`, iconSize: [26, 26] }) })
        .bindPopup(`<b>${esc(p.name)}</b><br>Day ${d.day} · stop ${j + 1}${p.rating ? ` · ${p.rating}★` : ""}`).addTo(map);
      mapLayers.push(mk); bounds.push([p.lat, p.lon]);
    });
  });
  $("#map-legend").innerHTML = it.days.map((d, i) => `<span><i style="background:${DAY_COLORS[i % DAY_COLORS.length]}"></i>Day ${d.day}</span>`).join("");
  if (bounds.length) map.fitBounds(bounds, { padding: [30, 30] });
  setTimeout(() => map.invalidateSize(), 60);
}

function renderDays(it) {
  const icon = { attraction: "📍", restaurant: "🍽️", lodging: "🏨" };
  const modeIcon = { WALK: "🚶", TRANSIT: "🚇", DRIVE: "🚗" };
  const total = it.days.reduce((a, d) => a + d.travel_time_s, 0);
  $("#days-meta").textContent = `${it.days.length} days · ${it.days.reduce((a, d) => a + d.stops.length, 0)} stops · ${mins(total / Math.max(1, it.days.length))} travel per day on average`;
  $("#days").innerHTML = it.days.map((d, i) => {
    const color = DAY_COLORS[i % DAY_COLORS.length];
    const legs = d.legs;
    const rows = d.stops.map((sid, j) => {
      const p = it.places[sid] || { name: sid, category: "attraction" };
      const leg = legs[j];
      const hop = leg ? `<div class="hop">${modeIcon[leg.mode] || ""} ${mins(leg.duration_s)} · ${(leg.distance_m / 1000).toFixed(1)} km</div>` : "";
      return `${hop}<div class="stop"><div class="n">${j + 1}</div><div><div class="nm">${icon[p.category] || ""} ${esc(p.name)}</div>
        <div class="meta">${p.rating ? `${p.rating}★` : ""}${p.types && p.types.length ? " · " + esc(p.types.filter((t) => !["tourist_attraction", "restaurant", "point_of_interest", "establishment"].includes(t)).slice(0, 2).join(", ")) : ""}</div></div></div>`;
    }).join("");
    const back = legs[d.stops.length] ? `<div class="hop">${modeIcon[legs[d.stops.length].mode] || ""} back to stay · ${mins(legs[d.stops.length].duration_s)}</div>` : "";
    return `<div class="day" style="--c:${color}"><div class="day-head"><b>Day ${d.day}</b><span class="muted">${dateFmt(d.date, { weekday: "short", day: "numeric", month: "short" })}</span></div>
      <div class="day-theme">${esc(d.theme)}</div>${rows}${back}
      <div class="day-foot">${mins(d.travel_time_s)} travel · ${(d.distance_m / 1000).toFixed(1)} km</div></div>`;
  }).join("");
}

// ------------------------------------------------------------------------------------- evaluation
let evalLoaded = false;
async function loadEval() {
  if (evalLoaded) return;
  const res = await fetch("/api/eval/summary");
  if (!res.ok) { $("#eval-kpis").innerHTML = `<div class="card">Run <code>travelplanner eval run</code> to populate this page.</div>`; return; }
  const s = await res.json(); evalLoaded = true;
  const k = [
    ["Queries", s.n_queries, `${s.mode} mode`], ["Success rate", `${(s.success_rate * 100).toFixed(0)}%`, "complete, valid itineraries"],
    ["Mean response", lat(s.latency_s.mean), `p50 ${lat(s.latency_s.p50)} · p95 ${lat(s.latency_s.p95)}`],
    ["Tool calls / request", s.tool_calls.mean.toFixed(1), `range ${s.tool_calls.min}–${s.tool_calls.max}`],
    ["Grounding", `${(s.grounding_rate * 100).toFixed(1)}%`, "entities traced to tool results"],
    ["Constraints met", `${(s.constraint_rate * 100).toFixed(1)}%`, "dates, travellers, budget, coverage"],
  ];
  $("#eval-kpis").innerHTML = k.map(([a, b, c]) => `<div class="kpi card"><span>${a}</span><b>${b}</b><small>${c}</small></div>`).join("");
  $("#eval-figs").innerHTML = (s.figures || []).map((f) => `<div class="card"><img src="/figures/${f}" alt="${f}"></div>`).join("");
  const rows = Object.entries(s.by_category || {});
  $("#eval-table").innerHTML = `<table><thead><tr><th>Category</th><th>Queries</th><th>Success</th><th>Mean latency</th><th>Mean tool calls</th><th>Constraints met</th></tr></thead><tbody>${rows.map(([c, v]) =>
    `<tr><td>${esc(c.replace("_", " "))}</td><td>${v.n}</td><td>${(v.success_rate * 100).toFixed(0)}%</td><td>${lat(v.latency_mean)}</td><td>${v.tool_calls_mean.toFixed(1)}</td><td>${(v.constraint_rate * 100).toFixed(0)}%</td></tr>`).join("")}</tbody></table>`;
}

// ------------------------------------------------------------------------------------- architecture
let graphLoaded = false;
async function loadGraph() {
  if (graphLoaded) return;
  graphLoaded = true;
  const { default: mermaid } = await import("https://cdn.jsdelivr.net/npm/mermaid@11/dist/mermaid.esm.min.mjs");
  mermaid.initialize({ startOnLoad: false, theme: "neutral", flowchart: { curve: "basis" } });
  const overview = `flowchart TB
    U([Traveller query]) --> S[Supervisor<br/>parse + decompose]
    S --> F[Flights agent]
    S --> P[Places & lodging agent]
    F --> R[Route agent]
    P --> R
    R --> V{Supervisor review<br/>budget and coverage}
    V -- approved --> Y[Synthesizer]
    Y --> I([Itinerary, metrics, trace])
    V -. over budget: revise once .-> S2[Flights + places<br/>re-plan with feedback]
    S2 -.-> R
    subgraph EXT [External services]
      direction LR
      K[(Kiwi.com MCP<br/>search-flight)]
      G[(Google Places<br/>Text Search)]
      T[(Google Routes<br/>Matrix + Routes)]
      GM[(Gemini<br/>reasoning for every agent)]
    end
    F -. MCP .-> K
    P -. REST .-> G
    R -. REST .-> T
    classDef sup fill:#ede9fe,stroke:#7c3aed,color:#1e1b4b
    classDef fl fill:#dbeafe,stroke:#2563eb,color:#0f172a
    classDef pl fill:#d1fae5,stroke:#059669,color:#0f172a
    classDef ro fill:#ffedd5,stroke:#ea580c,color:#0f172a
    classDef sy fill:#fce7f3,stroke:#db2777,color:#0f172a
    classDef ext fill:#f8fafc,stroke:#94a3b8,color:#0f172a
    class S,V,S2 sup; class F fl; class P pl; class R ro; class Y sy; class K,G,T,GM ext`;
  $("#mermaid").innerHTML = (await mermaid.render("overview-svg", overview)).svg;
  const src = await (await fetch("/api/graph")).text();
  $("#mermaid-graph").innerHTML = (await mermaid.render("graph-svg", src)).svg;
}

boot();
