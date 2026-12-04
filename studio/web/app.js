// Robot Studio web panel. Talks to studio/web.py: GET /api/state, POST /api/<action>, events from /api/events.
"use strict";

const S = {
  state: null, type: "all", element: null, search: "", collapsed: new Set(), tab: "explore",
  sort: { col: "mass", dir: -1 }, dragging: false, inflight: false, pending: null,
};
const $ = (q) => document.querySelector(q);
const $$ = (q) => Array.from(document.querySelectorAll(q));

function h(tag, attrs = {}, ...kids) {
  const el = document.createElement(tag);
  for (const [k, v] of Object.entries(attrs || {})) {
    if (v === undefined || v === null || v === false) continue;
    if (k === "class") el.className = v;
    else if (k === "html") el.innerHTML = v;
    else if (k.startsWith("on")) el.addEventListener(k.slice(2), v);
    else if (k === "style") el.setAttribute("style", v);
    else el.setAttribute(k, v === true ? "" : v);
  }
  for (const k of kids.flat()) if (k !== null && k !== undefined && k !== false) el.append(k instanceof Node ? k : document.createTextNode(String(k)));
  return el;
}

async function api(path, body) {
  const opt = body === undefined ? {} : { method: "POST", headers: { "Content-Type": "application/json" }, body: JSON.stringify(body) };
  const r = await fetch(path, opt);
  const j = await r.json();
  if (j && j.ok === false) toast("error", j.error || "failed");
  return j;
}

// ---------- model helpers ----------
const st = () => S.state;
const body = (i) => st().bodies[i];
const jointKey = (e, n) => `${e}/${n}`;
const jointOf = (e, n) => st().joints.find((j) => j.element === e && j.name === n);
const jointsOfBody = (i) => st().joints.filter((j) => j.body === i);
const childrenOf = (i) => st().bodies.filter((b) => b.index && b.parent === i && b.element === body(i).element);
const isHinge = (j) => j.type === "hinge";
const unit = (j) => (isHinge(j) ? 180 / Math.PI : 1);
const fmtJ = (v, j) => (isHinge(j) ? `${(v * unit(j)).toFixed(2)}°` : `${v.toFixed(4)} m`);
const fmt = (x, d = 3) => (x === null || x === undefined ? "–" : Number(x).toFixed(d));
const vec = (v, d = 3) => (v ? "[" + v.map((x) => Number(x).toFixed(d)).join(", ") + "]" : "–");
const sci = (x) => (Math.abs(x) >= 0.01 && Math.abs(x) < 1000 ? x.toPrecision(2) : x.toExponential(1));
const sameSel = (a, b) => a && b && a.kind === b.kind && (a.kind === "link" ? a.body === b.body :
  a.kind === "robot" ? a.element === b.element : a.element === b.element && a.name === b.name);

function issuesByBody() {
  const out = {};
  const rep = st().report;
  if (!rep) return out;
  const rank = { error: 2, warning: 1, info: 0 };
  for (const i of rep.issues) {
    if (i.body === null || i.body === undefined) continue;
    if (!out[i.body] || rank[i.severity] > rank[out[i.body]]) out[i.body] = i.severity;
  }
  return out;
}

function depthMap(el) {
  const d = {};
  for (const i of el.tree) {
    const p = body(i).parent;
    d[i] = d[p] !== undefined && body(p).element === el.id ? d[p] + 1 : 0;
  }
  return d;
}

// ---------- selection and actions ----------
function select(sel) { api("/api/select", { selection: sel }); }
const selLink = (i) => ({ kind: "link", body: i });
const selJoint = (e, n) => ({ kind: "joint", element: e, name: n });
const selRobot = (e) => ({ kind: "robot", element: e });

function sendJoint(e, n, value) {          // latest value wins while a move is being checked
  S.pending = { e, n, value };
  if (S.inflight) return;
  const next = async () => {
    if (!S.pending) { S.inflight = false; return; }
    const p = S.pending; S.pending = null; S.inflight = true;
    await api("/api/joint", { element: p.e, name: p.n, value: p.value });
    next();
  };
  next();
}

// ---------- rendering: header ----------
function renderHeader() {
  const s = st();
  $("#project-name").textContent = s.project.name;
  const sim = s.project.simulator + (s.project.version ? " " + s.project.version : "");
  $("#project-meta").textContent = `${sim} · ${s.project.path || "not saved"}`;
  const tabIssues = $("#tab-issues");
  if (s.report) {
    const e = s.report.issues.filter((i) => i.severity === "error").length;
    const w = s.report.issues.filter((i) => i.severity === "warning").length;
    tabIssues.textContent = e || w || "";
    tabIssues.className = "count " + (e ? "err" : w ? "warn" : "");
  } else tabIssues.textContent = "";
}

// ---------- explore: filters and tree ----------
function renderFilters() {
  const els = st().elements || [];
  if (!S.element || (S.element !== "*" && !els.find((e) => e.id === S.element))) S.element = els.length === 1 ? els[0].id : "*";
  const chips = $("#element-chips");
  chips.replaceChildren(
    ...(els.length > 1 ? [h("span", { class: "chip " + (S.element === "*" ? "active" : ""), onclick: () => { S.element = "*"; renderAllExplore(); } }, "All")] : []),
    ...els.map((e) => h("span", { class: "chip robot " + (S.element === e.id ? "active" : ""), onclick: () => { S.element = e.id; renderAllExplore(); } },
      e.type === "robot" || e.dynamic ? `${e.id} · ${e.mass.toFixed(2)} kg` : `${e.id} · static`)));
  $$("#type-seg button").forEach((b) => b.classList.toggle("active", b.dataset.type === S.type));
}

function treeRows() {
  const s = st(), rows = [];
  const iss = issuesByBody();
  const text = S.search.trim().toLowerCase();
  const els = (s.elements || []).filter((e) => S.element === "*" || e.id === S.element);
  for (const el of els) {
    const depth = depthMap(el);
    if (!text && S.type === "all") rows.push({ kind: "robot", sel: selRobot(el.id), name: el.id, depth: 0, shape: el.type !== "robot",
      meta: el.type === "robot" ? `${el.nbody} links · ${el.njoint} joints` : `${el.nbody} part${el.nbody === 1 ? "" : "s"}${el.dynamic ? " · dynamic" : ""}` });
    if (el.type !== "robot") continue;   // a prop's parts are the element itself
    const hidden = new Set();
    for (const i of el.tree) {
      const b = body(i);
      const p = b.parent;
      if (hidden.has(p) || (S.collapsed.has(p) && !text)) hidden.add(i);
      const d = text || S.type === "joint" ? 0 : depth[i];
      for (const j of jointsOfBody(i)) {
        if (S.type === "link") continue;
        if (text && !(`${el.id}/${j.name}`.toLowerCase().includes(text))) continue;
        if (!text && S.type === "all" && hidden.has(i)) continue;
        rows.push({ kind: "joint", sel: selJoint(el.id, j.name), name: j.name, depth: d, meta: fmtJ(j.value, j), key: jointKey(el.id, j.name) });
      }
      if (S.type === "joint") continue;
      if (text && !b.name.toLowerCase().includes(text)) continue;
      if (!text && hidden.has(i)) continue;
      const kids = childrenOf(i).length;
      rows.push({ kind: "link", sel: selLink(i), name: b.short, depth: d, twisty: !text && kids ? (S.collapsed.has(i) ? "▸" : "▾") : "",
        body: i, meta: b.mass > 0.001 ? `${b.mass.toFixed(3)} kg` : "", issue: iss[i], mirror: s.mirror && s.mirror.frame === i });
    }
  }
  return rows;
}

function renderTree() {
  const tree = $("#tree");
  const rows = treeRows();
  const sel = st().selection;
  const tools = h("div", { class: "tree-tools" }, `${rows.length} items`,
    h("span", {}, h("a", { onclick: () => { S.collapsed.clear(); renderTree(); } }, "expand all"),
      h("a", { onclick: () => { for (const b of st().bodies) if (b.index && childrenOf(b.index).length) S.collapsed.add(b.index); for (const e of st().elements) S.collapsed.delete(e.root_body); renderTree(); } }, "collapse")));
  const els = rows.map((r) => {
    const icon = r.shape ? "■" : r.kind === "robot" ? "◆" : r.kind === "joint" ? "⟳" : "▣";
    const row = h("div", { class: `row ${r.kind} ${sameSel(r.sel, sel) ? "selected" : ""}`, style: `padding-left:${10 + 14 * r.depth}px`,
      onclick: () => select(r.sel) },
      h("span", { class: "twisty", onclick: (ev) => { if (r.kind === "link" && r.twisty) { ev.stopPropagation(); S.collapsed.has(r.body) ? S.collapsed.delete(r.body) : S.collapsed.add(r.body); renderTree(); } } }, r.twisty || ""),
      h("span", { class: "icon" }, icon), h("span", { class: "name", title: r.name }, r.name),
      r.mirror ? h("span", { class: "tag", title: "mirror plane frame" }, "mirror frame") : null,
      r.issue && r.issue !== "info" ? h("span", { class: `dot ${r.issue}`, title: r.issue }) : null,
      h("span", { class: "meta" }, r.meta || ""));
    if (r.key) row.dataset.joint = r.key;
    return row;
  });
  tree.replaceChildren(tools, ...els);
  const selected = tree.querySelector(".row.selected");
  if (selected) selected.scrollIntoView({ block: "nearest" });
}

function updateTreeValues() {   // joint values in place: rebuilding the rows while playing swallows clicks on them
  const byKey = new Map(st().joints.map((j) => [jointKey(j.element, j.name), j]));
  for (const row of document.querySelectorAll("#tree .row.joint")) {
    const j = byKey.get(row.dataset.joint);
    const meta = row.querySelector(".meta");
    if (j && meta) meta.textContent = fmtJ(j.value, j);
  }
}

// ---------- details ----------
function chipFor(sel) {
  if (sel.kind === "link") return h("span", { class: "chip link", onclick: () => select(sel) }, body(sel.body).short);
  if (sel.kind === "joint") return h("span", { class: "chip joint", onclick: () => select(sel) }, sel.name);
  return h("span", { class: "chip robot", onclick: () => select(sel) }, sel.element);
}
const kv = (rows) => h("div", { class: "kv" }, ...rows.flatMap(([k, v]) => [h("div", { class: "k" }, k), h("div", { class: "v" }, v)]));
const rel = (rows) => h("div", { class: "rel" }, ...rows.filter((r) => r[1].length).flatMap(([k, chips]) => [h("div", { class: "k" }, k), h("div", { class: "chips" }, ...chips)]));

function isolateButton() {
  return h("button", { class: "btn small " + (st().isolate ? "on" : ""), title: "show only the selection", onclick: () => api("/api/isolate", { on: !st().isolate }) },
    st().isolate ? "◎ Isolated · show all" : "◎ Isolate");
}

function renderDetails() {
  const box = $("#details");
  const s = st();
  const sel = s.selection;
  if (!sel) { box.replaceChildren(h("div", { class: "empty" }, "Select a robot, link or joint in the tree, or click a part in the 3D view.")); return; }
  const known = sel.kind === "link" ? !!body(sel.body) : s.elements.some((x) => x.id === sel.element) && (sel.kind !== "joint" || !!jointOf(sel.element, sel.name));
  if (!known) return;   // selected by an edit whose new state is still on its way: the state event redraws
  const parts = sel.kind === "robot" ? (st().elements.find((x) => x.id === sel.element) || {}).type !== "robot" ? shapeDetails(sel.element) : robotDetails(sel.element) : sel.kind === "link" ? linkDetails(sel.body) : jointDetails(sel.element, sel.name);
  box.replaceChildren(...parts.filter((x) => x));
}

function robotDetails(eid) {
  const e = st().elements.find((x) => x.id === eid);
  const lk = e.looks || {};
  const rep = st().report && st().report.robots[eid];
  return [h("div", { class: "d-head" }, h("span", { class: "d-kind" }, "robot"), h("span", { class: "d-title" }, eid)),
    h("div", { class: "d-actions" }, isolateButton()),
    kv([["mass", `${fmt(e.mass)} kg (asset ${fmt(e.source_mass)} kg)`], ["links · joints", `${e.nbody} · ${e.njoint}`],
      ["nq · nv · actuators", `${e.nq} · ${e.nv} · ${e.nu}`],
      ["visual geoms", `${lk.visual || 0}: ${lk.textured || 0} textured, ${lk.colored || 0} coloured, ${lk.default || 0} grey`],
      ["asset", e.asset], ...(rep ? [["centre of mass", vec(rep.com) + " m"]] : [])]),
    h("div", { class: "h" }, "Structure"),
    rel([["Root link", [chipFor(selLink(e.root_body))]], ["Joints", st().joints.filter((j) => j.element === eid).map((j) => chipFor(selJoint(eid, j.name)))]])];
}

function shapeDetails(eid) {     // a prop or a generated shape
  const e = st().elements.find((x) => x.id === eid);
  const d = docEl(eid) || {};
  const what = d.type === "prop" ? d.shape : d.kind;
  return [h("div", { class: "d-head" }, h("span", { class: "d-kind" }, what || e.type), h("span", { class: "d-title" }, eid)),
    h("div", { class: "d-actions" }, isolateButton(), h("button", { class: "btn small", onclick: () => { S.editId = eid; $$(".tab").find((t) => t.dataset.tab === "project").click(); } }, "✎ Edit")),
    kv([["type", e.type === "prop" ? `prop · ${e.dynamic ? "dynamic, " + fmt(e.mass) + " kg" : "static"}` : `generated ${what} · ${e.nbody} boxes · static`],
      ["position", vec(d.pose && d.pose.pos) + " m"], ["rotation", vec(d.pose && d.pose.rpy_deg, 1) + " °"], ["friction", fmt(d.friction, 2)]]),
    h("div", { class: "hint" }, "Drag the handle in the 3D view to move it, or edit it in the Project tab.")];
}

function linkDetails(i) {
  const b = body(i), s = st();
  const isMirror = s.mirror && s.mirror.frame === i;
  const kids = childrenOf(i);
  const out = [h("div", { class: "d-head" }, h("span", { class: "d-kind" }, "link"), h("span", { class: "d-title" }, b.short)),
    h("div", { class: "d-actions" }, isolateButton(),
      h("button", { class: "btn small " + (isMirror ? "on" : ""), title: "the mirror check's plane goes through this link's frame",
        onclick: () => { api("/api/mirror", { frame: i }); toast("info", `Mirror plane frame: ${b.short}`); } }, isMirror ? "✓ Mirror frame" : "⊕ Use as mirror frame")),
    kv([["mass", `${fmt(b.mass, 4)} kg`], ["with children", `${fmt(b.subtree_mass, 4)} kg`], ["centre of mass", vec(b.com, 4) + " m"],
      ["inertia", vec(b.inertia, 5) + " kg·m²"], ["world position", vec(b.position, 3) + " m"]]),
    h("div", { class: "h" }, "Structure"),
    rel([["Robot", [chipFor(selRobot(b.element))]], ["Joint", jointsOfBody(i).map((j) => chipFor(selJoint(j.element, j.name)))],
      ["Parent", body(b.parent).element === b.element ? [chipFor(selLink(b.parent))] : []],
      ["Children", kids.map((k) => chipFor(selLink(k.index)))],
      ["Child joints", kids.flatMap((k) => jointsOfBody(k.index).map((j) => chipFor(selJoint(j.element, j.name))))]])];
  out.push(...linkChecks(i));
  return out;
}

function linkChecks(i) {
  const rep = st().report;
  const out = [h("div", { class: "h" }, "Checks")];
  if (!rep) return [...out, h("div", { class: "hint" }, "Run the checks (Checks tab) to see this link's results.")];
  const L = rep.links[i];
  const rows = [];
  if (L && L.mass > 0.001) {
    rows.push(["own geometry", `${L.shapes} shape${L.shapes === 1 ? "" : "s"}`]);
    if (L.inertia_ratio) {
      rows.push(["I model", L.inertia_model.map(sci).join("  ")], ["I estimate", L.inertia_estimate.map(sci).join("  ")],
        ["model / estimate", ratioPills(L.inertia_ratio)]);
    }
    if ("com_inside" in L) rows.push(["centre of mass", L.com_inside ? "inside its geometry" : "OUTSIDE its geometry"]);
  }
  const m = rep.mirror;
  if (m) {
    for (const p of m.pairs) if (p.a_index === i || p.b_index === i) {
      const other = p.a_index === i ? p.b_index : p.a_index;
      rows.push(["mirror partner", h("span", {}, chipFor(selLink(other)), " Δ mass ", pctPill(p.dmass, 0.02), " Δ I ", pctPill(p.dinertia, 0.05), " Δ CoM ", mmPill(p.dcom, 0.005))]);
    }
    for (const o of m.on_plane) if (o.index === i) rows.push(["mirror", `on the plane (${(1000 * o.offset).toFixed(1)} mm)`]);
    for (const u of m.unmatched) if (u.index === i) rows.push(["mirror", `no partner · ${(1000 * u.offset).toFixed(0)} mm from the plane`]);
  }
  if (rows.length) out.push(kv(rows));
  const partners = m ? m.pairs.filter((p) => p.b_index === i).map((p) => p.a_index) : [];
  const found = rep.issues.filter((x) => x.body === i || partners.includes(x.body));
  out.push(...(found.length ? found.map((x) => h("div", { class: `alert ${x.severity}` }, x.message)) : [h("div", { class: "alert ok" }, "no issue")]));
  return out;
}

function jointDetails(e, n) {
  const j = jointOf(e, n), s = st();
  const k = unit(j);
  const [lo, hi] = j.limits;
  const step = isHinge(j) ? 0.1 : 0.001;
  const slider = h("input", { type: "range", id: "j-slider", min: (lo * k).toFixed(3), max: (hi * k).toFixed(3), step, value: (j.value * k).toFixed(3),
    onpointerdown: () => { S.dragging = true; }, onpointerup: () => { S.dragging = false; },
    oninput: (ev) => { const v = Number(ev.target.value) / k; $("#j-value").textContent = fmtJ(v, j); sendJoint(e, n, v); } });
  const number = h("input", { type: "number", id: "j-number", class: "num", step, value: (j.value * k).toFixed(3),
    onchange: (ev) => { sendJoint(e, n, Number(ev.target.value) / k); ev.target.blur(); } });
  const free = s.free.find((f) => f.element === e && f.name === n);
  const limit = s.limit && s.limit.element === e && s.limit.joint === n ? s.limit : null;
  const parent = body(j.body).parent;
  return [h("div", { class: "d-head" }, h("span", { class: "d-kind" }, j.type), h("span", { class: "d-title" }, n)),
    h("div", { class: "joint-ctl" },
      h("div", { class: "joint-row" }, h("span", { class: "big", id: "j-value" }, fmtJ(j.value, j)), h("span", { style: "flex:1" }), number,
        h("span", { class: "hint" }, isHinge(j) ? "deg" : "m")),
      slider, h("div", { class: "limits" }, h("span", {}, fmtJ(lo, j)), h("span", {}, fmtJ(hi, j))),
      h("div", { id: "j-alert" }, limit ? limitAlert(limit, j) : null),
      s.sim && s.sim.playing ? h("div", { class: "alert info" }, s.sim.hold ? "Physics running: the slider sets this joint's target; the joint hold drives it there."
        : "Physics running with the joints limp: switch on “hold joints” to drive them with the slider.") : null,
      free ? h("div", { class: "alert info" }, `contact-free ${fmtJ(free.lo, j)} (${why(free.blocked_lo)}) … ${fmtJ(free.hi, j)} (${why(free.blocked_hi)})`) : null),
    h("div", { class: "d-actions" }, isolateButton(),
      h("button", { class: "btn small", disabled: !s.capabilities.collision, title: "sweep to each limit; stop at the first new contact",
        onclick: async (ev) => { ev.target.disabled = true; await api("/api/free_range", { element: e, name: n }); await loadState(); } }, "↔ Free range")),
    kv([["type", j.type], ["axis", vec(j.axis, 3) + " (child link frame)"], ["limits", j.range ? `${fmtJ(j.range[0], j)} … ${fmtJ(j.range[1], j)}` : "none"]]),
    h("div", { class: "h" }, "Structure"),
    rel([["Robot", [chipFor(selRobot(e))]], ["Parent link", body(parent).element === e ? [chipFor(selLink(parent))] : []], ["Child link", [chipFor(selLink(j.body))]]]),
    s.capabilities.collision ? null : h("div", { class: "alert info" }, "No collision check: " + (s.capabilities.note || ""))];
}

const why = (pairs) => (!pairs || !pairs.length ? "limit" : pairs.map((p) => p.map((x) => x.split("/").pop()).join(" ↔ ")).join(", "));

function limitAlert(limit, j) {
  const names = Object.fromEntries(st().bodies.map((b) => [b.name, b.index]));
  return h("div", { class: "alert error" }, h("b", {}, "Collision. "), `Stopped at ${fmtJ(limit.reached, j)} (asked ${fmtJ(limit.requested, j)}): `,
    ...limit.contacts.map((p) => h("span", {}, ...p.map((x, k) => [k ? " ↔ " : "", names[x] && body(names[x]).element ? chipFor(selLink(names[x])) : x.split("/").pop()]), " ")));
}

function updateJointInPlace(e, n) {    // keep the slider under the user's pointer while values come back
  const sel = st().selection;
  if (!sel || sel.kind !== "joint" || sel.element !== e || sel.name !== n) return false;
  const j = jointOf(e, n), k = unit(j);
  const v = $("#j-value"), sl = $("#j-slider"), num = $("#j-number"), al = $("#j-alert");
  if (!v) return false;
  v.textContent = fmtJ(j.value, j);
  if (!S.dragging && sl) sl.value = (j.value * k).toFixed(3);
  if (num && document.activeElement !== num) num.value = (j.value * k).toFixed(3);
  const limit = st().limit && st().limit.element === e && st().limit.joint === n ? st().limit : null;
  al.replaceChildren(...(limit ? [limitAlert(limit, j)] : []));
  return true;
}

// ---------- checks report ----------
const pill = (text, cls) => h("span", { class: `pill ${cls}` }, text);
const ratioPills = (rs) => h("span", {}, ...rs.map((r) => pill(r.toFixed(2), r >= 0.5 && r <= 2 ? "good" : r >= 0.25 && r <= 4 ? "mid" : "bad")));
const pctPill = (v, lim) => pill(`${(100 * v).toFixed(1)}%`, Math.abs(v) > lim ? "bad" : "good");
const mmPill = (v, lim) => pill(`${(1000 * v).toFixed(1)} mm`, Math.abs(v) > lim ? "bad" : "good");

function renderMirror() {
  const m = st().mirror || {};
  $("#mirror-frame").textContent = m.frame !== undefined && st().bodies ? body(m.frame).short : "–";
  $("#mirror-frame").onclick = () => m.frame !== undefined && select(selLink(m.frame));
  $$("#mirror-normal button").forEach((b) => b.classList.toggle("active", b.dataset.n === m.normal));
  const tol = $("#mirror-tol");
  if (document.activeElement !== tol) tol.value = m.tolerance ? Math.round(m.tolerance * 1000) : 25;
  const plane = { x: "y-z", y: "x-z", z: "x-y" }[m.normal] || "";
  $("#mirror-text").textContent = m.frame !== undefined ? `The ${plane} plane of ${body(m.frame).short}; links pair when one's centre of mass, mirrored, lands within ${Math.round((m.tolerance || 0.025) * 1000)} mm of the other's.` : "";
}

function renderReport() {
  const box = $("#report");
  const rep = st().report;
  if (!rep) { box.replaceChildren(h("div", { class: "empty" }, "Run the checks: inertia against each link's geometry, mass without geometry, mirror symmetry.")); return; }
  const n = (s) => rep.issues.filter((i) => i.severity === s).length;
  const robots = Object.entries(rep.robots);
  const out = [h("div", { class: "tiles" },
    h("div", { class: "tile error" }, h("div", { class: "n" }, n("error")), h("div", { class: "t" }, "errors")),
    h("div", { class: "tile warning" }, h("div", { class: "n" }, n("warning")), h("div", { class: "t" }, "warnings")),
    h("div", { class: "tile info" }, h("div", { class: "n" }, n("info")), h("div", { class: "t" }, "notes")),
    h("div", { class: "tile" }, h("div", { class: "n" }, robots.length ? robots[0][1].mass.toFixed(2) : "–"), h("div", { class: "t" }, "kg total")))];

  out.push(h("div", { class: "section" }, "Issues", h("span", { class: "hint" }, "click to select")));
  out.push(...(rep.issues.length ? rep.issues.map((i) => {
    const who = i.body ? body(i.body).short : i.element || "";
    const named = who && i.message.startsWith(who);   // the message already names the link
    return h("div", { class: `issue ${i.severity}`, onclick: () => i.body && select(selLink(i.body)) },
      named ? null : h("b", {}, who), h("span", {}, i.message));
  }) : [h("div", { class: "alert ok" }, "nothing found")]));

  // links table
  const links = Object.entries(rep.links).map(([k, v]) => ({ index: Number(k), ...v })).filter((v) => v.mass > 0.001);
  const top = Math.max(...links.map((v) => v.mass), 1e-9);
  const keyOf = { link: (v) => body(v.index).short, mass: (v) => v.mass, shapes: (v) => v.shapes,
    ratio: (v) => (v.inertia_ratio ? Math.max(...v.inertia_ratio.map((r) => Math.abs(Math.log(r)))) : -1) };
  const k = keyOf[S.sort.col] || keyOf.mass;
  links.sort((a, b) => (k(a) > k(b) ? 1 : k(a) < k(b) ? -1 : 0) * S.sort.dir);
  const th = (label, col, cls = "") => h("th", { class: cls, onclick: () => { S.sort = { col, dir: S.sort.col === col ? -S.sort.dir : -1 }; renderReport(); } },
    label + (S.sort.col === col ? (S.sort.dir < 0 ? " ▾" : " ▴") : ""));
  out.push(h("div", { class: "section" }, `Links with mass · ${links.length}`, h("span", { class: "hint" }, "inertia: model against a uniform solid of the link's own shape")));
  out.push(h("div", { class: "scroll-table" }, h("table", { class: "t" },
    h("thead", {}, h("tr", {}, th("link", "link"), th("mass kg", "mass"), th("shapes", "shapes", "r"), h("th", {}, "I model / estimate kg·m²"), th("ratio", "ratio"), h("th", {}, "CoM"))),
    h("tbody", {}, ...links.map((v) => h("tr", { onclick: () => select(selLink(v.index)), style: "cursor:pointer" },
      h("td", {}, body(v.index).short),
      h("td", {}, h("div", { class: "bar" }, h("i", { style: `width:${(100 * v.mass / top).toFixed(1)}%` }), h("span", {}, v.mass.toFixed(3)))),
      h("td", { class: "r" }, v.shapes),
      h("td", { class: "mono" }, h("div", {}, (v.inertia_model || v.principal).map(sci).join(" ")),
        h("div", { class: "hint" }, v.inertia_estimate ? v.inertia_estimate.map(sci).join(" ") : "no geometry")),
      h("td", {}, v.inertia_ratio ? ratioPills(v.inertia_ratio) : ""),
      h("td", {}, "com_inside" in v ? (v.com_inside ? "✓" : h("b", { style: "color:var(--err)" }, "outside")) : "")))))));
  out.push(h("div", { class: "chart", id: "chart-inertia" }));
  out.push(h("div", { class: "chart", id: "chart-mass" }));

  const bare = rep.parts.filter((p) => p.bare && p.bare.length);
  if (bare.length) {
    out.push(h("div", { class: "section" }, "Mass on links without geometry", h("span", { class: "hint" }, "checked with their rigid part")));
    out.push(h("table", { class: "t" }, h("thead", {}, h("tr", {}, h("th", {}, "part"), h("th", { class: "r" }, "kg"), h("th", {}, "mass on"), h("th", {}, "model / estimate"))),
      h("tbody", {}, ...bare.map((p) => h("tr", { onclick: () => select(selLink(p.body)), style: "cursor:pointer" }, h("td", {}, body(p.body).short), h("td", { class: "r" }, p.mass.toFixed(3)),
        h("td", {}, p.bare.map((x) => x.split("/").pop()).join(", ")), h("td", {}, p.inertia_ratio ? ratioPills(p.inertia_ratio) : "–"))))));
  }

  const m = rep.mirror;
  if (m) {
    const plane = { x: "y-z", y: "x-z", z: "x-y" }[m.normal];
    out.push(h("div", { class: "section" }, `Mirror symmetry · ${m.pairs.length} pairs`, h("span", { class: "hint" }, `${plane} plane of ${body(m.frame).short}`)));
    out.push(h("div", { class: "scroll-table" }, h("table", { class: "t" },
      h("thead", {}, h("tr", {}, h("th", {}, "pair"), h("th", { class: "r" }, "kg"), h("th", {}, "Δ mass"), h("th", {}, "Δ inertia"), h("th", {}, "Δ CoM"))),
      h("tbody", {}, ...m.pairs.map((p) => h("tr", { onclick: () => select(selLink(p.a_index)), style: "cursor:pointer" },
        h("td", {}, `${body(p.a_index).short} ↔ ${body(p.b_index).short}`), h("td", { class: "r mono" }, `${p.mass_a.toFixed(3)} / ${p.mass_b.toFixed(3)}`),
        h("td", {}, pctPill(p.dmass, 0.02)), h("td", {}, pctPill(p.dinertia, 0.05)), h("td", {}, mmPill(p.dcom, 0.005))))))));
    if (m.on_plane.length) out.push(h("div", { class: "chips", style: "margin-top:6px" }, h("span", { class: "hint" }, "on the plane:"), ...m.on_plane.map((o) => chipFor(selLink(o.index)))));
    if (m.unmatched.length) out.push(h("div", { class: "chips", style: "margin-top:4px" }, h("span", { class: "hint" }, "no partner:"),
      ...m.unmatched.map((u) => h("span", { class: "chip link", onclick: () => select(selLink(u.index)) }, `${body(u.index).short} ${(1000 * u.offset).toFixed(0)} mm`))));
    out.push(h("div", { class: "chart", id: "chart-mirror" }));
  }
  box.replaceChildren(...out);
  drawCharts(rep, links);
  if (S.tab === "checks") resizeCharts();
}

function resizeCharts() {   // charts drawn while their tab was hidden have no width: size them when shown
  if (typeof Plotly === "undefined") return;
  requestAnimationFrame(() => document.querySelectorAll(".chart").forEach((c) => { if (c.data) Plotly.Plots.resize(c); }));
}

function drawCharts(rep, links) {
  if (typeof Plotly === "undefined") return;
  const base = { margin: { l: 50, r: 10, t: 30, b: 40 }, font: { size: 11, family: "system-ui" }, paper_bgcolor: "#fff", plot_bgcolor: "#fff" };
  const cfg = { displayModeBar: false, responsive: true };
  // inertia: model against estimate, every principal moment
  const pts = links.filter((v) => v.inertia_ratio).flatMap((v) => v.inertia_model.map((mdl, k) => ({ x: v.inertia_estimate[k], y: mdl, r: mdl / v.inertia_estimate[k], name: body(v.index).short, k, i: v.index })));
  if (pts.length && document.getElementById("chart-inertia")) {
    const lo = Math.min(...pts.flatMap((p) => [p.x, p.y])) / 2, hi = Math.max(...pts.flatMap((p) => [p.x, p.y])) * 2;
    const line = (f, dash) => ({ x: [lo, hi], y: [f * lo, f * hi], mode: "lines", line: { color: "#9ca3af", dash, width: 1 }, hoverinfo: "skip", showlegend: false });
    Plotly.react("chart-inertia", [line(1, "solid"), line(0.25, "dot"), line(4, "dot"), {
      x: pts.map((p) => p.x), y: pts.map((p) => p.y), mode: "markers", customdata: pts.map((p) => p.i),
      text: pts.map((p) => `${p.name} · axis ${p.k + 1}<br>model ${sci(p.y)} · estimate ${sci(p.x)} · ×${p.r.toFixed(2)}`),
      hovertemplate: "%{text}<extra></extra>", showlegend: false,
      marker: { size: 7, color: pts.map((p) => (p.r >= 0.5 && p.r <= 2 ? "#2e7d32" : p.r >= 0.25 && p.r <= 4 ? "#b26a00" : "#c62828")), line: { width: 0.5, color: "#fff" } } }],
      { ...base, title: { text: "Principal inertia: model against estimate from mass and shape (kg·m²)", font: { size: 12 } },
        xaxis: { type: "log", title: "estimate (uniform solid)" }, yaxis: { type: "log", title: "model" } }, cfg);
    document.getElementById("chart-inertia").on("plotly_click", (ev) => { const p = ev.points[0]; if (p && p.customdata !== undefined) select(selLink(p.customdata)); });
  }
  const heavy = [...links].sort((a, b) => b.mass - a.mass).slice(0, 25).reverse();
  if (document.getElementById("chart-mass")) {
    Plotly.react("chart-mass", [{ type: "bar", orientation: "h", x: heavy.map((v) => v.mass), y: heavy.map((v) => body(v.index).short), customdata: heavy.map((v) => v.index),
      marker: { color: "#5b8fc9" }, hovertemplate: "%{y}: %{x:.3f} kg<extra></extra>" }],
      { ...base, margin: { l: 150, r: 10, t: 30, b: 30 }, title: { text: "Mass per link (kg), heaviest 25", font: { size: 12 } } }, cfg);
    document.getElementById("chart-mass").on("plotly_click", (ev) => select(selLink(ev.points[0].customdata)));
  }
  const m = rep.mirror;
  if (m && m.pairs.length && document.getElementById("chart-mirror")) {
    const labels = m.pairs.map((p) => `${body(p.a_index).short}↔${body(p.b_index).short}`);
    Plotly.react("chart-mirror", [
      { type: "bar", name: "Δ mass %", x: labels, y: m.pairs.map((p) => 100 * Math.abs(p.dmass)), marker: { color: "#5b8fc9" } },
      { type: "bar", name: "Δ inertia %", x: labels, y: m.pairs.map((p) => 100 * p.dinertia), marker: { color: "#e3a43b" } },
      { type: "bar", name: "Δ CoM mm", x: labels, y: m.pairs.map((p) => 1000 * p.dcom), marker: { color: "#9b6bc4" } }],
      { ...base, barmode: "group", margin: { l: 40, r: 10, t: 30, b: 110 }, title: { text: "Mirror pairs (dotted: 2 % / 2 mm)", font: { size: 12 } },
        legend: { orientation: "h", y: 1.12 }, shapes: [{ type: "line", xref: "paper", x0: 0, x1: 1, y0: 2, y1: 2, line: { color: "#c62828", dash: "dot", width: 1 } }] }, cfg);
  }
}

// ---------- simulation bar ----------
function renderSim() {
  const s = st(), sim = s.sim || {};
  const can = !!(s.capabilities && s.capabilities.physics);
  $("#simbar").classList.toggle("off", !can);
  $("#simbar").title = can ? "" : "Physics is not available for this simulator yet";
  const play = $("#sim-play");
  play.disabled = !can; $("#sim-step").disabled = !can || sim.playing;
  play.textContent = sim.playing ? "⏸ Pause" : "▶ Play";
  play.classList.toggle("playing", !!sim.playing);
  $("#sim-time").textContent = `t = ${(sim.time || 0).toFixed(2)} s`;
  const set = (id, v) => { const el = $(id); if (document.activeElement !== el) el.value = v; };
  $("#sim-gravity").checked = !!sim.gravity; $("#sim-hold").checked = !!sim.hold;
  set("#sim-g", sim.g); set("#sim-kp", sim.kp); set("#sim-kd", sim.kd);
  ["#sim-gravity", "#sim-hold", "#sim-g", "#sim-kp", "#sim-kd"].forEach((q) => { $(q).disabled = !can; });
}

// ---------- scene tab ----------
function renderScene() {
  const s = st();
  $$(".switch input[data-flag]").forEach((c) => {
    c.checked = !!s.display[c.dataset.flag];
    c.disabled = c.dataset.flag === "check" && !s.capabilities.collision;
  });
  $("#capability-note").textContent = s.capabilities.note || "";
  $("#mass-table").replaceChildren(h("table", { class: "t" },
    h("thead", {}, h("tr", {}, h("th", {}, "element"), h("th", { class: "r" }, "kg in scene"), h("th", { class: "r" }, "kg asset"), h("th", {}, ""))),
    h("tbody", {}, ...s.elements.filter((e) => e.type === "robot").map((e) => h("tr", {}, h("td", {}, e.id), h("td", { class: "r mono" }, fmt(e.mass)), h("td", { class: "r mono" }, fmt(e.source_mass)),
      h("td", {}, Math.abs(e.mass - e.source_mass) <= 1e-4 * Math.max(1, e.source_mass) ? pill("ok", "good") : pill("differs", "bad")))))));
  $("#warnings").replaceChildren(...(s.warnings.length ? s.warnings.map((w) => h("div", { class: "alert warning" }, (w.element ? w.element + ": " : "") + w.message)) : [h("div", { class: "alert ok" }, "no warnings")]));
}

// ---------- project tab: file, add, elements, physics ----------
const doc = () => st().project.doc;
const docEl = (id) => doc().elements.find((e) => e.id === id);
const ADD = [
  ["box", "■", "Box"], ["sphere", "●", "Sphere"], ["cylinder", "▮", "Cylinder"], ["capsule", "⬭", "Capsule"],
  ["stairs", "▟", "Stairs"], ["ramp", "◢", "Ramp"], ["wall", "▌", "Wall"], ["robot", "◆", "Robot…"],
];
const SIZE_LABELS = { box: ["x", "y", "z"], sphere: ["r"], cylinder: ["r", "len"], capsule: ["r", "len"] };
const PARAM_UNITS = { steps: "", rise: "m", run: "m", width: "m", length: "m", angle_deg: "°", thickness: "m", height: "m" };
const hex = (c) => "#" + c.map((x) => Math.round(Math.max(0, Math.min(1, x)) * 255).toString(16).padStart(2, "0")).join("");
const unhex = (s) => [1, 3, 5].map((k) => parseInt(s.slice(k, k + 2), 16) / 255);

async function edit(e) {
  document.body.classList.add("busy");
  try { return await api("/api/edit", e); } finally { document.body.classList.remove("busy"); }
}
const update = (id, changes) => edit({ action: "update", id, changes });

function editTarget() {        // the element the form edits: the selected element, or the element of a selected link
  const sel = st().selection;
  if (S.editId && docEl(S.editId)) return S.editId;
  if (!sel || !st().bodies) return null;
  if (sel.kind === "robot" || sel.kind === "joint") return sel.element;
  return body(sel.body).element;
}

function numInput(value, onchange, attrs = {}) {
  return h("input", { type: "number", class: "num", value: value, step: attrs.step || "any", min: attrs.min, title: attrs.title,
    onchange: (ev) => { const v = Number(ev.target.value); if (Number.isFinite(v)) onchange(v); } });
}

function xyzInput(values, labels, onchange, attrs = {}) {
  const vals = [...values];
  return h("span", { class: "xyz" }, ...labels.flatMap((l, k) => [h("span", { class: "ax" }, l),
    numInput(Number(vals[k]).toFixed(attrs.digits ?? 3), (v) => { vals[k] = v; onchange([...vals]); }, attrs)]));
}

function seg(options, current, onpick) {
  return h("span", { class: "seg small" }, ...options.map(([v, label]) =>
    h("button", { class: v === current ? "active" : "", onclick: () => v !== current && onpick(v) }, label)));
}

function renderProject() {
  const s = st(), p = s.project;
  if (!p.doc) return;
  $("#tab-dirty").textContent = p.dirty ? "●" : "";
  $("#tab-dirty").className = "count " + (p.dirty ? "warn" : "");
  $("#file-state").replaceChildren(p.dirty ? h("span", { class: "dirty" }, "unsaved changes") : "saved",
    p.path ? ` · ${p.path}` : " · no file yet");
  $("#btn-undo").disabled = !p.undo; $("#btn-redo").disabled = !p.redo;
  $("#btn-undo").title = `undo the last edit (Ctrl+Z) · ${p.undo} step${p.undo === 1 ? "" : "s"}`;
  const name = $("#proj-name");
  if (document.activeElement !== name) name.value = p.doc.name;
  $$("#proj-sim button").forEach((b) => b.classList.toggle("active", b.dataset.sim === p.doc.simulator));

  $("#add-grid").replaceChildren(...ADD.map(([kind, glyph, label]) => h("button", { class: "add-btn", title: kind === "robot" ? "add a robot from a model file" : `add a ${kind}`,
    onclick: () => { if (kind === "robot") { $("#add-robot-row").classList.remove("hidden"); $("#robot-asset").focus(); } else edit({ action: "add", kind }); } },
    h("span", { class: "glyph" }, glyph), label)),
    ...(p.doc.elements.some((e) => e.type === "ground") ? [] : [h("button", { class: "add-btn", onclick: () => edit({ action: "add", kind: "ground" }) }, h("span", { class: "glyph" }, "▁"), "Ground")]));

  const target = editTarget();
  $("#el-list").replaceChildren(...p.doc.elements.map((e) => {
    const icon = e.type === "robot" ? "◆" : e.type === "ground" ? "▁" : e.type === "generator" ? { stairs: "▟", ramp: "◢", wall: "▌" }[e.kind] : ADD.find((a) => a[0] === e.shape)[1];
    const what = e.type === "prop" ? e.shape : e.type === "generator" ? e.kind : e.type === "robot" ? e.asset.split("/").pop() : "plane";
    const sc = s.elements && s.elements.find((x) => x.id === e.id);
    return h("div", { class: "el-row " + (e.id === target ? "selected" : ""), onclick: () => { S.editId = e.id; if (e.type !== "ground" && s.bodies) select(selRobot(e.id)); renderProject(); } },
      h("span", { class: "icon" }, icon),
      e.color ? h("span", { class: "swatch", style: `background:${hex(e.color)}` }) : null,
      h("span", { class: "name" }, e.id), h("span", { class: "hint" }, what),
      e.dynamic ? h("span", { class: "tag dyn" }, "dynamic") : null,
      h("span", { class: "meta" }, sc && sc.mass ? `${sc.mass.toFixed(2)} kg` : ""));
  }));
  renderElementForm(target);
  renderPhysicsForm();
}

function renderElementForm(id) {
  const box = $("#el-form");
  const e = id && docEl(id);
  if (!e) { box.replaceChildren(h("div", { class: "card-title" }, "Element"), h("div", { class: "hint" }, "Pick an element in the list above or click one in the 3D view.")); return; }
  const rows = [];
  const row = (label, input) => rows.push(h("label", {}, label), input);
  row("id", h("input", { class: "text", type: "text", value: e.id, spellcheck: "false", onchange: (ev) => { const v = ev.target.value.trim(); if (v && v !== e.id) { S.editId = v; update(e.id, { id: v }); } } }));
  if (e.pose) {
    row("position", xyzInput(e.pose.pos, ["x", "y", "z"], (v) => update(e.id, { pose: { pos: v } }), { step: 0.05 }));
    row("rotation °", xyzInput(e.pose.rpy_deg, ["r", "p", "y"], (v) => update(e.id, { pose: { rpy_deg: v } }), { step: 5, digits: 1 }));
  }
  if (e.type === "prop") {
    row("shape", seg(SHAPE_OPTS, e.shape, (v) => update(e.id, { shape: v })));
    const labels = SIZE_LABELS[e.shape];
    row("size m", xyzInput(e.size.slice(0, labels.length), labels, (v) => update(e.id, { size: [...v, ...e.size.slice(v.length)] }), { step: 0.05, min: 0.001 }));
    row("dynamic", h("span", { class: "xyz" }, h("label", { class: "switch mini" }, h("input", { type: "checkbox", checked: e.dynamic, onchange: (ev) => update(e.id, { dynamic: ev.target.checked }) }), h("span")),
      h("i", { class: "hint" }, e.dynamic ? "falls and collides" : "fixed in place")));
    if (e.dynamic) row("mass kg", numInput(e.mass, (v) => update(e.id, { mass: v }), { step: 0.1, min: 0.001 }));
  }
  if (e.type === "generator") {
    row("kind", seg([["stairs", "stairs"], ["ramp", "ramp"], ["wall", "wall"]], e.kind, (v) => update(e.id, { kind: v })));
    const defs = st().project.generator_defaults[e.kind];
    for (const [k, d] of Object.entries(defs)) {
      const v = e.params[k] ?? d;
      row(`${k.replace("_deg", "")} ${PARAM_UNITS[k] || ""}`, h("span", { class: "xyz" }, numInput(v, (x) => update(e.id, { params: { ...e.params, [k]: k === "steps" ? Math.max(1, Math.round(x)) : x } }), { step: k === "steps" ? 1 : 0.05, min: 0 }),
        e.params[k] !== undefined ? h("a", { class: "hint", style: "cursor:pointer", title: `default ${d}`, onclick: () => { const q = { ...e.params }; delete q[k]; update(e.id, { params: q }); } }, "default") : null));
    }
  }
  if (e.type === "prop" || e.type === "generator") {
    row("colour", h("input", { type: "color", value: hex(e.color), onchange: (ev) => update(e.id, { color: unhex(ev.target.value) }) }));
    row("friction", numInput(e.friction, (v) => update(e.id, { friction: v }), { step: 0.05, min: 0 }));
  }
  if (e.type === "robot") {
    row("asset", h("input", { class: "text", type: "text", value: e.asset, spellcheck: "false", onchange: (ev) => update(e.id, { asset: ev.target.value.trim() }) }));
    row("base", seg([["floating", "floating"], ["fixed", "fixed"]], e.base, (v) => update(e.id, { base: v })));
    const argText = Object.entries(e.xacro_args || {}).map(([k, v]) => `${k}:=${v}`).join(" ");
    if (/\.xacro$/i.test(e.asset) || argText)
      row("xacro args", h("input", { class: "text", type: "text", value: argText, placeholder: "name:=value …", spellcheck: "false",
        title: "xacro arguments, e.g. ur_type:=ur5e name:=ur",
        onchange: (ev) => { const args = {}; for (const t of ev.target.value.trim().split(/\s+/).filter(Boolean)) { const [k, ...v] = t.split(":="); if (k && v.length) args[k] = v.join(":="); }
          update(e.id, { xacro_args: args }); } }));
    row("ROS packages", h("input", { class: "text", type: "text", value: (e.packages || []).join("; "), placeholder: "found automatically · extra folders; separated by ;", spellcheck: "false",
      title: "folders with ROS packages (searched below). Packages are also found through ROS_PACKAGE_PATH, AMENT_PREFIX_PATH and the model's own repository",
      onchange: (ev) => update(e.id, { packages: ev.target.value.split(";").map((x) => x.trim()).filter(Boolean) }) }));
    const sc = (st().elements || []).find((x) => x.id === e.id);
    if (sc && sc.packages && Object.keys(sc.packages).length)
      row("resolved", h("span", { class: "hint" }, Object.entries(sc.packages).map(([k, v]) => `${k} → ${v}`).join(" · ")));
    const n = Object.keys(e.initial_joints || {}).length;
    row("initial joints", h("span", { class: "hint" }, n ? `${n} set in the file` : "from the model"));
  }
  const actions = h("div", { class: "form-actions" },
    e.type !== "ground" && st().bodies ? h("button", { class: "btn small", onclick: () => { select(selRobot(e.id)); $$(".tab").find((t) => t.dataset.tab === "explore").click(); } }, "Show in explorer") : null,
    h("span", { style: "flex:1" }),
    e.type !== "ground" ? h("button", { class: "btn small", onclick: () => edit({ action: "duplicate", id: e.id }) }, "⧉ Duplicate") : null,
    h("button", { class: "btn small danger", onclick: () => { S.editId = null; edit({ action: "remove", id: e.id }); } }, "✕ Remove"));
  const kind = e.type === "prop" ? `${e.shape}` : e.type === "generator" ? e.kind : e.type;
  box.replaceChildren(h("div", { class: "d-head" }, h("span", { class: "d-kind" }, kind), h("span", { class: "d-title" }, e.id)),
    h("div", { class: "form" }, ...rows), actions,
    e.pose && st().display && st().display.move ? h("div", { class: "hint", style: "margin-top:6px" }, "Drag the handle in the 3D view to move it; the pose is written when you let go.") : null);
}
const SHAPE_OPTS = [["box", "box"], ["sphere", "sphere"], ["cylinder", "cylinder"], ["capsule", "capsule"]];

function renderPhysicsForm() {
  const d = doc(), sim = d.simulator, ph = d.physics[sim];
  if (!ph) {   // the built-in backend: no physics
    $("#physics-form").replaceChildren(h("div", { class: "card-title" }, "Physics"),
      h("div", { class: "hint" }, "The built-in backend (plain Python) moves joints kinematically and checks collisions; it has no physics. Switch the simulator to MuJoCo or Isaac to play. Their settings are kept in the project either way."));
    return;
  }
  const rows = [];
  const row = (label, input) => rows.push(h("label", {}, label), input);
  const set = (changes) => edit({ action: "physics", simulator: sim, changes });
  if (sim === "mujoco") {
    row("timestep s", numInput(ph.timestep, (v) => set({ timestep: v }), { step: 0.0005, min: 0.0001 }));
    row("integrator", h("select", { onchange: (ev) => set({ integrator: ev.target.value }) },
      ...["implicitfast", "implicit", "RK4", "Euler"].map((x) => h("option", { value: x, selected: x === ph.integrator }, x))));
  } else {
    row("dt s", numInput(ph.dt, (v) => set({ dt: v }), { step: 0.001, min: 0.0001 }));
  }
  row("gravity m/s²", xyzInput(ph.gravity, ["x", "y", "z"], (v) => set({ gravity: v }), { step: 0.1, digits: 2 }));
  $("#physics-form").replaceChildren(h("div", { class: "card-title" }, `Physics · ${sim === "mujoco" ? "MuJoCo" : "Isaac"}`,
    h("span", { class: "hint" }, " (saved in the project; the bar above changes gravity for this session only)")), h("div", { class: "form" }, ...rows),
    sim === "isaac" ? h("div", { class: "hint", style: "margin-top:6px" }, "Isaac uses the magnitude of gravity along −z.") : null);
}

function filePrompt(mode) {      // "saveas" | "open": the path row under the file buttons
  S.fileMode = mode;
  const row = $("#file-path-row"), inp = $("#file-path");
  row.classList.remove("hidden");
  inp.placeholder = mode === "open" ? "project.yaml to open (or its folder)" : "save as: project.yaml path (or a folder)";
  inp.value = mode === "saveas" ? st().project.path || "" : "";
  inp.focus();
}

async function fileGo() {
  const path = $("#file-path").value.trim();
  if (!path) return;
  const r = S.fileMode === "open" ? await api("/api/open", { path }) : await api("/api/save", { path });
  if (r.ok) { $("#file-path-row").classList.add("hidden"); toast("info", S.fileMode === "open" ? `Opened ${path}` : `Saved ${r.path}`); }
}

// ---------- toasts ----------
function toast(kind, text, onclick) {
  const t = h("div", { class: `toast ${kind}`, onclick: () => { if (onclick) onclick(); t.remove(); } }, text);
  $("#toasts").append(t);
  setTimeout(() => t.remove(), kind === "error" ? 7000 : 3500);
}

// ---------- state and events ----------
function renderAllExplore() { renderFilters(); renderTree(); renderDetails(); }
function renderAll() {
  const s = st();
  renderHeader();
  renderProject();
  if (s.error || !s.bodies) {
    $("#tree").replaceChildren(h("div", { class: "alert error", style: "margin:12px" }, h("b", {}, "Error: "), s.error ? s.error.message : "no scene",
      s.error && s.error.detail ? h("pre", { style: "white-space:pre-wrap;font-size:11px" }, s.error.detail.slice(-3000)) : null));
    $("#details").replaceChildren();
    return;
  }
  renderAllExplore(); renderMirror(); renderReport(); renderScene(); renderSim();
}

async function loadState() { S.state = await api("/api/state"); renderAll(); }

function onEvent(ev) {
  if (!S.state) return;
  const s = st();
  switch (ev.type) {
    case "state": loadState(); break;
    case "selection": {
      s.selection = ev.selection; S.editId = null;
      const sel = ev.selection;      // the explorer's element filter follows the selection
      const eid = !sel ? null : sel.kind === "link" ? (body(sel.body) || {}).element : sel.element;
      if (eid && S.element !== "*" && S.element !== eid && (s.elements || []).some((x) => x.id === eid)) { S.element = eid; renderFilters(); }
      renderTree(); renderDetails(); renderProject(); break;
    }
    case "joints":
      for (const v of ev.values) { const j = jointOf(v.element, v.name); if (j) j.value = v.value; }
      s.limit = ev.limit; s.free = [];
      if (ev.limit) {
        const j = jointOf(ev.limit.element, ev.limit.joint);
        toast("error", `Collision: ${ev.limit.joint} stopped at ${fmtJ(ev.limit.reached, j)} — ${why(ev.limit.contacts)}`, () => select(selJoint(ev.limit.element, ev.limit.joint)));
      }
      if (!(ev.values.length === 1 && updateJointInPlace(ev.values[0].element, ev.values[0].name))) renderDetails();
      renderTree();
      break;
    case "display": s.display = ev.display; if (ev.isolate !== undefined) s.isolate = ev.isolate; renderScene(); renderDetails(); renderProject(); break;
    case "mirror": s.mirror = ev.mirror; renderMirror(); renderTree(); renderDetails(); break;
    case "report": loadState(); break;
    case "sim": {
      const wasPlaying = s.sim && s.sim.playing;
      s.sim = ev.sim;
      for (const v of ev.values || []) { const j = jointOf(v.element, v.name); if (j) j.value = v.value; }
      if (ev.ncontacts !== undefined) $("#sim-contacts").textContent = `${ev.ncontacts} contact${ev.ncontacts === 1 ? "" : "s"}`;
      renderSim();
      const sel = s.selection;
      if (wasPlaying !== s.sim.playing) renderDetails();   // the joint controls change meaning (target vs. value)
      else if (sel && sel.kind === "joint") updateJointInPlace(sel.element, sel.name);
      if ((ev.values || []).length) updateTreeValues();
      break;
    }
    case "toast": toast(ev.kind || "info", ev.text); break;
  }
}

// ---------- wiring ----------
function wire() {
  $$(".tab").forEach((t) => t.addEventListener("click", () => {
    $$(".tab").forEach((x) => x.classList.toggle("active", x === t));
    $$(".tabpane").forEach((p) => p.classList.toggle("active", p.id === "tab-" + t.dataset.tab));
    S.tab = t.dataset.tab;
    if (S.tab === "checks") resizeCharts();
  }));
  $$("#type-seg button").forEach((b) => b.addEventListener("click", () => { S.type = b.dataset.type; renderAllExplore(); }));
  $("#search").addEventListener("input", (e) => { S.search = e.target.value; renderTree(); });
  $("#btn-reset").addEventListener("click", () => api("/api/reset", {}));
  $("#btn-reload").addEventListener("click", async (e) => { e.target.disabled = true; await api("/api/reload", {}); e.target.disabled = false; });
  $("#btn-checks").addEventListener("click", async (e) => {
    const b = e.target; b.disabled = true; b.replaceChildren(h("span", { class: "spin" }), " Checking…");
    await api("/api/checks", {}); b.disabled = false; b.textContent = "Run checks";
  });
  $$("#mirror-normal button").forEach((b) => b.addEventListener("click", () => api("/api/mirror", { normal: b.dataset.n })));
  $("#mirror-tol").addEventListener("change", (e) => api("/api/mirror", { tolerance: Number(e.target.value) / 1000 }));
  $$(".switch input[data-flag]").forEach((c) => c.addEventListener("change", () => api("/api/display", { [c.dataset.flag]: c.checked })));
  // physics
  $("#sim-play").addEventListener("click", () => api("/api/sim", { action: st().sim.playing ? "pause" : "play" }));
  $("#sim-step").addEventListener("click", () => api("/api/sim", { action: "step" }));
  $("#sim-gravity").addEventListener("change", (e) => api("/api/sim", { gravity: e.target.checked }));
  $("#sim-hold").addEventListener("change", (e) => api("/api/sim", { hold: e.target.checked }));
  for (const [id, key] of [["#sim-g", "g"], ["#sim-kp", "kp"], ["#sim-kd", "kd"]])
    $(id).addEventListener("change", (e) => api("/api/sim", { [key]: Number(e.target.value) }));
  // project tab
  $("#btn-undo").addEventListener("click", () => api("/api/undo", {}));
  $("#btn-redo").addEventListener("click", () => api("/api/redo", {}));
  $("#btn-save").addEventListener("click", async () => {
    if (!st().project.path) return filePrompt("saveas");
    const r = await api("/api/save", {}); if (r.ok) toast("info", `Saved ${r.path}`);
  });
  $("#btn-saveas").addEventListener("click", () => filePrompt("saveas"));
  $("#btn-open").addEventListener("click", () => filePrompt("open"));
  $("#file-go").addEventListener("click", fileGo);
  $("#file-path").addEventListener("keydown", (e) => { if (e.key === "Enter") fileGo(); if (e.key === "Escape") $("#file-path-row").classList.add("hidden"); });
  $("#file-cancel").addEventListener("click", () => $("#file-path-row").classList.add("hidden"));
  $("#proj-name").addEventListener("change", (e) => { const v = e.target.value.trim(); if (v) edit({ action: "project", changes: { name: v } }); });
  $$("#proj-sim button").forEach((b) => b.addEventListener("click", () => {
    if (b.dataset.sim !== doc().simulator) { toast("info", `Starting ${b.textContent}…`); edit({ action: "project", changes: { simulator: b.dataset.sim } }); }
  }));
  const addRobot = async () => { const a = $("#robot-asset").value.trim(); if (!a) return; const r = await edit({ action: "add", kind: "robot", asset: a }); if (r.ok) { $("#add-robot-row").classList.add("hidden"); $("#robot-asset").value = ""; } };
  $("#robot-go").addEventListener("click", addRobot);
  $("#robot-asset").addEventListener("keydown", (e) => { if (e.key === "Enter") addRobot(); if (e.key === "Escape") $("#add-robot-row").classList.add("hidden"); });
  $("#robot-cancel").addEventListener("click", () => $("#add-robot-row").classList.add("hidden"));
  document.addEventListener("keydown", (e) => {
    if (!(e.ctrlKey || e.metaKey) || ["INPUT", "SELECT", "TEXTAREA"].includes(document.activeElement.tagName)) return;
    const k = e.key.toLowerCase();
    if (k === "z") { e.preventDefault(); api(e.shiftKey ? "/api/redo" : "/api/undo", {}); }
    else if (k === "y") { e.preventDefault(); api("/api/redo", {}); }
    else if (k === "s") { e.preventDefault(); $("#btn-save").click(); }
  });
  // splitter
  const sp = $("#splitter"), panel = $("#panel"), frame = $("#viser");
  sp.addEventListener("pointerdown", (e) => {
    sp.classList.add("drag"); frame.style.pointerEvents = "none"; sp.setPointerCapture(e.pointerId);
    const move = (ev) => { panel.style.width = Math.max(360, window.innerWidth - ev.clientX - 3) + "px"; };
    const up = () => { sp.classList.remove("drag"); frame.style.pointerEvents = ""; sp.removeEventListener("pointermove", move); sp.removeEventListener("pointerup", up); };
    sp.addEventListener("pointermove", move); sp.addEventListener("pointerup", up);
  });
}

(async function main() {
  wire();
  const cfg = await api("/api/config");
  $("#viser").src = cfg.viser_path;   // the 3D view, through this page's own port
  await loadState();
  const es = new EventSource("/api/events");
  es.onmessage = (m) => onEvent(JSON.parse(m.data));
})();
