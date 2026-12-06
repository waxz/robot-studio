// Robot Studio web panel. Talks to studio/web.py: GET /api/state, POST /api/<action>, events from /api/events.
"use strict";

const S = {
  state: null, type: "all", element: null, search: "", collapsed: new Set(), tab: "explore",
  sort: { col: "mass", dir: -1 }, dragging: false, inflight: false, pending: null,
};
// optional parts are written `cond ? part : null`: replaceChildren would show them as the text "null"
const _replaceChildren = Element.prototype.replaceChildren;
Element.prototype.replaceChildren = function (...kids) {
  return _replaceChildren.apply(this, kids.filter((k) => k !== null && k !== undefined && k !== false));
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

// The server takes a POST to /api/ only with this session's token (studio/web.py): every fetch of ours carries it.
const STUDIO_TOKEN = document.querySelector('meta[name="studio-token"]')?.content || "";
{
  const plainFetch = window.fetch.bind(window);
  window.fetch = (url, opt = {}) => {
    if (typeof url === "string" && url.startsWith("/api/")) opt = { ...opt, headers: { ...(opt.headers || {}), "X-Studio-Token": STUDIO_TOKEN } };
    return plainFetch(url, opt);
  };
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
// ---------- the shared robot selector (Explore, Checks, Kinematics) ----------
// S.robot: a robot's id, or "*" (all; not in Kinematics, which shows one robot). A click on a robot in the 3D view
// selects it. Explore lists the equipment (props, generated shapes, layouts) through its Equipment filter.
function currentRobot() {
  const robots = ((st() && st().elements) || []).filter((e) => e.type === "robot");
  if (!S.robot || (S.robot !== "*" && !robots.find((e) => e.id === S.robot))) S.robot = robots.length === 1 ? robots[0].id : "*";
  return S.robot;
}
// the equipment's categories (the Explore filter, the Designer list)
const EQ_CATS = [["conveyor", "Conveyors"], ["flow", "Sources and chutes"], ["sensor", "Sensors"], ["panel", "Operator panels"], ["shape", "Shapes"], ["layout", "Layouts"]];
const CONVEYOR_SET = new Set(["belt", "roller", "curved_belt", "curved_roller", "polygon_belt", "diverter", "wheel_sorter", "elevator"]);
function categoryOf(id) {
  const d = docEl(id) || {};
  if (d.type === "robot") return "robot";
  if (d.type === "layout") return "layout";
  if (d.type === "generator") return CONVEYOR_SET.has(d.kind) ? "conveyor" : ["source", "pallet", "chute"].includes(d.kind) ? "flow"
    : ["ir_sensor", "laser_banner"].includes(d.kind) ? "sensor" : d.kind === "control_panel" ? "panel" : "shape";
  return "shape";
}
const kindOf = (id) => { const d = docEl(id) || {}; return d.type === "prop" ? d.shape : d.type === "generator" ? d.kind : d.type || ""; };
const glyphOf = (id) => { const d = docEl(id) || {}; const k = d.type === "layout" ? "layout" : d.type === "robot" ? "robot" : kindOf(id);
  return (ADD.find((a) => a[0] === k) || [0, "■"])[1]; };

function setRobot(id, quiet) {
  if (id === S.robot) return;
  S.robot = id;
  S.element = id;
  if (id !== "*" && K.element !== id && robotsOf().some((r) => r.id === id)) {
    K.element = id; K.frame = null; K.target = null; K.sols = null; K.ik = null; K.design = null; K.designKey = null;
    if (K.drag) { K.drag = false; api("/api/ik_target", { element: null }); }
  }
  if (quiet) return;
  renderRobotBar(); renderAllExplore(); renderReport(); renderMirror();
  if (S.tab === "kin") kinRefresh();
}

function renderRobotBar() {
  const bar = $("#robot-bar");
  const els = ((st() && st().elements) || []).filter((e) => e.type === "robot");
  const shown = ["explore", "checks", "kin"].includes(S.tab) && els.length && !(S.tab === "explore" && S.type === "equipment");
  bar.classList.toggle("hidden", !shown);
  if (!shown) return;
  const cur = currentRobot();
  const kin = S.tab === "kin";
  const robots = els.filter((e) => e.type === "robot"), others = els.filter((e) => e.type !== "robot");
  const kinCur = kin ? (cur === "*" ? K.element || (robots[0] || {}).id : cur) : cur;
  const rep = st().report;
  const count = (id) => (rep ? rep.issues.filter((i) => issueElement(i) === id && i.severity !== "info").length : 0);
  const chip = (e) => h("span", { class: "chip robot " + (kinCur === e.id ? "active" : ""), title: rep && e.type === "robot" ? `${count(e.id)} errors and warnings in the checks` : e.type,
    onclick: () => { setRobot(e.id); if (S.tab === "explore") select(selRobot(e.id)); } }, e.type === "layout" ? `${e.id} · layout` : e.type === "robot" || e.dynamic ? (e.mass > 1e-6 ? `${e.id} · ${e.mass.toFixed(2)} kg` : `${e.id} · no mass`) : `${e.id} · static`,
    rep && count(e.id) ? h("span", { class: "count warn", style: "margin-left:4px" }, count(e.id)) : null);
  bar.replaceChildren(
    ...(!kin && els.length > 1 ? [h("span", { class: "chip " + (cur === "*" ? "active" : ""), onclick: () => setRobot("*") }, "All")] : []),
    ...robots.map(chip));
}

function renderFilters() {
  S.element = currentRobot();
  renderRobotBar();
  $$("#type-seg button").forEach((b) => b.classList.toggle("active", b.dataset.type === S.type));
  const box = $("#eq-cats"), eq = S.type === "equipment" || S.type === "all";
  box.classList.toggle("hidden", !eq);
  if (!eq) return;
  box.replaceChildren(...filterChips(exploreItems(), EQ_CATS, renderAllExplore));
}
// ---- the category and kind filter, one for Explore, the Designer's list and the Fieldbus tab (S.eqCat, S.eqKind) ----
// items: [{id, cat, kind}]; groups: [[cat, label]] in their order. A row of categories, then the kinds within the
// chosen one (belt, roller, diverter, ir sensor ...); a kind chip clicked again shows them all.
function filterChips(items, groups, rerender) {
  if (S.eqCat && !items.some((i) => i.cat === S.eqCat)) S.eqCat = null;
  if (S.eqKind && !items.some((i) => i.kind === S.eqKind && (!S.eqCat || i.cat === S.eqCat))) S.eqKind = null;
  const chip = (on, label, fn, title) => h("span", { class: "chip " + (on ? "active" : ""), title: title || "", onclick: () => { fn(); rerender(); } }, label);
  const cats = groups.filter(([c]) => items.some((i) => i.cat === c));
  const row1 = [chip(!S.eqCat && !S.eqKind, `All ${items.length}`, () => { S.eqCat = null; S.eqKind = null; }),
    ...cats.map(([c, label]) => chip(S.eqCat === c && !S.eqKind, `${label} ${items.filter((i) => i.cat === c).length}`, () => { S.eqCat = c; S.eqKind = null; }))];
  const pool = S.eqCat ? items.filter((i) => i.cat === S.eqCat) : items;
  const kinds = [...new Set(pool.map((i) => i.kind))].filter(Boolean);
  const row2 = kinds.length > 1 ? kinds.map((k) => chip(S.eqKind === k, `${k.replace(/_/g, " ")} ${pool.filter((i) => i.kind === k).length}`,
    () => { S.eqKind = S.eqKind === k ? null : k; }, "this kind only (again: all of them)")) : [];
  return [h("div", { class: "chips fchips" }, ...row1), row2.length ? h("div", { class: "chips fchips kinds" }, ...row2) : null];
}
const filterPass = (i) => (!S.eqCat || i.cat === S.eqCat) && (!S.eqKind || i.kind === S.eqKind);
const exploreItems = () => (st().elements || []).filter((e) => e.type !== "robot").map((e) => ({ id: e.id, cat: categoryOf(e.id), kind: kindOf(e.id) }));

function equipmentMeta(el) {
  const k = kindOf(el.id).replace(/_/g, " ");
  if (el.type === "layout") return `layout · ${(el.layout && el.layout.segments) || 0} lines · ${el.nbody} walls`;
  const u = st().flow && st().flow.units && st().flow.units[el.id];
  const live = u ? (u.speed !== undefined ? ` · ${Number(u.speed).toFixed(2)} m/s` : u.blocked !== undefined ? (u.blocked ? " · blocked" : " · clear") : u.count !== undefined ? ` · ${u.count} in` : "") : "";
  return `${k}${el.dynamic ? " · dynamic" : ""}${live}`;
}

function treeRows() {
  const s = st(), rows = [];
  const iss = issuesByBody();
  const text = S.search.trim().toLowerCase();
  const showRobots = S.type !== "equipment", showEq = S.type === "all" || S.type === "equipment";
  const robots = (s.elements || []).filter((e) => e.type === "robot" && (S.element === "*" || e.id === S.element));
  const equipment = (s.elements || []).filter((e) => e.type !== "robot" && filterPass({ cat: categoryOf(e.id), kind: kindOf(e.id) })
    && (!text || `${e.id} ${kindOf(e.id)}`.toLowerCase().includes(text)));
  if (S.type === "equipment") {   // grouped by category
    for (const [c, label] of EQ_CATS) {
      const mine = equipment.filter((e) => categoryOf(e.id) === c);
      if (!mine.length) continue;
      rows.push({ kind: "group", name: label, meta: `${mine.length}` });
      for (const el of mine) rows.push({ kind: "robot", sel: selRobot(el.id), name: el.id, depth: 1, shape: true, glyph: glyphOf(el.id), meta: equipmentMeta(el) });
    }
    return rows;
  }
  for (const el of showRobots ? robots : []) {
    const depth = depthMap(el);
    if ((!text || el.id.toLowerCase().includes(text)) && (S.type === "all" || S.type === "robot")) rows.push({ kind: "robot", sel: selRobot(el.id), name: el.id, depth: 0,
      meta: `${el.nbody} links · ${el.njoint} joints` });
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
  if (showEq && equipment.length) {
    if (rows.length) rows.push({ kind: "group", name: "Equipment", meta: `${equipment.length}` });
    for (const el of equipment) rows.push({ kind: "robot", sel: selRobot(el.id), name: el.id, depth: 0, shape: true, glyph: glyphOf(el.id), meta: equipmentMeta(el) });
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
    if (r.kind === "group") return h("div", { class: "row group" }, h("span", { class: "name" }, r.name), h("span", { class: "meta" }, r.meta));
    const icon = r.glyph || (r.shape ? "■" : r.kind === "robot" ? "◆" : r.kind === "joint" ? "⟳" : "▣");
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
  const note = sel.kind === "robot" && (docEl(sel.element) || {}).note;
  if (note) parts.splice(1, 0, h("div", { class: "el-note", title: "its note (Designer: the element's form)" }, note));
  box.replaceChildren(...parts.filter((x) => x));
}

// ---- the details card's shared parts: the owner and relations, the jump to the Designer
function switchTab(name) { const t = $$(".tab").find((x) => x.dataset.tab === name); if (t) t.click(); }
function openInDesigner(eid) {
  S.editId = eid;
  switchTab("designer");
  renderProject();
  requestAnimationFrame(() => { const f = $("#el-form"); if (f) f.scrollIntoView({ block: "start", behavior: "smooth" }); });
}
const designerButton = (eid) => h("button", { class: "btn small", title: "edit its position and properties in the Designer tab", onclick: () => openInDesigner(eid) }, "✎ Edit in Designer");
const ownerChip = () => h("span", { class: "chip", title: "the project (its settings: the Project tab)", onclick: () => switchTab("project") }, `project · ${st().project.name}`);
function relationRows(eid) {   // how an element hangs together with the others (studio/app.py relations)
  const r = (st().relations || {})[eid] || {};
  const chips = (ids) => (ids || []).map((id) => (docEl(id) ? chipFor(selRobot(id)) : h("span", { class: "chip" }, id)));
  return [["Placed on", chips(r.on)], ["Carries", chips(r.carries)], ["Fed by", chips(r.fed_by)], ["Feeds", chips(r.feeds)],
    ["Triggered by", chips(r.triggered_by)], ["Triggers", chips(r.triggers)], ["Infeed", chips(r.infeed)], ["Infeed of", chips(r.infeed_of)],
    ["Controller", (r.controller || []).map((f) => h("span", { class: "chip", title: "the controller (Project tab) names it: it reads or commands it", onclick: () => switchTab("project") }, f))]];
}
const poseText = (d) => `${vec(d.pose && d.pose.pos, 3)} m · yaw ${fmt(d.pose && d.pose.rpy_deg && d.pose.rpy_deg[2], 1)}°`;

function robotDetails(eid) {
  const e = st().elements.find((x) => x.id === eid);
  const d = docEl(eid) || {};
  const lk = e.looks || {};
  const rep = st().report && st().report.robots[eid];
  return [h("div", { class: "d-head" }, h("span", { class: "d-kind" }, "robot"), h("span", { class: "d-title" }, eid)),
    h("div", { class: "d-actions" }, isolateButton(), designerButton(eid),
      h("button", { class: "btn small", title: "every robot's joints back to the initial pose (and the physics to time 0)", onclick: () => api("/api/reset", {}) }, "⟲ Reset joints")),
    kv([["base", d.base === "fixed" ? "fixed to the world" : "floating (free to fall and move)"], ["pose", poseText(d)],
      ["mass", `${fmt(e.mass)} kg (asset ${fmt(e.source_mass)} kg)`], ["links · joints", `${e.nbody} · ${e.njoint}`],
      ["nq · nv · actuators", `${e.nq} · ${e.nv} · ${e.nu}`],
      ["visual geoms", `${lk.visual || 0}: ${lk.textured || 0} textured, ${lk.colored || 0} coloured, ${lk.default || 0} grey`],
      ["asset", e.asset], ...(rep ? [["centre of mass", vec(rep.com) + " m"]] : [])]),
    ...(d.control === "external" ? [h("div", { class: "h" }, "Robot program"), h("div", { id: "robot-live", "data-el": eid, class: "flow-live" }),
      h("div", { class: "hint" }, "Start it beside the studio: ", h("span", { class: "mono" }, `~/.venv-studio/bin/python -m studio.robot_program <project> --robot ${eid}`))] : []),
    h("div", { class: "h" }, "Structure"),
    rel([["Owner", [ownerChip()]], ["Root link", [chipFor(selLink(e.root_body))]], ["Joints", st().joints.filter((j) => j.element === eid).map((j) => chipFor(selJoint(eid, j.name)))],
      ...relationRows(eid)])];
}

const MAIN_PARAMS = ["length", "width", "radius", "start_deg", "end_deg", "height", "levels", "rows", "columns", "interval", "mode", "capacity", "span", "mount"];
function shapeDetails(eid) {     // a prop or a generated shape
  const e = st().elements.find((x) => x.id === eid);
  if (e.type === "layout") return layoutDetails(eid);
  const d = docEl(eid) || {};
  const what = d.type === "prop" ? d.shape : d.kind;
  const p = d.type === "generator" ? { ...st().project.generator_defaults[d.kind], ...d.params } : {};
  const main = MAIN_PARAMS.filter((k) => k in p).map((k) => `${k.replace("_deg", "").replace(/_/g, " ")} ${typeof p[k] === "number" ? +Number(p[k]).toFixed(3) : p[k]}${typeof p[k] === "number" ? (PARAM_UNITS[k] ?? PARAM_UNITS_MORE[k] ?? "") : ""}`).join(" · ");
  return [h("div", { class: "d-head" }, h("span", { class: "d-kind" }, what || e.type), h("span", { class: "d-title" }, eid)),
    h("div", { class: "d-actions" }, isolateButton(), designerButton(eid)),
    kv([["type", e.type === "prop" ? `prop · ${e.dynamic ? "dynamic, " + fmt(e.mass) + " kg" : "static"}` : `${categoryOf(eid)} · ${what.replace(/_/g, " ")} · ${e.nbody} parts`],
      ["pose", poseText(d)], ...(main ? [["size", main]] : []), ["friction", fmt(d.friction, 2)]]),
    h("div", { class: "h" }, "Structure"),
    rel([["Owner", [ownerChip()]], ...relationRows(eid)]),
    d.type === "generator" && FLOW_KINDS.has(d.kind) ? equipmentControls(eid, d) : null,
    h("div", { class: "hint", style: "margin-top:6px" }, "Drag the handle in the 3D view to move it, or edit it in the Designer tab.")];
}

function equipmentControls(eid, d) {   // MuJoCo: live (motors, counts); otherwise the set speed, kept in the project
  if ((st().flow_kinds || {})[eid]) return flowBlock(eid, d);
  if (!BELTED.has(d.kind) && d.kind !== "wheel_sorter") return h("div", { class: "hint", style: "margin-top:8px" }, "It runs in MuJoCo: switch the project's simulator to MuJoCo (Project tab) and press Play.");
  const p = { ...st().project.generator_defaults[d.kind], ...d.params };
  return h("div", {}, h("div", { class: "h" }, "Motor"),
    h("div", { class: "form" }, h("label", {}, "set speed m/s"), h("span", { class: "xyz" },
      numInput(p.speed, (v) => update(eid, { params: { ...d.params, speed: v } }), { step: 0.1, title: "the speed it starts with (negative: reverse); saved in the project" }),
      h("button", { class: "btn small", title: "stopped when the simulation starts", onclick: () => update(eid, { params: { ...d.params, speed: 0 } }) }, "■ Off"),
      h("button", { class: "btn small", title: "running at 0.5 m/s when the simulation starts", onclick: () => update(eid, { params: { ...d.params, speed: Math.abs(p.speed) > 1e-6 ? p.speed : 0.5 } }) }, "▶ On"))),
    h("div", { class: "hint" }, "Saved in the project. Run, stop and the live speed work while it runs in MuJoCo (Project tab: simulator)."));
}

function linkDetails(i) {
  const b = body(i), s = st();
  const isMirror = s.mirror && s.mirror.frame === i;
  const kids = childrenOf(i);
  const out = [h("div", { class: "d-head" }, h("span", { class: "d-kind" }, "link"), h("span", { class: "d-title" }, b.short)),
    h("div", { class: "d-actions" }, isolateButton(),
      h("button", { class: "btn small " + (isMirror ? "on" : ""), title: "the mirror check's plane goes through this link's frame",
        onclick: () => { api("/api/mirror", { frame: i, enabled: true }); toast("info", `Mirror plane frame: ${b.short} (mirror check on)`); } }, isMirror ? "✓ Mirror frame" : "⊕ Use as mirror frame")),
    kv([["mass", `${fmt(b.mass, 4)} kg`], ["with children", `${fmt(b.subtree_mass, 4)} kg`], ["centre of mass", vec(b.com, 4) + " m"],
      ["inertia", vec(b.inertia, 5) + " kg·m²"], ["world position", vec(b.position, 3) + " m"]]),
    h("div", { class: "h" }, "Structure"),
    rel([["Owner", [chipFor(selRobot(b.element))]], ["Joint", jointsOfBody(i).map((j) => chipFor(selJoint(j.element, j.name)))],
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
      s.sim && s.sim.playing ? h("div", { class: "alert info" }, s.sim.hold ? "Physics running: the slider sets this joint's target; the joint hold controller drives it there."
        : "Physics running with the joints limp: add or switch on the joint hold controller (Project tab) to drive them with the slider.") : null,
      free ? h("div", { class: "alert info" }, `contact-free ${fmtJ(free.lo, j)} (${why(free.blocked_lo)}) … ${fmtJ(free.hi, j)} (${why(free.blocked_hi)})`) : null),
    h("div", { class: "d-actions" }, isolateButton(),
      h("button", { class: "btn small", disabled: !s.capabilities.collision, title: "sweep to each limit; stop at the first new contact",
        onclick: async (ev) => { ev.target.disabled = true; await api("/api/free_range", { element: e, name: n }); await loadState(); } }, "↔ Free range")),
    dragModeRow(),
    kv([["type", j.type], ["axis", vec(j.axis, 3) + " (child link frame)"], ["limits", j.range ? `${fmtJ(j.range[0], j)} … ${fmtJ(j.range[1], j)}` : "none"]]),
    h("div", { class: "h" }, "Structure"),
    rel([["Owner", [chipFor(selRobot(e))]], ["Parent link", body(parent).element === e ? [chipFor(selLink(parent))] : []], ["Child link", [chipFor(selLink(j.body))]]]),
    s.capabilities.collision ? null : h("div", { class: "alert info" }, "No collision check: " + (s.capabilities.note || ""))];
}

function dragModeRow() {   // the 3D ring: grab it without clicks on links changing the selection
  const d = st().display;
  return h("div", { class: "drag-mode" + (d.drag_lock ? " on" : "") },
    h("label", { class: "switch mini", title: "clicks on parts in the 3D view keep this joint selected, so the ring can be grabbed where it sits inside a link" },
      h("input", { type: "checkbox", checked: d.drag_lock, disabled: !d.ring, onchange: (ev) => api("/api/display", { drag_lock: ev.target.checked }) }), h("span"), "drag mode"),
    h("span", { class: "hint" }, d.ring ? (d.drag_lock ? "selection locked · drag the ring (drawn on top)" : "lock the selection to grab the ring") : "the drag ring is off (Scene tab)"),
    h("span", { style: "flex:1" }),
    h("span", { class: "hint" }, "ring"),
    h("input", { type: "range", min: 0.05, max: 1.0, step: 0.05, value: d.ring_size ?? 0.25, style: "width:90px", title: "ring size (m)", disabled: !d.ring,
      onchange: (ev) => api("/api/display", { ring_size: Number(ev.target.value) }) }),
    h("span", { class: "hint mono" }, `${(d.ring_size ?? 0.25).toFixed(2)} m`));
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
  const on = !!m.enabled;
  $("#mirror-on").checked = on;
  $("#mirror-body").classList.toggle("hidden", !on);
  $("#mirror-off").classList.toggle("hidden", on);
  $("#mirror-frame").textContent = m.frame !== undefined && st().bodies ? body(m.frame).short : "–";
  $("#mirror-frame").onclick = () => m.frame !== undefined && select(selLink(m.frame));
  $$("#mirror-normal button").forEach((b) => b.classList.toggle("active", b.dataset.n === m.normal));
  const tol = $("#mirror-tol");
  if (document.activeElement !== tol) tol.value = m.tolerance ? Math.round(m.tolerance * 1000) : 25;
  const plane = { x: "y-z", y: "x-z", z: "x-y" }[m.normal] || "";
  $("#mirror-text").textContent = m.frame !== undefined ? `The ${plane} plane of ${body(m.frame).short}; links pair when one's centre of mass, mirrored, lands within ${Math.round((m.tolerance || 0.025) * 1000)} mm of the other's. Run the checks again after changing this.` : "";
}

// materials for scale: a link's density is its mass over its hull volume, so hollow parts read low
const MATERIALS = [[50, "very light: hollow or mass missing"], [500, "foam, or a hollow shell"], [1600, "plastic"], [3200, "aluminium"],
  [5500, "titanium / mixed"], [9500, "steel, copper"], [20000, "tungsten"], [Infinity, "impossible"]];
const material = (d) => MATERIALS.find(([lim]) => d < lim)[1];
const densityPill = (d) => pill(d >= 1000 ? `${(d / 1000).toFixed(2)} t/m³` : `${d.toFixed(0)} kg/m³`, d > 20000 ? "bad" : d < 50 ? "mid" : "neutral");
const stepHead = (n, title, hint) => h("div", { class: "step-head", id: `step-${n}` }, h("span", { class: "step-n" }, n), h("span", { class: "step-title" }, title), hint ? h("span", { class: "hint" }, hint) : null);
const CATS = { mass: "Mass & inertia", torque: "Torques", limits: "Joint limits", mirror: "Mirror" };

function sortable(rows, keyOf, cols, rowFn, key) {   // a table whose headers sort it; S.sorts[key] = {col, dir}
  S.sorts = S.sorts || {};
  const so = S.sorts[key] || cols.find((c) => c.def) || cols[0];
  const sorter = keyOf[so.col];
  const sorted = sorter ? [...rows].sort((a, b) => (sorter(a) > sorter(b) ? 1 : sorter(a) < sorter(b) ? -1 : 0) * (so.dir || -1)) : rows;
  const th = (c) => h("th", { class: c.cls || "", onclick: c.col && keyOf[c.col] ? () => { const cur = S.sorts[key] || so;
    S.sorts[key] = { col: c.col, dir: cur.col === c.col ? -(cur.dir || -1) : -1 }; renderReport(); } : null, style: keyOf[c.col] ? "cursor:pointer" : "" },
    c.label + (so.col === c.col ? ((so.dir || -1) < 0 ? " ▾" : " ▴") : ""));
  return h("div", { class: "scroll-table" }, h("table", { class: "t" }, h("thead", {}, h("tr", {}, ...cols.map(th))), h("tbody", {}, ...sorted.map(rowFn))));
}

// the robot the Checks tab shows ("*" = all); the checks run on every robot, the tab filters
function checksRobot() {
  const robots = (st().elements || []).filter((e) => e.type === "robot");
  const cur = currentRobot();
  return { robots, el: cur === "*" || robots.some((r) => r.id === cur) ? cur : "*" };
}

function renderChecksRobots() { renderRobotBar(); }

const issueElement = (i) => i.element || (i.body !== null && i.body !== undefined && body(i.body) ? body(i.body).element : null);

function filterReport(full, el) {
  if (!full || el === "*") return full;
  const mine = (b) => body(b) && body(b).element === el;
  const m = full.mirror;
  return { ...full,
    issues: full.issues.filter((i) => issueElement(i) === el),
    links: Object.fromEntries(Object.entries(full.links).filter(([k]) => mine(Number(k)))),
    parts: full.parts.filter((p) => p.element === el),
    robots: full.robots[el] ? { [el]: full.robots[el] } : {},
    torques: (full.torques || []).filter((t) => t.element === el),
    joints: (full.joints || []).filter((j) => j.element === el),
    mirror: m && mine(m.frame) ? m : m ? { ...m, pairs: [], on_plane: [], unmatched: [], elsewhere: body(m.frame).element } : m };
}

function renderReport() {
  const box = $("#report");
  renderChecksRobots();
  const rep = filterReport(st().report, checksRobot().el);
  $("#checks-hint").textContent = `physical properties at the current pose · gravity ${fmt((st().sim || {}).g || 9.81, 2)} m/s²`;
  if (!rep) {
    box.replaceChildren(h("div", { class: "empty" }, "Run the checks: 1 mass and density, 2 inertia, 3 the torque each joint needs to hold the current pose. Mirror symmetry is an optional last step."));
    $("#mirror-report").replaceChildren();
    return;
  }
  const n = (s) => rep.issues.filter((i) => i.severity === s).length;
  const torques = rep.torques || [];
  const loaded = torques.filter((t) => t.load !== undefined);
  const worst = loaded.reduce((a, t) => (!a || t.load > a.load ? t : a), null);
  const totalMass = Object.values(rep.robots).reduce((a, r) => a + r.mass, 0);
  const out = [h("div", { class: "tiles" },
    h("div", { class: "tile" }, h("div", { class: "n" }, totalMass.toFixed(2)), h("div", { class: "t" }, "kg total")),
    h("div", { class: "tile error" }, h("div", { class: "n" }, n("error")), h("div", { class: "t" }, "errors")),
    h("div", { class: "tile warning" }, h("div", { class: "n" }, n("warning")), h("div", { class: "t" }, "warnings")),
    h("div", { class: "tile " + (worst ? (worst.load > 1 ? "error" : worst.load > 0.8 ? "warning" : "") : "") },
      h("div", { class: "n" }, worst ? `${Math.round(100 * worst.load)}%` : "–"), h("div", { class: "t" }, worst ? `peak hold load · ${worst.name}` : "no effort limits")))];

  // issues, by category
  const cats = Object.keys(CATS).filter((c) => rep.issues.some((i) => (i.category || "mass") === c));
  if (S.issueCat && !cats.includes(S.issueCat)) S.issueCat = null;
  const shown = rep.issues.filter((i) => !S.issueCat || (i.category || "mass") === S.issueCat);
  out.push(h("div", { class: "section" }, "Issues", h("span", { class: "hint" }, "click to select")));
  if (cats.length > 1) out.push(h("div", { class: "cat-chips" },
    h("span", { class: "chip " + (!S.issueCat ? "active" : ""), onclick: () => { S.issueCat = null; renderReport(); } }, `All ${rep.issues.length}`),
    ...cats.map((c) => h("span", { class: "chip " + (S.issueCat === c ? "active" : ""), onclick: () => { S.issueCat = c; renderReport(); } },
      `${CATS[c]} ${rep.issues.filter((i) => (i.category || "mass") === c).length}`))));
  out.push(h("div", { class: "scroll-table", style: "max-height:180px;border:0" }, ...(shown.length ? shown.map((i) => {
    const who = i.body ? body(i.body).short : i.element || "";
    const named = who && i.message.startsWith(who);
    return h("div", { class: `issue ${i.severity}`, onclick: () => i.body && select(selLink(i.body)) },
      h("span", { class: "cat" }, CATS[i.category || "mass"] ? (i.category || "mass") : ""), named ? null : h("b", {}, who), h("span", {}, i.message));
  }) : [h("div", { class: "alert ok" }, "nothing found")])));

  // 1 mass and density
  const links = Object.entries(rep.links).map(([k, v]) => ({ index: Number(k), ...v })).filter((v) => v.mass > 0.001);
  const top = Math.max(...links.map((v) => v.mass), 1e-9);
  out.push(stepHead(1, "Mass and density", `${links.length} links with mass`));
  out.push(h("div", { class: "note" }, "Density = mass / volume of the link's own geometry (convex hulls). Shells and housings are hollow, so real parts read lighter than their material; above any metal (> 20 t/m³) the mass or the geometry is wrong."));
  out.push(sortable(links, { link: (v) => body(v.index).short, mass: (v) => v.mass, vol: (v) => v.volume || 0, dens: (v) => v.density || 0 },
    [{ label: "link", col: "link" }, { label: "mass kg", col: "mass", def: true }, { label: "volume L", col: "vol", cls: "r" }, { label: "density", col: "dens" }, { label: "", col: null }, { label: "CoM", col: null }],
    (v) => h("tr", { onclick: () => select(selLink(v.index)), style: "cursor:pointer" },
      h("td", {}, body(v.index).short),
      h("td", {}, h("div", { class: "bar" }, h("i", { style: `width:${(100 * v.mass / top).toFixed(1)}%` }), h("span", {}, v.mass.toFixed(3)))),
      h("td", { class: "r mono" }, v.volume ? (v.volume * 1000).toFixed(v.volume < 0.001 ? 3 : 2) : "–"),
      h("td", {}, v.density ? densityPill(v.density) : h("span", { class: "hint" }, v.shapes ? "–" : "no geometry")),
      h("td", { class: "mat" }, v.density ? material(v.density) : ""),
      h("td", {}, "com_inside" in v ? (v.com_inside ? "✓" : h("b", { style: "color:var(--err)" }, "outside")) : "")), "mass"));
  out.push(h("div", { class: "chart", id: "chart-mass" }));
  const bare = rep.parts.filter((p) => p.bare && p.bare.length);
  if (bare.length) {
    out.push(h("div", { class: "section" }, "Mass on links without geometry", h("span", { class: "hint" }, "checked with their rigid part")));
    out.push(h("table", { class: "t" }, h("thead", {}, h("tr", {}, h("th", {}, "part"), h("th", { class: "r" }, "kg"), h("th", {}, "mass on"), h("th", {}, "density"), h("th", {}, "inertia ratio"))),
      h("tbody", {}, ...bare.map((p) => h("tr", { onclick: () => select(selLink(p.body)), style: "cursor:pointer" }, h("td", {}, body(p.body).short), h("td", { class: "r" }, p.mass.toFixed(3)),
        h("td", {}, p.bare.map((x) => x.split("/").pop()).join(", ")), h("td", {}, p.density ? densityPill(p.density) : "–"), h("td", {}, p.inertia_ratio ? ratioPills(p.inertia_ratio) : "–"))))));
  }

  // 2 inertia
  const withI = links.filter((v) => v.inertia_ratio);
  out.push(stepHead(2, "Inertia", "model against a uniform solid of the link's shape and mass"));
  out.push(h("div", { class: "note" }, "Each principal moment of the model divided by the same moment of the link's hulls filled uniformly with its mass. Green 0.5–2×, amber 0.25–4×, red outside: a factor of 10 usually means a unit error (g·mm², kg·cm²) or a copied value."));
  out.push(sortable(withI, { link: (v) => body(v.index).short, mass: (v) => v.mass, ratio: (v) => Math.max(...v.inertia_ratio.map((r) => Math.abs(Math.log(r)))) },
    [{ label: "link", col: "link" }, { label: "kg", col: "mass", cls: "r" }, { label: "model / estimate", col: "ratio", def: true }, { label: "principal kg·m²: model · estimate", col: null }],
    (v) => h("tr", { onclick: () => select(selLink(v.index)), style: "cursor:pointer" },
      h("td", {}, body(v.index).short), h("td", { class: "r mono" }, v.mass.toFixed(3)),
      h("td", {}, ratioPills(v.inertia_ratio)),
      h("td", { class: "mono" }, h("div", {}, v.inertia_model.map(sci).join(" ")), h("div", { class: "hint" }, v.inertia_estimate.map(sci).join(" ")))), "inertia"));
  out.push(h("div", { class: "chart", id: "chart-inertia" }));

  // 3 static joint torques
  out.push(stepHead(3, "Static joint torques", "to hold the current pose"));
  out.push(h("div", { class: "note" }, `Gravity only (${fmt(rep.gravity, 2)} m/s²), base held in place, no friction, no motion: the torque (N·m; N for a sliding joint) each joint must give to keep this pose. Pose the joints in the explorer, then run again. A standing legged robot is supported at its feet, not its base: there the legs carry the body and need more.`));
  if (!torques.length) out.push(h("div", { class: "hint" }, "no hinge or slide joints"));
  else {
    out.push(sortable(torques, { joint: (t) => t.name, tau: (t) => Math.abs(t.torque), load: (t) => t.load ?? -1, mass: (t) => t.carried_mass },
      [{ label: "joint", col: "joint" }, { label: "carries kg", col: "mass", cls: "r" }, { label: "lever m", col: null, cls: "r" }, { label: "hold torque", col: "tau", cls: "r" }, { label: "limit", col: null, cls: "r" }, { label: "load", col: "load", def: true }],
      (t) => {
        const unitT = t.type === "slide" ? "N" : "N·m";
        const cls = t.load === undefined ? "" : t.load > 1 ? "bad" : t.load > 0.8 ? "mid" : "good";
        return h("tr", { onclick: () => select(selJoint(t.element, t.name)), style: "cursor:pointer" },
          h("td", {}, t.name, t.mimic ? h("span", { class: "hint" }, " mimic") : null), h("td", { class: "r mono" }, t.carried_mass.toFixed(2)),
          h("td", { class: "r mono" }, t.type === "slide" ? "–" : t.lever.toFixed(3)),
          h("td", { class: "r mono" }, `${Math.abs(t.torque) < 0.005 ? " " : t.torque > 0 ? "+" : "−"}${Math.abs(t.torque).toFixed(2)} ${unitT}`),
          h("td", { class: "r mono" }, t.effort ? `${t.effort.toFixed(t.effort < 10 ? 2 : 0)}` : "–"),
          h("td", {}, t.load === undefined ? h("span", { class: "hint" }, "no limit in the model") :
            h("div", { class: `load ${cls}` }, h("i", { style: `width:${Math.min(100, 100 * t.load).toFixed(1)}%` }), h("span", {}, `${(100 * t.load).toFixed(t.load < 0.1 ? 1 : 0)}%`))));
      }, "torque"));
    out.push(h("div", { class: "chart", id: "chart-torque" }));
  }
  // 4 joint limits
  const jl = rep.joints || [];
  out.push(stepHead(4, "Joint limits", jl.some((j) => j.free) ? "with contact-free ranges at this pose" : "switch on “contact-free ranges” to measure them"));
  out.push(h("div", { class: "note" }, "Each moving joint: its limits (the bar), the current value (black), the contact-free part at this pose (green, when measured: a sweep to each limit, the other joints held), soft limits (amber, from the URDF's safety controller), the effort and velocity limits from the URDF."));
  if (jl.length) {
    const fj = (j, v) => (v === null || v === undefined ? "–" : j.type === "hinge" ? `${(v * 180 / Math.PI).toFixed(1)}°` : `${(1000 * v).toFixed(1)} mm`);
    const bar = (j) => {
      if (!j.range) return h("div", { class: "range unl", title: "no limits" });
      const [lo, hi] = j.range, span = hi - lo || 1, pct = (v) => `${(100 * (v - lo) / span).toFixed(2)}%`;
      return h("div", { class: "range", title: `${fj(j, lo)} … ${fj(j, hi)}` },
        j.free ? h("div", { class: "free", style: `left:${pct(j.free[0])};width:${(100 * (j.free[1] - j.free[0]) / span).toFixed(2)}%` }) : null,
        j.soft ? h("div", { class: "soft", style: `left:${pct(j.soft[0] ?? lo)};width:${(100 * ((j.soft[1] ?? hi) - (j.soft[0] ?? lo)) / span).toFixed(2)}%` }) : null,
        j.value !== null && j.value !== undefined ? h("div", { class: "now", style: `left:${pct(Math.min(Math.max(j.value, lo), hi))}` }) : null);
    };
    out.push(sortable(jl, { joint: (j) => j.name, span: (j) => j.span ?? 1e9, margin: (j) => j.margin ?? 1, usable: (j) => j.usable ?? 2 },
      [{ label: "joint", col: "joint" }, { label: "limits", col: "span" }, { label: "now", col: "margin", cls: "r" },
       { label: "free", col: "usable", cls: "r" }, { label: "effort", col: null, cls: "r" }, { label: "velocity", col: null, cls: "r" }],
      (j) => h("tr", { onclick: () => select(selJoint(j.element, j.name)), style: "cursor:pointer" },
        h("td", {}, j.name, h("div", { class: "hint" }, j.urdf_type || j.type)),
        h("td", {}, bar(j), h("div", { class: "hint mono", style: "display:flex;justify-content:space-between" },
          h("span", {}, j.range ? fj(j, j.range[0]) : "no limits"), h("span", {}, j.range ? fj(j, j.range[1]) : ""))),
        h("td", { class: "r mono" }, fj(j, j.value)),
        h("td", { class: "r mono" }, j.usable !== undefined ? `${Math.round(100 * j.usable)}%` : "–"),
        h("td", { class: "r mono" }, j.effort === null || j.effort === undefined ? "–" : j.effort.toFixed(j.effort < 10 ? 1 : 0)),
        h("td", { class: "r mono" }, j.velocity === null || j.velocity === undefined ? "–" : `${(j.type === "hinge" ? j.velocity * 180 / Math.PI : 1000 * j.velocity).toFixed(0)}${j.type === "hinge" ? "°/s" : " mm/s"}`)), "limits"));
  } else out.push(h("div", { class: "hint" }, "no moving joints"));

  box.replaceChildren(...out);

  // 5 mirror (its own card, after the steps)
  renderMirrorReport(rep);
  drawCharts(rep, links, torques);
  if (S.tab === "checks") resizeCharts();
}

function renderMirrorReport(rep) {
  const m = rep.mirror, box = $("#mirror-report");
  if (m && m.elsewhere) {
    const el = checksRobot().el, robot = st().elements.find((e) => e.id === el);
    box.replaceChildren(h("div", { class: "alert info", style: "margin-top:8px" }, `The mirror frame is on ${m.elsewhere}. `,
      robot ? h("a", { style: "cursor:pointer;font-weight:600", onclick: () => api("/api/mirror", { frame: robot.root_body, enabled: true }) }, `Use ${el}'s root (${body(robot.root_body).short}) and run again`) : null));
    return;
  }
  if (!m) { box.replaceChildren(...(st().mirror && st().mirror.enabled ? [h("div", { class: "hint", style: "margin-top:6px" }, "Run the checks to compare the mirror pairs.")] : [])); return; }
  const plane = { x: "y-z", y: "x-z", z: "x-y" }[m.normal];
  const out = [h("div", { class: "section" }, `${m.pairs.length} pairs`, h("span", { class: "hint" }, `${plane} plane of ${body(m.frame).short}`))];
  out.push(h("div", { class: "scroll-table" }, h("table", { class: "t" },
    h("thead", {}, h("tr", {}, h("th", {}, "pair"), h("th", { class: "r" }, "kg"), h("th", {}, "Δ mass"), h("th", {}, "Δ inertia"), h("th", {}, "Δ CoM"))),
    h("tbody", {}, ...m.pairs.map((p) => h("tr", { onclick: () => select(selLink(p.a_index)), style: "cursor:pointer" },
      h("td", {}, `${body(p.a_index).short} ↔ ${body(p.b_index).short}`), h("td", { class: "r mono" }, `${p.mass_a.toFixed(3)} / ${p.mass_b.toFixed(3)}`),
      h("td", {}, pctPill(p.dmass, 0.02)), h("td", {}, pctPill(p.dinertia, 0.05)), h("td", {}, mmPill(p.dcom, 0.005))))))));
  if (m.on_plane.length) out.push(h("div", { class: "chips", style: "margin-top:6px" }, h("span", { class: "hint" }, "on the plane:"), ...m.on_plane.map((o) => chipFor(selLink(o.index)))));
  if (m.unmatched.length) out.push(h("div", { class: "chips", style: "margin-top:4px" }, h("span", { class: "hint" }, "no partner:"),
    ...m.unmatched.map((u) => h("span", { class: "chip link", onclick: () => select(selLink(u.index)) }, `${body(u.index).short} ${(1000 * u.offset).toFixed(0)} mm`))));
  out.push(h("div", { class: "chart", id: "chart-mirror" }));
  box.replaceChildren(...out);
}

function resizeCharts() {   // charts drawn while their tab was hidden have no width: size them when shown
  if (typeof Plotly === "undefined") return;
  requestAnimationFrame(() => document.querySelectorAll(".chart").forEach((c) => { if (c.data) Plotly.Plots.resize(c); }));
}

function drawCharts(rep, links, torques) {
  if (typeof Plotly === "undefined") return;
  const base = { margin: { l: 50, r: 10, t: 30, b: 40 }, font: { size: 11, family: "system-ui" }, paper_bgcolor: "#fff", plot_bgcolor: "#fff" };
  const cfg = { displayModeBar: false, responsive: true };
  const heavy = [...links].sort((a, b) => b.mass - a.mass).slice(0, 25).reverse();
  if (document.getElementById("chart-mass")) {
    Plotly.react("chart-mass", [{ type: "bar", orientation: "h", x: heavy.map((v) => v.mass), y: heavy.map((v) => body(v.index).short), customdata: heavy.map((v) => v.index),
      marker: { color: heavy.map((v) => (v.density > 20000 ? "#c62828" : "#5b8fc9")) },
      text: heavy.map((v) => (v.density ? `${v.density.toFixed(0)} kg/m³` : "")), hovertemplate: "%{y}: %{x:.3f} kg · %{text}<extra></extra>" }],
      { ...base, margin: { l: 150, r: 10, t: 30, b: 30 }, title: { text: "Mass per link (kg), heaviest 25", font: { size: 12 } } }, cfg);
    document.getElementById("chart-mass").on("plotly_click", (ev) => select(selLink(ev.points[0].customdata)));
  }
  const pts = links.filter((v) => v.inertia_ratio).flatMap((v) => v.inertia_model.map((mdl, k) => ({ x: v.inertia_estimate[k], y: mdl, r: mdl / v.inertia_estimate[k], name: body(v.index).short, k, i: v.index })));
  if (pts.length && document.getElementById("chart-inertia")) {
    const lo = Math.min(...pts.flatMap((p) => [p.x, p.y])) / 2, hi = Math.max(...pts.flatMap((p) => [p.x, p.y])) * 2;
    const line = (f, dash) => ({ x: [lo, hi], y: [f * lo, f * hi], mode: "lines", line: { color: "#9ca3af", dash, width: 1 }, hoverinfo: "skip", showlegend: false });
    Plotly.react("chart-inertia", [line(1, "solid"), line(0.25, "dot"), line(4, "dot"), {
      x: pts.map((p) => p.x), y: pts.map((p) => p.y), mode: "markers", customdata: pts.map((p) => p.i),
      text: pts.map((p) => `${p.name} · axis ${p.k + 1}<br>model ${sci(p.y)} · estimate ${sci(p.x)} · ×${p.r.toFixed(2)}`),
      hovertemplate: "%{text}<extra></extra>", showlegend: false,
      marker: { size: 7, color: pts.map((p) => (p.r >= 0.5 && p.r <= 2 ? "#2e7d32" : p.r >= 0.25 && p.r <= 4 ? "#b26a00" : "#c62828")), line: { width: 0.5, color: "#fff" } } }],
      { ...base, title: { text: "Principal inertia: model against estimate (kg·m²)", font: { size: 12 } },
        xaxis: { type: "log", title: "estimate (uniform solid)" }, yaxis: { type: "log", title: "model" } }, cfg);
    document.getElementById("chart-inertia").on("plotly_click", (ev) => { const p = ev.points[0]; if (p && p.customdata !== undefined) select(selLink(p.customdata)); });
  }
  if (torques && torques.length && document.getElementById("chart-torque")) {
    const ts = [...torques].filter((t) => !t.mimic);
    const lab = ts.map((t) => t.name);
    const color = (t) => (t.load === undefined ? "#5b8fc9" : t.load > 1 ? "#c62828" : t.load > 0.8 ? "#e3a43b" : "#2e7d32");
    const withLimits = ts.some((t) => t.load !== undefined);
    const trace = withLimits   // the load against each joint's own limit: one scale for every joint
      ? { type: "bar", x: lab, y: ts.map((t) => (t.load !== undefined ? 100 * t.load : null)), customdata: ts.map((t) => [t.element, t.name]),
          hovertext: ts.map((t) => `${Math.abs(t.torque).toFixed(2)} of ${t.effort ? t.effort.toFixed(1) : "?"}`), marker: { color: ts.map(color) },
          textposition: "none", hovertemplate: "%{x}: %{y:.1f}% (%{hovertext})<extra></extra>" }
      : { type: "bar", x: lab, y: ts.map((t) => Math.abs(t.torque)), customdata: ts.map((t) => [t.element, t.name]), marker: { color: "#5b8fc9" },
          hovertemplate: "%{x}: %{y:.2f}<extra></extra>" };
    const peak = Math.max(...ts.map((t) => 100 * (t.load || 0)));
    const top = Math.max(10, peak * 1.25);   // small loads stay readable; the 80 % and 100 % lines show when near
    Plotly.react("chart-torque", [trace], { ...base, margin: { l: 50, r: 10, t: 30, b: 90 },
      title: { text: withLimits ? `Load to hold the pose: |τ| / limit (peak ${peak.toFixed(peak < 10 ? 1 : 0)} %; dotted: 80 %, 100 %)` : "Holding torque |τ| (N·m; N for slides)", font: { size: 12 } },
      yaxis: withLimits ? { range: [0, top], ticksuffix: "%" } : {},
      shapes: withLimits ? [{ type: "line", xref: "paper", x0: 0, x1: 1, y0: 100, y1: 100, line: { color: "#c62828", dash: "dot", width: 1 } },
        { type: "line", xref: "paper", x0: 0, x1: 1, y0: 80, y1: 80, line: { color: "#e3a43b", dash: "dot", width: 1 } }] : [] }, cfg);
    document.getElementById("chart-torque").on("plotly_click", (ev) => { const c = ev.points[0].customdata; if (c) select(selJoint(c[0], c[1])); });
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
// ---- the simulation's history: speed, cycle budget, time per step and lag, sampled with each "sim" event ----
const SH = { open: false, pts: [], window: 120 };
function simHistoryPush(sim) {
  if (!sim || !sim.playing) return;
  SH.pts.push({ w: performance.now() / 1000, t: Number(sim.time), actual: sim.actual, want: Number(sim.realtime ?? 1),
    budget: sim.budget, step: sim.step_ms, sps: sim.steps_per_s, lag: sim.lag_ms, slips: sim.slips });
  const cut = SH.pts.length - 3000;
  if (cut > 0) SH.pts.splice(0, cut);
  if (SH.open && !SH.timer) {   // redrawn twice a second while it plays, not on each of its ten updates a second
    const wait = Math.max(0, 500 - (performance.now() - (SH.drawn || 0)));
    SH.timer = setTimeout(() => { SH.timer = null; renderSimHistory(); }, wait);
  }
}
function simHistoryCsv() {
  const cols = ["w", "t", "actual", "want", "budget", "step", "sps", "lag", "slips"];
  const t0 = SH.pts.length ? SH.pts[0].w : 0;
  const rows = SH.pts.map((p) => cols.map((c) => c === "w" ? (p.w - t0).toFixed(2) : (p[c] ?? "")).join(","));
  const head = "wall_s,sim_s,actual_x,asked_x,cycle_budget_pct,ms_per_step,steps_per_s,lag_ms,slips";
  const a = document.createElement("a");
  a.href = URL.createObjectURL(new Blob([head + "\n" + rows.join("\n") + "\n"], { type: "text/csv" }));
  a.download = "sim_history.csv";
  a.click();
  setTimeout(() => URL.revokeObjectURL(a.href), 1000);
}
function renderSimHistory() {
  if (!SH.open) return;
  SH.drawn = performance.now();
  const box = $("#sh-charts");
  const W = 580, H = 70, L = 40, R = 6, T = 15, B = 6, AX = 14;  // 4 panels, the time axis under the last
  const now = performance.now() / 1000;
  const kept = SH.pts.filter((p) => p.w >= now - SH.window);
  const span = Math.max(10, Math.min(SH.window, kept.length ? now - kept[0].w : 0));  // the axis grows to 2 min
  const x0 = now - span, pts = kept.filter((p) => p.w >= x0);
  const X = (w) => L + (w - x0) / span * (W - L - R);
  const root = svg("svg", { viewBox: `0 0 ${W} ${H * 4 + AX}` });
  const last = pts[pts.length - 1] || {};
  const fmt = (v, d = 2) => v == null || Number.isNaN(v) ? "–" : Number(v).toFixed(d);
  const panel = (k, title, series, opts) => {
    const g = svg("g", { transform: `translate(0 ${k * H})` });
    const vals = series.flatMap((s) => pts.map((p) => s.get(p))).filter((v) => v != null && Number.isFinite(v));
    let lo = opts.min ?? Math.min(0, ...vals), hi = Math.max(opts.floorMax ?? 1e-9, ...vals, ...(opts.fitRefs === false ? [] : (opts.refs || []).map((r) => r * 1.05)));
    if (!vals.length) hi = opts.floorMax ?? 1;
    const Y = (v) => T + (1 - (v - lo) / (hi - lo || 1)) * (H - T - B);
    g.append(svg("line", { x1: L, x2: W - R, y1: Y(lo), y2: Y(lo), class: "sh-axis" }));
    for (const r of (opts.refs || []).filter((r) => r <= hi)) {  // a reference line out of the range: not drawn
      g.append(svg("line", { x1: L, x2: W - R, y1: Y(r), y2: Y(r), class: "sh-ref" }));
      const tk = svg("text", { x: L - 4, y: Y(r) + 3, "text-anchor": "end", class: "sh-tick" }); tk.textContent = `${r}`; g.append(tk);
    }
    if (!(opts.refs || []).some((r) => Math.abs(Y(r) - Y(hi)) < 10)) {  // the top value, unless a reference line is there
      const tk = svg("text", { x: L - 4, y: Y(hi) + 8, "text-anchor": "end", class: "sh-tick" }); tk.textContent = fmt(hi, hi < 10 ? 1 : 0); g.append(tk);
    }
    if (opts.over != null) {  // shade where it is over the line: one rectangle a run of points over it
      let from = null, prev = null;
      const shade = (a, b) => g.append(svg("rect", { x: X(a) - 1, y: T, width: Math.max(2.5, X(b) - X(a) + 1.5), height: H - T - B, class: "sh-over" }));
      for (const p of pts) {
        if ((series[0].get(p) ?? 0) >= opts.over) { if (from == null) from = p.w; prev = p.w; }
        else if (from != null) { shade(from, prev); from = null; }
      }
      if (from != null) shade(from, prev);
    }
    for (const s of series) {
      let d = "", pen = false;
      for (const p of pts) {
        const v = s.get(p);
        if (v == null || !Number.isFinite(v)) { pen = false; continue; }
        d += `${pen ? "L" : "M"}${X(p.w).toFixed(1)},${Y(v).toFixed(1)}`;
        pen = true;
      }
      if (d) g.append(svg("path", { d, class: s.cls }));
    }
    const t = svg("text", { x: L, y: 11, class: "sh-title" });
    t.textContent = title + "   " + series.map((s) => `${s.name} ${fmt(s.get(last), s.digits ?? 2)}${s.unit || ""}`).join(" · ");
    g.append(t);
    const step = span > 60 ? 30 : span > 30 ? 10 : span > 15 ? 5 : 2;
    if (k === 3) for (let sec = Math.floor(span / step) * step; sec >= 0; sec -= step) {
      const lx = svg("text", { x: X(now - sec), y: H + AX - 3, "text-anchor": "middle", class: "sh-tick" }); lx.textContent = sec ? `-${sec}s` : "now"; g.append(lx);
    }
    root.append(g);
  };
  panel(0, "speed (×)", [{ name: "actual", get: (p) => p.actual, cls: "sh-a" }, { name: "asked", get: (p) => p.want || null, cls: "sh-want" }], { min: 0, floorMax: 1 });
  panel(1, "cycle budget (%)", [{ name: "used", get: (p) => p.budget, cls: "sh-a", digits: 0, unit: " %" }], { min: 0, refs: [70, 100], floorMax: 100, over: 100 });
  panel(2, "compute per step (ms)", [{ name: "", get: (p) => p.step, cls: "sh-a", digits: 3, unit: " ms" }], { min: 0, floorMax: 1 });
  panel(3, "lag behind the wall clock (ms; 500: a slip)", [{ name: "", get: (p) => p.lag, cls: "sh-b", digits: 0, unit: " ms" }], { min: 0, floorMax: 20, refs: [500], fitRefs: false, over: 500 });
  box.replaceChildren(root);
  if (!pts.length) { const e = document.createElement("div"); e.className = "hint"; e.textContent = "Play to record."; box.append(e); }
}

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
  const speed = $("#sim-speed"), want = Number(sim.realtime ?? 1);
  if (document.activeElement !== speed) speed.value = String(want);
  speed.disabled = !can;
  const act = $("#sim-actual"), a = Number(sim.actual || 0);
  if (!sim.playing) { act.textContent = "–"; act.className = "pill neutral"; }
  else {
    const lag = Number(sim.lag_ms || 0), slips = Number(sim.slips || 0);
    act.textContent = `${a.toFixed(a < 10 ? 2 : 1)}× actual` + (want > 0 ? ` · lag ${lag < 10 ? lag.toFixed(1) : Math.round(lag)} ms` : "") + (slips ? ` · ${slips} slip${slips === 1 ? "" : "s"}` : "");
    const ok = want > 0 ? a >= 0.98 * want && lag < 100 : true;
    act.className = "pill " + (ok ? "good" : "mid");
    act.title = want > 0
      ? "Locked to the wall clock: the simulated time is due to be the speed × the time since Play; a slow frame is made up in the next ones. " +
        "lag: how far the simulated time is behind the clock now. A slip: the computer fell more than 0.5 s behind, so the clock was given up and restarted from there. " +
        (ok ? `Keeping up with ${want}×.` : `Asked for ${want}×: the computer keeps up with ${a.toFixed(2)}× (fewer parcels, a larger timestep, or a lower speed).`)
      : "as fast as it goes";
  }
  const perf = $("#sim-perf");
  perf.classList.toggle("hidden", !sim.playing || sim.step_ms == null);
  if (sim.playing && sim.step_ms != null) {
    const sps = Number(sim.steps_per_s || 0), b = sim.budget;
    perf.textContent = `${Number(sim.step_ms).toFixed(sim.step_ms < 1 ? 3 : 2)} ms/step · ` +
      `${sps >= 10000 ? (sps / 1000).toFixed(1) + "k" : sps} steps/s · cycle ${Number(sim.cycle_ms)} ms` +
      (b != null ? `: ${Math.round(b)} %` : "");
    perf.className = "pill " + (b == null ? "neutral" : b < 70 ? "good" : b < 100 ? "mid" : "bad");
    perf.title = "The simulation's own compute (the worker's time, not its waits), over the last 2 s.\n" +
      `time per step: ${sim.step_ms} ms of compute per physics step (MuJoCo, the traction, the scans).\n` +
      "steps per second: physics steps run per wall second (each one physics timestep of simulated time).\n" +
      `cycle: the scan period (physics.mujoco.scan), the PLC's cycle: sensors, controllers and the IO bridge run once per cycle. ` +
      `Its compute is ${sim.cycle_used_ms} ms` + (b != null ? `, ${b} % of its wall-time budget (${sim.cycle_ms} ms ÷ the speed): ` +
      (b < 70 ? "room to spare." : b < 100 ? "close to the limit." : "over budget: it cannot keep this speed.") : ".");
  }
  const set = (id, v) => { const el = $(id); if (document.activeElement !== el) el.value = v; };
  $("#sim-gravity").checked = !!sim.gravity;
  set("#sim-g", sim.g);
  ["#sim-gravity", "#sim-g"].forEach((q) => { $(q).disabled = !can; });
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
  ["stairs", "▟", "Stairs"], ["ramp", "◢", "Ramp"], ["wall", "▌", "Wall"], ["curved_wall", "◠", "Curved wall"], ["robot", "◆", "Robot…"], ["layout", "▦", "Layout…"],
  ["belt", "▭", "Belt"], ["roller", "☰", "Roller"], ["curved_belt", "◜", "Curved belt"], ["curved_roller", "◝", "Curved roller"],
  ["polygon_belt", "⬠", "Polygon belt"],
  ["diverter", "⇥", "Diverter"], ["wheel_sorter", "⁘", "Wheel sorter"], ["elevator", "⇕", "Elevator"],
  ["source", "⊕", "Source"], ["pallet", "▤", "Pallet"], ["chute", "⊔", "Chute"], ["ir_sensor", "⦿", "IR sensor"], ["laser_banner", "⫼", "Laser banner"],
  ["control_panel", "⊞", "Control panel"],
];
const TERRAIN = [["stairs", "stairs"], ["ramp", "ramp"], ["wall", "wall"], ["curved_wall", "curved wall"]];
const EQUIPMENT = [["belt", "belt"], ["roller", "roller"], ["curved_belt", "curved"], ["curved_roller", "curved rollers"], ["polygon_belt", "polygon"], ["diverter", "diverter"], ["wheel_sorter", "wheels"], ["elevator", "elevator"]];
const FLOWPARTS = [["source", "source"], ["pallet", "pallet"], ["chute", "chute"], ["ir_sensor", "IR sensor"], ["laser_banner", "laser banner"]];
const PANELS = [["control_panel", "control panel"]];
const INTEGER_PARAMS = new Set(["steps", "rows", "columns", "levels", "every", "pool", "seed", "capacity", "beams", "layers", "spare"]);
const SIGNED_PARAMS = new Set(["side", "steer_deg", "start_deg", "end_deg", "speed", "travel_deg"]);
const PARAM_HELP = { buttons: "its push buttons, name:colour each, comma separated (start:green, stop:red, reset:yellow): add, rename or remove them here; colours green red yellow amber blue white black gray. Each is a BIT in to the PLC",
  leds: "its lamps, name:colour each (running:green, fault:red): each a BIT the PLC (or a controller) lights", columns: "buttons and lamps to a row",
  tilt_deg: "the face tilted back from upright", press_time: "s a click in the 3D view holds a button down (in Explore: as long as you hold it)",
  height: "the belt / roller top above the floor (a control panel: its face's centre)", stroke: "the push plate: 0 home at the belt edge … 1 across",
  reach: "where a full push leaves the plate: m past the belt's far edge (0: at the edge, the parcel pushed all the way off; negative: short of it)",
  side: "+1 pushes to the left (+y), −1 to the right", steer_deg: "where the wheels point: 0 straight on", platform: "the platform's level: 0 … levels − 1",
  pitch: "roller spacing", leg_pitch: "a pair of legs every …", frame: "side frame height", level_height: "between two levels",
  speed: "the motor's set speed when the simulation starts (negative: reverse)", accel: "how fast the motor changes speed",
  radius: "of the centre line; the origin is the circle's centre", start_deg: "where the conveyor starts on the circle (0 = +x)",
  end_deg: "where it ends: larger turns counter-clockwise, smaller clockwise", trigger: "a sensor's id: push when it sees a parcel (empty: by command only)",
  every: "push every n-th parcel the trigger sees", delay: "from the trigger to the push", hold: "how long the plate stays out",
  auto: "cycle: load at level 0, lift, unload at the top, come back", infeed: "the conveyor stopped while the elevator is busy",
  interval: "between two parcels (± jitter)", pool: "parcels out at once at most", mode: "delete: removed and counted; keep: they pile up, full at capacity",
  capacity: "full at this many parcels (keep)", span: "beam length, across the belt", beam_height: "above the floor",
  outline: "its corners, x,y in metres in its own frame (x,y x,y x,y ...): draw it with Click to place", travel_deg: "the direction it carries, in its frame (0 = +x)",
  traction: "how it carries parcels: project (the project's choice, Project tab), kinematic (the parcel takes its speed over the catch-up time) or friction (pulled by at most grip μ·m·g)",
  catch_up: "seconds for a parcel to reach this conveyor's speed (kinematic; friction: scaled the same way)",
  frame_edges: "edges with a guide rail: 0 is corner 0 to 1, ... (e.g. 1, 3); the others are open (set them in the edges table)",
  box_length: "each box on the pallet: its length (x)", box_width: "each box: its width (y)", box_height: "each box: its height; a layer is this high",
  layers: "layers of boxes on a full pallet (a robot takes them: the project's controller asks its robot program)", mass: "each box's mass",
  refill: "an empty pallet is replaced after this long (0: only with Refill)",
  spare: "boxes beyond one pallet's: out on the line while the next pallet is loaded", pallet_height: "the pallet's own height",
  stack: "keep mode: none (they pile up) or pallet (stacked on a pallet in rows and layers, no robot)", stack_height: "the stack's highest, above the pallet" };
const PARAM_HELP_KIND = { polygon_belt: { frame: "guide rail height above the belt, on the frame edges" },
  chute: { wall: "wall height (0: no walls, a table)", open_side: "a side without a wall, to pick parcels from: entry (the slide's end, x = 0), far, left (+y), right" } };
const PARAM_UNITS_MORE = { catch_up: "s", traction: "", radius: "m", start_deg: "°", end_deg: "°", speed: "m/s", accel: "m/s²", push_speed: "m/s", reach: "m", every: "", delay: "s",
  hold: "s", steer_rate: "°/s", lift_speed: "m/s", interval: "s", jitter: "s", min_length: "m", max_length: "m", min_width: "m", max_width: "m",
  min_height: "m", max_height: "m", min_mass: "kg", max_mass: "kg", yaw_jitter_deg: "°", pool: "", seed: "", wall: "m", capacity: "",
  span: "m", beam_height: "m", beams: "", beam_bottom: "m", beam_top: "m", travel_deg: "°", outline: "", frame_edges: "",
  box_length: "m", box_width: "m", box_height: "m", layers: "", mass: "kg", refill: "s", spare: "", pallet_height: "m", stack: "", stack_height: "m" };
const SIZE_LABELS = { box: ["x", "y", "z"], sphere: ["r"], cylinder: ["r", "len"], capsule: ["r", "len"] };
const PARAM_UNITS = { steps: "", rise: "m", run: "m", width: "m", length: "m", angle_deg: "°", thickness: "m", height: "m",
  frame: "m", leg_pitch: "m", drum_d: "m", roller_d: "m", pitch: "m", stroke: "", side: "", rows: "", columns: "", steer_deg: "°",
  levels: "", level_height: "m", platform: "" };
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
  const desc = $("#proj-desc");
  if (document.activeElement !== desc) desc.value = p.doc.description || "";
  $$("#proj-sim button").forEach((b) => b.classList.toggle("active", b.dataset.sim === p.doc.simulator));

  $("#add-grid").replaceChildren(...ADD.filter(([kind]) => kind === "robot").map(([kind, glyph, label]) => h("button", { class: "add-btn", title: kind === "robot" ? "add a robot from a model file" : kind === "layout" ? "a 2D CAD drawing (DXF) on the floor, to place robots and equipment by" : `add a ${kind}`,
    onclick: () => { if (kind === "robot") showLibrary(); else if (kind === "layout") showLayoutRow(); else edit({ action: "add", kind }); } },
    h("span", { class: "glyph" }, glyph), label)),
    ...(p.doc.elements.some((e) => e.type === "ground") ? [] : [h("button", { class: "add-btn", onclick: () => edit({ action: "add", kind: "ground" }) }, h("span", { class: "glyph" }, "▁"), "Ground")]));

  const target = editTarget();
  const q = (S.elSearch || "").trim().toLowerCase();
  const groups = [["robot", "Robots"], ...EQ_CATS, ["ground", "Ground"]];
  const catOf = (e) => (e.type === "ground" ? "ground" : categoryOf(e.id));
  const item = (e) => ({ id: e.id, cat: catOf(e), kind: e.type === "generator" ? e.kind : e.type === "prop" ? e.shape : e.type });
  $("#el-cats").replaceChildren(...filterChips(p.doc.elements.map(item), groups, renderProject));
  const listed = p.doc.elements.filter((e) => filterPass(item(e)) && (!q || `${e.id} ${e.type} ${e.kind || e.shape || ""}`.toLowerCase().includes(q)));
  $("#el-list").replaceChildren(...groups.flatMap(([c, label]) => {
    const mine = listed.filter((e) => catOf(e) === c);
    return mine.length ? [h("div", { class: "el-group" }, `${label} · ${mine.length}`), ...mine.map(elRow)] : [];
  }));
  function elRow(e) {
    const icon = e.type === "robot" ? "◆" : e.type === "ground" ? "▁" : e.type === "layout" ? "▦" : e.type === "generator" ? (ADD.find((a) => a[0] === e.kind) || [0, "▣"])[1] : ADD.find((a) => a[0] === e.shape)[1];
    const what = e.type === "prop" ? e.shape : e.type === "generator" ? e.kind : e.type === "robot" ? e.asset.split("/").pop() : e.type === "layout" ? (e.file ? e.file.split("/").pop() : `sketch · ${e.lines.length} lines`) : "plane";
    const sc = s.elements && s.elements.find((x) => x.id === e.id);
    return h("div", { class: "el-row " + (e.id === target ? "selected" : ""), "data-id": e.id, onclick: () => { S.editId = e.id; if (e.type !== "ground" && s.bodies) select(selRobot(e.id)); renderProject(); } },
      h("span", { class: "icon" }, icon),
      e.color && e.type !== "layout" ? h("span", { class: "swatch", style: `background:${hex(e.color)}` }) : null,
      h("span", { class: "name" }, e.id), h("span", { class: "hint" }, what),
      e.dynamic ? h("span", { class: "tag dyn" }, "dynamic") : null,
      e.type === "robot" ? h("span", { class: "tag" }, e.base) : null,
      h("span", { class: "meta" }, sc && sc.mass ? `${sc.mass.toFixed(2)} kg` : ""));
  }
  renderElementForm(target);
  renderPhysicsForm();
  renderController();
  renderLayoutTab();
}

function renderElementForm(id) {
  const box = $("#el-form");
  const e = id && docEl(id);
  if (!e) { box.replaceChildren(h("div", { class: "card-title" }, "Element"), h("div", { class: "hint" }, "Pick an element in the list above or click one in the 3D view.")); return; }
  const rows = [];
  const row = (label, input) => rows.push(h("label", {}, label), input);
  row("id", h("input", { class: "text", type: "text", value: e.id, spellcheck: "false", onchange: (ev) => { const v = ev.target.value.trim(); if (v && v !== e.id) { S.editId = v; update(e.id, { id: v }); } } }));
  row(h("span", { title: "what it is, why it is here: kept in project.yaml (YAML comments are lost when the studio saves)" }, "note"),
    h("textarea", { class: "text notes", rows: (e.note || "").split("\n").length > 1 ? 3 : 1, spellcheck: "true", placeholder: "a note (kept in the file)",
      onchange: (ev) => { const v = ev.target.value.replace(/\s+$/, ""); if (v !== (e.note || "")) update(e.id, { note: v }); } }, e.note || ""));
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
    const group = [TERRAIN, EQUIPMENT, FLOWPARTS, PANELS].find((g) => g.some(([k]) => k === e.kind)) || EQUIPMENT;
    row("kind", seg(group, e.kind, (v) => update(e.id, { kind: v })));
    const defs = st().project.generator_defaults[e.kind];
    const choices = (st().project.generator_choices || {})[e.kind] || {};
    for (const [k, d] of Object.entries(defs)) {
      const v = e.params[k] ?? d, int = INTEGER_PARAMS.has(k);
      const step = int || k === "side" ? 1 : k === "stroke" || k === "platform" ? 0.1 : k.endsWith("_deg") ? 5 : 0.05;
      const lo = SIGNED_PARAMS.has(k) ? undefined : 0;
      const label = h("span", { title: (PARAM_HELP_KIND[e.kind] || {})[k] || PARAM_HELP[k] || "" }, `${k === "frame" && e.kind === "polygon_belt" ? "rail" : k.replace("_deg", "").replace(/_/g, " ")} ${PARAM_UNITS[k] ?? PARAM_UNITS_MORE[k] ?? ""}`);
      const setP = (x) => update(e.id, { params: { ...e.params, [k]: x } });
      const input = choices[k] ? seg(choices[k].map((c) => [c, String(c)]), typeof d === "number" ? Number(v) : v, setP)
        : typeof d === "string" ? (
          h("input", { class: "text", type: "text", value: v, placeholder: "–", spellcheck: "false", title: PARAM_HELP[k] || "", onchange: (ev) => setP(ev.target.value.trim()) }))
        : numInput(v, (x) => setP(int ? Math.max(k === "seed" ? 0 : 1, Math.round(x)) : k === "side" ? (x < 0 ? -1 : 1) : x), { step, min: lo, title: PARAM_HELP[k] });
      row(label,
        h("span", { class: "xyz" }, input,
        e.params[k] !== undefined ? h("a", { class: "hint", style: "cursor:pointer", title: `default ${d}`, onclick: () => { const q = { ...e.params }; delete q[k]; update(e.id, { params: q }); } }, "default") : null));
    }
  }
  if (e.type === "generator" && e.kind === "polygon_belt") row(h("span", { title: "edge i runs from corner i to corner i + 1 (the outline's order)" }, "edges"), polygonEdges(e));
  if (e.type === "prop" || e.type === "generator") {
    row("colour", h("input", { type: "color", value: hex(e.color), onchange: (ev) => update(e.id, { color: unhex(ev.target.value) }) }));
    const conveyor = e.type === "generator" && CONVEYOR_SET.has(e.kind);
    row(conveyor ? h("span", { title: "the friction traction's grip: it pulls a parcel by at most μ·m·g (a hard start slips)" }, "grip μ") : "friction",
      numInput(e.friction, (v) => update(e.id, { friction: v }), { step: 0.05, min: 0 }));
  }
  if (e.type === "layout") layoutForm(e, row);
  if (e.type === "robot") {
    row("asset", h("input", { class: "text", type: "text", value: e.asset, spellcheck: "false", list: "lib-ids", title: "lib://NAME (the robot library) or a file path",
      onfocus: loadLibraryIds, onchange: (ev) => update(e.id, { asset: ev.target.value.trim() }) }));
    row(h("span", { title: "simulator: its joints are the studio's (the joint hold, the sliders). external: a robot program, a separate process, moves it (studio/robot_program.py): joint commands in, state out, over fastmq (MuJoCo)" }, "control"),
      h("span", { class: "xyz" }, seg([["simulator", "simulator"], ["external", "external program"]], e.control || "simulator", (v) => update(e.id, { control: v }))));
    if (e.control === "external") {
      row(h("span", { title: "its gripper's body (a suction cup at its origin); empty: tool0, tcp, ee_link or flange" }, "tool"),
        h("input", { class: "text", type: "text", value: e.tool || "", placeholder: "auto", spellcheck: "false", onchange: (ev) => update(e.id, { tool: ev.target.value.trim() }) }));
      row(h("span", { title: "free: the simulation runs on (locked to the clock), the program keeps up. lockstep: each frame waits for the program's answer (repeatable)" }, "sync"),
        seg([["free", "free"], ["lockstep", "lockstep"]], e.sync || "free", (v) => update(e.id, { sync: v })));
    }
    row(h("span", { title: "fixed: bolted to the world (an arm on a table); floating: a free body that falls, stands and walks (a legged robot)" }, "base"),
      h("span", { class: "xyz" }, seg([["fixed", "fixed"], ["floating", "floating"]], e.base, (v) => update(e.id, { base: v })),
        h("i", { class: "hint" }, e.base === "fixed" ? "bolted to the world" : "free: falls and moves under physics")));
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
    e.type !== "ground" && st().bodies ? h("button", { class: "btn small", onclick: () => { select(selRobot(e.id)); switchTab("explore"); } }, "Show in explorer") : null,
    e.pose && e.type !== "layout" ? h("button", { class: "btn small", title: "click in the 3D view where it goes (snaps like the place tools); its height and turn stay", onclick: () => moveByClick(e.id) }, "⌖ Move to a click") : null,
    h("span", { style: "flex:1" }),
    e.type !== "ground" && e.pose ? h("button", { class: "btn small", title: "a copy where you click (a preview first) · Ctrl+C, Ctrl+V", onclick: () => startPaste(e.id) }, "⧉ Duplicate…") : null,
    h("button", { class: "btn small danger", title: "remove it (asks first) · Delete", onclick: () => removeElement(e.id) }, "✕ Remove"));
  const kind = e.type === "prop" ? `${e.shape}` : e.type === "generator" ? e.kind : e.type;
  const extra = e.type === "layout" ? layoutLayers(e) : null;
  box.replaceChildren(h("div", { class: "d-head" }, h("span", { class: "d-kind" }, kind), h("span", { class: "d-title" }, e.id)),
    h("div", { class: "form" }, ...rows), ...(extra ? [extra] : []), actions,
    e.pose && st().display && st().display.move ? h("div", { class: "hint", style: "margin-top:6px" }, "Drag the handle in the 3D view to move it; the pose is written when you let go.") : null);
}
const SHAPE_OPTS = [["box", "box"], ["sphere", "sphere"], ["cylinder", "cylinder"], ["capsule", "capsule"]];

function parseOutline(text) {
  return String(text || "").replace(/;/g, " ").trim().split(/\s+/).map((t) => t.split(",").map(Number)).filter((v) => v.length === 2 && v.every(Number.isFinite));
}
function polygonEdges(e) {     // per edge: carry along it (either way), a guide rail on it
  const p = { ...st().project.generator_defaults[e.kind], ...e.params };
  const pts = parseOutline(p.outline);
  const rails = new Set(String(p.frame_edges || "").split(/[,;\s]+/).filter((x) => x !== "").map((x) => ((Number(x) % pts.length) + pts.length) % pts.length));
  const travel = ((Number(p.travel_deg) % 360) + 360) % 360;
  const setP = (q) => update(e.id, { params: { ...e.params, ...q } });
  const rows = pts.map((a, i) => {
    const b = pts[(i + 1) % pts.length];
    const ang = Math.atan2(b[1] - a[1], b[0] - a[0]) * 180 / Math.PI, len = Math.hypot(b[0] - a[0], b[1] - a[1]);
    const along = (deg) => Math.abs(((travel - ((deg % 360) + 360) % 360 + 540) % 360) - 180) < 0.5;
    const fwd = along(ang), back = along(ang + 180);
    return h("tr", {},
      h("td", { class: "mono" }, i), h("td", { class: "mono r" }, `${len.toFixed(2)} m`), h("td", { class: "mono r" }, `${ang.toFixed(0)}°`),
      h("td", {}, h("span", { class: "seg small" },
        h("button", { class: fwd ? "active" : "", title: `carry along edge ${i}: corner ${i} → ${(i + 1) % pts.length}`, onclick: () => setP({ travel_deg: +ang.toFixed(3) }) }, "→"),
        h("button", { class: back ? "active" : "", title: `carry along edge ${i} the other way`, onclick: () => setP({ travel_deg: +(((ang + 180 + 180) % 360) - 180).toFixed(3) }) }, "←"))),
      h("td", {}, h("label", { class: "chk", title: "a guide rail on this edge (frame m high above the belt)" }, h("input", { type: "checkbox", checked: rails.has(i),
        onchange: (ev) => { const r = new Set(rails); ev.target.checked ? r.add(i) : r.delete(i); setP({ frame_edges: [...r].sort((x, y) => x - y).join(",") }); } }), " rail")));
  });
  return h("div", {}, h("table", { class: "t" }, h("thead", {}, h("tr", {}, h("th", {}, "edge"), h("th", { class: "r" }, "length"), h("th", { class: "r" }, "angle"), h("th", {}, "carries"), h("th", {}, "rail"))),
    h("tbody", {}, ...rows)), h("div", { class: "hint" }, `travel ${travel.toFixed(0)}° in its frame: along an edge (→ ←), or type travel_deg above · rails: the edges parcels must not leave by`));
}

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
    row(h("span", { title: "the line's scan period, like a PLC's cycle: sources, sensors, the inner controllers (the IO bridge to an external PLC) and the robots' states run this often, in whole timesteps; while playing each scan waits for its own time on the wall clock. Shorter reacts sooner and costs more" }, "scan s"),
      numInput(ph.scan ?? 0.004, (v) => set({ scan: v }), { step: 0.001, min: 0.0005 }));
    row(h("span", { title: "implicitfast: stable with joint damping and stiff actuators (robots). Euler: about 20 % less per step, the same results on a conveyor line (parcels have no damping); the time per step is in the top bar while playing" }, "integrator"), h("select", { onchange: (ev) => set({ integrator: ev.target.value }) },
      ...["implicitfast", "implicit", "RK4", "Euler"].map((x) => h("option", { value: x, selected: x === ph.integrator }, x))));
    row(h("span", { title: "the contact solver. Newton: exact, few iterations (the default). CG: cheaper per iteration, softer: parcels sink a little deeper into each other and tilt more. PGS: slowest on a busy line" }, "solver"), h("select", { onchange: (ev) => set({ solver: ev.target.value }) },
      ...["Newton", "CG", "PGS"].map((x) => h("option", { value: x, selected: x === (ph.solver || "Newton") }, x))));
    row(h("span", { title: "the solver's iteration cap (MuJoCo's default 100); it stops sooner when converged" }, "iterations"),
      numInput(ph.iterations ?? 100, (v) => set({ iterations: Math.max(1, Math.round(v)) }), { step: 10, min: 1 }));
    row(h("span", { title: "how conveyors carry parcels (each conveyor can choose its own: its traction). kinematic: a parcel takes the surface's velocity over the conveyor's catch-up time and stays upright: smooth and stable, as plc_simulator. friction: pulled by at most grip μ·m·g, so it slips on a hard start" }, "traction"),
      seg([["kinematic", "kinematic"], ["friction", "friction"]], ph.traction || "kinematic", (v) => set({ traction: v })));
    row(h("span", { title: "the conveying surfaces' contact priority: they decide the contact's friction against parcels (MuJoCo geom priority)" }, "surface priority"),
      numInput(ph.surface_priority ?? 1, (v) => set({ surface_priority: Math.max(0, Math.round(v)) }), { step: 1, min: 0 }));
    row(h("span", { title: "the contact friction on conveying surfaces: about 0 lets the traction alone drive; higher adds MuJoCo's own friction (it then drags parcels too)" }, "surface friction"),
      numInput(ph.surface_friction ?? 0.001, (v) => set({ surface_friction: v }), { step: 0.001, min: 0 }));
    row(h("span", { title: "parcels against everything that is not a conveying surface: walls, chutes, slides, each other" }, "parcel friction"),
      numInput(ph.parcel_friction ?? 0.5, (v) => set({ parcel_friction: v }), { step: 0.05, min: 0 }));
  } else {
    row("dt s", numInput(ph.dt, (v) => set({ dt: v }), { step: 0.001, min: 0.0001 }));
  }
  row("gravity m/s²", xyzInput(ph.gravity, ["x", "y", "z"], (v) => set({ gravity: v }), { step: 0.1, digits: 2 }));
  $("#physics-form").replaceChildren(h("div", { class: "card-title" }, `Physics · ${sim === "mujoco" ? "MuJoCo" : "Isaac"}`,
    h("span", { class: "hint" }, " (saved in the project; the bar above changes gravity for this session only)")), h("div", { class: "form" }, ...rows),
    ...(sim === "isaac" ? [h("div", { class: "hint", style: "margin-top:6px" }, "Isaac uses the magnitude of gravity along −z.")] : []));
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
  if (S.fileMode === "open" && !externalsOk()) return;
  const r = S.fileMode === "open" ? await api("/api/open", { path }) : await api("/api/save", { path });
  if (r.ok) { $("#file-path-row").classList.add("hidden"); toast("info", S.fileMode === "open" ? `Opened ${path}` : `Saved ${r.path}`); }
}

// ---------- material flow (MuJoCo): live equipment ----------
const FLOW_KINDS = new Set(["belt", "roller", "curved_belt", "curved_roller", "polygon_belt", "diverter", "wheel_sorter", "elevator", "source", "pallet", "chute", "ir_sensor", "laser_banner", "control_panel"]);
const BELTED = new Set(["belt", "roller", "curved_belt", "curved_roller", "diverter", "elevator"]);
async function flowCmd(element, cmd) {
  const r = await api("/api/command", { element, ...cmd });
  if (r.ok) { st().flow = r.flow; updateFlowLive(); }
}
const pillOf = (on, yes, no, cls = "bad") => h("span", { class: `pill ${on ? cls : "neutral"}` }, on ? yes : no);

function flowBlock(eid, d) {
  const live = (st().flow_kinds || {})[eid];
  if (!live) return h("div", { class: "hint", style: "margin-top:8px" }, "It runs in MuJoCo: switch the project's simulator to MuJoCo (Project tab) and press Play to see it move.");
  const p = { ...st().project.generator_defaults[d.kind], ...d.params };
  const rows = [];
  const row = (label, ...input) => rows.push(h("label", {}, label), h("span", { class: "xyz" }, ...input));
  const btn = (label, cmd, title) => h("button", { class: "btn small", title: title || "", onclick: () => flowCmd(eid, cmd) }, label);
  if (BELTED.has(d.kind)) {
    row(d.kind === "elevator" ? "deck m/s" : "speed m/s", numInput(p.speed, (v) => flowCmd(eid, { speed: v }), { step: 0.1, title: "the motor's set speed (negative: reverse)" }),
      btn("▶ Run", { run: true }), btn("■ Stop", { run: false }));
  }
  if (d.kind === "diverter") row("pusher", btn("Push", { push: true }), btn("Retract", { push: false }));
  if (d.kind === "elevator") row("go to level", ...Array.from({ length: Math.max(2, p.levels) }, (_, k) => btn(String(k), { level: k })));
  if (d.kind === "wheel_sorter") {
    row("wheels m/s", numInput(p.speed, (v) => flowCmd(eid, { wheel_speed: v }), { step: 0.1, title: "every wheel's motor" }), btn("▶ Run", { run: true }), btn("■ Stop", { run: false }));
    row("steer all °", numInput(p.steer_deg, (v) => flowCmd(eid, { steer: v }), { step: 5, title: "every row's steer motor, −60 … 60" }),
      btn("−30", { steer: -30 }), btn("0", { steer: 0 }), btn("+30", { steer: 30 }));
  }
  if (d.kind === "source") {
    row("parcels", btn("▶ On", { on: true }), btn("■ Off", { on: false }), h("button", { class: "btn small", title: "remove every parcel in the scene", onclick: () => api("/api/command", { clear: true }) }, "Remove all"));
    row("interval s", numInput(p.interval, (v) => flowCmd(eid, { interval: v }), { step: 0.5, min: 0.1 }));
  }
  if (d.kind === "pallet") row("pallet", btn("Refill", { refill: true }, "a full pallet now (the boxes left go back first)"),
    btn("■ No refill", { on: false }, "an empty pallet is not replaced"), btn("▶ Refill when empty", { on: true }), btn("Reset count", { reset_count: true }));
  if (d.kind === "chute") row("", btn("Empty", { empty: true }, p.stack === "pallet" && p.mode === "keep" ? "take the pallet away (a new, empty one in its place)" : "remove the parcels in it"),
    btn("Reset count", { reset_count: true }, "the count and the rates start over"));
  if (CONVEYOR_SET.has(d.kind)) {   // how it carries, live; "keep" writes it into the project (a rebuild)
    const tr = st().flow && st().flow.units && st().flow.units[eid];
    const mode = (tr && tr.traction) || p.traction || "project";
    row(h("span", { title: PARAM_HELP.traction }, "traction"), seg([["project", "project"], ["kinematic", "kinematic"], ["friction", "friction"]], mode, (v) => flowCmd(eid, { traction: v })));
    row(h("span", { title: PARAM_HELP.catch_up }, "catch-up s"), numInput(tr ? tr.catch_up : p.catch_up, (v) => flowCmd(eid, { catch_up: v }), { step: 0.02, min: 0.005 }),
      h("span", { class: "hint" }, "grip μ"), numInput(tr ? tr.grip : d.friction, (v) => flowCmd(eid, { grip: v }), { step: 0.05, min: 0 }),
      h("button", { class: "btn small", title: "write these into the project (the simulation restarts)",
        onclick: () => { const u = st().flow.units[eid] || {}; update(eid, { params: { ...d.params, traction: u.traction, catch_up: u.catch_up }, friction: u.grip }); } }, "Keep"));
  }
  if (d.kind === "ir_sensor" || d.kind === "laser_banner") row("", btn("Reset count", { reset_count: true }));
  if (d.kind === "control_panel") {   // hold a button as long as the mouse is down; click a lamp to light it (a lamp test)
    const items = (s) => String(s || "").split(/[,;]/).map((x) => x.trim()).filter(Boolean).map((x) => x.split(":").map((y) => y.trim()));
    const hold = (name) => {
      let down = false;
      const up = () => { if (down) { down = false; flowCmd(eid, { release: name }); } };
      return h("button", { class: "btn small panel-btn", "data-button": name, title: "held while the mouse button is down: the PLC sees it pressed",
        onpointerdown: (e) => { e.preventDefault(); down = true; flowCmd(eid, { press: name, seconds: 0 });
          try { e.currentTarget.setPointerCapture(e.pointerId); } catch (_) { /* no capture: pointerup on the button still releases */ } },
        onpointerup: up, onpointercancel: up, onlostpointercapture: up }, name);
    };
    row("buttons", ...items(p.buttons).map(([n]) => hold(n)));
    row("lamps", ...items(p.leds).map(([n, c]) => h("button", { class: "btn small panel-led", "data-led": n, "data-color": c || "green",
      title: "light it or put it out (a lamp test; the PLC writes it again when its output changes)",
      onclick: () => { const u = ((st().flow || {}).units || {})[eid] || {}; flowCmd(eid, { led: n, lit: !((u.leds || {})[n]) }); } }, h("i", { class: "lamp" }), n)));
  }
  setTimeout(updateFlowLive, 0);
  return h("div", {}, h("div", { class: "h" }, "Live"), h("div", { id: "flow-live", "data-el": eid, class: "flow-live" }),
    h("div", { class: "form", style: "margin-top:6px" }, ...rows));
}

function updateFlowLive() {
  const flow = st().flow;
  const box = document.getElementById("flow-live");
  renderParcelsCard();
  controllerFlowChanged();
  const rb = document.getElementById("robot-live");
  if (rb) {
    const r = flow && flow.robots && flow.robots[rb.dataset.el];
    const s = (r && r.status) || {};
    rb.replaceChildren(!r ? h("div", { class: "hint" }, "Press Play (MuJoCo): the link to its program starts with the simulation.")
      : h("table", { class: "t" }, h("tbody", {}, ...[
        ["program", pillOf(r.connected, "connected", "not running", "good"), r.connected ? `${r.commands} commands` : "start it (below)"],
        ["task", s.id ? `#${s.id} ${s.op || ""}` : "–", s.state ? pillOf(s.state !== "error", s.state, s.state, s.state === "error" ? "bad" : "good") : ""],
        ["gripper", r.holding ? "holding a box" : "empty", `tool ${r.tool} · ${r.sync}`],
        ...(s.message ? [["message", h("span", { style: "white-space:normal" }, s.message), ""]] : [])].map(([k, v, x]) =>
          h("tr", {}, h("td", { class: "hint" }, k), h("td", { class: "mono" }, v), h("td", {}, x || ""))))));
  }
  if (!box) return;
  const u = flow && flow.units[box.dataset.el];
  if (!u) { box.replaceChildren(h("div", { class: "hint" }, "Press Play: the motors, counts and sensors show here while it runs.")); return; }
  const f2 = (x) => Number(x).toFixed(2);
  const out = [];
  if (u.speed !== undefined) out.push(["speed", `${f2(u.speed)} m/s (set ${f2(u.set)})`, pillOf(u.run && Math.abs(u.speed) > 0.01, "running", "stopped", "good")]);
  if (u.kind === "diverter") out.push(["pusher", `stroke ${f2(u.stroke)} → ${f2(u.stroke_set)}`, ""]);
  if (u.kind === "elevator") out.push(["lift", `level ${f2(u.level)} → ${f2(u.level_set)}`, u.on_deck ? "loaded" : "empty"]);
  if (u.kind === "wheel_sorter") u.steer.forEach((a, i) => out.push([`row ${i}`, `${a.toFixed(0)}° → ${u.steer_set[i].toFixed(0)}°`, `${f2(u.wheels[i].reduce((x, y) => x + y, 0) / u.wheels[i].length)} m/s`]));
  if (u.kind === "source") out.push(["parcels", `${u.spawned} made · ${u.active} of ${u.pool} out`, h("span", {}, pillOf(u.on, "on", "off", "good"), " ", u.blocked ? pillOf(true, "area not clear", "") : "")]);
  if (u.kind === "pallet") {
    out.push(["pallet", `${u.on_pallet} on it`, pillOf(u.on, "refills", "no refill", "good")]);
    out.push(["pallets", `${u.pallets} loaded · ${u.active} of ${u.pool} boxes out`, u.refill_in != null ? `next in ${u.refill_in.toFixed(1)} s` : u.on_pallet ? "" : "empty: Refill"]);
    if (u.error) out.push(["problem", h("span", { style: "white-space:normal;color:#b91c1c" }, u.error), ""]);
  }
  if (u.kind === "chute" && u.stacked !== undefined) out.push(["stacked", `${u.stacked} on the pallet`, u.stack_full ? pillOf(true, "pallet full", "") : "rows, then layers"]);
  if (u.kind === "chute") {
    out.push(["count", `${u.count} · ${u.inside + (u.stacked || 0)} in it${u.mode === "keep" ? ` of ${u.capacity}` : ""}`, u.mode === "keep" ? pillOf(u.full, "FULL", "not full") : "removes them"]);
    const r = u.stats || {};
    out.push(["rate", `${Number(r.per_min || 0).toFixed(1)} / min · ${Math.round(r.per_hour || 0)} / h`, `average over ${fmtDur(r.seconds || 0)}`]);
    out.push(["last minute", `${r.last_min || 0}`, "parcels in the last 60 s (simulated)"]);
  }
  if (u.traction) out.push(["traction", `${u.traction}${u.traction === "project" ? ` (${((doc().physics || {}).mujoco || {}).traction || "kinematic"})` : ""}`, `catch-up ${Number(u.catch_up).toFixed(2)} s · grip μ ${Number(u.grip).toFixed(2)}`]);
  if (u.kind === "ir_sensor" || u.kind === "laser_banner") out.push(["beam", pillOf(u.blocked, "blocked", "clear"), `${u.edges} parcels${u.beams.length > 1 ? " · " + u.beams.map((b) => (b ? "●" : "○")).join("") : ""}`]);
  if (u.kind === "control_panel") {
    const dot = (on, c) => h("i", { class: "lamp" + (on ? " on" : ""), "data-color": c });
    const colors = (key) => Object.fromEntries(String(((docEl(box.dataset.el) || {}).params || {})[key] ?? (st().project.generator_defaults.control_panel || {})[key] ?? "")
      .split(/[,;]/).map((x) => x.trim()).filter(Boolean).map((x) => { const [n, c] = x.split(":").map((y) => y.trim()); return [n, c || "green"]; }));
    const lc = colors("leds");
    out.push(["buttons", h("span", { class: "panel-live" }, ...Object.entries(u.buttons || {}).map(([n, v]) => h("span", { class: "pill " + (v ? "good" : "neutral") }, n))),
      `${Object.values(u.presses || {}).reduce((a, b) => a + b, 0)} presses`]);
    out.push(["lamps", h("span", { class: "panel-live" }, ...Object.entries(u.leds || {}).map(([n, v]) => h("span", { class: "lamp-item" }, dot(v, lc[n] || "green"), n))), ""]);
    for (const b of document.querySelectorAll("#flow-live ~ .form .panel-btn")) b.classList.toggle("on", !!(u.buttons || {})[b.dataset.button]);
    for (const b of document.querySelectorAll("#flow-live ~ .form .panel-led")) b.querySelector(".lamp").classList.toggle("on", !!(u.leds || {})[b.dataset.led]);
  }
  if (u.measured) out.push(["measured", `${(u.measured.length * 1000).toFixed(0)} × ${(u.measured.width * 1000).toFixed(0)} mm`, `length × width, parcel ${u.measured.count} · ±${(u.measured.pitch * 1000).toFixed(0)} mm across`]);
  for (const [k, v] of Object.entries(u.notes || {})) out.push([k, typeof v === "number" ? (Number.isInteger(v) ? String(v) : v.toFixed(2)) : String(v), "controller"]);
  box.replaceChildren(h("table", { class: "t" }, h("tbody", {}, ...out.map(([k, v, x]) => h("tr", {}, h("td", { class: "hint" }, k), h("td", { class: "mono" }, v), h("td", {}, x || ""))))));
}

// ---------- the project's controllers (Project tab) ----------
// A list like a PLC's tasks: each on or off, run in order every frame while the physics plays. The menu is found like
// the IK solvers (POST /api/controllers, studio/controller_plugins.py): built in (the joint hold, when there is a
// robot), the project folder's step(io) files, the workspace's controllers/, the examples.
const CTRL_KINDS = [["builtin", "Built in"], ["project", "This project"], ["workspace", "Workspace"], ["example", "Generic (studio)"]];
const ctrlKindLabel = (k) => (CTRL_KINDS.find((x) => x[0] === k) || [0, k])[1];
function ctrlLive(use, info) {   // the worker's state of a controller file (MuJoCo, after the first build), by its path
  const fl = (st().flow || {}).controllers || [];
  const file = info && info.file;
  return fl.find((c) => (file && c.file === file) || c.file.endsWith("/" + use.replace(/^(\.\/|studio:)/, "")));
}
const innerPending = (use) => (((st() || {}).external || {}).inner_pending || {})[use];
function ctrlStatus(c, info) {   // [label, pill class, detail]
  if (info && info.error && !(info.kind === "builtin")) return ["unavailable", "bad", info.error];
  if (!c.enabled) return ["off", "neutral", "switched off: not run"];
  const sim = st().sim || {};
  if (c.use === "joint_hold") {
    const robots = (st().elements || []).filter((e) => e.type === "robot").length;
    if (!robots) return ["no robot", "mid", "there is no robot to hold"];
    return sim.playing ? ["holding", "good", "driving the joints to their targets"] : ["ready", "good", "holds the joints while the physics plays"];
  }
  if (doc().simulator !== "mujoco") return ["MuJoCo only", "mid", "a line's logic runs in MuJoCo: switch the simulator above"];
  if (innerPending(c.use)) return ["needs approval", "mid", "it runs Python code in the simulation: check it, then Allow"];
  const l = ctrlLive(c.use, info);
  if (!l) return ["runs on Play", "neutral", "loaded when the simulation starts"];
  if (l.error) return ["error", "bad", "stopped by an error (below); fix the file, then Reload"];
  return [sim.playing ? "running" : "loaded", "good", `${l.steps || 0} scans so far`];
}
const fmtDur = (s) => (s < 90 ? `${Math.round(s)} s` : s < 5400 ? `${(s / 60).toFixed(1)} min` : `${(s / 3600).toFixed(2)} h`);
// the parcels, line-wide (Explore): only when the project has a source; live in MuJoCo
function renderParcelsCard() {
  const card = $("#parcels-card");
  if (!card || !doc()) return;
  const sources = doc().elements.filter((e) => e.type === "generator" && (e.kind === "source" || e.kind === "pallet"));
  card.classList.toggle("hidden", !sources.length);
  if (!sources.length) return;
  const flow = st().flow, units = (flow && flow.units) || {};
  const live = (st().flow_kinds || {})[sources[0].id];
  const on = sources.filter((e) => units[e.id] && units[e.id].on).length;
  const chutes = Object.values(units).filter((u) => u.kind === "chute");
  const delivered = chutes.reduce((a, u) => a + (u.count || 0), 0);
  const rate = chutes.reduce((a, u) => a + ((u.stats && u.stats.per_min) || 0), 0);
  if (!card.querySelector(".pc-n")) {
    card.replaceChildren(h("span", { class: "pc-title" }, "📦 Parcels"), h("span", { class: "pc-n mono" }), h("span", { class: "pc-info hint" }),
      h("span", { style: "flex:1" }),
      h("button", { class: "btn small", title: "start every source", onclick: () => api("/api/command", { sources: true }) }, "▶ Sources on"),
      h("button", { class: "btn small", title: "stop every source", onclick: () => api("/api/command", { sources: false }) }, "■ off"),
      h("button", { class: "btn small danger", title: "remove every parcel in the scene (they go back to their sources)", onclick: async () => {
        if (await confirmBox({ title: "Remove every parcel?", text: "They go back to their sources; the counts stay.", ok: "Remove all", danger: true })) api("/api/command", { clear: true }); } }, "✕ Clear all"));
  }
  card.querySelector(".pc-n").textContent = live ? `${flow ? flow.parcels : 0} out` : "";
  card.querySelector(".pc-info").textContent = !live ? `${sources.length} source${sources.length === 1 ? "" : "s"} · they run in MuJoCo (Project tab: simulator), on Play`
    : `${on} of ${sources.length} source${sources.length === 1 ? "" : "s"} on · ${delivered} delivered${chutes.length ? ` · ${rate.toFixed(1)} / min` : ""}`;
  $$("#parcels-card button").forEach((b) => { b.disabled = !live; });
}

// A flow event (10 a second while playing): the inner controllers' card is drawn again only when something it shows
// changed (the list, a status, the selection, the menu); else only the selected one's scan count and log update, so a
// click in the card is never lost to a redraw.
function controllerFlowChanged() {
  if (!doc()) return;
  const all = doc().controllers || [], avail = S.ctrlAvail;
  const infoOf = (use) => (avail && (avail.used.find((x) => x.use === use) || avail.controllers.find((x) => x.use === use))) || null;
  const inner = all.filter((c) => (c.type || "inner") === "inner");
  const sel = inner.find((c) => c.use === S.ctrlSel);
  const selLive = sel ? ctrlLive(sel.use, infoOf(sel.use) || {}) : null;
  const key = JSON.stringify([all, S.ctrlSel, S.ctrlAdding, !!avail, inner.map((c) => ctrlStatus(c, infoOf(c.use) || {})[0]),
    selLive ? [!!selLive, selLive.error || null] : null]);
  if (key !== S.ctrlFlowKey) { S.ctrlFlowKey = key; renderController(); return; }
  if (selLive) {
    const scans = document.getElementById("ctrl-scans");
    if (scans) scans.textContent = String(selLive.steps || 0);
    const box = document.getElementById("ctrl-log");
    if (box) updateLog(box, sel.use, selLive);
  }
  externalChanged();
}

function renderController() {
  const box = $("#controller-card"), det = $("#controller-detail");
  if (!box || !doc()) return;
  const d = doc(), avail = S.ctrlAvail, all = d.controllers || [];
  const ctrls = all.filter((c) => (c.type || "inner") === "inner"), ext = all.filter((c) => c.type === "external");
  const key = JSON.stringify(all.map((c) => c.use));   // the menu's "used" follows the list (one fetch per change)
  if ((!avail || S.ctrlKey !== key) && !S.ctrlLoading) { S.ctrlKey = key; loadControllers(); }
  const infoOf = (use) => (avail && (avail.used.find((x) => x.use === use) || avail.controllers.find((x) => x.use === use))) || null;
  const setAll = (list) => edit({ action: "project", changes: { controllers: [...list, ...ext] } });   // the inner ones; the external kept
  if (S.ctrlSel !== undefined && S.ctrlSel !== null && !ctrls.some((c) => c.use === S.ctrlSel)) S.ctrlSel = null;
  const rows = ctrls.map((c, k) => {
    const info = infoOf(c.use) || {}, [label, cls, why] = ctrlStatus(c, info);
    return h("div", { class: "ctrl-row" + (c.enabled ? "" : " off") + (S.ctrlSel === c.use ? " selected" : ""), onclick: () => { S.ctrlSel = c.use; renderController(); } },
      h("span", { class: "ctrl-n" }, k + 1),
      h("label", { class: "switch mini", title: c.enabled ? "on: runs every frame (click: off)" : "off (click: on)", onclick: (ev) => ev.stopPropagation() },
        h("input", { type: "checkbox", checked: c.enabled, onchange: (ev) => setAll(ctrls.map((x, j) => (j === k ? { ...x, enabled: ev.target.checked } : x))) }), h("span")),
      h("span", { class: "ctrl-name" }, h("b", {}, info.name || c.use), h("span", { class: "hint" }, info.kind === "builtin" ? "built in" : c.use)),
      h("span", { class: "badge neutral" }, ctrlKindLabel(info.kind || "project")),
      h("span", { class: `pill ${cls}`, title: why }, label));
  });
  const head = h("div", { class: "card-title ctrl-head" }, h("span", { title: "they run in the simulator's loop, once per frame (MuJoCo): signals, interlocks, the IO bridge to an external PLC" }, "Inner controllers"),
    h("span", { class: "count-chip" }, ctrls.length ? `${ctrls.filter((c) => c.enabled).length} / ${ctrls.length} on` : "none"),
    h("span", { style: "flex:1" }),
    h("button", { class: "btn small " + (S.ctrlAdding ? "" : "primary"), onclick: () => { S.ctrlAdding = !S.ctrlAdding; if (S.ctrlAdding) loadControllers(); renderController(); } }, S.ctrlAdding ? "Done" : "+ Add controller"));
  const sub = h("div", { class: "hint", style: "margin:-2px 0 8px" }, ctrls.length ? "In the simulation loop: in this order, every frame while the physics plays. Click one for its details." : "In the simulation loop, every frame. Without one the joints are limp and the motors run at their set speeds.");
  box.replaceChildren(head, sub,
    rows.length ? h("div", { class: "ctrl-list" }, ...rows) : h("div", { class: "empty-note" }, avail && avail.robots
      ? "No controller. Add the joint hold to keep the robots' joints at their targets while the physics runs, or a line's logic."
      : "No controller. A line's logic (a Python file with step(io)) reads the sensors and commands the motors: add an example or write a new one."),
    S.ctrlAdding ? controllerMenu(ctrls, setAll) : null);
  // the selected controller's details
  const sel = ctrls.find((c) => c.use === S.ctrlSel);
  det.classList.toggle("hidden", !sel);
  if (sel) det.replaceChildren(...controllerDetails(sel, ctrls.indexOf(sel), ctrls, infoOf(sel.use) || {}, setAll));
  externalChanged();
}

// ---------- external controllers: the project's standalone processes (studio/external.py) ----------
// A robot program (the robot's IK and motion), a PLC program (a step(io) file run beside the simulation, through the
// IO bridge), any command. The studio starts them while the project is open (saved, MuJoCo) and keeps their output.
const extKeyOf = (c, ext) => { const n = ext.slice(0, ext.indexOf(c)).filter((x) => x.use === c.use).length; return n ? `${c.use}#${n + 1}` : c.use; };   // studio/external.py keyed()
const extInfo = (use) => (((st() || {}).external || {}).procs || {})[use];
const extPending = (use) => (((st() || {}).external || {}).pending || {})[use];   // waits for the user's approval
async function extAct(use, action) { const r = await api("/api/external", { use, action }); if (r.ok) { st().external = r.external; S.extKey = null; externalChanged(); } }
async function extStopAll() {
  const n = externalRunning().length;
  if (!n) return;
  const r = await api("/api/external", { action: "stop_all" });
  if (r.ok) { st().external = r.external; S.extKey = null; externalChanged(); toast("info", `Stopped ${n} external program${n > 1 ? "s" : ""}`); }
}
const extLog = (use) => { const p = extInfo(use); return controllerLog("ext:" + use, p ? { log: p.log } : null, () => extAct(use, "clear_log")); };
function externalChanged() {   // a process started or stopped: redraw the card; it only printed: only its log
  const ex = (st() || {}).external || {};
  const ext = ((doc() || {}).controllers || []).filter((c) => c.type === "external");
  const key = JSON.stringify([ex.note, Object.keys(ex.pending || {}), Object.entries(ex.procs || {}).map(([k, p]) => [k, p.state, p.pid, p.returncode]), ext, S.extSel, S.extAdding, !!S.ctrlAvail]);
  if (key !== S.extKey) { S.extKey = key; renderExternal(); return; }
  const box = document.getElementById("ext-log");
  if (box && S.extSel) { const p = extInfo(S.extSel); updateLog(box, "ext:" + S.extSel, p ? { log: p.log } : null, () => extAct(S.extSel, "clear_log")); }
}
function extName(c) {
  if (c.use.startsWith("studio:robot_program")) { const m = /--robot\s+(\S+)/.exec(c.args || ""); return `Robot program${m ? " · " + m[1] : ""}`; }
  return c.use.endsWith(".py") ? `PLC program · ${c.use.replace(/^studio:/, "")}` : c.use;
}
function extStatus(c, key) {   // [label, pill class, detail]
  const p = extInfo(key), note = ((st() || {}).external || {}).note;
  if (!c.enabled) return ["off", "neutral", "switched off: not started"];
  if (extPending(key)) return ["needs approval", "mid", "it runs a command on this machine: check it, then Allow"];
  if (!p) return ["not started", "mid", note || "starts with the simulation"];
  if (p.state === "running") return ["running", "good", `pid ${p.pid}`];
  if (p.state === "stopped") return ["stopped", "neutral", "stopped by hand: Start"];
  if (p.state === "failed") return ["failed", "bad", "it could not start: its log says why"];
  return [`exited ${p.returncode}`, p.returncode === 0 ? "neutral" : "bad", "it ended: its log says why; Restart"];
}
function renderExternal() {
  const box = $("#external-card"), det = $("#external-detail");
  if (!box || !doc()) return;
  const all = doc().controllers || [], ext = all.filter((c) => c.type === "external"), inner = all.filter((c) => c.type !== "external");
  const setExt = (list) => edit({ action: "project", changes: { controllers: [...inner, ...list] } });
  if (S.extSel && !ext.some((c) => extKeyOf(c, ext) === S.extSel)) S.extSel = null;
  const note = ((st() || {}).external || {}).note;
  const rows = ext.map((c, k) => {
    const key = extKeyOf(c, ext), [label, cls, why] = extStatus(c, key);
    return h("div", { class: "ctrl-row" + (c.enabled ? "" : " off") + (S.extSel === key ? " selected" : ""), onclick: () => { S.extSel = key; S.extKey = null; externalChanged(); } },
      h("span", { class: "ctrl-n" }, "⧉"),
      h("label", { class: "switch mini", title: c.enabled ? "on: the studio runs it (click: off, it stops)" : "off (click: on, it starts)", onclick: (ev) => ev.stopPropagation() },
        h("input", { type: "checkbox", checked: c.enabled, onchange: (ev) => setExt(ext.map((x, j) => (j === k ? { ...x, enabled: ev.target.checked } : x))) }), h("span")),
      h("span", { class: "ctrl-name" }, h("b", {}, extName(c)), h("span", { class: "hint mono" }, `${c.use}${c.args ? " " + c.args : ""}`)),
      h("span", { class: `pill ${cls}`, title: why }, label));
  });
  const head = h("div", { class: "card-title ctrl-head" }, h("span", { title: "standalone processes beside the simulation: the robot programs, a PLC program, any command" }, "External controllers"),
    h("span", { class: "count-chip" }, ext.length ? `${ext.filter((c) => extInfo(extKeyOf(c, ext)) && extInfo(extKeyOf(c, ext)).state === "running").length} / ${ext.length} running` : "none"),
    h("span", { style: "flex:1" }),
    externalRunning().length ? h("button", { class: "btn small danger", id: "ext-stop-all", title: "stop every running external program (each stays stopped until you start it: Start or Restart)", onclick: extStopAll }, "■ Stop all") : null,
    h("button", { class: "btn small " + (S.extAdding ? "" : "primary"), onclick: () => { S.extAdding = !S.extAdding; if (S.extAdding && !S.ctrlAvail) loadControllers(); renderExternal(); } }, S.extAdding ? "Done" : "+ Add external"));
  const sub = h("div", { class: "hint", style: "margin:-2px 0 8px" }, "Standalone processes the studio starts beside the simulation (MuJoCo, the project saved) and stops with it: a robot program (IK, motion), a PLC program (through the inner IO bridge). They talk over fastmq shared memory.");
  box.replaceChildren(head, sub, note && ext.length ? h("div", { class: "alert warning" }, note) : null,
    rows.length ? h("div", { class: "ctrl-list" }, ...rows) : h("div", { class: "empty-note" }, "None. A robot with control: external needs its robot program; a PLC program runs a cell's logic outside the simulation."),
    S.extAdding ? externalMenu(ext, setExt) : null);
  const sel = ext.find((c) => extKeyOf(c, ext) === S.extSel);
  det.classList.toggle("hidden", !sel);
  if (sel) det.replaceChildren(...externalDetails(sel, ext, setExt));
}
function externalMenu(ext, setExt) {
  const used = new Set(ext.map((c) => c.use + " " + (c.args || "")));
  const add = (use, args) => { S.extSel = ext.some((c) => c.use === use) ? null : use; S.extAdding = false; setExt([...ext, { use, type: "external", args, enabled: true }]); };
  const robots = doc().elements.filter((e) => e.type === "robot");
  const items = [];
  for (const r of robots) {
    const args = `--robot ${r.id}`, inUse = ext.some((c) => c.use.startsWith("studio:robot_program") && (c.args || "").includes(args));
    items.push(h("div", { class: "ctrl-item" + (inUse ? " dim" : "") },
      h("div", { class: "ctrl-item-main" }, h("b", {}, `Robot program · ${r.id}`),
        h("div", { class: "hint" }, r.control === "external" ? "plans and runs its picks and places: IK (the Kinematics tab's solvers), smooth joint moves" : "its control is 'simulator': set it to 'external program' (Designer) for this to move it")),
      h("div", { class: "ctrl-item-actions" }, inUse ? h("span", { class: "pill neutral" }, "added")
        : h("button", { class: "btn small primary", onclick: () => add("studio:robot_program", args) }, "Add"))));
  }
  const files = ((S.ctrlAvail || {}).controllers || []).filter((c) => c.kind !== "builtin" && !c.error && !/io_bridge/.test(c.use));
  for (const c of files) {
    const inUse = used.has(c.use + " ");
    items.push(h("div", { class: "ctrl-item" + (inUse ? " dim" : "") },
      h("div", { class: "ctrl-item-main" }, h("b", {}, `PLC program · ${c.name}`), h("div", { class: "hint" }, c.description || c.use), h("div", { class: "hint mono" }, c.use)),
      h("div", { class: "ctrl-item-actions" }, inUse ? h("span", { class: "pill neutral" }, "added")
        : h("button", { class: "btn small primary", title: "run its step(io) as a process of its own, through the IO bridge (add the inner controller 'IO bridge' too)", onclick: () => add(c.use, "") }, "Add"))));
  }
  const cmd = h("input", { class: "text", type: "text", placeholder: "a command: ./my_robot_driver --fast", spellcheck: "false" });
  return h("div", { class: "ctrl-menu" }, h("div", { class: "el-group" }, "Robot programs and PLC programs"), ...items,
    h("div", { class: "form-actions" }, cmd, h("button", { class: "btn small", title: "any program (it reads STUDIO_PROJECT and STUDIO_LINK_NS)", onclick: () => { const v = cmd.value.trim(); if (v) add(v, ""); } }, "Add command")));
}
function externalDetails(c, ext, setExt) {
  const k = ext.indexOf(c), key = extKeyOf(c, ext), p = extInfo(key), [label, cls, why] = extStatus(c, key);
  const act = (action) => extAct(key, action);
  const args = h("input", { class: "text", type: "text", value: c.args || "", spellcheck: "false", placeholder: "command-line arguments",
    onchange: (ev) => setExt(ext.map((x, j) => (j === k ? { ...x, args: ev.target.value.trim() } : x))) });
  const out = [h("div", { class: "d-head" }, h("span", { class: "d-kind" }, "external"), h("span", { class: "d-title" }, extName(c))),
    kv([["status", h("span", {}, h("span", { class: `pill ${cls}` }, label), " ", h("span", { class: "hint" }, why))],
      ["command", h("span", { class: "mono", style: "white-space:normal;word-break:break-all" }, p ? p.cmd : (extPending(key) || {}).cmd || "–")]]),
    extPending(key) ? h("div", { class: "alert warning" },
      h("div", {}, "This project wants to run the command above on this machine. Allow it only if you trust the project; you are asked once for it."),
      h("div", { class: "form-actions" }, h("button", { class: "btn small primary", onclick: () => act("approve") }, "Allow and start"))) : null,
    h("div", { class: "form" }, h("label", { title: "changing them restarts it" }, "arguments"), args),
    h("div", { class: "hint" }, "It reads the project file: save the project for it to see an edit (Restart)."),
    h("div", { id: "ext-log" }, extLog(key)),
    h("div", { class: "form-actions" },
      h("button", { class: "btn small primary", disabled: !p || p.state === "running", onclick: () => act("start") }, "▶ Start"),
      h("button", { class: "btn small", disabled: !p || p.state !== "running", onclick: () => act("stop") }, "■ Stop"),
      h("button", { class: "btn small", disabled: !p, onclick: () => act("restart") }, "↻ Restart"),
      h("span", { style: "flex:1" }),
      h("button", { class: "btn small danger", title: "remove it from the project (it stops)", onclick: async () => {
        if (!(await confirmBox({ title: `Remove ${extName(c)}?`, text: "It stops and leaves the project's list (its file stays).", ok: "Remove", danger: true }))) return;
        S.extSel = null; setExt(ext.filter((_, j) => j !== k)); } }, "Remove"))];
  return out;
}
// ---------- the Fieldbus tab: TCP channels chosen from the line's signals (studio/fieldbus/editor.py) ----------
// A channel is a TCP port of the gateway and the signals its client reads (inputs: feedback) and writes (outputs:
// commands). Pick them here; Save writes fieldbus.yaml, wires the gateway and a plc_mock per channel with a program,
// saves the project and restarts them. The I/O map and the PLC code come from the same channels.
const FBUS = { data: null, model: null, file: "fieldbus.yaml", ch: 0, open: new Set(), dirty: false, preview: null, gen: "ax", opts: {}, showFile: false, showCode: false, code: null, path: null, timer: null };
async function fbLoad() {
  const r = await api("/api/fieldbus", { op: "load" });
  if (!r.ok) return;
  Object.assign(FBUS, { data: r, model: r.model, file: r.file, ch: 0, dirty: false, preview: null, path: st().project.path,
    catalogSig: JSON.stringify((doc() || {}).elements || []) });
  if (!FBUS.model.channels.length) fbAddChannel(false);
  renderFieldbus();
  fbPreview();
}
function fbChanged() {
  FBUS.dirty = true;
  renderFieldbus();
  clearTimeout(FBUS.timer);
  FBUS.timer = setTimeout(() => fbPreview(), 250);
}
async function fbPreview(report = false) {
  const r = await api("/api/fieldbus", { op: "preview", model: FBUS.model, file: FBUS.file, report });
  if (r.ok) { FBUS.preview = r; renderFieldbusOut(); renderFieldbusChannels(); fbCode(); }
  return r;
}
const fbCh = () => FBUS.model.channels[FBUS.ch];
const fbDevIndex = (id) => FBUS.data.devices.findIndex((d) => d.id === id);
function fbAddChannel(changed = true) {
  const used = new Set(FBUS.model.channels.map((c) => c.name)), ports = FBUS.model.channels.map((c) => c.port);
  let n = FBUS.model.channels.length + 1, name = n === 1 ? "plc" : `plc_${n}`;
  while (used.has(name)) name = `plc_${++n}`;
  FBUS.model.channels.push({ name, port: ports.length ? Math.max(...ports) + 1 : 5001, node: FBUS.model.channels.length + 1, watchdog: 0.5, program: "", inputs: [], outputs: [] });
  FBUS.ch = FBUS.model.channels.length - 1;
  if (changed) fbChanged();
}
function fbEntry(ch, side, devId) { return (ch[side] || []).find((d) => d.from === devId); }
function fbField(ch, side, devId, name) { const d = fbEntry(ch, side, devId); return d ? d.fields.find((f) => (f.src || f.name) === name) : null; }
function fbOwners(side) {   // the simulation's outputs other channels write: "dev/field" -> channel
  const own = {};
  FBUS.model.channels.forEach((c, i) => { if (i === FBUS.ch) return; for (const d of c[side] || []) for (const f of d.fields) own[(f.src || f.name).includes("/") ? f.src : `${d.from}/${f.src || f.name}`] = c.name; });
  return own;
}
function fbToggle(side, dev, spec, on) {
  const ch = fbCh(), list = ch[side] = ch[side] || [];
  let d = fbEntry(ch, side, dev.id);
  if (on) {
    if (!d) {
      d = { dev: dev.id, from: dev.id, fields: [] };
      list.push(d);
      list.sort((a, b) => fbDevIndex(a.from) - fbDevIndex(b.from));
    }
    if (!d.fields.some((f) => (f.src || f.name) === spec[1])) {
      d.fields.push({ type: spec[0], name: spec[1], count: spec[2], src: spec[1] });
      const order = dev[side].map((s) => s[1]);
      d.fields.sort((a, b) => order.indexOf(a.src || a.name) - order.indexOf(b.src || b.name));
    }
  } else if (d) {
    d.fields = d.fields.filter((f) => (f.src || f.name) !== spec[1]);
    if (!d.fields.length) list.splice(list.indexOf(d), 1);
  }
}
function fbCount(ch, side) { return (ch[side] || []).reduce((n, d) => n + d.fields.length, 0); }

function renderFieldbus() {
  if (S.tab !== "fieldbus") return;
  const tab = $("#tab-fb");
  if (tab) tab.textContent = FBUS.dirty ? "•" : "";
  if (!FBUS.data) { $("#fb-channels").replaceChildren(h("div", { class: "hint" }, "Loading…")); return; }
  renderFieldbusChannels();
  renderFieldbusSignals();
  renderFieldbusOut();
}
function renderFieldbusChannels() {
  const box = $("#fb-channels");
  if (!box || !FBUS.model) return;
  const ch = fbCh(), pv = FBUS.preview || {}, size = (pv.channels || []).find((c) => c.name === (ch && ch.name));
  const chips = FBUS.model.channels.map((c, i) => h("button", { class: "fb-chan" + (i === FBUS.ch ? " active" : ""), title: `TCP port ${c.port}, node ${c.node}`, onclick: () => { FBUS.ch = i; FBUS.code = null; renderFieldbus(); fbCode(); } },
    c.name, h("span", { class: "hint" }, `:${c.port}`)));
  const head = h("div", { class: "card-title ctrl-head" }, h("span", { title: "each channel is a TCP port of the gateway with its own input and output images" }, "Fieldbus channels"),
    h("span", { class: "count-chip" }, `${FBUS.file}${FBUS.data.exists ? "" : " (new)"}${FBUS.dirty ? " · not saved" : ""}`), h("span", { style: "flex:1" }),
    h("button", { class: "btn small", title: "read fieldbus.yaml and the project again (drops what is not saved here)", onclick: () => { if (!FBUS.dirty || confirm("Drop the changes made here?")) fbLoad(); } }, "↻"));
  const out = [head, FBUS.data.error ? h("div", { class: "alert error" }, FBUS.data.error) : null,
    !FBUS.data.saved ? h("div", { class: "alert warning" }, "Save the project first: fieldbus.yaml goes beside project.yaml.") : null,
    h("div", { class: "fb-chans" }, ...chips, h("button", { class: "btn small", onclick: () => fbAddChannel() }, "+ Channel"))];
  if (ch) {
    const num = (k, min, max) => h("input", { class: "text", type: "number", min, max, value: ch[k], onchange: (e) => { ch[k] = Math.max(min, Math.min(max, parseInt(e.target.value, 10) || min)); fbChanged(); } });
    out.push(h("div", { class: "form" },
      h("label", {}, "name"), h("input", { class: "text", type: "text", value: ch.name, spellcheck: "false", onchange: (e) => { const v = e.target.value.trim().replace(/[^A-Za-z0-9_]/g, "_"); if (v && !FBUS.model.channels.some((c) => c !== ch && c.name === v)) ch.name = v; fbChanged(); } }),
      h("label", { title: "the gateway listens on it; the client connects to it" }, "TCP port"), num("port", 1, 65535),
      h("label", { title: "the client's node id in its frames" }, "node"), num("node", 0, 255),
      h("label", { title: "seconds without an output image (or the client gone) before the channel's outputs go to the safe state: conveyors and sources stopped, pushers home; 0: off" }, "watchdog s"),
      h("input", { class: "text", type: "number", min: 0, max: 60, step: 0.1, value: ch.watchdog ?? 0.5, onchange: (e) => { ch.watchdog = Math.max(0, Math.min(60, parseFloat(e.target.value) || 0)); fbChanged(); } }),
      h("label", { title: "a PLC program (step(plc)) the studio runs on this channel with plc_mock; empty: a PLC or device of your own connects" }, "program"),
      h("span", { class: "xyz fb-prog" }, h("input", { class: "text", type: "text", value: ch.program || "", placeholder: "plc.py, or empty: your own PLC connects", spellcheck: "false", onchange: (e) => { ch.program = e.target.value.trim(); fbChanged(); } }),
        h("button", { class: "btn small danger", title: "remove this channel", onclick: async () => { if (!(await confirmBox({ title: `Remove the channel ${ch.name}?`, text: "Its signals are unassigned; nothing is written until you save.", ok: "Remove", danger: true }))) return; FBUS.model.channels.splice(FBUS.ch, 1); FBUS.ch = Math.max(0, FBUS.ch - 1); fbChanged(); } }, "Remove"))));
    out.push(h("div", { class: "fb-sizes hint" },
      h("span", {}, `inputs: ${fbCount(ch, "inputs")} signals${size ? ` · ${size.inputs[0]} B · ${size.inputs[1].toString(16).toUpperCase().padStart(8, "0")}` : ""}`),
      h("span", {}, `outputs: ${fbCount(ch, "outputs")} signals${size ? ` · ${size.outputs[0]} B · ${size.outputs[1].toString(16).toUpperCase().padStart(8, "0")}` : ""}`)));
  }
  box.replaceChildren(...out);
}
function renderFieldbusSignals() {
  const box = $("#fb-signals"), ch = fbCh();
  if (!box) return;
  $("#fb-sig-title").textContent = ch ? `Signals of ${ch.name}` : "Signals";
  if (!ch) { box.replaceChildren(h("div", { class: "hint" }, "Add a channel.")); return; }
  const q = ($("#fb-search").value || "").trim().toLowerCase(), only = $("#fb-only").checked;
  const taken = fbOwners("outputs");
  // the 3D view's and Explore's selection, and Explore's equipment category, filter the list too
  const sel = selectedElement(), picked = FBUS.data.devices.some((d) => d.id === sel) ? sel : null;
  const item = (d) => ({ id: d.id, cat: docEl(d.id) ? categoryOf(d.id) : "other", kind: d.equipment || d.kind.toLowerCase() });
  $("#fb-cats").replaceChildren(
    picked ? h("div", { class: "chips fchips" }, h("span", { class: "chip active", title: "the selection in the 3D view or Explore; ✕ clears it" }, `selected: ${picked} `,
      h("b", { style: "cursor:pointer", onclick: () => select(null) }, "✕"))) : null,
    ...filterChips(FBUS.data.devices.map(item), [...EQ_CATS, ["other", "Line"]], renderFieldbusSignals));
  const rows = [];
  for (const dev of FBUS.data.devices) {
    const nin = (fbEntry(ch, "inputs", dev.id) || { fields: [] }).fields.length, nout = (fbEntry(ch, "outputs", dev.id) || { fields: [] }).fields.length;
    if (picked && dev.id !== picked) continue;
    if (!picked && !filterPass(item(dev))) continue;
    if (q && !dev.id.toLowerCase().includes(q) && !dev.kind.toLowerCase().includes(q)) continue;
    if (only && !nin && !nout) continue;
    const open = FBUS.open.has(dev.id) || dev.id === picked;
    const head = h("div", { class: "fb-dev-row", onclick: () => { if (dev.id === picked) return; open ? FBUS.open.delete(dev.id) : FBUS.open.add(dev.id); renderFieldbusSignals(); } },
      h("span", { class: "tw" }, open ? "▾" : "▸"), h("span", { class: "id" }, dev.id), h("span", { class: "hint", title: dev.doc || "" }, dev.kind + (dev.equipment ? ` · ${dev.equipment.replace(/_/g, " ")}` : "")),
      docEl(dev.id) && dev.id !== picked ? h("button", { class: "btn small fb-locate", title: "select it in the 3D view (the list then shows it alone)", onclick: (e) => { e.stopPropagation(); select(selRobot(dev.id)); } }, "◎") : null,
      h("span", { class: "cnt" }, h("span", { class: "pill " + (nin ? "good" : "neutral"), title: "inputs chosen (it reads)" }, `in ${nin}/${dev.inputs.length}`),
        dev.outputs.length ? h("span", { class: "pill " + (nout ? "good" : "neutral"), title: "outputs chosen (it writes)" }, `out ${nout}/${dev.outputs.length}`) : null));
    const parts = [head];
    if (open) {
      const body = [];
      const entry = fbEntry(ch, "inputs", dev.id) || fbEntry(ch, "outputs", dev.id);
      if (dev.doc) body.push(h("div", { class: "hint fb-doc" }, dev.doc));
      if (entry) body.push(h("div", { class: "fb-alias" }, h("span", { class: "hint", title: "the device's name on this channel (its STRUCT member on the PLC); the simulation's stays " + dev.id }, "name on the channel"),
        h("input", { class: "text", type: "text", value: entry.dev, spellcheck: "false", onchange: (e) => { const v = e.target.value.trim().replace(/[^A-Za-z0-9_]/g, "_") || dev.id; for (const s of ["inputs", "outputs"]) { const d = fbEntry(ch, s, dev.id); if (d) d.dev = v; } fbChanged(); } })));
      for (const side of ["inputs", "outputs"]) {
        if (!dev[side].length) continue;
        body.push(h("div", { class: "fb-grp" }, side === "inputs" ? "inputs · it reads" : "outputs · it writes",
          h("button", { class: "btn small", onclick: () => { for (const s of dev[side]) if (!(side === "outputs" && taken[`${dev.id}/${s[1]}`])) fbToggle(side, dev, s, true); fbChanged(); } }, "all"),
          h("button", { class: "btn small", onclick: () => { for (const s of dev[side]) fbToggle(side, dev, s, false); fbChanged(); } }, "none")));
        for (const s of dev[side]) {
          const f = fbField(ch, side, dev.id, s[1]), other = side === "outputs" ? taken[`${dev.id}/${s[1]}`] : null;
          const label = `${s[1]}${s[2] ? `[${s[2]}]` : ""}`;
          body.push(h("div", { class: "fb-sig" + (other && !f ? " taken" : ""), title: other ? `channel ${other} writes it: an output has one writer` : `the simulation's ${dev.id}/${label}, ${s[0]}${s[3] ? ": " + s[3] : ""}` },
            h("input", { type: "checkbox", checked: !!f, disabled: !!other && !f, onchange: (e) => { fbToggle(side, dev, s, e.target.checked); fbChanged(); } }),
            h("span", { class: "nm" }, label, other && !f ? h("span", { class: "hint" }, ` · ${other}`) : null),
            f ? h("select", { title: "its type on the channel (the value is converted: a REAL into a WORD is rounded)", onchange: (e) => { f.type = e.target.value; fbChanged(); } },
              ...FBUS.data.types.map((t) => h("option", { value: t, selected: t === f.type }, t))) : h("span", { class: "hint" }, s[0]),
            f ? h("input", { class: "text", type: "text", value: f.name, spellcheck: "false", title: "its name on the channel", onchange: (e) => { f.name = e.target.value.trim().replace(/[^A-Za-z0-9_]/g, "_") || s[1]; fbChanged(); } }) : h("span", { class: "hint fb-what" }, s[3] || "")));
        }
      }
      parts.push(h("div", { class: "fb-dev-body" }, ...body));
    }
    rows.push(h("div", { class: "fb-dev" }, ...parts));
  }
  box.replaceChildren(...(rows.length ? rows : [h("div", { class: "hint" }, "No equipment matches.")]));
}
function fbDownload(name, text, type = "text/plain") {
  const a = h("a", { href: URL.createObjectURL(new Blob([text], { type })), download: name });
  document.body.appendChild(a); a.click(); a.remove();
}
async function fbReport() {
  const w = window.open("", "_blank");   // opened now (a click), filled when the page comes
  const r = await fbPreview(true);
  if (!r.ok || !r.html) { if (w) w.close(); toast("error", (r && r.error) || "no report"); return; }
  const url = URL.createObjectURL(new Blob([r.html], { type: "text/html" }));
  if (w) w.location = url; else fbDownload(FBUS.file.replace(/\.\w+$/, "") + ".html", r.html, "text/html");
}
async function fbSave() {
  const p = FBUS.preview || {};
  if (p.error) { toast("error", p.error); return; }
  if ((p.issues || []).some((i) => i[0] === "error")) { toast("error", "Fix the errors first (Check, below)"); return; }
  if (st().project.dirty && !confirm("When the fieldbus controllers change, the project is saved too, with its other unsaved changes. Continue?")) return;
  const r = await api("/api/fieldbus", { op: "save", model: FBUS.model, file: FBUS.file });
  if (!r.ok) return;
  FBUS.dirty = false; FBUS.data.exists = true;
  toast("info", `Saved ${FBUS.file}` + (r.wired ? " and the project's controllers" : "") + (r.restarted.length ? `; restarted ${r.restarted.length} fieldbus program${r.restarted.length > 1 ? "s" : ""}` : "") +
    (r.missing.length ? `. Missing program: ${r.missing.join(", ")}` : ""));
  renderFieldbus();
}
// the code of the PLC on the selected channel (one channel a file), from the generator chosen under "PLC code"
function fbGenRequest(save) {
  const g = FBUS.data.generators.find((x) => x.id === FBUS.gen), ch = fbCh();
  const opts = FBUS.opts[FBUS.gen] || {};
  const filename = (opts.__file || "").trim() || `${ch.name}${g.suffix}`;
  return { op: "generate", model: FBUS.model, file: FBUS.file, generator: FBUS.gen, channel: ch.name, options: opts, filename, save };
}
async function fbGenerate(save) {
  if (!fbCh()) return;
  const r = await api("/api/fieldbus", fbGenRequest(save));
  if (!r.ok) return;
  if (save) toast("info", `Wrote ${r.path}`); else fbDownload(r.filename, r.text);
}
async function fbCode() {   // the previewer: quietly, as the model changes (an error shows in its place)
  if (!FBUS.showCode || !fbCh()) return;
  let r = null;
  try { r = await (await fetch("/api/fieldbus", { method: "POST", headers: { "Content-Type": "application/json" }, body: JSON.stringify(fbGenRequest(false)) })).json(); } catch { r = null; }
  FBUS.code = r ? (r.ok ? { text: r.text, filename: r.filename } : { error: r.error }) : { error: "no answer" };
  const box = $("#fb-code");
  if (box) box.replaceChildren(...fbCodeView());
}
function fbCodeView() {
  const c = FBUS.code;
  if (!c) return [h("div", { class: "hint" }, "…")];
  if (c.error) return [h("div", { class: "alert error" }, c.error)];
  const copy = h("button", { class: "btn small", title: "copy the code to the clipboard", onclick: async () => {
    const ok = await copyText(FBUS.code && FBUS.code.text || "");
    copy.textContent = ok ? "✓ Copied" : "Copy failed";
    copy.classList.toggle("on", ok);
    clearTimeout(copy._t); copy._t = setTimeout(() => { copy.textContent = "⧉ Copy"; copy.classList.remove("on"); }, 1500);
  } }, "⧉ Copy");
  return [h("div", { class: "fb-code-head" }, h("span", { class: "hint" }, `${c.filename} · ${c.text.split("\n").length} lines`), copy),
    h("pre", { class: "fb-file fb-code mono" }, c.text)];
}
async function copyText(text) {   // the clipboard API needs a secure page (localhost, https); else the old way
  try { if (window.isSecureContext && navigator.clipboard) { await navigator.clipboard.writeText(text); return true; } } catch { /* the fallback */ }
  const ta = h("textarea", { style: "position:fixed;left:-9999px;top:0;opacity:0", readonly: "" });
  ta.value = text; document.body.append(ta); ta.select();
  let ok = false;
  try { ok = document.execCommand("copy"); } catch { ok = false; }
  ta.remove();
  return ok;
}
function renderFieldbusOut() {
  const box = $("#fb-out");
  if (!box || !FBUS.data || S.tab !== "fieldbus") return;
  const p = FBUS.preview || {}, issues = (p.issues || []).filter((i) => i[0] !== "info"), errs = issues.filter((i) => i[0] === "error").length;
  const g = FBUS.data.generators.find((x) => x.id === FBUS.gen) || FBUS.data.generators[0];
  const opts = FBUS.opts[g.id] = FBUS.opts[g.id] || {};
  const optInputs = Object.entries(g.options).map(([k, o]) => [h("label", {}, o.label), h("input", { class: "text", type: "text", value: opts[k] ?? o.default, placeholder: k === "namespace" && fbCh() ? `Fieldbus.${fbCh().name}` : "", onchange: (e) => { opts[k] = e.target.value.trim(); fbCode(); } })]).flat();
  const chName = fbCh() ? fbCh().name : "";
  box.replaceChildren(
    h("div", { class: "card-title" }, "Check, save, generate"),
    p.error ? h("div", { class: "alert error" }, p.error)
      : h("div", { class: "alert " + (errs ? "error" : issues.length ? "warning" : "ok") }, errs ? `${errs} error${errs > 1 ? "s" : ""}: they must go before saving` : issues.length ? `${issues.length} warning${issues.length > 1 ? "s" : ""}` : "Every signal maps."),
    issues.length ? h("ul", { class: "fb-issues" }, ...issues.slice(0, 12).map(([lvl, w, t]) => h("li", { class: lvl }, h("b", {}, w), ": ", t))) : null,
    p.held ? h("div", { class: "hint" }, `${Object.keys(p.held).length} devices have outputs no channel writes: the gateway holds them as the line has them.`) : null,
    h("div", { class: "fb-row" },
      h("button", { class: "btn small", title: "the bit map of each image, every variable's address and type, the findings: in a new tab", onclick: fbReport }, "Open I/O map"),
      h("button", { class: "btn small", onclick: () => { FBUS.showFile = !FBUS.showFile; renderFieldbusOut(); } }, FBUS.showFile ? "Hide file" : `Show ${FBUS.file}`),
      h("span", { style: "flex:1" }),
      h("button", { class: "btn small primary", disabled: !FBUS.data.saved || !!p.error || errs > 0, title: `write ${FBUS.file}, wire the gateway and a plc_mock per channel with a program, save the project, restart them`, onclick: fbSave }, FBUS.data.wired ? "Save and restart" : "Save and wire")),
    FBUS.showFile && p.text ? h("pre", { class: "fb-file mono" }, p.text) : null,
    h("div", { class: "fb-grp", style: "margin-top:10px" }, chName ? `PLC code · channel ${chName}` : "PLC code"),
    h("div", { class: "form" },
      h("label", { title: "the code is for the PLC (or device) on one channel: the one selected above" }, "channel"), h("span", { class: "fb-genchan" }, chName || "—"),
      h("label", {}, "generator"), h("select", { onchange: (e) => { FBUS.gen = e.target.value; FBUS.code = null; renderFieldbusOut(); fbCode(); } }, ...FBUS.data.generators.map((x) => h("option", { value: x.id, selected: x.id === g.id }, x.label))),
      ...optInputs,
      h("label", {}, "file"), h("input", { class: "text", type: "text", value: opts.__file || "", placeholder: `${chName}${g.suffix}`, spellcheck: "false", onchange: (e) => { opts.__file = e.target.value.trim(); fbCode(); } })),
    h("div", { class: "hint", style: "margin:4px 0" }, g.description),
    h("div", { class: "fb-row" },
      h("button", { class: "btn small" + (FBUS.showCode ? " active" : ""), disabled: !chName, title: "show the code here; it follows your changes", onclick: () => { FBUS.showCode = !FBUS.showCode; renderFieldbusOut(); fbCode(); } }, FBUS.showCode ? "Hide preview" : "Preview"),
      h("button", { class: "btn small", disabled: !chName, onclick: () => fbGenerate(false) }, "Download"),
      h("button", { class: "btn small", disabled: !FBUS.data.saved || !chName, title: "write it into the project's folder", onclick: () => fbGenerate(true) }, "Save to project")),
    FBUS.showCode ? h("div", { id: "fb-code" }, ...fbCodeView()) : null);
}

function controllerMenu(ctrls, setAll) {   // the "Add controller" panel: grouped like the IK solver menu
  const avail = S.ctrlAvail;
  if (!avail) return h("div", { class: "ctrl-menu" }, h("div", { class: "hint" }, "Looking for controllers…"));
  const used = new Set(ctrls.map((c) => c.use));
  const groups = CTRL_KINDS.map(([kind, label]) => {
    const items = avail.controllers.filter((c) => c.kind === kind && !(c.kind === "builtin" && c.error));   // the joint hold only with a robot
    if (!items.length) return null;
    return h("div", { class: "ctrl-group" }, h("div", { class: "el-group" }, `${label} · ${items.length}`),
      ...items.map((c) => {
        const inUse = used.has(c.use), blocked = c.error && c.kind !== "project" ? c.error : c.error;
        return h("div", { class: "ctrl-item" + (inUse || blocked ? " dim" : "") },
          h("div", { class: "ctrl-item-main" }, h("b", {}, c.name), h("div", { class: "hint" }, c.description || c.use),
            c.file && c.kind !== "builtin" ? h("div", { class: "hint mono" }, c.use) : null),
          h("div", { class: "ctrl-item-actions" },
            inUse ? h("span", { class: "pill neutral" }, "added") : blocked ? h("span", { class: "pill mid", title: blocked }, c.kind === "builtin" ? "needs a robot" : "not usable") :
              h("button", { class: "btn small primary", title: "run it in this project", onclick: () => { S.ctrlSel = c.use; setAll([...ctrls, { use: c.use }]); } }, "Add"),
            (c.kind === "example" || c.kind === "workspace") && !blocked ? h("button", { class: "btn small", title: "copy the file into the project folder (to change it) and add the copy",
              onclick: () => copyController(c.use) }, "Copy to project") : null));
      }));
  });
  return h("div", { class: "ctrl-menu" }, ...groups,
    h("div", { class: "form-actions" }, h("span", { class: "hint", style: "align-self:center" }, "Your own: a Python file with step(io) in the project folder, or in the workspace's controllers/ to share it"),
      h("span", { style: "flex:1" }),
      h("button", { class: "btn small", title: "look for controller files again", onclick: () => { S.ctrlKey = null; S.ctrlAvail = null; renderController(); } }, "↻ Rescan"),
      h("button", { class: "btn small primary", title: "a new controller file from the template, in the project folder", onclick: () => copyController(null) }, "New from template")));
}
async function copyController(source) {
  const r = await api("/api/new_controller", source ? { source } : {});
  if (r.ok) { S.ctrlKey = null; S.ctrlSel = r.path.split("/").pop(); S.ctrlAdding = false; toast("info", `Wrote ${r.path}: edit it, save, then Reload`); }
}
function controllerDetails(c, k, ctrls, info, setAll) {
  const [label, cls, why] = ctrlStatus(c, info);
  const move = (dk) => { const list = [...ctrls]; const [x] = list.splice(k, 1); list.splice(k + dk, 0, x); setAll(list); };
  const builtin = info.kind === "builtin" || c.use === "joint_hold";
  const live = builtin ? null : ctrlLive(c.use, info);
  const rows = [["status", h("span", {}, h("span", { class: `pill ${cls}` }, label), " ", h("span", { class: "hint" }, why))],
    ["source", builtin ? "built into the studio" : h("span", { class: "mono" }, info.file || c.use)],
    ["order", `${k + 1} of ${ctrls.length} (each frame, after the sensors are read)`]];
  if (live) rows.push(["scans", h("span", { id: "ctrl-scans" }, String(live.steps || 0))]);
  const out = [h("div", { class: "d-head" }, h("span", { class: "d-kind" }, builtin ? "built in" : ctrlKindLabel(info.kind || "project")), h("span", { class: "d-title" }, info.name || c.use)),
    info.doc ? h("div", { class: "ctrl-doc" }, ...info.doc.split(/\n\s*\n/).map((para) => h("p", {}, para.replace(/\s*\n\s*/g, " ")))) : null, kv(rows)];
  if (builtin) {
    const prm = { ...(info.params || { kp: 300, kd: 8 }), ...c.params };
    const robots = (st().elements || []).filter((e) => e.type === "robot");
    out.push(h("div", { class: "h" }, "Settings"), h("div", { class: "form" },
      ...Object.entries(prm).flatMap(([pk, pv]) => [h("label", { title: pk === "kp" ? "stiffness: torque per radian of error" : "damping: torque per rad/s" }, pk === "kp" ? "kp N·m/rad" : "kd N·m·s/rad"),
        numInput(pv, (v) => setAll(ctrls.map((x, j) => (j === k ? { ...x, params: { ...x.params, [pk]: v } } : x))), { step: pk === "kp" ? 10 : 1, min: 0 })]),
      h("label", {}, "robots"), h("span", { class: "hint" }, robots.length ? robots.map((r) => `${r.id} (${r.njoint} joints)`).join(", ") : "none in the scene")),
      h("div", { class: "hint" }, "Changing these, or switching it on or off, does not restart the simulation."));
  }
  if (innerPending(c.use)) out.push(h("div", { class: "alert warning" },
    h("div", {}, `This project wants to run ${innerPending(c.use).file} in the simulation (Python, on this machine). Allow it only if you trust the project; you are asked once for it.`),
    h("div", { class: "form-actions" }, h("button", { class: "btn small primary", onclick: () => extAct(c.use, "approve") }, "Allow and build"))));
  if (live && live.error) out.push(h("div", { class: "h" }, "Error"), h("pre", { class: "log err" }, live.error));
  if (info.error && !builtin) out.push(h("div", { class: "alert warning" }, info.error));
  if (!builtin) out.push(h("div", { id: "ctrl-log" }, controllerLog(c.use, live)));
  out.push(h("div", { class: "form-actions" },
    h("button", { class: "btn small", onclick: () => setAll(ctrls.map((x, j) => (j === k ? { ...x, enabled: !x.enabled } : x))) }, c.enabled ? "Switch off" : "Switch on"),
    h("button", { class: "btn small", disabled: k === 0, title: "run it earlier", onclick: () => move(-1) }, "▲ Earlier"),
    h("button", { class: "btn small", disabled: k === ctrls.length - 1, title: "run it later", onclick: () => move(1) }, "▼ Later"),
    c.use === "joint_hold" ? h("button", { class: "btn small", title: "every robot's joints back to the initial pose (and the physics to time 0)", onclick: () => api("/api/reset", {}) }, "⟲ Reset joints") : null,
    !builtin && info.kind !== "project" ? h("button", { class: "btn small", title: "copy the file into the project folder to change it; the copy replaces it here", onclick: () => copyController(c.use) }, "Copy to project") : null,
    h("span", { style: "flex:1" }),
    h("button", { class: "btn small danger", title: "remove it from the project (the file stays)", onclick: async () => {
      if (!(await confirmBox({ title: `Remove the controller ${c.use}?`, text: "It leaves the project's list (its file stays).", ok: "Remove", danger: true }))) return;
      S.ctrlSel = null; setAll(ctrls.filter((_, j) => j !== k)); } }, "Remove")));
  return out;
}
// a controller's own log: io.log / io.debug / io.info / io.warn / io.error, its errors; filtered by level (that level
// and above), cleared in the worker, following the latest lines unless switched off
const LOG_LEVELS = ["debug", "info", "warn", "error"];
S.logLevel = {}; S.logFollow = true;
// a log's lines: only the new ones appended (and the ones that fell out of its window removed) while it is open, not
// all of them again 10 times a second; anything else (another level, cleared) draws them anew
const logKey = (e) => `${e.t}|${e.level}|${e.text}`;
const logLine = (e) => h("div", { class: `log-line ${e.level}` }, h("span", { class: "log-t" }, e.t.toFixed(2)), h("span", { class: "log-l" }, e.level), h("span", { class: "log-x" }, e.text));
function fillLog(view, shown, total) {   // how many lines it added
  const keys = shown.map(logKey), had = view._keys;
  if (had && had.length && keys.length && view.childElementCount === had.length) {
    const i = keys.lastIndexOf(had[had.length - 1]), drop = had.length - (i + 1);
    if (i >= 0 && drop >= 0 && keys.slice(0, i + 1).every((k, j) => k === had[drop + j])) {
      for (let j = 0; j < drop; j++) view.firstElementChild.remove();
      const add = shown.slice(i + 1);
      for (const e of add) view.appendChild(logLine(e));
      view._keys = keys;
      return add.length;
    }
  }
  view.replaceChildren(...(shown.length ? shown.map(logLine)
    : [h("div", { class: "hint", style: "padding:6px" }, total ? "nothing at this level" : "nothing logged yet (io.log, io.warn, io.error …)")]));
  view._keys = shown.length ? keys : null;
  return shown.length;
}
function updateLog(box, use, live, onClear) {   // an open log: its lines patched, its bar redrawn
  const view = box.querySelector(".log-view");
  if (view && live && controllerLog(use, live, onClear, view) === null) return;
  box.replaceChildren(controllerLog(use, live, onClear));
}
function controllerLog(use, live, onClear, view) {
  const head = h("div", { class: "h log-head" }, "Log");
  if (!live) return h("div", {}, head, h("div", { class: "hint" }, doc().simulator === "mujoco" ? "Its lines show here once it runs." : "It runs in MuJoCo: its lines show here then."));
  const entries = live.log || [];
  const lvl = S.logLevel[use] || "debug", min = LOG_LEVELS.indexOf(lvl);
  const n = (l) => entries.filter((e) => e.level === l).length;
  const shown = entries.filter((e) => LOG_LEVELS.indexOf(e.level) >= min);
  const bar = h("div", { class: "log-bar" },
    h("span", { class: "seg small" }, ...LOG_LEVELS.map((l) => h("button", { class: l === lvl ? "active" : "", title: `${l} and above`,
      onclick: () => { S.logLevel[use] = l; if (use.startsWith("ext:")) renderExternal(); else renderController(); } }, `${l === "debug" ? "all" : l === "warn" ? "warn+" : l === "error" ? "errors" : "info+"}`,
      n(l) && l !== "debug" && l !== "info" ? h("span", { class: `count ${l === "error" ? "err" : "warn"}`, style: "margin-left:4px" }, n(l)) : null))),
    h("span", { class: "hint" }, `${shown.length} of ${entries.length}`),
    h("span", { style: "flex:1" }),
    h("label", { class: "chk", title: "keep the newest line in view" }, h("input", { type: "checkbox", checked: S.logFollow, onchange: (ev) => { S.logFollow = ev.target.checked; } }), " follow"),
    h("button", { class: "btn small", title: "empty its log (in the simulation too)", disabled: !entries.length,
      onclick: onClear || (async () => { const r = await api("/api/command", { clear_log: live.file }); if (r.ok) { st().flow = r.flow; renderController(); } }) }, "Clear"));
  const fresh = !view, box = view || h("div", { class: "log-view" });
  const added = fillLog(box, shown, entries.length);
  if (S.logFollow && (added || fresh)) requestAnimationFrame(() => { box.scrollTop = box.scrollHeight; });
  if (!fresh) {   // patched in place (its scroll position kept): only the bar anew
    const old = box.parentNode && box.parentNode.querySelector(".log-bar");
    if (old) old.replaceWith(bar);
    return null;
  }
  return h("div", {}, head, bar, box);
}
async function loadControllers() {
  S.ctrlLoading = true;
  try { const r = await api("/api/controllers", {}); if (r.ok) S.ctrlAvail = r; } finally { S.ctrlLoading = false; }
  renderController();
}

// ---------- the Layout tab: modes, sketch (CAD-like), place, snaps, views ----------
const LINEAR_KINDS = new Set(["belt", "roller", "diverter", "wheel_sorter", "stairs", "ramp", "wall"]);
const CURVED_KINDS = new Set(["curved_belt", "curved_roller", "curved_wall"]);
const CONVEYOR_KINDS = new Set(["belt", "roller", "diverter", "wheel_sorter"]);
const PLACEABLE = ["belt", "roller", "curved_belt", "curved_roller", "polygon_belt", "diverter", "wheel_sorter", "elevator",
  "source", "pallet", "chute", "ir_sensor", "laser_banner", "control_panel", "box", "cylinder", "sphere", "capsule", "wall", "curved_wall", "stairs", "ramp"];
S.placeFrom = "clicks";
const SNAP_NAMES = [["endpoint", "endpoints"], ["midpoint", "midpoints"], ["center", "centres"], ["intersection", "intersections"], ["nearest", "on a line"],
  ["align", "align (tracking)"], ["polar", "polar 15°"], ["grid", "grid"]];
const SNAP_HELP = { align: "x or y lined up with a point of the layout, the sketch, the equipment or the last point: an orange guide line shows it",
  polar: "from the last point at a multiple of 15° (the length on the grid)", nearest: "the nearest point on a line of the drawing or the sketch",
  grid: "the grid's points (the size after it)" };
S.layoutMode = "view";
S.snaps = new Set(SNAP_NAMES.map(([k]) => k));
S.grid = 0.05;

async function toolApi(body) {
  const r = await api("/api/tool", body);
  if (r.ok) { st().tool = r.tool; renderToolStatus(); }
  return r;
}
async function placeTool(kind) {
  S.placeKind = kind;
  const fromSketch = S.placeFrom === "sketch";
  const mode = kind === "polygon_belt" ? (fromSketch ? "shape" : "polygon") : CURVED_KINDS.has(kind) ? (fromSketch ? "along" : "curve")
    : LINEAR_KINDS.has(kind) ? (fromSketch && (CONVEYOR_KINDS.has(kind) || kind === "wall") ? "along" : "conveyor") : "place";
  await toolApi({ mode, kind, yaw: Number($("#place-yaw").value) || 0, reverse: $("#place-reverse").checked, snaps: [...S.snaps], grid: S.grid });
}
async function sketchTool(t) { S.sketchTool = t; await toolApi({ mode: t, yaw: t === "rect" ? Number($("#rect-angle").value) || 0 : 0, snaps: [...S.snaps], grid: S.grid }); }
async function moveByClick(eid) { applyLock(); await toolApi({ mode: "move", target: { element: eid }, snaps: [...S.snaps], grid: S.grid }); renderLayoutTab(); }
async function pickPoint(target) { await toolApi({ mode: "pick", target, snaps: [...S.snaps], grid: S.grid }); }
async function stopTool() { await api("/api/tool", {}); st().tool = null; renderToolStatus(); }
// lock: no rotating in the 3D view (left-button drags are swallowed before the camera controls see them; clicks,
// right-button panning and the wheel still work). The view is this page's own origin (/viser/), so it can be reached.
function applyLock() {
  const w = $("#viser").contentWindow;
  if (w && !w.__studioLock) {
    w.__studioLock = true;
    const swallow = (e) => { if (S.viewLock && (e.buttons & 1)) e.stopImmediatePropagation(); };
    w.addEventListener("pointermove", swallow, true);
    w.addEventListener("mousemove", swallow, true);
    w.addEventListener("pointermove", (e) => hoverAt(w, e), { passive: true });
    w.addEventListener("pointerdown", (e) => {   // where this panel saw the press: the server pairs it with viser's click
      const q = canvasUV(w, e);
      if (q && e.button === 0) fetch("/api/hover", { method: "POST", headers: { "Content-Type": "application/json" }, body: JSON.stringify({ ...q, down: true }) });
    }, true);
    w.document.addEventListener("pointerleave", () => {   // off the 3D view: the mark goes
      S.hoverNext = null; S.hoverOut = true; $("#tool-hover").textContent = "";
      if (st() && st().tool) fetch("/api/hover", { method: "POST", headers: { "Content-Type": "application/json" }, body: '{"clear": true}' });
    });
    w.addEventListener("keydown", toolKeys, true);   // after a click in the 3D view the keys go there
    w.addEventListener("keydown", editKeys, true);
  }
  $("#lay-lock").checked = !!S.viewLock;
}
// ---- asking first: a small dialog in the panel (Enter: yes, Esc: no) ----
function confirmBox({ title, text, ok = "OK", danger = false }) {
  return new Promise((resolve) => {
    const done = (v) => { back.remove(); document.removeEventListener("keydown", key, true); resolve(v); };
    const key = (ev) => { if (ev.key === "Escape") { ev.preventDefault(); ev.stopPropagation(); done(false); } else if (ev.key === "Enter") { ev.preventDefault(); ev.stopPropagation(); done(true); } };
    const back = h("div", { class: "modal-back", onclick: (ev) => { if (ev.target === back) done(false); } },
      h("div", { class: "modal", role: "dialog" }, h("div", { class: "modal-title" }, title), text ? h("div", { class: "modal-text" }, text) : null,
        h("div", { class: "modal-actions" }, h("button", { class: "btn small", onclick: () => done(false) }, "Cancel"),
          h("button", { class: "btn small " + (danger ? "danger-solid" : "primary"), onclick: () => done(true) }, ok))));
    document.body.append(back);
    document.addEventListener("keydown", key, true);
    back.querySelector(".modal-actions button:last-child").focus();
  });
}
async function removeElement(eid) {
  const d = docEl(eid);
  if (!d) return;
  const what = d.type === "layout" ? (d.file ? `the drawing ${eid}` : `the sketch ${eid} (${d.lines.length} lines, ${(d.arcs || []).length} arcs)`) : `${eid} (${kindOf(eid).replace(/_/g, " ")})`;
  if (!(await confirmBox({ title: `Remove ${what}?`, text: "Undo (Ctrl+Z) brings it back.", ok: "Remove", danger: true }))) return;
  if (S.editId === eid) S.editId = null;
  await edit({ action: "remove", id: eid });
}
// ---- copy and paste an element: Ctrl+C the selected one; Ctrl+V (or Duplicate…) places copies where you click ----
function selectedElement() {
  const sel = st() && st().selection;
  if (!sel) return S.tab === "designer" ? editTarget() : null;
  return sel.kind === "link" ? (body(sel.body) || {}).element : sel.element;
}
async function startPaste(eid) {
  if (!eid || !docEl(eid) || !docEl(eid).pose) { toast("info", "Select a robot or a piece of equipment first"); return; }
  S.clip = eid;
  if (S.tab !== "designer") switchTab("designer");
  S.viewLock = true; applyLock();
  const r = await toolApi({ mode: "paste", target: { element: eid }, snaps: [...S.snaps], grid: S.grid });
  if (r.ok) { renderLayoutTab(); toast("info", `Click where the copy of ${eid} goes · R turns it · Enter creates · Esc stops`); }
}
async function deleteSelected() {   // the Delete key: the selected sketch line or arc (Sketch mode), else the element
  const ss = sketchSel();
  if (S.tab === "designer" && S.layoutMode === "sketch" && ss) {
    const sk = docEl(ss.sketch);
    if (!sk) return;
    if (!(await confirmBox({ title: `Delete ${ss.kind} ${ss.index} of ${sk.id}?`, text: "Undo (Ctrl+Z) brings it back.", ok: "Delete", danger: true }))) return;
    const lines = sk.lines.filter((_, j) => ss.kind !== "line" || j !== ss.index), arcs = (sk.arcs || []).filter((_, j) => ss.kind !== "arc" || j !== ss.index);
    await update(sk.id, { lines, arcs }); selectEntity(null);
    return;
  }
  const eid = selectedElement();
  if (eid && docEl(eid) && docEl(eid).type !== "ground") removeElement(eid);
}
// undo / redo (the project's edit stack: sketch lines, placed equipment, moves) and save, from the panel or the 3D view
async function undoRedo(redo) {
  const p = st() && st().project;
  if (!p || !(redo ? p.redo : p.undo)) { toast("info", redo ? "Nothing to redo" : "Nothing to undo"); return; }
  if (st().tool && st().tool.pending) await api("/api/tool", { cancel: true });   // a preview is not an edit: drop it first
  await api(redo ? "/api/redo" : "/api/undo", {});
}
function editKeys(e) {
  const tag = (e.target && e.target.tagName) || "";
  if (document.querySelector(".modal-back")) return;   // a dialog is open: its own keys
  if ((e.key === "Delete" || e.key === "Del") && !e.ctrlKey && !e.metaKey && !["INPUT", "SELECT", "TEXTAREA"].includes(tag)
      && !["INPUT", "SELECT", "TEXTAREA"].includes(document.activeElement.tagName) && !(st() && st().tool && st().tool.pending)) {
    e.preventDefault(); deleteSelected(); return;
  }
  if (!(e.ctrlKey || e.metaKey) || ["INPUT", "SELECT", "TEXTAREA"].includes(tag) || ["INPUT", "SELECT", "TEXTAREA"].includes(document.activeElement.tagName)) return;
  const k = e.key.toLowerCase();
  if (k === "c" && !e.shiftKey) {
    const sel = (e.view && e.view.getSelection && String(e.view.getSelection())) || "";
    if (sel) return;   // copying text in the panel
    const eid = selectedElement();
    if (eid && docEl(eid) && docEl(eid).pose) { e.preventDefault(); S.clip = eid; toast("info", `Copied ${eid}: Ctrl+V places a copy where you click`); }
    return;
  }
  if (k === "v") { e.preventDefault(); if (S.clip && docEl(S.clip)) startPaste(S.clip); else toast("info", "Nothing copied: select an element, Ctrl+C"); return; }
  if (k === "z") { e.preventDefault(); e.stopPropagation(); undoRedo(e.shiftKey); }
  else if (k === "y") { e.preventDefault(); e.stopPropagation(); undoRedo(true); }
  else if (k === "s") { e.preventDefault(); $("#btn-save").click(); }
}
// keys while sketching or placing (the panel or the 3D view focused): Esc drops the piece in progress, a second Esc
// leaves Sketch or Place (or stops a one-off tool); Enter finishes (ends a line chain, closes a polygon belt); C closes
// a line chain back to its start (a triangle, any outline)
function toolKeys(ev) {
  if (!st() || document.querySelector(".modal-back")) return;
  const active = st().tool || (S.tab === "designer" && S.layoutMode !== "view");
  if (!active || ev.ctrlKey || ev.metaKey || ev.altKey) return;
  const tag = (ev.target && ev.target.tagName) || "";
  if (ev.key === "Escape") { ev.preventDefault(); escTool(); return; }
  if (["INPUT", "TEXTAREA", "SELECT"].includes(tag) || !st().tool) return;
  if (ev.key === "Enter") { ev.preventDefault(); toolApi({ finish: true }); }
  else if ((ev.key === "r" || ev.key === "R") && st().tool.pending) { ev.preventDefault(); toolApi({ reverse: !st().tool.reverse }); }
  else if (ev.key === "c" || ev.key === "C") { ev.preventDefault(); toolApi({ finish: true, close: true }); }
}
async function escTool() {
  const t = st().tool;
  if (t && ((t.points && t.points.length) || t.chain)) {
    const r = await api("/api/tool", { cancel: true });
    if (r.ok && r.cancelled) { st().tool = r.tool; renderToolStatus(); return; }
  }
  if (S.layoutMode !== "view") { S.placeKind = null; await setLayoutMode("view"); toast("info", "Left the edit mode (View)"); }
  else if (t) { await stopTool(); renderLayoutTab(); }
}
// CAD's live snap: while a tool is on, where the pointer would land (snapped, with its guide lines) is drawn in the
// 3D view as it moves. One request at a time; the latest position wins.
function canvasUV(w, e) {   // the pointer over viser's canvas: 0..1 across and down, as viser measures it (pixel centres)
  const canvas = [...w.document.querySelectorAll("canvas")].sort((a, b) => b.clientWidth * b.clientHeight - a.clientWidth * a.clientHeight)[0];
  if (!canvas) return null;
  const r = canvas.getBoundingClientRect();
  const u = (e.clientX - r.left + 0.5) / r.width, v = (e.clientY - r.top + 0.5) / r.height;
  if (u < 0 || u > 1 || v < 0 || v > 1) return null;
  return { u, v, size: [r.width, r.height, w.devicePixelRatio || 1] };
}
function hoverAt(w, e) {
  if (!st() || !st().tool || (e.buttons & 1)) return;
  const q0 = canvasUV(w, e);
  if (!q0) return;
  S.hoverOut = false;
  S.hoverNext = q0;   // which browser's camera: this one's (its canvas size)
  if (S.hoverBusy) return;
  const go = async () => {
    const q = S.hoverNext; S.hoverNext = null;
    if (!q) {   // done; if the pointer left meanwhile, the last answer drew a mark: take it away
      S.hoverBusy = false;
      if (S.hoverOut) fetch("/api/hover", { method: "POST", headers: { "Content-Type": "application/json" }, body: '{"clear": true}' });
      return;
    }
    S.hoverBusy = true;
    try {
      const r2 = await fetch("/api/hover", { method: "POST", headers: { "Content-Type": "application/json" }, body: JSON.stringify(q) }).then((x) => x.json());
      const hit = r2 && r2.hit, box = $("#tool-hover");
      if (box) box.textContent = hit ? `↳ ${hit.point[0].toFixed(3)}, ${hit.point[1].toFixed(3)} m · ${hit.snap}` : "";
    } catch (_) { /* the next move tries again */ }
    go();
  };
  go();
}
async function setLayoutMode(m) {
  S.layoutMode = m;
  S.viewLock = m !== "view";   // drawing and placing: the view stays put (the lock can be switched off)
  applyLock();
  if (m === "view") { S.placeKind = null; await stopTool(); }
  else if (m === "sketch") await sketchTool(S.sketchTool || "line");
  else { S.placeKind = null; await stopTool(); }
  renderLayoutTab();
}
function renderLayoutTab() {
  const m = S.layoutMode, t = st() && st().tool;
  $$("#lay-mode button").forEach((b) => b.classList.toggle("active", b.dataset.m === m));
  $("#tab-mode").textContent = m === "view" ? "" : m === "sketch" ? "✎" : "▦";
  $("#tab-mode").className = "count " + (m === "view" ? "" : "warn");
  $("#lay-sketch").classList.toggle("hidden", m !== "sketch");
  $("#lay-sketches").classList.toggle("hidden", m !== "sketch");
  $$("#place-from button").forEach((b) => b.classList.toggle("active", b.dataset.f === S.placeFrom));
  $("#lay-place .card-title .hint").textContent = S.placeFrom === "sketch"
    ? "click a line, an arc or an edge of a closed shape in the sketch: a preview shows the conveyor (green, with its direction); Create or Enter adds it"
    : "a conveyor: its start, then its end · a curve: centre, start, end · a polygon belt: its corners · the rest: one click · each shows a preview first: Create (Enter) adds it";
  renderSketchManager();
  $("#lay-place").classList.toggle("hidden", m !== "place");
  $("#lay-snap").classList.toggle("hidden", m === "view" && !t);
  $("#lay-command").classList.toggle("hidden", m === "view" && !t);
  $("#des-elements").classList.toggle("hidden", m === "sketch");
  $("#el-form").classList.toggle("hidden", m === "sketch");
  $$("#lay-sketch-tools button").forEach((b) => b.classList.toggle("on", !!t && t.mode === b.dataset.t));
  $("#lay-place-grid").replaceChildren(...PLACEABLE.map((k) => {
    const a = ADD.find((x) => x[0] === k) || [k, "▣", k];
    return h("button", { class: "add-btn " + (t && t.kind === k ? "on" : ""), title: `place a ${k.replace("_", " ")} by clicking`, onclick: () => placeTool(k) }, h("span", { class: "glyph" }, a[1]), a[2].replace("…", ""));
  }));
  $("#lay-snaps").replaceChildren(...SNAP_NAMES.map(([k, label]) => h("label", { class: "chk", title: SNAP_HELP[k] || "" },
    h("input", { type: "checkbox", checked: S.snaps.has(k), onchange: (ev) => { ev.target.checked ? S.snaps.add(k) : S.snaps.delete(k); toolApi({ snaps: [...S.snaps] }); } }), " ", label)),
    h("span", { class: "hint" }, "grid m"), numInput(S.grid, (v) => { S.grid = v; toolApi({ grid: v }); }, { step: 0.01, min: 0.001 }));
  const sk = doc() && doc().elements.find((e) => e.type === "layout" && !e.file);
  $("#lay-sketch-info").textContent = sk ? `${sk.id}: ${sk.lines.length} lines, ${(sk.arcs || []).length} arcs` : "no sketch yet";
  renderToolStatus();
}
// ---- the sketch manager: sketches and drawings, the active sketch's lines and arcs ----
const isSketch = (e) => e.type === "layout" && !e.file;
function sketchSel() { return (st() && st().sketch && st().sketch.selection) || null; }
S.wallH = 1.0; S.wallT = 0.1;
async function wallsFrom(sketch, items, height) {   // walls on sketch lines and arcs (all of the sketch: items null)
  const r = await api("/api/walls", { sketch, items, height: height || S.wallH, thickness: S.wallT });
  if (r.ok) toast("info", `${r.walls} wall${r.walls === 1 ? "" : "s"} added (one undo step)`);
}
async function selectEntity(sel) { await api("/api/sketch", { select: sel }); st().sketch = { ...(st().sketch || {}), selection: sel }; renderSketchManager(); }
function renderSketchManager() {
  const box = $("#lay-sketch-list");
  if (!box || !doc()) return;
  const els = doc().elements, active = st().sketch && st().sketch.active, sel = sketchSel();
  const rows = els.filter((e) => e.type === "layout").map((e) => {
    const sk = isSketch(e), hidden = (e.hidden_layers || []).includes("SKETCH");
    return h("div", { class: "el-row " + (sk && e.id === active ? "selected" : "") },
      sk ? h("input", { type: "radio", name: "active-sketch", checked: e.id === active, title: "the tools draw into this sketch",
        onchange: () => api("/api/sketch", { activate: e.id }).then(loadState) }) : h("span", { class: "icon" }, "▦"),
      h("span", { class: "name" }, e.id), h("span", { class: "hint" }, sk ? `${e.lines.length} lines · ${(e.arcs || []).length} arcs` : e.file),
      sk ? h("label", { class: "chk", title: "show it" }, h("input", { type: "checkbox", checked: !hidden,
        onchange: (ev) => update(e.id, { hidden_layers: ev.target.checked ? [] : ["SKETCH"] }) }), "shown") : null,
      sk ? null : h("button", { class: "btn small", title: "crop it and place it (the whole drawing shown)", onclick: () => openLayoutSetup(e.id, false) }, "✂ crop / place"),
      h("button", { class: "btn small ghost", title: sk ? "delete this sketch (asks first)" : "remove this drawing (asks first)", onclick: () => removeElement(e.id) }, "✕"));
  });
  box.replaceChildren(...(rows.length ? rows : [h("div", { class: "hint" }, "No sketch or drawing yet: draw with the tools below (a sketch is made), or import a DXF.")]));
  const sk = els.find((e) => e.id === active && isSketch(e)), list = $("#lay-entities");
  if (!sk) { list.replaceChildren(); return; }
  const setItem = (kind, k, vals) => {
    const lines = sk.lines.map((x) => [...x]), arcs = (sk.arcs || []).map((x) => [...x]);
    (kind === "line" ? lines : arcs)[k] = vals;
    update(sk.id, { lines, arcs });
  };
  const remove = (kind, k) => {
    const lines = sk.lines.filter((_, j) => kind !== "line" || j !== k), arcs = (sk.arcs || []).filter((_, j) => kind !== "arc" || j !== k);
    update(sk.id, { lines, arcs }); selectEntity(null);
  };
  const entRow = (kind, k, vals) => {
    const on = sel && sel.sketch === sk.id && sel.kind === kind && sel.index === k;
    const labels = kind === "line" ? ["x0", "y0", "x1", "y1"] : ["cx", "cy", "r", "a0°", "a1°"];
    const info = kind === "line" ? `${Math.hypot(vals[2] - vals[0], vals[3] - vals[1]).toFixed(3)} m` : ((vals[4] - vals[3] + 360) % 360 < 1e-6 ? "circle" : `${((vals[4] - vals[3] + 360) % 360).toFixed(1)}°`);
    return h("div", { class: "ent-row " + (on ? "on" : ""), onclick: () => { if (!on) selectEntity({ sketch: sk.id, kind, index: k }); } },
      h("span", { class: "hint" }, `${kind === "line" ? "╱" : "◠"} ${k}`),
      on ? h("span", { class: "xyz" }, ...labels.flatMap((l, j) => [h("span", { class: "ax" }, l),
        numInput(Number(vals[j]).toFixed(3), (v) => { const nv = [...vals]; nv[j] = v; setItem(kind, k, nv); }, { step: j > 2 ? 5 : 0.05 })]),
        h("span", { class: "picks" }, h("span", { class: "hint" }, "pick in 3D:"), ...(kind === "line" ? [["start", 0], ["end", 1]] : [["centre", "center"], ["start", "start"], ["end", "end"]]).map(([label, which]) => {
          const t = st().tool, busy = t && t.mode === "pick" && t.target && t.target.index === k && t.target.kind === kind && t.target.which === which;
          return h("button", { class: "btn small " + (busy ? "on" : ""), title: `click in the 3D view where its ${label} goes: it snaps to the grid and the layout's points (endpoints, centres, alignment)`,
            onclick: (ev) => { ev.stopPropagation(); pickPoint({ sketch: sk.id, kind, index: k, which }); } }, `⌖ ${label}`);
        })),
        h("button", { class: "btn small ghost", title: "delete it (asks first) · Delete", onclick: async (ev) => { ev.stopPropagation(); if (await confirmBox({ title: `Delete ${kind} ${k} of ${sk.id}?`, text: "Undo (Ctrl+Z) brings it back.", ok: "Delete", danger: true })) remove(kind, k); } }, "✕"))
        : h("span", { class: "mono" }, vals.map((v) => Number(v).toFixed(2)).join(", ")),
      h("span", { class: "hint" }, info));
  };
  const items = [...sk.lines.map((v, k) => entRow("line", k, v)), ...(sk.arcs || []).map((v, k) => entRow("arc", k, v))];
  const selHere = sel && sel.sketch === sk.id;
  const wallBar = h("div", { class: "tool-row wall-bar" }, h("b", {}, "Walls"),
    h("span", { class: "hint" }, "height"), numInput(S.wallH, (v) => { S.wallH = v; }, { step: 0.1, min: 0.05 }),
    h("span", { class: "hint" }, "thick"), numInput(S.wallT, (v) => { S.wallT = v; }, { step: 0.05, min: 0.01 }),
    h("button", { class: "btn small", disabled: !selHere, title: selHere ? `a wall on ${sel.kind} ${sel.index}` : "select a line or arc first (in the list or with Select)",
      onclick: () => wallsFrom(sk.id, [{ kind: sel.kind, index: sel.index }]) }, selHere ? `▌ on ${sel.kind} ${sel.index}` : "▌ on the selection"),
    h("button", { class: "btn small", disabled: !items.length, title: "a wall on every line and arc of this sketch (one undo step)", onclick: () => wallsFrom(sk.id, null) }, `▌ on all ${items.length}`));
  list.replaceChildren(wallBar, h("div", { class: "h" }, `${sk.id}: lines and arcs`, h("span", { class: "hint" }, " click one to select and edit it (or Select in the 3D view) · Focus frames it")),
    h("div", { class: "ent-list" }, ...items.slice(0, 300)),
    items.length > 300 ? h("div", { class: "hint" }, `first 300 of ${items.length}`) : null);
}

const PLACE_STEPS = { conveyor: ["its start", "its end"], curve: ["the centre of the circle", "where it starts (the radius)", "where it ends"],
  polygon: ["its first corner", "the next corner", "the next corner (C or Enter closes it)"], place: ["where it goes"],
  along: ["a line or arc of the sketch"], shape: ["an edge of a closed shape in the sketch"] };
function renderPlaceCallout() {   // what is being placed, how, and the next click: big, so it is hard to miss
  const box = $("#place-callout"), t = st() && st().tool;
  if (!box) return;
  const kind = t && t.kind;
  if (!t || !kind) { box.className = "callout idle"; box.replaceChildren(h("b", {}, "Pick what to place"), h("span", {}, " · then click in the 3D view: you see a preview before anything is added")); return; }
  const label = (ADD.find((a) => a[0] === kind) || [0, "", kind])[2].replace("…", "");
  const steps = PLACE_STEPS[t.mode] || ["where it goes"];
  const n = (t.points || []).length;
  if (t.pending) {
    box.className = "callout pending";
    box.replaceChildren(h("div", {}, h("b", {}, `${label}: preview`), h("span", {}, ` · ${(t.note || "").replace(/^preview: /, "").split(" · ")[0]} · nothing added yet`)),
      h("div", { class: "callout-actions" },
        h("button", { class: "btn small primary", title: "add it (Enter)", onclick: () => toolApi({ finish: true }) }, "✓ Create"),
        h("button", { class: "btn small", title: t.pending.paste ? "turn the copy 90° (R)" : "the other way (R)", onclick: () => toolApi({ reverse: !t.reverse }) }, t.pending.paste ? "⟳ Turn 90°" : "⇄ Reverse"),
        h("button", { class: "btn small ghost", title: "drop it (Esc)", onclick: () => api("/api/tool", { cancel: true }).then((r) => { if (r.ok) { st().tool = r.tool; renderToolStatus(); } }) }, "✕ Cancel")));
    return;
  }
  box.className = "callout active";
  const from = t.mode === "along" || t.mode === "shape" ? "from the sketch" : "by clicks";
  box.replaceChildren(h("b", {}, `${label} ${from}`), h("span", { class: "step" }, steps.length > 1 && !["along", "shape", "place"].includes(t.mode)
    ? ` · step ${Math.min(n + 1, steps.length)} of ${steps.length}: click ${steps[Math.min(n, steps.length - 1)]}` : ` · click ${steps[0]}`));
}
function renderToolStatus() {
  const t = st() && st().tool, box = $("#tool-status");
  if (!box) return;
  renderPlaceCallout();
  const p = st().project || {};
  for (const [id, n] of [["#tool-undo", p.undo], ["#lay-undo", p.undo], ["#tool-redo", p.redo], ["#lay-redo", p.redo]]) { const b = $(id); if (b) b.disabled = !n; }
  $("#tool-stop").disabled = !t;
  $("#tool-finish").classList.toggle("hidden", !(t && (t.mode === "polygon" || t.mode === "line")));
  $("#tool-close").classList.toggle("hidden", !(t && t.mode === "line"));
  document.body.classList.toggle("tool-on", !!t);
  $$("#lay-sketch-tools button").forEach((b) => b.classList.toggle("on", !!t && t.mode === b.dataset.t));
  $$("#lay-place-grid .add-btn").forEach((b, k) => b.classList.toggle("on", !!t && t.kind === PLACEABLE[k]));
  $("#lay-snap").classList.toggle("hidden", S.layoutMode === "view" && !t);
  $("#lay-command").classList.toggle("hidden", S.layoutMode === "view" && !t);
  const pend = t && t.pending, bar = $("#tool-pending");
  bar.classList.toggle("hidden", !pend);
  if (pend) {
    $("#place-reverse").checked = !!t.reverse;
    bar.replaceChildren(h("span", { class: "pending-text" }, h("b", {}, "Preview "), (t.note || "").replace(/^preview: /, "").split(" · ")[0]),
      h("span", { style: "flex:1" }),
      h("button", { class: "btn small primary", title: "add it (Enter, or click the same line again)", onclick: () => toolApi({ finish: true }) }, "✓ Create"),
      h("button", { class: "btn small", title: pend.paste ? "turn the copy 90° (R)" : "the other way along it (R)", onclick: () => toolApi({ reverse: !t.reverse }) }, pend.paste ? "⟳ Turn 90°" : "⇄ Reverse"),
      h("button", { class: "btn small ghost", title: "drop the preview (Esc)", onclick: () => api("/api/tool", { cancel: true }).then((r) => { if (r.ok) { st().tool = r.tool; renderToolStatus(); } }) }, "✕ Cancel"));
  }
  if (!t) { $("#tool-hover").textContent = ""; box.textContent = S.layoutMode === "place" ? "pick what to place" : S.layoutMode === "sketch" ? "pick a tool" : ""; return; }
  const last = t.last ? ` · last: ${t.last.point.map((v) => v.toFixed(3)).join(", ")} m (${t.last.snap})` : "";
  box.replaceChildren(h("b", {}, t.message), last, t.note && !pend ? h("div", {}, t.note) : null);
}

// ---------- layouts (2D CAD drawings) ----------
const layoutOf = (id) => ((st().elements || []).find((x) => x.id === id) || {}).layout || null;
const SKIPPABLE = [["DIMENSION", "dimensions"], ["HATCH", "hatches"], ["LEADER", "leaders"]];

// ---- a drawing's crop and placement: the whole drawing shown, a rectangle dragged (or typed) to keep part of it, and
// where it goes on the floor (the crop's lower-left corner) and its turn; first after an import, any time later ----
const LS = { open: false };
const SVG_NS = "http://www.w3.org/2000/svg";
const svg = (tag, attrs = {}) => { const e = document.createElementNS(SVG_NS, tag); for (const [k, v] of Object.entries(attrs)) e.setAttribute(k, v); return e; };
async function openLayoutSetup(id, first, units) {
  const r = await api("/api/layout_preview", units ? { id, units } : { id });
  if (!r.ok) return;
  const keep = LS.open && LS.id === id;
  Object.assign(LS, { open: true, id, first, data: r, units: r.units_setting,
    crop: keep && !units ? LS.crop : r.crop, pos: keep ? LS.pos : [...r.pose.pos], yaw: keep ? LS.yaw : r.pose.rpy_deg[2],
    pick: keep ? LS.pick : first });
  if (units) LS.crop = null;   // other units: other numbers; start from the whole drawing
  if (!keep || units) { LS.zoom = null; LS.center = null; }
  renderLayoutSetup();
}
function closeLayoutSetup() { LS.open = false; const m = $("#layout-setup"); if (m) m.remove(); }
async function applyLayoutSetup() {
  const id = LS.id, crop = LS.crop ? LS.crop.map((v) => +Number(v).toFixed(4)) : null;
  const r = await update(id, { crop, units: LS.units, pose: { pos: [+LS.pos[0], +LS.pos[1], +LS.pos[2] || 0], rpy_deg: [0, 0, +LS.yaw || 0] } });
  const pick = LS.pick;
  closeLayoutSetup();
  if (r && r.ok !== false && pick) moveByClick(id);   // then where it goes: a click in the 3D view (it snaps)
}
function renderLayoutSetup() {
  const d = LS.data, [bx0, by0, bx1, by1] = d.bounds;
  const W = Math.max(bx1 - bx0, 1e-3), H = Math.max(by1 - by0, 1e-3), m = 0.03 * Math.max(W, H);
  const view = [bx0 - m, -(by1 + m), W + 2 * m, H + 2 * m];   // y up: the drawing is drawn with y negated
  const el = svg("svg", { viewBox: view.join(" "), class: "ls-svg", preserveAspectRatio: "xMidYMid meet" });
  // zoom and pan: the slider (1x .. 40x), the wheel (around the pointer), a right-button or Shift drag pans
  if (!LS.zoom || !LS.center) { LS.zoom = 1; LS.center = [view[0] + view[2] / 2, view[1] + view[3] / 2]; }
  const ZMAX = 40;
  const zoomLabel = h("span", { class: "hint mono", style: "width:44px;text-align:right" });
  const slider = h("input", { type: "range", min: 0, max: Math.log2(ZMAX), step: 0.01, value: Math.log2(LS.zoom), style: "flex:1",
    title: "zoom (also the mouse wheel; drag with the right button or Shift to pan)", oninput: (ev) => { LS.zoom = 2 ** Number(ev.target.value); applyView(); } });
  const applyView = () => {
    LS.zoom = Math.min(Math.max(LS.zoom, 1), ZMAX);
    const w = view[2] / LS.zoom, hh = view[3] / LS.zoom;
    LS.center = [Math.min(Math.max(LS.center[0], view[0] + w / 2), view[0] + view[2] - w / 2),   // stay over the drawing
      Math.min(Math.max(LS.center[1], view[1] + hh / 2), view[1] + view[3] - hh / 2)];
    el.setAttribute("viewBox", `${LS.center[0] - w / 2} ${LS.center[1] - hh / 2} ${w} ${hh}`);
    slider.value = Math.log2(LS.zoom);
    zoomLabel.textContent = `${LS.zoom < 10 ? LS.zoom.toFixed(1) : Math.round(LS.zoom)}×`;
  };
  const zoomTo = (box) => {   // [x0, y0, x1, y1] in the drawing (y up)
    const [x0, x1] = [Math.min(box[0], box[2]), Math.max(box[0], box[2])], [y0, y1] = [Math.min(box[1], box[3]), Math.max(box[1], box[3])];
    LS.center = [(x0 + x1) / 2, -(y0 + y1) / 2];
    LS.zoom = 0.85 * Math.min(view[2] / Math.max(x1 - x0, 1e-6), view[3] / Math.max(y1 - y0, 1e-6));
    applyView();
  };
  const svgPoint = (ev) => { const pt = el.createSVGPoint(); pt.x = ev.clientX; pt.y = ev.clientY; return pt.matrixTransform(el.getScreenCTM().inverse()); };
  el.addEventListener("wheel", (ev) => {
    ev.preventDefault();
    const q = svgPoint(ev), f = Math.exp(-ev.deltaY * 0.0015);
    const z0 = LS.zoom; LS.zoom = Math.min(Math.max(z0 * f, 1), ZMAX);
    const k = z0 / LS.zoom;   // the point under the pointer stays under it
    LS.center = [q.x + (LS.center[0] - q.x) * k, q.y + (LS.center[1] - q.y) * k];
    applyView();
  }, { passive: false });
  el.addEventListener("contextmenu", (ev) => ev.preventDefault());
  const byColor = {};
  d.segments.forEach((q, k) => { const c = d.colors[d.layer[k]] || [90, 90, 90]; const key = c.join(","); (byColor[key] = byColor[key] || []).push(`M${q[0]} ${-q[1]}L${q[2]} ${-q[3]}`); });
  for (const [c, parts] of Object.entries(byColor)) {
    const [r, g, b] = c.split(",").map(Number), dark = r + g + b > 600 ? "90,90,90" : c;   // white layers on white: grey
    el.append(svg("path", { d: parts.join(""), stroke: `rgb(${dark})`, "stroke-width": 1.2, fill: "none", "vector-effect": "non-scaling-stroke" }));
  }
  const shade = svg("path", { fill: "rgba(15,23,42,0.28)", "fill-rule": "evenodd" });
  const rect = svg("rect", { fill: "rgba(37,99,235,0.06)", stroke: "#2563eb", "stroke-width": 2, "stroke-dasharray": "6 4", "vector-effect": "non-scaling-stroke" });
  el.append(shade, rect);
  const draw = () => {
    const c = LS.crop;
    rect.style.display = c ? "" : "none";
    if (!c) { shade.setAttribute("d", ""); }
    else {
      const [x0, x1] = [Math.min(c[0], c[2]), Math.max(c[0], c[2])], [y0, y1] = [Math.min(c[1], c[3]), Math.max(c[1], c[3])];
      rect.setAttribute("x", x0); rect.setAttribute("y", -y1); rect.setAttribute("width", x1 - x0); rect.setAttribute("height", y1 - y0);
      const [vx, vy, vw, vh] = view;
      shade.setAttribute("d", `M${vx} ${vy}h${vw}v${vh}h${-vw}Z M${x0} ${-y1}v${y1 - y0}h${x1 - x0}v${-(y1 - y0)}Z`);
    }
    const info = $("#ls-crop-info");
    if (info) info.textContent = c ? `${Math.abs(c[2] - c[0]).toFixed(2)} × ${Math.abs(c[3] - c[1]).toFixed(2)} m` : `all: ${W.toFixed(2)} × ${H.toFixed(2)} m`;
    $$("#ls-crop input").forEach((inp, k) => { if (document.activeElement !== inp) inp.value = c ? Number(c[k]).toFixed(3) : ""; });
  };
  const toDrawing = (ev) => { const pt = el.createSVGPoint(); pt.x = ev.clientX; pt.y = ev.clientY; const q = pt.matrixTransform(el.getScreenCTM().inverse()); return [q.x, -q.y]; };
  const clamp = (p) => [Math.min(Math.max(p[0], bx0 - m), bx1 + m), Math.min(Math.max(p[1], by0 - m), by1 + m)];
  el.addEventListener("pointerdown", (ev) => {
    el.setPointerCapture(ev.pointerId);
    if (ev.button === 2 || ev.button === 1 || ev.shiftKey) { LS.pan = { x: ev.clientX, y: ev.clientY, c: [...LS.center], s: el.getScreenCTM().a }; el.style.cursor = "grabbing"; return; }
    const a = clamp(toDrawing(ev)); LS.drag = a; LS.crop = [...a, ...a]; draw();
  });
  el.addEventListener("pointermove", (ev) => {
    if (LS.pan) { LS.center = [LS.pan.c[0] - (ev.clientX - LS.pan.x) / LS.pan.s, LS.pan.c[1] - (ev.clientY - LS.pan.y) / LS.pan.s]; applyView(); return; }
    if (!LS.drag) return; const b = clamp(toDrawing(ev)); LS.crop = [Math.min(LS.drag[0], b[0]), Math.min(LS.drag[1], b[1]), Math.max(LS.drag[0], b[0]), Math.max(LS.drag[1], b[1])]; draw(); });
  el.addEventListener("pointerup", () => { if (LS.pan) { LS.pan = null; el.style.cursor = ""; return; } LS.drag = null; if (LS.crop && (LS.crop[2] - LS.crop[0] < 0.01 * W || LS.crop[3] - LS.crop[1] < 0.01 * H)) LS.crop = null; draw(); });
  const num = (v, on, step = 0.1) => h("input", { type: "number", class: "num", step, value: v === null || v === undefined ? "" : Number(v).toFixed(3), onchange: (ev) => on(Number(ev.target.value)) });
  const cropIn = (k) => num(LS.crop ? LS.crop[k] : null, (v) => { if (!Number.isFinite(v)) return; LS.crop = LS.crop ? [...LS.crop] : [bx0, by0, bx1, by1]; LS.crop[k] = v; draw(); });
  const anchor = d.origin === "lower_left" ? "the crop's lower-left corner (or the drawing's, uncropped)" : "the drawing's own 0,0";
  const modal = h("div", { class: "modal-back", id: "layout-setup" },
    h("div", { class: "modal ls-modal", role: "dialog" },
      h("div", { class: "modal-title" }, LS.first ? `Imported ${d.file}: crop it and place it` : `${LS.id}: crop and placement`),
      h("div", { class: "hint" }, `${d.count} line pieces${d.shown < d.count ? ` (the ${d.shown} longest shown)` : ""} · ${d.inserts} block references · units ${d.units}. Drag a rectangle over the part to keep; the rest is left out (its walls and blocks too).`),
      h("div", { class: "ls-body" }, h("div", { class: "ls-left" },
        h("div", { class: "ls-zoom" }, h("span", { class: "hint" }, "zoom"), h("button", { class: "btn small", title: "zoom out", onclick: () => { LS.zoom /= 1.5; applyView(); } }, "−"),
          slider, h("button", { class: "btn small", title: "zoom in", onclick: () => { LS.zoom *= 1.5; applyView(); } }, "+"), zoomLabel,
          h("button", { class: "btn small", title: "all of the drawing", onclick: () => { LS.zoom = 1; applyView(); } }, "Fit"),
          h("button", { class: "btn small", title: "the crop rectangle", onclick: () => (LS.crop ? zoomTo(LS.crop) : toast("info", "No crop yet: drag a rectangle")) }, "Zoom to crop")),
        h("div", { class: "ls-view" }, el),
        h("div", { class: "hint" }, "left-drag: the crop · wheel: zoom at the pointer · right-drag or Shift+drag: pan")),
        h("div", { class: "ls-form" },
          h("div", { class: "h" }, "Crop"),
          h("div", { id: "ls-crop", class: "ls-grid" }, h("span", { class: "ax" }, "x0"), cropIn(0), h("span", { class: "ax" }, "y0"), cropIn(1),
            h("span", { class: "ax" }, "x1"), cropIn(2), h("span", { class: "ax" }, "y1"), cropIn(3)),
          h("div", { class: "xyz" }, h("span", { id: "ls-crop-info", class: "hint" }), h("span", { style: "flex:1" }),
            h("button", { class: "btn small", title: "keep all of the drawing", onclick: () => { LS.crop = null; draw(); } }, "Whole drawing")),
          h("div", { class: "h" }, "Units"),
          seg([["auto", "auto"], ["mm", "mm"], ["cm", "cm"], ["m", "m"], ["inch", "in"], ["ft", "ft"]], LS.units, (v) => openLayoutSetup(LS.id, LS.first, v)),
          h("div", { class: "h" }, "Placement"),
          h("div", { class: "hint" }, `where ${anchor} goes on the floor, and its turn`),
          h("div", { class: "ls-grid" }, h("span", { class: "ax" }, "x"), num(LS.pos[0], (v) => { LS.pos[0] = v; }), h("span", { class: "ax" }, "y"), num(LS.pos[1], (v) => { LS.pos[1] = v; }),
            h("span", { class: "ax" }, "turn °"), num(LS.yaw, (v) => { LS.yaw = v; }, 15)),
          h("label", { class: "chk", title: "after Apply: click in the 3D view where it goes (it snaps)" }, h("input", { type: "checkbox", checked: LS.pick, onchange: (ev) => { LS.pick = ev.target.checked; } }), " then pick the position in the 3D view"))),
      h("div", { class: "modal-actions" }, h("span", { class: "hint", style: "margin-right:auto" }, "You can change both later: the drawing's ✂ Crop and place."),
        h("button", { class: "btn small", onclick: closeLayoutSetup }, LS.first ? "Keep it whole, here" : "Cancel"),
        h("button", { class: "btn small primary", onclick: applyLayoutSetup }, "Apply"))));
  const old = $("#layout-setup");
  if (old) old.replaceWith(modal); else document.body.append(modal);
  applyView();
  draw();
}

// ---- importing a drawing: browse the disk for a DXF / DWG (studio/app.py browse, import_drawing) ----
const FB = { path: null, data: null, pick: null, copy: true };
async function showLayoutRow() {   // the import dialog (in the sketch manager)
  hideLibrary();
  const box = $("#add-layout-row");
  if (!box.classList.contains("hidden")) { box.classList.add("hidden"); return; }
  box.classList.remove("hidden");
  if (!st().project.path) toast("info", "Save the project first: a drawing is kept next to it.");
  await browseTo(FB.path);
}
async function browseTo(path) {
  const r = await api("/api/browse", path ? { path } : {});
  if (!r.ok) return;
  FB.data = r; FB.path = r.path; FB.pick = null;
  renderBrowser();
}
function renderBrowser() {
  const box = $("#add-layout-row"), d = FB.data;
  if (!d) return;
  const kb = (n) => (n > 1e6 ? `${(n / 1e6).toFixed(1)} MB` : `${Math.max(1, Math.round(n / 1e3))} kB`);
  const parts = d.path.split("/").filter(Boolean);
  const crumbs = parts.map((name, i) => h("a", { class: "crumb", onclick: () => browseTo("/" + parts.slice(0, i + 1).join("/")) }, name));
  const pickedPath = FB.pick ? `${d.path}/${FB.pick}` : null;
  box.replaceChildren(
    h("div", { class: "fb-head" }, h("b", {}, "Import a drawing"), h("span", { class: "hint" }, " DXF or DWG floor plan"), h("span", { style: "flex:1" }),
      h("button", { class: "btn small ghost", onclick: () => box.classList.add("hidden") }, "✕")),
    h("div", { class: "fb-places" }, ...d.places.map((p) => h("button", { class: "btn small " + (p.path === d.path ? "on" : ""), onclick: () => browseTo(p.path) }, p.label))),
    h("div", { class: "fb-crumbs" }, h("button", { class: "btn small", disabled: !d.parent, title: "the folder above", onclick: () => browseTo(d.parent) }, "↑"),
      h("a", { class: "crumb", onclick: () => browseTo("/") }, "/"), ...crumbs.flatMap((c, i) => (i ? [h("span", { class: "hint" }, "/"), c] : [c]))),
    h("div", { class: "fb-list" },
      ...d.dirs.map((n) => h("div", { class: "fb-row dir", ondblclick: () => browseTo(`${d.path}/${n}`), onclick: () => browseTo(`${d.path}/${n}`) }, h("span", { class: "icon" }, "📁"), h("span", {}, n))),
      ...d.files.map((f) => h("div", { class: "fb-row file " + (FB.pick === f.name ? "on" : ""), onclick: () => { FB.pick = f.name; renderBrowser(); },
        ondblclick: () => { FB.pick = f.name; importPicked(); } },
        h("span", { class: "icon" }, "▦"), h("span", {}, f.name), h("span", { class: "hint", style: "margin-left:auto" }, kb(f.size)))),
      !d.dirs.length && !d.files.length ? h("div", { class: "hint", style: "padding:8px" }, "no folders and no DXF / DWG files here") : null),
    h("div", { class: "fb-upload" }, h("span", { class: "hint" }, "or from this computer:"),
      h("label", { class: "btn small", title: "send a DXF or DWG from this computer: it is saved in the project's drawings/ folder" }, "⇪ Upload a file…",
        h("input", { type: "file", accept: ".dxf,.dwg", style: "display:none", onchange: (ev) => uploadDrawing(ev.target.files[0]) }))),
    h("div", { class: "fb-foot" },
      d.in_project ? h("span", { class: "hint" }, "in the project folder: used where it is")
        : h("label", { class: "chk", title: "copy it into the project's drawings/ folder, so the project keeps working when moved or shared" },
          h("input", { type: "checkbox", checked: FB.copy, onchange: (ev) => { FB.copy = ev.target.checked; } }), " copy into the project"),
      h("span", { style: "flex:1" }),
      h("span", { class: "hint mono" }, pickedPath ? FB.pick : "pick a file"),
      h("button", { class: "btn small primary", disabled: !pickedPath, onclick: importPicked }, "Import")));
}
async function uploadDrawing(file) {   // the browser's file, its bytes to the studio (drawings/), added as a layout
  if (!file) return;
  if (!/\.(dxf|dwg)$/i.test(file.name)) { toast("error", `${file.name}: not a DXF or DWG file`); return; }
  toast("info", `Uploading ${file.name} (${Math.max(1, Math.round(file.size / 1e3))} kB)…`);
  const r = await fetch(`/api/upload_drawing?name=${encodeURIComponent(file.name)}`, { method: "POST", headers: { "Content-Type": "application/octet-stream" }, body: file }).then((x) => x.json());
  if (r.ok) { $("#add-layout-row").classList.add("hidden"); toast("info", `Imported ${r.file}`); openLayoutSetup(r.id, true); } else toast("error", r.error || "upload failed");
}
async function importPicked() {
  if (!FB.pick || !FB.data) return;
  const r = await api("/api/import_drawing", { path: `${FB.data.path}/${FB.pick}`, copy: FB.copy });
  if (r.ok) { $("#add-layout-row").classList.add("hidden"); toast("info", `Imported ${r.file}`); openLayoutSetup(r.id, true); }
}

function layoutForm(e, row) {
  const info = layoutOf(e.id);
  if (!e.file) {   // a sketch drawn here
    row("sketch", h("span", { class: "xyz" }, h("i", { class: "hint" }, `${e.lines.length} lines, drawn with Sketch (Place and draw)`),
      h("button", { class: "btn small", onclick: () => update(e.id, { lines: e.lines.slice(0, -1) }), disabled: !e.lines.length }, "Undo line"),
      h("button", { class: "btn small", onclick: () => update(e.id, { lines: [] }) }, "Clear")));
    row("walls", (e.walls || {}).SKETCH
      ? h("span", { class: "xyz" }, h("i", { class: "hint" }, `the whole sketch stands as walls ${e.walls.SKETCH} m high (the old way)`),
          h("button", { class: "btn small", title: "a wall element for each line and arc instead (each one movable, removable)", onclick: () => wallsFrom(e.id, null, e.walls.SKETCH) }, "Make them wall elements"))
      : h("span", { class: "hint" }, "walls are elements: select a line or arc in the sketch manager (Sketch mode), or Place → Wall from the sketch"));
    return;
  }
  row("crop and place", h("span", { class: "xyz" }, h("button", { class: "btn small primary", onclick: () => openLayoutSetup(e.id, false) }, "✂ Crop and place…"),
    h("i", { class: "hint" }, e.crop ? `cropped to ${(e.crop[2] - e.crop[0]).toFixed(2)} × ${(e.crop[3] - e.crop[1]).toFixed(2)} m` : "all of the drawing")));
  row("drawing", h("input", { class: "text", type: "text", value: e.file, spellcheck: "false", list: "drawing-files", title: "a DXF (or DWG) file, relative to the project folder",
    onfocus: async () => { const r = await api("/api/drawings"); $("#drawing-files").replaceChildren(...(r.files || []).map((f) => h("option", { value: f }))); },
    onchange: (ev) => update(e.id, { file: ev.target.value.trim() }) }));
  row("units", h("span", { class: "xyz" }, seg([["auto", "auto"], ["mm", "mm"], ["cm", "cm"], ["m", "m"], ["inch", "in"], ["ft", "ft"]], e.units, (v) => update(e.id, { units: v })),
    info && !info.error ? h("i", { class: "hint" }, e.units === "auto" ? info.units : "") : null));
  row("origin", seg([["lower_left", "lower-left corner"], ["drawing", "drawing's 0,0"]], e.origin, (v) => update(e.id, { origin: v })));
  row("show", h("span", { class: "xyz" }, ...SKIPPABLE.map(([t, label]) => h("label", { class: "chk", title: `draw the drawing's ${label}` },
    h("input", { type: "checkbox", checked: !e.skip.includes(t), onchange: (ev) => {
      const skip = new Set(e.skip); const types = t === "LEADER" ? ["LEADER", "MLEADER"] : [t];
      types.forEach((x) => (ev.target.checked ? skip.delete(x) : skip.add(x)));
      update(e.id, { skip: [...skip] }); } }), " ", label))));
  row("lines", h("span", { class: "xyz" },
    h("label", { class: "chk" }, h("input", { type: "checkbox", checked: e.color == null, onchange: (ev) => update(e.id, { color: ev.target.checked ? null : [0.25, 0.27, 0.3] }) }), " layer colours"),
    e.color != null ? h("input", { type: "color", value: hex(e.color), onchange: (ev) => update(e.id, { color: unhex(ev.target.value) }) }) : null));
  row("walls", h("span", { class: "xyz", title: "the walls made from the layers given a height (table below)" },
    numInput(e.wall_thickness, (v) => update(e.id, { wall_thickness: v }), { step: 0.01, min: 0.005 }), h("i", { class: "hint" }, "m thick"),
    h("input", { type: "color", value: hex(e.wall_color), onchange: (ev) => update(e.id, { wall_color: unhex(ev.target.value) }) })));
}

function layoutLayers(e) {       // the layers: shown or hidden, and walls of a height
  const info = layoutOf(e.id);
  if (!info) return null;
  if (info.error) return h("div", { class: "msg error" }, info.error);
  const setHidden = (name, hide) => update(e.id, { hidden_layers: hide ? [...new Set([...e.hidden_layers, name])] : e.hidden_layers.filter((x) => x !== name) });
  const setWall = (name, v) => { const w = { ...e.walls }; if (v > 0) w[name] = v; else delete w[name]; update(e.id, { walls: w }); };
  return h("div", {},
    h("div", { class: "h" }, "Layers ", h("span", { class: "hint" }, `${info.size[0].toFixed(2)} × ${info.size[1].toFixed(2)} m · ${info.segments} line pieces · ${info.units}`)),
    h("table", { class: "t" }, h("thead", {}, h("tr", {}, h("th", {}, ""), h("th", {}, "layer"), h("th", { class: "r" }, "pieces"), h("th", {}, "shown"), h("th", { title: "a height makes the layer's lines into walls (static boxes) that the collision check and physics see" }, "wall m"))),
      h("tbody", {}, ...info.layers.map((l) => h("tr", {},
        h("td", {}, h("span", { class: "swatch", style: `background:rgb(${l.color.join(",")})` })),
        h("td", {}, l.name), h("td", { class: "r" }, l.count),
        h("td", {}, h("input", { type: "checkbox", checked: !l.hidden, onchange: (ev) => setHidden(l.name, !ev.target.checked) })),
        h("td", {}, h("input", { type: "number", class: "num", style: "width:64px", value: l.wall ?? "", placeholder: "–", step: 0.1, min: 0,
          onchange: (ev) => setWall(l.name, Number(ev.target.value) || 0) })))))),
    ...info.warnings.map((w) => h("div", { class: "msg warn" }, w)));
}

function layoutDetails(eid) {
  const e = st().elements.find((x) => x.id === eid), d = docEl(eid) || {}, info = e.layout || {};
  const placeable = doc().elements.filter((x) => x.pose && x.type !== "layout");
  if (!S.placeWhat || !placeable.some((x) => x.id === S.placeWhat)) S.placeWhat = (placeable.find((x) => x.type === "robot") || placeable[0] || {}).id;
  if (S.placeRotate === undefined) S.placeRotate = true;
  const out = [h("div", { class: "d-head" }, h("span", { class: "d-kind" }, "layout"), h("span", { class: "d-title" }, eid)),
    h("div", { class: "d-actions" }, h("button", { class: "btn small", onclick: () => openInDesigner(eid) }, "✎ Layers and units (Designer)"),
      d.file ? h("button", { class: "btn small", onclick: () => openLayoutSetup(eid, false) }, "✂ Crop and place…") : null)];
  if (info.error) return [...out, h("div", { class: "msg error" }, info.error)];
  out.push(kv([["drawing", d.file || "sketch (drawn here)"], ["units", info.units], ["size", `${info.size[0].toFixed(2)} × ${info.size[1].toFixed(2)} m`],
    ["lines", `${info.segments} pieces on ${info.layers.filter((l) => !l.hidden).length} of ${info.layers.length} layers`],
    ["walls", Object.keys(d.walls || {}).length ? `${e.nbody} boxes from ${Object.entries(d.walls).map(([k, v]) => `${k} ${v} m`).join(", ")}` : "none (give a layer a height in the Designer tab)"],
    ["position", vec(d.pose && d.pose.pos) + " m"], ["rotation", vec(d.pose && d.pose.rpy_deg, 1) + " °"]]));
  out.push(...info.warnings.map((w) => h("div", { class: "msg warn" }, w)));
  out.push(h("div", { class: "h" }, "Place on a block"),
    h("div", { class: "hint" }, "The drawing's block references: where its robots and equipment go. Place moves the chosen element there."));
  if (!info.blocks.length) { out.push(h("div", { class: "hint" }, "The drawing has no block references (INSERT). Move elements with their handle in the 3D view instead.")); return out; }
  out.push(h("div", { class: "form" },
    h("label", {}, "move"), h("span", { class: "xyz" }, h("select", { onchange: (ev) => { S.placeWhat = ev.target.value; } },
      ...placeable.map((x) => h("option", { value: x.id, selected: x.id === S.placeWhat }, `${x.id} (${x.type === "prop" ? x.shape : x.type})`))),
      h("label", { class: "chk", title: "turn it as the block is turned in the drawing" }, h("input", { type: "checkbox", checked: S.placeRotate, onchange: (ev) => { S.placeRotate = ev.target.checked; } }), " with the block's rotation"))));
  for (const b of info.blocks) {
    out.push(h("div", { class: "blk-head" }, h("b", {}, b.name), h("span", { class: "hint" }, ` ${b.count} reference${b.count === 1 ? "" : "s"}${b.count > b.inserts.length ? `, first ${b.inserts.length} listed` : ""}`)));
    out.push(h("div", { class: "blk-list" }, ...b.inserts.slice(0, 40).map((ins) => h("div", { class: "blk-row" },
      h("span", { class: "mono" }, `${ins.world[0].toFixed(3)}, ${ins.world[1].toFixed(3)} m`), h("span", { class: "hint" }, `${ins.rot_deg.toFixed(0)}° · ${ins.layer}`),
      h("button", { class: "btn small", disabled: !S.placeWhat, title: `move ${S.placeWhat} here`,
        onclick: async () => { const r = await api("/api/place", { element: S.placeWhat, layout: eid, index: ins.index, rotate: S.placeRotate }); if (r.ok) toast("info", `${S.placeWhat} placed on ${b.name}`); } }, "Place")))));
  }
  return out;
}

// ---------- kinematics tab (Pinocchio) ----------
const K = { element: null, frame: null, result: null, orientation: true, target: null, timer: null, ik: null };
const robotsOf = () => (st().elements || []).filter((e) => e.type === "robot");
const deg = (r) => (r * 180) / Math.PI;

function kinRefreshSoon(ms = 150) {      // joint values change often: one request per burst
  if (S.tab !== "kin") return;
  clearTimeout(K.timer);
  K.timer = setTimeout(kinRefresh, ms);
}

async function kinRefresh() {
  if (!K.solvers) loadSolvers();
  const robots = robotsOf();
  if (!robots.length) { K.result = null; renderKin(); return; }
  const cur = currentRobot();
  if (cur !== "*" && robots.some((r) => r.id === cur) && K.element !== cur) { K.element = cur; K.frame = null; }
  if (!K.element || !robots.find((r) => r.id === K.element)) { K.element = robots[0].id; K.frame = null; }
  if (!K.frame) {   // first call: ask with the root link to learn the tips, then pick the first tip
    const root = body(robots.find((r) => r.id === K.element).root_body).name.split("/").slice(1).join("/");
    const r0 = await api("/api/kinematics", { element: K.element, frame: root });
    if (!r0.ok) { K.result = { error: r0.error }; renderKin(); return; }
    K.frame = (r0.result.tips && r0.result.tips[0]) || root;
  }
  const r = await api("/api/kinematics", { element: K.element, frame: K.frame });
  K.result = r.ok ? r.result : { error: r.error };
  designRefresh();
  renderEnvelope();
  if (r.ok && !K.target) {   // a new frame: the target starts at its pose; fewer than 6 joints cannot also turn it
    K.target = { pos: r.result.position, rpy: r.result.rpy.map(deg) };
    K.orientation = r.result.frame_dof >= 6;
  }
  renderKin();
}

function renderKin() {
  const robots = robotsOf();
  renderRobotBar();
  const res = K.result;
  const sel = $("#kin-frame");
  if (res && !res.error) {
    const links = st().bodies.filter((b) => b.element === K.element && b.index).map((b) => b.name.split("/").slice(1).join("/"));
    const tips = res.tips || [];
    sel.replaceChildren(h("optgroup", { label: "chain ends (end effectors, feet)" }, ...tips.map((n) => h("option", { value: n, selected: n === K.frame }, n))),
      h("optgroup", { label: "all links" }, ...links.filter((n) => !tips.includes(n)).map((n) => h("option", { value: n, selected: n === K.frame }, n))));
  }
  if (!res) { $("#kin-dof").replaceChildren(h("div", { class: "hint" }, robots.length ? "…" : "No robot in the scene.")); $("#kin-jac").replaceChildren(); $("#kin-grav").replaceChildren(); return; }
  if (res.error) { $("#kin-dof").replaceChildren(h("div", { class: "alert error" }, res.error)); $("#kin-jac").replaceChildren(); $("#kin-grav").replaceChildren(); return; }

  // degrees of freedom
  const d = res.dof;
  const kinds = Object.entries(d.kinds).map(([k, n]) => `${n} ${k}`).join(", ");
  $("#kin-dof").replaceChildren(...[h("div", { class: "card-title" }, "Degrees of freedom"),
    h("div", { class: "metrics" }, metric(d.joints, "joint variables"), metric(d.nq, "nq (configuration)"), metric(d.nv, "nv (velocity)"), metric(res.frame_dof, `joints move ${res.frame}`)),
    h("div", { class: "note" }, `${kinds || "no moving joints"}${d.mimic.length ? ` · ${d.mimic.length} mimic (${d.mimic.join(", ")}): follow their leader, not variables` : ""}. ` +
      `Continuous joints use 2 configuration numbers (cos, sin), so nq can exceed nv. The root link is held: a floating base's 6 DoF are not counted here.`),
    h("div", { class: "h" }, `Chain root → ${res.frame}`),
    h("div", { class: "chainrow" }, ...(res.chain.length ? res.chain.flatMap((n, i) => [i ? h("span", { class: "arrow" }, "→") : null,
      h("span", { class: "chip joint", onclick: () => select(selJoint(K.element, n)) }, n)]) : [h("span", { class: "hint" }, "no joint: this link does not move")])),
    res.unused_in_chain.length ? h("div", { class: "alert warning" }, `In the chain but not moving the frame at this pose: ${res.unused_in_chain.join(", ")}`) : null].filter(Boolean));

  // Jacobian
  const s = res.singular_values, smax = Math.max(...s, 1e-9);
  const cond = res.singular ? null : res.condition;   // singular: infinite
  const near = s.length && s[Math.min(s.length, 6) - 1] < 0.05 * smax;
  $("#kin-jac").replaceChildren(...[h("div", { class: "card-title" }, "Jacobian at the current pose", h("span", { class: "hint" }, " of the frame's origin, world axes; columns: the joints that move it")),
    h("div", { class: "metrics" },
      metric(`${res.rank} / ${Math.min(6, res.frame_dof)}`, `rank (${res.rank_translation} translation, ${res.rank_rotation} rotation)`, res.rank < Math.min(6, res.frame_dof) ? "bad" : ""),
      metric(Math.max(0, res.frame_dof - 6), "redundant DoF (null space)"),
      metric(res.manipulability !== null ? sci(res.manipulability) : "–", "manipulability (product of σ)", near ? "mid" : ""),
      metric(cond ? (cond > 1e4 ? "∞" : cond.toFixed(1)) : "∞", "condition number σmax/σmin", !cond || cond > 50 ? "bad" : cond > 10 ? "mid" : "")),
    ...(res.singular ? [h("div", { class: "alert error" }, h("b", {}, "Singular here. "), `${res.capacity - res.rank} of the ${res.capacity} directions these joints normally control are lost at this pose: `,
      ...res.lost.map((l, i) => h("span", {}, i ? "; " : "", "velocity ", h("code", {}, vec(l.direction, 2)), " with rotation ", h("code", {}, vec(l.rotation, 2)), ` (σ ${sci(l.sigma)})`)),
      ". Typical: an arm stretched straight, two wrist axes aligned. Move a joint away from this pose.")] :
      near ? [h("div", { class: "alert warning" }, "Close to a singularity: the smallest singular value is under 5 % of the largest; small target moves need large joint motion.")] : []),
    res.frame_dof < 6 ? h("div", { class: "note" }, `${res.frame_dof} joints move this frame: they control ${res.capacity} of its 6 directions (${res.rank_translation} of translation), so it cannot follow every position and orientation; use position-only targets.`) : null,
    res.frame_dof > 6 ? h("div", { class: "note" }, `${res.frame_dof} joints for 6 directions: ${res.frame_dof - 6} redundant DoF; the IK picks the solution nearest the current pose.`) : null,
    h("div", { class: "heat", id: "kin-heat" }),
    h("div", { class: "h" }, "Singular values"),
    ...s.map((v) => h("div", { class: "sv" }, h("span", { style: "width:60px;text-align:right" }, sci(v)), h("div", { class: "b " + (v < 1e-3 ? "low" : ""), style: `width:${Math.max(2, 220 * v / smax)}px` })))].filter(Boolean));
  drawHeat(res);

  // IK form
  const t = K.target || { pos: res.position, rpy: res.rpy.map(deg) };
  K.target = t;
  $$("#kin-mode button").forEach((b) => b.classList.toggle("active", (b.dataset.o === "1") === K.orientation));
  renderSolverMenu();
  if (K.solver === "all") K.orientation = true;   // a closed form solves the full pose
  // the analytical solver always solves the full pose: the switch stays in its grid cell, disabled
  $("#kin-mode").classList.toggle("off", K.solver === "all");
  $("#kin-mode").title = K.solver === "all" ? "the analytical solver always solves position and orientation" : "";
  $("#kin-solve").textContent = "Solve and move";
  const xyzIn = (vals, labels, step, digits, key) => labels.flatMap((l, i) => [h("span", { class: "ax" }, l),
    h("input", { type: "number", class: "num", step, value: Number(vals[i]).toFixed(digits), onchange: (ev) => { K.target[key][i] = Number(ev.target.value); } })]);
  $("#kin-pos").replaceChildren(...xyzIn(t.pos, ["x", "y", "z"], 0.01, 3, "pos"));
  $("#kin-rpy").replaceChildren(...xyzIn(t.rpy, ["r", "p", "y"], 5, 1, "rpy"));
  $$("#kin-rpy input").forEach((i) => { i.disabled = !K.orientation; });
  $("#kin-drag").checked = !!(st().ik_target || K.drag);
  renderIkResult();

  // gravity
  const g = res.gravity, lim = res.limits;
  const rows = Object.entries(g).filter(([n]) => res.joints.includes(n));
  $("#kin-grav").replaceChildren(h("div", { class: "card-title" }, "Gravity torques", h("span", { class: "hint" }, ` Pinocchio RNEA at this pose, ${fmt(st().sim.g, 2)} m/s², root held: the same quantity as Checks → 3, computed independently`)),
    h("div", { class: "scroll-table", style: "max-height:220px" }, h("table", { class: "t" }, h("thead", {}, h("tr", {}, h("th", {}, "joint"), h("th", { class: "r" }, "τ to hold"), h("th", { class: "r" }, "position"))),
      h("tbody", {}, ...rows.map(([n, v]) => h("tr", { onclick: () => select(selJoint(K.element, n)), style: "cursor:pointer" }, h("td", {}, n), h("td", { class: "r mono" }, `${v.toFixed(3)}`),
        h("td", { class: "r mono" }, (() => { const j = jointOf(K.element, n); return j ? fmtJ(j.value, j) : ""; })())))))));
}

const metric = (v, t, cls = "") => h("div", { class: "metric " + cls }, h("div", { class: "v" }, String(v)), h("div", { class: "t" }, t));

function drawHeat(res) {
  if (typeof Plotly === "undefined" || !document.getElementById("kin-heat")) return;
  const cols = res.active.length ? res.active : res.joints;
  const idx = cols.map((n) => res.joints.indexOf(n));
  const z = res.jacobian.map((row) => idx.map((k) => row[k]));
  const m = Math.max(1e-9, ...z.flat().map(Math.abs));
  Plotly.react("kin-heat", [{ type: "heatmap", z, x: cols, y: res.rows, zmid: 0, zmin: -m, zmax: m, colorscale: "RdBu", reversescale: true,
    text: z.map((r) => r.map((v) => v.toFixed(3))), texttemplate: "%{text}", textfont: { size: 10 }, hovertemplate: "%{y} / %{x}: %{z:.4f}<extra></extra>", showscale: false }],
    { margin: { l: 34, r: 6, t: 6, b: 70 }, font: { size: 11, family: "system-ui" }, yaxis: { autorange: "reversed" }, paper_bgcolor: "#fff" }, { displayModeBar: false, responsive: true });
}

function renderIkResult() {
  const r = K.ik, box = $("#kin-ik-result");
  if (isPlugin()) { renderPluginResult(box); return; }
  if (K.solver === "all") { if (K.sols) renderSolutions(box); else box.replaceChildren(h("div", { class: "hint", style: "margin-top:6px" }, "Find every configuration that puts the frame at the target (closed-form arms).")); return; }
  if (!r) { box.replaceChildren(h("div", { class: "hint", style: "margin-top:6px" }, "Set a target, or switch on “drag in 3D” and move the handle: the robot follows.")); return; }
  const cls = r.converged ? "ok" : "warning";
  box.replaceChildren(h("div", { class: `alert ${cls}`, style: "margin-top:8px" },
    h("b", {}, r.converged ? "Reached. " : r.limited ? "Stopped by a collision. " : "Not reached. "),
    (r.position_error === null ? "no solution" : `position error ${(1000 * r.position_error).toFixed(2)} mm` + (r.orientation ? `, rotation error ${deg(r.rotation_error).toFixed(2)}°` : "")) +
    ` · ${r.iterations} iterations${r.starts > 1 ? `, ${r.starts} starts` : ""}` +
    (r.at_limit && r.at_limit.length ? ` · at a limit: ${r.at_limit.join(", ")}` : "") + (!r.converged && !r.limited ? " · out of reach, or blocked by the joint limits" : "")));
}

async function kinSolve() {
  if (!K.element || !K.frame) return;
  return solveWith();
  const b = $("#kin-solve"); b.disabled = true;
  const r = await api("/api/ik", { element: K.element, frame: K.frame, pos: K.target.pos, rpy_deg: K.orientation ? K.target.rpy : null,
    orientation: K.orientation, check: $("#kin-check").checked });
  b.disabled = false;
  if (r.ok) { K.ik = r.result; renderIkResult(); kinRefreshSoon(0); }
}

function kinDrag(on) {
  K.drag = on;
  api("/api/ik_target", on ? { element: K.element, frame: K.frame, orientation: K.solver === "all" ? true : K.orientation,
    check: $("#kin-check").checked, solver: K.solver } : { element: null });
}

function setTargetFields(t) {   // the 3D target moved: the fields follow (not the one being typed in)
  K.target = { pos: [...t.pos], rpy: [...t.rpy] };
  const set = (sel, vals, digits) => $$(sel + " input").forEach((inp, i) => { if (document.activeElement !== inp) inp.value = Number(vals[i]).toFixed(digits); });
  set("#kin-pos", t.pos, 3); set("#kin-rpy", t.rpy, 1);
}

function wireKin() {
  $("#kin-frame").addEventListener("change", (e) => { K.frame = e.target.value; K.target = null; K.ik = null; K.sols = null; kinRefresh(); if (K.drag) kinDrag(true); });
  $("#kin-use-sel").addEventListener("click", () => {
    const sel = st().selection;
    const b = sel && sel.kind === "link" ? body(sel.body) : sel && sel.kind === "joint" ? body(jointOf(sel.element, sel.name).body) : null;
    if (!b || !robotsOf().find((r) => r.id === b.element)) { toast("info", "Select a link of a robot first"); return; }
    K.element = b.element; K.frame = b.name.split("/").slice(1).join("/"); K.target = null; K.ik = null; kinRefresh(); if (K.drag) kinDrag(true);
  });
  $$("#kin-mode button").forEach((b) => b.addEventListener("click", () => { K.orientation = b.dataset.o === "1"; renderKin(); if (K.drag) kinDrag(true); }));
  $("#kin-from-current").addEventListener("click", () => {
    if (K.result && !K.result.error) { K.target = { pos: [...K.result.position], rpy: K.result.rpy.map(deg) }; renderKin(); if (K.drag) kinDrag(true); }   // the 3D target back on the frame
  });
  $("#kin-solve").addEventListener("click", kinSolve);
  $("#kin-drag").addEventListener("change", (e) => kinDrag(e.target.checked));
  $("#kin-check").addEventListener("change", () => { if (K.drag) kinDrag(true); });
}

// ---------- arm design, all IK solutions, comparison ----------
const FAMILY = {
  "6R-SPHERICAL_SECOND_TWO_PARALLEL": ["industrial: spherical wrist, axes 2 ∥ 3", "FANUC, ABB, KUKA layout. The last three axes meet in the wrist centre, so its position depends on axes 1–3 only and the tool's orientation on axes 4–6 only (Pieper). Axis 1 points the arm, axes 2 ∥ 3 make a planar two-link arm, the wrist is a set of Euler angles: up to 8 exact solutions (front/back × elbow up/down × wrist flip/no flip), in microseconds."],
  "6R-THREE_INNER_PARALLEL": ["UR: axes 2 ∥ 3 ∥ 4", "Universal Robots layout. No spherical wrist (the wrist axes are offset), but three parallel inner axes form a planar three-link arm: still closed form, up to 8 solutions. The offsets keep the wrist cables and links clear (no collisions, ±360° joints), at the price of a sideways shoulder–wrist offset."],
  "6R-OFFSET_WRIST_1D": ["offset wrist (CRX): 1-D search", "FANUC CRX layout: axes 2 ∥ 3, but the wrist is offset (axes 4–5 and 5–6 meet 150 mm apart along axis 5), so position and orientation do not decouple and there is no closed form. Axis 5 is perpendicular to axis 6, so joint 4's origin lies on a circle around the 5–6 point; for each point of the circle the elbow closes a triangle in the arm plane (up/down), and the forearm must be perpendicular to axis 5: one scalar equation in one angle. Its roots (sampled, then Brent's method) give every solution — up to 16 (Abbes & Poisson 2024)."],
  "6R-SPHERICAL_FIRST_TWO_INTERSECTING": ["spherical shoulder", "The first three axes meet in one point (a spherical shoulder): closed form after holding a joint."],
  "6R-SPHERICAL_FIRST_TWO_PARALLEL": ["spherical shoulder", "The first three axes meet in one point: closed form."],
  "6R-SPHERICAL_SECOND_TWO_INTERSECTING": ["spherical wrist, axes 2 and 3 intersect", "Closed form."],
};
const familyName = (f) => (FAMILY[f] ? FAMILY[f][0] : f && f !== "unknown" ? f.replace(/^\dR-/, "").toLowerCase().replaceAll("_", " ") : "no known closed form");
const relation = (r) => (r.kind === "parallel" ? `∥ ${(1000 * r.distance).toFixed(0)} mm apart` : r.kind === "coincident" ? "same line" :
  r.kind === "intersecting" ? `intersect at ${r.angle.toFixed(0)}°` : `skew ${r.angle.toFixed(0)}°, offset ${(1000 * r.distance).toFixed(0)} mm`);
K.solver = "num"; K.design = null; K.designKey = null; K.sols = null; K.lines = false;

async function designRefresh() {
  if (!K.element || !K.frame) return;
  const key = `${K.element}/${K.frame}`;
  if (K.designKey === key && K.design) { renderDesign(); return; }
  K.designKey = key; K.design = null; renderDesign();
  const r = await api("/api/design", { element: K.element, frame: K.frame });
  if (K.designKey !== key) return;
  K.design = r.ok ? r.result : { error: r.error };
  renderDesign();
  if (K.lines) api("/api/axis_lines", { element: K.element, frame: K.frame });
}

function renderDesign() {
  const d = K.design, box = $("#kin-design");
  const head = h("div", { class: "card-title" }, "Arm design", h("span", { class: "hint" }, " the joint axes' geometry at the zero pose, and what it does for the IK"),
    h("label", { class: "switch mini", style: "float:right", title: "draw the chain's joint axes as lines in the 3D view (wrist centre as a dot)" },
      h("input", { type: "checkbox", checked: K.lines, onchange: (e) => { K.lines = e.target.checked; api("/api/axis_lines", K.lines ? { element: K.element, frame: K.frame } : { element: null }); } }), h("span"), "axis lines"));
  if (!d) { box.replaceChildren(head, h("div", { class: "hint" }, "…")); return; }
  if (d.error) { box.replaceChildren(head, h("div", { class: "alert error" }, d.error)); return; }
  const fam = FAMILY[d.family];
  const badges = h("div", { class: "chainrow" },
    h("span", { class: "badge " + (d.closed_form ? "good" : d.solver ? "neutral" : "mid") }, d.closed_form ? (d.held ? `closed form, ${d.held} held` : "closed form") : d.solver ? `all solutions by ${d.solver}` : "numerical only"),
    h("span", { class: "badge neutral" }, familyName(d.family)),
    h("span", { class: "badge " + (d.spherical_wrist ? "good" : "neutral") }, d.spherical_wrist ? "spherical wrist" : "offset wrist"),
    h("span", { class: "badge neutral" }, `reach ${d.reach.toFixed(2)} m`));
  const explain = d.held ? `${d.joints.length} axes for 6 directions: a family of solutions, not a finite set. Holding ${d.held} leaves a 6-axis arm with a closed form (${familyName(d.family)}); the analytical IK sweeps ${d.held} over its range and solves each.` :
    fam ? fam[1] : d.closed_form ? "Closed form (subproblem decomposition)." : "No known closed-form decomposition: the numerical IK is the tool here (one solution, iterative, can miss).";
  const axes = h("table", { class: "t" }, h("thead", {}, h("tr", {}, h("th", {}, "#"), h("th", {}, "joint"), h("th", {}, "axis (root)"), h("th", {}, "with the next axis"))),
    h("tbody", {}, ...d.joints.map((n, i) => h("tr", { onclick: () => select(selJoint(K.element, n)), style: "cursor:pointer" },
      h("td", {}, i + 1), h("td", {}, n), h("td", { class: "mono" }, vec(d.axes[i], 2)), h("td", {}, d.pairs[i] ? relation(d.pairs[i]) : "")))));
  const dh = h("table", { class: "t" }, h("thead", {}, h("tr", {}, h("th", {}, "joint"), h("th", { class: "r" }, "a mm"), h("th", { class: "r" }, "α °"), h("th", { class: "r" }, "d mm"), h("th", { class: "r" }, "θ offset °"))),
    h("tbody", {}, ...d.dh.map((r) => h("tr", {}, h("td", {}, r.joint), h("td", { class: "r mono" }, (1000 * r.a).toFixed(1)), h("td", { class: "r mono" }, r.alpha.toFixed(1)),
      h("td", { class: "r mono" }, (1000 * r.d).toFixed(1)), h("td", { class: "r mono" }, r.theta.toFixed(1))))));
  box.replaceChildren(head, badges, h("div", { class: "note", style: "margin-top:6px" }, explain),
    ...d.features.map((f) => h("div", { class: "feat" }, f)),
    h("div", { class: "h" }, "Joint axes"), h("div", { class: "scroll-table", style: "max-height:220px" }, axes),
    h("div", { class: "h" }, "DH parameters", h("span", { class: "hint" }, " (modified, Craig; from the axis lines)")), h("div", { class: "scroll-table", style: "max-height:220px" }, dh),
    d.wrist ? h("div", { class: "note" }, d.wrist.spherical ? `Wrist centre ${vec(d.wrist.centre, 3)} m (root frame), ${(1000 * d.wrist.offset_to_frame).toFixed(0)} mm before ${d.frame}.` :
      `The last three axes miss a common point by ${(1000 * d.wrist.residual).toFixed(1)} mm.`) : null);
}


function renderSolutions(box) {
  const sols = K.sols;
  if (!sols.length) { box.replaceChildren(h("div", { class: "alert warning", style: "margin-top:8px" }, K.design && !K.design.solver ? "No closed form and no 1-D search for this arm: use the numerical solver." : "No solution: the target is out of reach.")); return; }
  const exact = sols.filter((s) => s.exact), ok = exact.filter((s) => s.within_limits);
  const shown = sols.length > 40 ? ok.slice(0, 40) : sols;
  const r = K.ik && K.ik.position_error !== undefined ? K.ik : null;
  box.replaceChildren(...[
    r ? h("div", { class: `alert ${r.converged ? "ok" : "warning"}`, style: "margin-top:8px" }, h("b", {}, r.converged ? (K.drag ? "Following the handle. " : "Reached. ") : r.limited ? "Stopped by a collision. " : "Not reached. "),
      r.position_error !== null && r.position_error !== undefined ? `solution 1 applied: position error ${lengthText(r.position_error)}, rotation ${(deg(r.rotation_error) * 3600).toFixed(2)}″` +
        (r.starts > 1 || r.iterations ? ` · ${r.iterations} iterations${r.starts > 1 ? `, ${r.starts} starts` : ""}` : "") + (r.at_limit && r.at_limit.length ? ` · at a limit: ${r.at_limit.join(", ")}` : "")
        : "no solution within the limits for this pose") : null,
    h("div", { class: "note", style: "margin-top:8px" }, `${exact.length} exact solutions, ${ok.length} within the joint limits` + (sols.length > 40 ? ` (showing the first ${shown.length} usable)` : "") + ". Click one to move the arm there; the first is nearest the current pose."),
    h("div", { class: "scroll-table", style: "max-height:260px" }, ...shown.map((s, i) => h("div", { class: "sol " + (s.within_limits && s.exact ? "" : "out"), title: Object.entries(s.values).map(([n, v]) => `${n} ${deg(v).toFixed(1)}°`).join("\n") },
      h("b", {}, i + 1), h("span", {}, s.label || "", h("div", { class: "mono" }, Object.values(s.values).map((v) => deg(v).toFixed(0)).join(" · ") + " °")),
      h("span", { class: "badge " + (s.exact ? (s.within_limits ? "good" : "mid") : "neutral") }, !s.exact ? `off by ${lengthText(s.position_error)}` : s.within_limits ? lengthText(s.position_error) : "outside limits"),
      h("button", { class: "btn small", disabled: !s.within_limits, onclick: () => api("/api/joints", { element: K.element, values: s.values, check: $("#kin-check").checked }) }, "apply"))))].filter(Boolean));
}

async function runCompare() {
  const b = $("#kin-compare-run"); b.disabled = true; b.replaceChildren(h("span", { class: "spin" }), " Comparing…");
  const r = await api("/api/compare", { n: 30 });
  b.disabled = false; b.textContent = "Run comparison";
  if (!r.ok) return;
  const rows = r.arms.filter((a) => !a.error);
  const ms = (v) => (v === undefined || v === null ? "–" : v < 0.1 ? `${(1000 * v).toFixed(0)} µs` : `${v.toFixed(v < 10 ? 2 : 0)} ms`);
  const fastest = Math.min(...rows.map((a) => a.benchmark.numerical.ms));
  $("#kin-compare-out").replaceChildren(...rows.map((a) => {
    const an = a.benchmark.analytical, nu = a.benchmark.numerical;
    return h("div", { class: "arm-row", onclick: () => { K.element = a.element; K.frame = a.frame; K.target = null; K.sols = null; kinRefresh(); } },
      h("div", { class: "chainrow" }, h("b", {}, a.element), h("span", { class: "hint" }, `${a.joints.length} axes · ${a.frame}`),
        h("span", { class: "badge " + (a.closed_form ? "good" : a.solver ? "neutral" : "mid") }, a.closed_form ? (a.held ? `closed form, ${a.held} swept` : "closed form") : a.solver ? `all solutions by ${a.solver}` : "numerical only"),
        h("span", { class: "badge neutral" }, familyName(a.family)), a.spherical_wrist ? h("span", { class: "badge good" }, "spherical wrist") : null),
      h("div", { class: "metrics five" },
        metric(a.reach.toFixed(2) + " m", "reach"),
        metric(an ? `${an.solutions.toFixed(1)} (${an.within_limits.toFixed(1)})` : "–", "exact solutions (within limits)"),
        metric(an ? ms(an.ms) : "–", `${an && an.solver === "1D search" ? "1-D search" : "analytical"} time · error ${an && an.error_mm !== null ? (an.error_mm * 1e6).toExponential(0) + " nm" : "–"}`, "good"),
        metric(`${Math.round(100 * nu.success)}%`, "numerical success", nu.success < 1 ? "mid" : ""),
        metric(ms(nu.ms), `numerical median · slowest ${ms(nu.ms_max)}`, nu.ms > 5 * fastest ? "mid" : "")));
  }),
    h("div", { class: "note" }, "Targets: the forward kinematics of random joint values within the limits (so all reachable), the same for both solvers. Analytical: EAIK, every solution, checked with Pinocchio. Numerical: damped least squares from the zero pose with up to 12 restarts, stopping at 0.1 mm. A 7-axis arm has a family of solutions: the analytical count is per sweep of the held joint."),
    ...r.arms.filter((a) => a.error).map((a) => h("div", { class: "alert warning" }, `${a.element}: ${a.error}`)));
}

function wireDesign() {
  $("#kin-solver-sel").addEventListener("change", (e) => { K.solver = e.target.value; K.sols = null; K.ik = null; K.plugin = null; K.bench = null; renderKin(); if (K.drag) kinDrag(true); });
  $("#kin-solver-new").addEventListener("click", newSolver);
  $("#kin-bench").addEventListener("click", benchSolver);
  $("#kin-compare-run").addEventListener("click", runCompare);
}

// ---------- project switcher (workspaces) ----------
const SW = { data: null, sim: "builtin" };
const ago = (t) => { const s = Date.now() / 1000 - t; return s < 3600 ? `${Math.max(1, Math.round(s / 60))} min ago` : s < 86400 ? `${Math.round(s / 3600)} h ago` : `${Math.round(s / 86400)} d ago`; };

async function openSwitcher() {
  $("#switcher").classList.remove("hidden");
  $("#sw-search").value = ""; $("#sw-search").focus();
  $("#sw-list").replaceChildren(h("div", { class: "empty" }, "Scanning the workspace…"));
  SW.data = await api("/api/projects");
  $("#sw-new-ws").replaceChildren(...SW.data.workspaces.map((w) => h("option", { value: w }, w)));
  $("#sw-new-ws").classList.toggle("hidden", SW.data.workspaces.length < 2);
  renderSwitcher();
}
const closeSwitcher = () => $("#switcher").classList.add("hidden");

function renderSwitcher() {
  const d = SW.data;
  if (!d) return;
  if (!d.workspaces.length) { $("#sw-list").replaceChildren(h("div", { class: "empty" }, "No workspace: start the studio on a folder (studio serve WORKSPACE) to switch projects here.")); return; }
  const text = $("#sw-search").value.trim().toLowerCase();
  const out = [];
  for (const w of d.workspaces) {
    const mine = d.projects.filter((p) => p.workspace === w && (!text || `${p.name} ${p.rel}`.toLowerCase().includes(text)));
    out.push(h("div", { class: "sw-ws" }, `${w} · ${mine.length}`));
    if (!mine.length) out.push(h("div", { class: "hint", style: "padding:4px 12px" }, text ? "no match" : "no projects yet: create one below"));
    for (const p of mine) {
      out.push(h("div", { class: "sw-item " + (p.path === d.current ? "current" : "") + (p.error ? " bad" : ""), title: p.error || p.path, onclick: () => switchTo(p.path) },
        h("span", { class: "n" }, p.name), h("span", { class: "m" }, p.error ? "cannot read" : `${p.simulator} · ${p.robots} robot${p.robots === 1 ? "" : "s"}`, h("br"), ago(p.modified)),
        h("span", { class: "r" }, p.rel === "." ? "(workspace root)" : p.rel)));
    }
  }
  $("#sw-list").replaceChildren(...out);
}

function discardOk() {
  return !(st().project && st().project.dirty) || confirm(`“${st().project.name}” has unsaved changes. Discard them?`);
}

function externalRunning() {   // the project's external controllers whose process runs now
  const procs = ((st() || {}).external || {}).procs || {};
  return Object.values(procs).filter((p) => p.state === "running");
}
function flowSwitchOk(sim, label) {   // the material flow, its controllers and the external programs are MuJoCo's: say what stops
  if (sim === "mujoco") return true;
  const d = doc(), flow = d.elements.filter((e) => e.type === "generator" && FLOW_KINDS.has(e.kind));
  const ctrls = d.controllers || [], inner = ctrls.filter((c) => c.enabled && c.type !== "external"), ext = ctrls.filter((c) => c.enabled && c.type === "external");
  if (!flow.length && !inner.length && !ext.length) return true;
  const what = [];
  if (flow.length) what.push(`  • ${flow.length} conveyor${flow.length > 1 ? "s" : ""}, source${flow.length > 1 ? "s" : ""} and sensors (${flow.slice(0, 4).map((e) => e.id).join(", ")}${flow.length > 4 ? ", …" : ""}): they stand still and make no parcels`);
  if (inner.length) what.push(`  • the inner controllers (${inner.map((c) => c.use).join(", ")}): they do not run`);
  if (ext.length) what.push(`  • the external programs (${ext.map((c) => c.use).join(", ")}): they are stopped`);
  return confirm(`“${d.name}” runs a material flow, which ${label} does not have yet (MuJoCo only):\n${what.join("\n")}\n\nThe project keeps them; switch back to MuJoCo to run the line. Switch to ${label} anyway?`);
}

function externalsOk(what = "Opening another project stops") {   // the running external controllers stop (or restart): ask first
  const run = externalRunning();
  if (!run.length) return true;
  const names = run.map((p) => `  • ${p.use}${p.args ? " " + p.args : ""} (pid ${p.pid})`).join("\n");
  return confirm(`${run.length} external program${run.length > 1 ? "s are" : " is"} running for “${st().project.name}”:\n${names}\n\n${what} ${run.length > 1 ? "them" : "it"}. Continue?`);
}

async function switchTo(path) {
  if (SW.data && path === SW.data.current) { closeSwitcher(); return; }
  if (!discardOk() || !externalsOk()) return;
  closeSwitcher();
  toast("info", "Opening…");
  const r = await api("/api/open", { path });
  if (r.ok) { K.element = null; K.frame = null; K.target = null; K.sols = null; K.result = null; K.design = null; K.designKey = null; S.element = null; S.robot = null; S.collapsed.clear(); }
}

async function createProject() {
  const name = $("#sw-new-name").value.trim();
  if (!name) { $("#sw-new-name").focus(); return; }
  if (!discardOk() || !externalsOk()) return;
  const r = await api("/api/new", { name, workspace: $("#sw-new-ws").value || null, simulator: SW.sim });
  if (r.ok) { closeSwitcher(); $("#sw-new-name").value = ""; toast("info", `Created ${r.path}`); }
}

function wireSwitcher() {
  $("#project-switch").addEventListener("click", () => ($("#switcher").classList.contains("hidden") ? openSwitcher() : closeSwitcher()));
  $("#sw-close").addEventListener("click", closeSwitcher);
  $("#sw-search").addEventListener("input", renderSwitcher);
  $("#sw-search").addEventListener("keydown", (e) => {
    if (e.key === "Escape") closeSwitcher();
    if (e.key === "Enter") { const first = $("#sw-list .sw-item:not(.current)"); if (first) first.click(); }
  });
  $$("#sw-new-sim button").forEach((b) => b.addEventListener("click", () => { SW.sim = b.dataset.sim; $$("#sw-new-sim button").forEach((x) => x.classList.toggle("active", x === b)); }));
  $("#sw-new-go").addEventListener("click", createProject);
  $("#sw-new-name").addEventListener("keydown", (e) => { if (e.key === "Enter") createProject(); });
  document.addEventListener("keydown", (e) => { if (e.key === "Escape") closeSwitcher(); });
  window.addEventListener("beforeunload", (e) => { if (st() && st().project && st().project.dirty) { e.preventDefault(); e.returnValue = ""; } });
}

// ---------- robot library ----------
async function loadLibraryIds() {
  const lib = await api("/api/library");
  $("#lib-ids").replaceChildren(...lib.robots.filter((r) => !r.error).map((r) => h("option", { value: `lib://${r.id}` }, r.name)));
  return lib;
}

function hideLibrary() { $("#robot-library").classList.add("hidden"); $("#add-robot-row").classList.add("hidden"); }

async function showLibrary() {
  const box = $("#robot-library");
  box.classList.remove("hidden"); $("#add-robot-row").classList.remove("hidden");
  box.replaceChildren(h("div", { class: "lib-head" }, "Robot library…"));
  const lib = await loadLibraryIds();
  if (!lib.libraries.length) {
    box.replaceChildren(h("div", { class: "hint", style: "padding:8px" }, "No robot library: add a robots/ folder to the workspace (one folder per model, see examples/robots), or [library] paths in studio.toml. A file path works too:"));
    return;
  }
  const out = [];
  for (const d of lib.libraries) {
    const mine = lib.robots.filter((r) => r.library === d || r.folder.startsWith(d + "/"));
    out.push(h("div", { class: "lib-head" }, `${d} · ${mine.length}`));
    for (const r of mine) {
      const ref = `lib://${r.id}`, used = lib.used.includes(ref);
      out.push(h("div", { class: "lib-item", title: r.error || `${r.file}\n${r.source || ""}${r.license ? "\nlicense: " + r.license : ""}`,
        onclick: async () => { if (r.error) return toast("error", r.error); const res = await edit({ action: "add", kind: "robot", asset: ref, base: r.base, name: r.id }); if (res.ok) hideLibrary(); } },
        h("span", {}, h("span", { class: "n" }, r.name), " ", h("span", { class: "id" }, ref)),
        h("span", { class: "u" }, r.error ? "error" : used ? "in this project" : r.base || ""),
        h("span", { class: "d" }, r.error || r.description || r.file)));
    }
  }
  box.replaceChildren(...out);
}

// ---------- operating space ----------
const ENV = { point: "j5", n: 8000 };

async function runEnvelope() {
  if (!K.element || !K.frame) return;
  const b = $("#env-run"); b.disabled = true; b.replaceChildren(h("span", { class: "spin" }), " Computing…");
  const r = await api("/api/envelope", { element: K.element, frame: K.frame, n: ENV.n, point: ENV.point,
    collision: $("#env-col").checked, floor: $("#env-floor").checked, show: $("#env-show").checked });
  b.disabled = false; b.textContent = "Compute";
  if (r.ok) { K.env = { ...r.result, element: K.element, frame: K.frame }; renderEnvelope(); }
}

function renderEnvelope() {
  const e = K.env, box = $("#env-out");
  if (!e || e.element !== K.element) {
    box.replaceChildren(h("div", { class: "hint", style: "margin-top:6px" }, "Samples every joint of the chain over its limits (spread evenly, plus the arm plane's boundary so the reach is accurate), drops the configurations that collide, and plots where the point can be: the side view in the arm's own plane, the top view, and the region in 3D."));
    return;
  }
  const d = e.dims, mm = (v) => (v === null || v === undefined ? "–" : `${Math.round(1000 * v)} mm`);
  box.replaceChildren(
    h("div", { class: "metrics five", style: "margin-top:6px" },
      metric(mm(d.max_front), "reach in front"), metric(mm(d.max_back), "reach behind"),
      metric(mm(d.top), "highest (above the base)"), metric(mm(d.bottom), "lowest"),
      metric(`${e.volume.toFixed(2)} m³`, "volume (approx.)")),
    h("div", { class: "note" }, `${e.point} · ${e.joints.length} joints over their limits · ${e.kept} of ${e.count} configurations kept` +
      (e.collision ? (e.floor ? " (no self-collision, not through the floor)" : " (no self-collision)") : " (joint limits only)") +
      ` · joint 1 ${Math.round(d.j1_range_deg[0])}…${Math.round(d.j1_range_deg[1])}° · closest to axis 1 ${mm(d.min_radius)} · joint-2 axis ${mm(d.axis2_height)} above the base.`),
    h("div", { class: "chart", id: "env-side", style: "height:340px" }), h("div", { class: "chart", id: "env-top", style: "height:340px" }));
  if (typeof Plotly === "undefined") return;
  const cfg = { displayModeBar: false, responsive: true };
  const base = { font: { size: 11, family: "system-ui" }, paper_bgcolor: "#fff", plot_bgcolor: "#fff", showlegend: false };
  const k1000 = (a) => a.map((v) => 1000 * v);
  const r = k1000(e.r), z = k1000(e.z), x = k1000(e.x), y = k1000(e.y);
  const marker = { size: 3, color: z, colorscale: [[0, "#2c6fd1"], [1, "#d9853a"]], opacity: 0.5 };
  const zmin = Math.min(0, ...z), zmax = Math.max(...z), rmin = Math.min(...r), rmax = Math.max(...r);
  Plotly.react("env-side", [
    { type: "scattergl", mode: "markers", x: r, y: z, marker, hoverinfo: "skip" },
    { type: "scatter", mode: "lines", x: [0, 0], y: [zmin - 50, zmax + 50], line: { color: "#9ca3af", dash: "dot", width: 1 }, hoverinfo: "skip" },
    { type: "scatter", mode: "lines", x: [rmin - 50, rmax + 50], y: [0, 0], line: { color: "#6b7280", width: 1 }, hoverinfo: "skip" },
    { type: "scatter", mode: "markers", x: [0], y: [1000 * d.axis2_height], marker: { size: 9, color: "#c62828" }, hovertemplate: "joint 2 axis<extra></extra>" }],
    { ...base, margin: { l: 50, r: 10, t: 28, b: 40 }, title: { text: "Side view: each point in its own arm plane (mm)", font: { size: 12 } },
      xaxis: { title: "forward from axis 1 (negative: behind)", zeroline: false }, yaxis: { title: "height", scaleanchor: "x", zeroline: false },
      annotations: [{ x: 1000 * d.max_front, y: 1000 * d.axis2_height, text: `${Math.round(1000 * d.max_front)}`, showarrow: false, xanchor: "left", font: { color: "#1f4e8c" } },
        { x: -1000 * d.max_back, y: 1000 * d.axis2_height, text: `${Math.round(1000 * d.max_back)}`, showarrow: false, xanchor: "right", font: { color: "#1f4e8c" } }] }, cfg);
  Plotly.react("env-top", [
    { type: "scattergl", mode: "markers", x, y, marker, hoverinfo: "skip" },
    { type: "scatter", mode: "markers", x: [0], y: [0], marker: { size: 9, color: "#c62828" }, hovertemplate: "axis 1<extra></extra>" }],
    { ...base, margin: { l: 50, r: 10, t: 28, b: 40 }, title: { text: `Top view (mm): joint 1 ${Math.round(d.j1_range_deg[0])}…${Math.round(d.j1_range_deg[1])}°`, font: { size: 12 } },
      xaxis: { title: "forward at joint 1 = 0", zeroline: false }, yaxis: { title: "left", scaleanchor: "x", zeroline: false } }, cfg);
}

function wireEnvelope() {
  $("#env-run").addEventListener("click", runEnvelope);
  $$("#env-point button").forEach((b) => b.addEventListener("click", () => { ENV.point = b.dataset.p; $$("#env-point button").forEach((x) => x.classList.toggle("active", x === b)); }));
  $$("#env-n button").forEach((b) => b.addEventListener("click", () => { ENV.n = Number(b.dataset.n); $$("#env-n button").forEach((x) => x.classList.toggle("active", x === b)); }));
  $("#env-show").addEventListener("change", (e) => { if (K.env && K.env.element === K.element) { if (e.target.checked) runEnvelope(); else api("/api/envelope", { element: null }); } });
}

// ---------- your own IK solvers ----------
const lengthText = (m) => (m < 1e-6 ? `${(m * 1e9).toFixed(1)} nm` : m < 1e-3 ? `${(m * 1e6).toFixed(1)} µm` : `${(m * 1e3).toFixed(2)} mm`);
const isPlugin = () => true;   // every solver, built in or yours, is a solver file run the same way

async function loadSolvers() {
  const r = await api("/api/ik_solvers");
  K.solvers = r.solvers || []; K.solverDirs = r;
  renderSolverMenu();
}

function renderSolverMenu() {
  const sel = $("#kin-solver-sel");
  if (!sel) return;
  const list = K.solvers || [];
  const builtin = list.filter((x) => x.kind === "builtin"), mine = list.filter((x) => x.kind === "yours"),
    examples = list.filter((x) => x.kind === "example");
  const opt = (v, label, title) => h("option", { value: v, selected: K.solver === v, title: title || "" }, label);
  sel.replaceChildren(
    h("optgroup", { label: "Built in (studio/ik_solvers)" }, ...(builtin.length ? builtin.map((x) => opt(x.id, x.name, x.file)) : [opt("num", "Numerical: damped least squares")])),
    ...(mine.length ? [h("optgroup", { label: "Your solvers" }, ...mine.map((x) => opt(x.id, x.error ? `⚠ ${x.name}` : x.name, x.file)))] : []),
    ...(examples.length ? [h("optgroup", { label: "Examples (copy one to edit)" }, ...examples.map((x) => opt(x.id, x.name, x.file)))] : []));
  if (![...sel.options].some((o) => o.value === K.solver)) { K.solver = "num"; sel.value = "num"; }
  const cur = list.find((x) => x.id === K.solver);
  $("#kin-ik-hint").textContent = K.solver === "num" ? "damped least squares, within the joint limits"
    : K.solver === "all" ? "every exact configuration, checked with Pinocchio" : "your solver's solutions, checked with Pinocchio";
  $("#kin-solver-info").replaceChildren(...(cur ? [cur.description ? cur.description + " · " : "", h("code", {}, cur.file),
    cur.error ? h("div", { style: "color:var(--err)" }, cur.error) : cur.kind === "builtin" ? " · built in: the reference for yours" : " · reloaded when you save it"] : []));
  // the analytical solver always solves the full pose: the switch stays in its grid cell, disabled
  $("#kin-mode").classList.toggle("off", K.solver === "all");
  $("#kin-mode").title = K.solver === "all" ? "the analytical solver always solves position and orientation" : "";
}

async function solveWith() {   // any solver: the server solves, applies the best solution, and sends the table
  const b = $("#kin-solve"); b.disabled = true;
  const r = await api("/api/ik", { element: K.element, frame: K.frame, pos: K.target.pos, rpy_deg: K.orientation || K.solver === "all" ? K.target.rpy : null,
    orientation: K.orientation, check: $("#kin-check").checked, solver: K.solver });
  b.disabled = false;
  if (r.ok) { K.ik = r.result; renderIkResult(); kinRefreshSoon(0); }
}

function renderPluginResult(box) {
  const p = K.plugin || {}, out = [];
  if (K.bench) out.push(benchLine(K.bench));
  if (p.error) out.push(h("div", { class: "solver-log err" }, p.error));
  if (K.sols) {
    const tmp = h("div");
    if (K.sols.length) renderSolutions(tmp); else tmp.append(h("div", { class: "alert warning", style: "margin-top:8px" }, p.error ? "The solver raised an error." : "The solver returned no solution."));
    out.push(...tmp.childNodes);
    out.push(h("div", { class: "hint" }, `${p.ms !== undefined ? p.ms.toFixed(p.ms < 10 ? 2 : 0) + " ms" : ""}` + (p.calls ? ` · ${p.calls.fk} fk, ${p.calls.jacobian} jacobian calls` : "") +
      " · reached = within 0.1 mm" + (K.orientation ? " and 0.06°" : "") + ", checked with Pinocchio"));
  } else if (!K.bench) out.push(h("div", { class: "hint", style: "margin-top:6px" }, "Solve to run your solver from the current pose; Benchmark runs it on 30 random reachable targets."));
  if (p.log) out.push(h("div", { class: "solver-log", title: "what solve() printed" }, p.log));
  box.replaceChildren(...out);
}

const benchLine = (b) => h("div", { class: `alert ${b.success >= 0.99 ? "ok" : b.success >= 0.8 ? "warning" : "error"}`, style: "margin-top:8px" },
  h("b", {}, `${Math.round(100 * b.success)}% of ${b.targets} targets reached`),
  ` · median ${b.ms === null ? "–" : b.ms.toFixed(b.ms < 10 ? 2 : 0)} ms, slowest ${b.ms_max === null ? "–" : b.ms_max.toFixed(0)} ms · median error ${b.error_mm === null ? "–" : b.error_mm.toFixed(3)} mm` +
  (b.solutions > 1.01 ? ` · ${b.solutions.toFixed(1)} solutions each` : ""), b.error ? h("div", { class: "solver-log err" }, b.error) : null);

async function benchSolver() {
  const b = $("#kin-bench"); b.disabled = true; b.replaceChildren(h("span", { class: "spin" }), " Running…");
  const r = await api("/api/ik_bench", { element: K.element, frame: K.frame, solver: K.solver, n: 30, orientation: K.solver === "all" ? true : K.orientation });
  b.disabled = false; b.textContent = "Benchmark";
  if (!r.ok) return;
  K.bench = r;
  renderIkResult();
}

async function newSolver() {
  const name = prompt("Name of the new solver (a file in the workspace's ik_solvers/ folder, from the example):", "my solver");
  if (!name) return;
  const r = await api("/api/ik_new_solver", { name });
  if (!r.ok) return;
  await loadSolvers();
  K.solver = `file:${r.path}`; K.sols = null; K.plugin = null; K.bench = null;
  renderSolverMenu(); renderIkResult();
  toast("info", `Created ${r.path}: open it in your editor, change solve(), save, then Solve or Benchmark`);
}

// ---------- toasts ----------
function toast(kind, text, onclick) {
  const t = h("div", { class: `toast ${kind}`, onclick: () => { if (onclick) onclick(); t.remove(); } }, text);
  $("#toasts").append(t);
  setTimeout(() => t.remove(), kind === "error" ? 7000 : 3500);
}

// ---------- state and events ----------
function renderAllExplore() { renderFilters(); renderTree(); renderDetails(); renderParcelsCard(); }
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

async function loadState() {
  S.state = await api("/api/state");
  if (K.drag && !S.state.ik_target) K.drag = false;   // a rebuild removes the 3D target
  renderAll();
  if (S.tab === "kin") kinRefresh();
  fbCatalogRefresh();
}
// the Fieldbus tab's devices follow the project's edits (a sensor added, a conveyor removed, a banner's beams),
// saved or not; its channels as edited there stay
async function fbCatalogRefresh() {
  if (!FBUS.data || FBUS.path !== (st().project || {}).path) return;
  const sig = JSON.stringify((doc() || {}).elements || []);
  if (sig === FBUS.catalogSig) return;
  const first = FBUS.catalogSig === undefined;
  FBUS.catalogSig = sig;
  if (first) return;   // just loaded with them
  const r = await api("/api/fieldbus", { op: "catalog" });
  if (!r.ok || !FBUS.data) return;
  FBUS.data.devices = r.devices;
  if (S.tab === "fieldbus") renderFieldbus();
  fbPreview();
}

function onEvent(ev) {
  if (!S.state) return;
  const s = st();
  switch (ev.type) {
    case "state": loadState(); break;
    case "selection": {
      s.selection = ev.selection; S.editId = null;
      const sel = ev.selection;      // the explorer's element filter follows the selection
      const eid = !sel ? null : sel.kind === "link" ? (body(sel.body) || {}).element : sel.element;
      // the robot selector follows (a click on a robot in the 3D view picks it); Explore's "All" stays all
      if (eid && eid !== S.robot && !(S.robot === "*" && S.tab === "explore") && (s.elements || []).some((x) => x.id === eid && x.type === "robot")) setRobot(eid);
      renderTree(); renderDetails(); renderProject();
      if (S.tab === "fieldbus" && FBUS.data) renderFieldbusSignals();
      break;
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
      kinRefreshSoon();
      break;
    case "display": s.display = ev.display; if (ev.isolate !== undefined) s.isolate = ev.isolate; renderScene(); renderDetails(); renderProject(); break;
    case "mirror": s.mirror = ev.mirror; renderMirror(); if (s.report) renderMirrorReport(filterReport(s.report, checksRobot().el)); renderTree(); renderDetails(); break;
    case "report": loadState(); break;
    case "sim": {
      const wasPlaying = s.sim && s.sim.playing;
      s.sim = ev.sim;
      simHistoryPush(ev.sim);
      for (const v of ev.values || []) { const j = jointOf(v.element, v.name); if (j) j.value = v.value; }
      if (ev.ncontacts !== undefined) $("#sim-contacts").textContent = `${ev.ncontacts} contact${ev.ncontacts === 1 ? "" : "s"}`;
      renderSim();
      const sel = s.selection;
      if (wasPlaying !== s.sim.playing) renderDetails();   // the joint controls change meaning (target vs. value)
      else if (sel && sel.kind === "joint") updateJointInPlace(sel.element, sel.name);
      if ((ev.values || []).length) { updateTreeValues(); kinRefreshSoon(400); }
      break;
    }
    case "flow": s.flow = ev.flow; updateFlowLive(); break;
    case "external": s.external = ev.external; externalChanged(); break;
    case "tool": s.tool = ev.tool; renderToolStatus(); break;
    case "sketch": s.sketch = { active: ev.active, selection: ev.selection }; renderSketchManager(); break;
    case "toast": toast(ev.kind || "info", ev.text); break;
    case "ik":
      K.ik = ev.result;
      if (ev.target) setTargetFields(ev.target);          // from the 3D target
      if (ev.solutions) K.sols = ev.solutions;            // dragging with the analytical solver or yours
      if (ev.log !== undefined) K.plugin = { ms: ev.ms, log: ev.log, error: ev.plugin_error };
      renderIkResult(); kinRefreshSoon(); break;
    case "ik_target": s.ik_target = ev.target; break;
  }
}

// ---------- wiring ----------
function wire() {
  $$(".tab").forEach((t) => t.addEventListener("click", () => {
    $$(".tab").forEach((x) => x.classList.toggle("active", x === t));
    $$(".tabpane").forEach((p) => p.classList.toggle("active", p.id === "tab-" + t.dataset.tab));
    const left = S.tab;
    S.tab = t.dataset.tab;
    if (left === "designer" && S.tab !== "designer" && (S.layoutMode !== "view" || (st() && st().tool))) setLayoutMode("view");   // no sketch or place tool outside the Designer
    if (S.tab === "checks") resizeCharts();
    if (S.tab === "project") { S.ctrlKey = null; renderController(); }
    renderRobotBar();
    if (S.tab === "kin") kinRefresh();
    if (S.tab === "designer") renderProject();         // the category and kind filter is shared: show it as it is now
    if (S.tab === "explore") renderAllExplore();
    if (S.tab === "fieldbus") { if (!FBUS.data || FBUS.path !== st().project.path) fbLoad(); else renderFieldbus(); }
  }));
  $("#fb-search").addEventListener("input", () => renderFieldbusSignals());
  $("#fb-only").addEventListener("change", () => renderFieldbusSignals());
  $$("#type-seg button").forEach((b) => b.addEventListener("click", () => { S.type = b.dataset.type; renderAllExplore(); }));
  $("#el-search").addEventListener("input", (e) => { S.elSearch = e.target.value; renderProject(); });
  $("#search").addEventListener("input", (e) => { S.search = e.target.value; renderTree(); });
  $("#btn-reload").addEventListener("click", async (e) => {   // re-reads the file: unsaved edits go, the external programs restart
    if (!discardOk() || !externalsOk("Reload re-reads the project file and restarts")) return;
    e.target.disabled = true; await api("/api/reload", {}); e.target.disabled = false;
  });
  $("#btn-checks").addEventListener("click", async (e) => {
    const b = e.target; b.disabled = true; b.replaceChildren(h("span", { class: "spin" }), " Checking…");
    const el = checksRobot().el, robots = checksRobot().robots;
    const free = $("#checks-free").checked ? (el !== "*" ? el : robots.length === 1 ? robots[0].id : null) : null;
    if ($("#checks-free").checked && !free) toast("info", "Contact-free ranges: select one robot");
    await api("/api/checks", { free_ranges: free }); b.disabled = false; b.textContent = "Run checks";
  });
  $$("#mirror-normal button").forEach((b) => b.addEventListener("click", () => api("/api/mirror", { normal: b.dataset.n })));
  $("#mirror-on").addEventListener("change", (e) => api("/api/mirror", { enabled: e.target.checked }));
  $("#mirror-tol").addEventListener("change", (e) => api("/api/mirror", { tolerance: Number(e.target.value) / 1000 }));
  $$(".switch input[data-flag]").forEach((c) => c.addEventListener("change", () => api("/api/display", { [c.dataset.flag]: c.checked })));
  // physics
  $("#sim-play").addEventListener("click", () => api("/api/sim", { action: st().sim.playing ? "pause" : "play" }));
  $("#sim-step").addEventListener("click", () => api("/api/sim", { action: "step" }));
  $("#sim-gravity").addEventListener("change", (e) => api("/api/sim", { gravity: e.target.checked }));
  $("#sim-g").addEventListener("change", (e) => api("/api/sim", { g: Number(e.target.value) }));
  $("#sim-speed").addEventListener("change", (e) => api("/api/sim", { realtime: Number(e.target.value) }));
  $("#sim-plot").addEventListener("click", () => { SH.open = !SH.open; $("#sim-history").classList.toggle("hidden", !SH.open); renderSimHistory(); });
  $("#sh-close").addEventListener("click", () => { SH.open = false; $("#sim-history").classList.add("hidden"); });
  $("#sh-clear").addEventListener("click", () => { SH.pts = []; renderSimHistory(); });
  $("#sh-csv").addEventListener("click", simHistoryCsv);
  wireKin();
  wireSwitcher();
  wireDesign();
  wireEnvelope();
  // project tab
  $("#btn-undo").addEventListener("click", () => api("/api/undo", {}));
  $("#btn-redo").addEventListener("click", () => api("/api/redo", {}));
  $("#btn-save").addEventListener("click", async () => {
    if (!st().project.path) return filePrompt("saveas");
    const r = await api("/api/save", {}); if (r.ok) toast("info", `Saved ${r.path}`);
  });
  $("#btn-saveas").addEventListener("click", () => filePrompt("saveas"));
  $("#btn-open").addEventListener("click", openSwitcher);  // the workspace's projects
  $("#file-go").addEventListener("click", fileGo);
  $("#file-path").addEventListener("keydown", (e) => { if (e.key === "Enter") fileGo(); if (e.key === "Escape") $("#file-path-row").classList.add("hidden"); });
  $("#file-cancel").addEventListener("click", () => $("#file-path-row").classList.add("hidden"));
  $("#proj-name").addEventListener("change", (e) => { const v = e.target.value.trim(); if (v) edit({ action: "project", changes: { name: v } }); });
  $("#proj-desc").addEventListener("change", (e) => { if (e.target.value !== (doc().description || "")) edit({ action: "project", changes: { description: e.target.value.replace(/\s+$/, "") } }); });
  $$("#proj-sim button").forEach((b) => b.addEventListener("click", () => {
    if (b.dataset.sim === doc().simulator || !flowSwitchOk(b.dataset.sim, b.textContent)) return;
    toast("info", `Starting ${b.textContent}…`); edit({ action: "project", changes: { simulator: b.dataset.sim } });
  }));
  const addRobot = async () => { const a = $("#robot-asset").value.trim(); if (!a) return; const r = await edit({ action: "add", kind: "robot", asset: a }); if (r.ok) { hideLibrary(); $("#robot-asset").value = ""; } };
  $("#robot-go").addEventListener("click", addRobot);
  $("#robot-asset").addEventListener("keydown", (e) => { if (e.key === "Enter") addRobot(); if (e.key === "Escape") $("#add-robot-row").classList.add("hidden"); });
  $("#robot-cancel").addEventListener("click", hideLibrary);
  $$("#place-from button").forEach((b) => b.addEventListener("click", () => { S.placeFrom = b.dataset.f; renderLayoutTab(); if (S.placeKind) placeTool(S.placeKind); }));
  $("#lay-lock").addEventListener("change", (ev) => { S.viewLock = ev.target.checked; applyLock(); });
  $("#lay-new-sketch").addEventListener("click", () => api("/api/sketch", { new: true }));
  $("#lay-import").addEventListener("click", showLayoutRow);
  $("#place-reverse").addEventListener("change", (ev) => {   // a preview turns round; else the tool starts over
    if (st().tool && st().tool.pending) toolApi({ reverse: ev.target.checked }); else if (S.placeKind) placeTool(S.placeKind); });
  $("#place-yaw").addEventListener("change", () => { if (S.placeKind) placeTool(S.placeKind); });
  $$("#lay-mode button").forEach((b) => b.addEventListener("click", () => setLayoutMode(b.dataset.m)));
  $$("#lay-views button").forEach((b) => b.addEventListener("click", () => api("/api/view", { view: b.dataset.v })));
  $$("#lay-sketch-tools button").forEach((b) => b.addEventListener("click", () => sketchTool(b.dataset.t)));
  $("#lay-undo").addEventListener("click", () => undoRedo(false));
  $("#lay-clear").addEventListener("click", () => { const sk = (st().sketch && doc().elements.find((e) => e.id === st().sketch.active)) || doc().elements.find((e) => e.type === "layout" && !e.file); if (sk) removeElement(sk.id); });
  $("#tool-stop").addEventListener("click", stopTool);
  $("#tool-finish").addEventListener("click", () => toolApi({ finish: true }));
  $("#lay-input").addEventListener("keydown", async (ev) => {
    if (ev.key !== "Enter" || !ev.target.value.trim()) return;
    const r = await toolApi({ input: ev.target.value.trim() });
    if (r.ok) ev.target.value = "";
  });
  document.addEventListener("keydown", toolKeys);
  $("#tool-close").addEventListener("click", () => toolApi({ finish: true, close: true }));
  $("#rect-angle").addEventListener("change", () => { if (st().tool && st().tool.mode === "rect") sketchTool("rect"); });
  document.addEventListener("keydown", editKeys);
  document.addEventListener("keydown", (e) => { if (e.key === "Escape" && $("#layout-setup")) { e.stopPropagation(); closeLayoutSetup(); } }, true);
  $("#lay-redo").addEventListener("click", () => undoRedo(true));
  $("#tool-undo").addEventListener("click", () => undoRedo(false));
  $("#tool-redo").addEventListener("click", () => undoRedo(true));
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
