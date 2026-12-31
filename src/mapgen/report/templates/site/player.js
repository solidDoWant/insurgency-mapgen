"use strict";
// The replay player. All data comes from the JSON embedded in the page; every text from the run folder is
// written with textContent, never built into markup. Compare mode draws two checkpoints with one clock.
(function () {
  // A node that the page lacks (an older or newer page than this script) is stood in for by a detached one of the
  // same kind, so no step throws. The stand-in starts like the node of a fresh page.
  var STUBS = { "canvas-a": ["canvas"], "canvas-b": ["canvas"], timeline: ["canvas"], view3d: ["iframe"],
    "pick-a": ["select"], "pick-b": ["select"], "pick-episode": ["select"], "pick-map-filter": ["select"],
    "pick-bot": ["select"], "pick-side": ["select"], "log-player": ["select"], "wall-pin": ["select"],
    speed: ["select"], scrub: ["input", "range"], "past-end": ["input", "checkbox"], "show-shots": ["input", "checkbox"],
    "cam-eye": ["input", "checkbox"], "cam-follow": ["input", "checkbox", true], "layer-route": ["input", "checkbox", true],
    "layer-bot": ["input", "checkbox", true], "layer-target": ["input", "checkbox", true],
    "path-set": ["select"], legend: ["details"], "keys-help": ["dialog"] };
  var stubs = {};
  function byId(id) {
    var node = document.getElementById(id) || stubs[id];
    if (node) { return node; }
    var kind = STUBS[id] || ["div"];
    node = stubs[id] = document.createElement(kind[0]);
    if (kind[1]) { node.type = kind[1]; node.checked = !!kind[2]; }
    if (id === "speed") { node.add(new Option("1x", "1", true, true)); }
    // Some steps go to the parent and write the text after the node, so it has both.
    var parent = document.createElement("div");
    parent.appendChild(node); parent.appendChild(document.createTextNode(""));
    return node;
  }
  var holder = document.getElementById("player-data");
  var root = document.getElementById("player");
  if (!holder || !root) { return; }
  var DATA = JSON.parse(holder.textContent);
  var T = UI.texts("player"), fill = UI.fill;
  var CAN_REBUILD = root.getAttribute("data-rebuild") === "yes";
  var query = new URLSearchParams(location.search);
  // Without a 3D viewer beside the page only the 2D view is offered; `viewer=` in the address names one.
  var HAS_3D = root.getAttribute("data-has-3d") !== "no" || query.has("viewer");
  var checkpoints = DATA.checkpoints;
  // The live server embeds no replay: the list comes from `api/replays/index.json`, each checkpoint from
  // `api/replays/step-N.json` when it is chosen. A checkpoint of that list is `loaded` once its data is here.
  var LAZY = root.getAttribute("data-lazy") === "yes";
  if (!LAZY) { checkpoints.forEach(function (ck) { ck.loaded = true; }); }
  var picks = { a: byId("pick-a"), b: byId("pick-b"),
    episode: byId("pick-episode"), map: byId("pick-map-filter") };
  var scrub = byId("scrub");
  var speed = byId("speed");
  var playButton = byId("play");
  var frameText = byId("frame-text");
  var pickBot = byId("pick-bot");
  var pickSide = byId("pick-side");
  var rebuild = document.getElementById("rebuild");
  var inspectorNote = byId("inspector-note");
  var fieldsBox = byId("inspector-fields");
  var timelineBox = byId("timeline-box");
  var headerLine = byId("header-line");
  var headerTask = byId("header-task");
  var headerResult = byId("header-result");
  var timeline = byId("timeline");
  var marksBox = byId("marks");
  var pastEnd = byId("past-end");
  var endStrip = byId("end-strip");
  var endLive = byId("end-live");
  var endFrozen = byId("end-frozen");
  var endNote = byId("end-note");
  var BOT_NAMES = [T.bot_0, T.bot_1];
  function namesOf(ep) {
    if (!ep || !ep.players) { return BOT_NAMES; }
    var ids = idsOf(ep.players);
    return ep.players.list.map(function (p, i) {
      return fill(p.model ? T.bot_name_model : T.bot_name, { id: ids[i], team: sideOf(ep.players, p) });
    });
  }
  // A0, A1, ... for the attacking team and D0, D1, ... for the defending one, in the order of the list. The 3D viewer
  // names the players the same way.
  function idsOf(pl) {
    var n = { A: 0, D: 0 };
    return pl.list.map(function (p) { var side = p.team === pl.attacking_team ? "A" : "D"; return side + n[side]++; });
  }
  var LEAN_DEADZONE = 0.05;
  function leanOf(p, i) {
    return p.lean && typeof p.lean[i] === "number" ? p.lean[i] : 0;
  }
  // "L", "R" or nothing.
  function leanSide(p, i) {
    var v = p.alive[i] ? leanOf(p, i) : 0;
    return v < -LEAN_DEADZONE ? "L" : v > LEAN_DEADZONE ? "R" : "";
  }
  function leanLabel(p, i) { return { L: T.lean_left, R: T.lean_right }[leanSide(p, i)] || ""; }
  // "RLD" while reloading, "EMPTY" with no round in the magazine; nothing when the replay holds neither.
  function badgeOf(p, i) {
    if (!p.alive[i]) { return ""; }
    if (p.reload_kind && p.reload_kind[i]) { return T.tag_reload; }
    return p.clip && p.clip[i] === 0 && !(p.clip_size && p.clip_size[i] === 0) ? T.tag_empty : "";
  }
  function sideOf(pl, p) { return p.team === pl.attacking_team ? "attacker" : "defender"; }
  function teamColour(pl, p) { return p.team === pl.attacking_team ? "#2f8cff" : "#ff3b3b"; }
  var STANCE_NAMES = [T.stand, T.crouch, T.prone];
  // Where the round stands at frame `i`: the outcome, the objective and who is alive.
  function playersText(ep, i) {
    var pl = ep.players, n = pl.objectives.length, stage = pl.stage[i];
    var count = function (side) {
      var all = pl.list.filter(function (p) { return sideOf(pl, p) === side; });
      return fill(T.alive_of, { alive: all.filter(function (p) { return p.alive[i]; }).length, all: all.length });
    };
    var model = pl.list.filter(function (p) { return p.model; });
    var modelText = model.length > 1 ?
      fill(T.model_alive, { alive: model.filter(function (p) { return p.alive[i]; }).length, all: model.length }) :
      model.length ? (model[0].alive[i] ? STANCE_NAMES[model[0].stance[i]] || T.stand : T.dead) : "";
    return fill(modelText ? T.score_model : T.score, { outcome: pl.outcome, model: modelText,
      objective: stage < n ? fill(T.score_objective, { letter: String.fromCharCode(65 + stage), count: n,
        percent: Math.round(pl.progress[i] * 100) }) : T.score_all_taken,
      attackers: count("attacker"), defenders: count("defender") });
  }
  // "A · 42%" for the active objective, "A ✓" for a taken one, else its letter; the 3D view writes the same.
  function objectiveText(pl, k, i) {
    var letter = String.fromCharCode(65 + k);
    return k < pl.stage[i] ? letter + " \u2713" : k > pl.stage[i] ? letter :
      letter + " \u00b7 " + Math.round(Math.max(0, Math.min(1, pl.progress[i])) * 100) + "%";
  }
  // The places a name can move to when another one is in the way, nearest first, as [columns, rows].
  var TAG_PLACES = [];
  for (var row = -3; row <= 6; row++) { for (var col = -3; col <= 3; col++) { TAG_PLACES.push([col, row]); } }
  TAG_PLACES.sort(function (a, b) {
    return Math.hypot(a[0] * 2, a[1]) - Math.hypot(b[0] * 2, b[1]) || b[1] - a[1] || b[0] - a[0];
  });
  // Writes the names so that none covers another or the label of an objective: the picked player first, then the living, then the dead. A name that
  // had to move has a line to its player. Yellow is reloading or empty; the picked player's name says more.
  function drawNames(g, pl, i, points, picked, labels) {
    var ids = idsOf(pl), placed = [], rank = function (k) { return k === picked ? 0 : pl.list[k].alive[i] ? 1 : 2; };
    var order = pl.list.map(function (_, k) { return k; }).sort(function (a, b) { return rank(a) - rank(b) || a - b; });
    g.textBaseline = "middle"; g.textAlign = "left";
    order.forEach(function (k) {
      var p = pl.list[k], badge = badgeOf(p, i), big = k === picked, lean = p.stance[i] === 2 ? "" : leanSide(p, i);
      var text = ids[k] + (big && p.alive[i] ? " " + "SCP".charAt(p.stance[i]) : "") + (big && lean ? " " + lean : "") +
        (big && badge ? " " + badge : "");
      g.font = big ? "700 13px sans-serif" : "600 10px sans-serif";
      var w = g.measureText(text).width + 7, h = big ? 18 : 13, x = points[k][0] + 9, y = points[k][1] - 11 - h / 2, box = null;
      box = UI.freeBox(TAG_PLACES, function (place) {
        return { x: x + place[0] * (w + 1), y: y - place[1] * (h + 1), w: w, h: h, bot: k, text: text };
      }, labels.concat(placed));
      placed.push(box);
      if (Math.abs(box.x - x) + Math.abs(box.y - y) > h + 2) {
        line(g, [points[k], [box.x + (box.x < points[k][0] ? w : 0), box.y + h / 2]], "rgba(255,255,255,.6)", 1);
      }
    });
    placed.forEach(function (b) {
      var p = pl.list[b.bot], big = b.bot === picked;
      g.font = big ? "700 13px sans-serif" : "600 10px sans-serif";
      g.fillStyle = "rgba(10,12,16,.78)"; g.fillRect(b.x, b.y, b.w, b.h);
      g.fillStyle = teamColour(pl, p); g.fillRect(b.x, b.y, 2, b.h);
      if (big) { g.strokeStyle = PICK_COLOUR; g.lineWidth = 1.5; g.strokeRect(b.x, b.y, b.w, b.h); }
      g.fillStyle = !p.alive[i] ? "#999" : badgeOf(p, i) ? "#ffd60a" : "#fff";
      g.fillText(b.text, b.x + 4, b.y + b.h / 2 + 0.5);
    });
    return placed;
  }
  var PICK_COLOUR = "#19e6ff"; // the ring, the name frame and the spread of the picked player, as in 3D
  // The spread of the picked player's weapon in degrees from the aim to the edge, or null.
  function spreadOf(pl, p, i) {
    var w = p.alive[i] && p.weapon && pl.weapons && pl.weapons[p.weapon[i]];
    return w && w.spread > 0 && w.spread < 90 ? w.spread : null;
  }
  var CONE_LENGTH = 1500;
  function drawSpread(g, p, i, spread, at, scale) {
    var a = -p.yaw[i] * Math.PI / 180, half = spread * Math.PI / 180, far = CONE_LENGTH * scale;
    g.beginPath(); g.moveTo(at[0], at[1]); g.arc(at[0], at[1], far, a - half, a + half); g.closePath();
    g.fillStyle = "rgba(25,230,255,.25)"; g.fill(); g.strokeStyle = PICK_COLOUR; g.lineWidth = 1; g.stroke();
  }
  function edgeKey3d(a, b) {
    var ka = a[0] + "," + a[1] + "," + a[2], kb = b[0] + "," + b[1] + "," + b[2];
    return ka < kb ? ka + "|" + kb : kb + "|" + ka;
  }
  function drawObjectivePolygons(g, polys, active, progress, to, text) {
    var items = [], edgeCounts = {}, zMin = Infinity, zMax = -Infinity;
    var minX = Infinity, minY = Infinity, maxX = -Infinity, maxY = -Infinity;
    polys.forEach(function (quad) {
      if (!quad || quad.length < 3) { return; }
      var qz = 0, pts = [];
      for (var k = 0; k < quad.length; k++) {
        var p = quad[k], q = quad[(k + 1) % quad.length], s = to(p);
        qz += p[2]; pts.push(s);
        if (s[0] < minX) { minX = s[0]; } if (s[0] > maxX) { maxX = s[0]; }
        if (s[1] < minY) { minY = s[1]; } if (s[1] > maxY) { maxY = s[1]; }
        var key = edgeKey3d(p, q);
        edgeCounts[key] = (edgeCounts[key] || 0) + 1;
      }
      qz /= quad.length;
      if (qz < zMin) { zMin = qz; } if (qz > zMax) { zMax = qz; }
      items.push({ quad: quad, pts: pts, qz: qz });
    });
    if (!items.length) { return null; }
    items.sort(function (a, b) { return a.qz - b.qz; });
    var multiFloor = zMax - zMin > 64, zMid = (zMin + zMax) / 2;
    items.forEach(function (item) {
      var isLower = multiFloor && item.qz < zMid;
      g.beginPath();
      g.moveTo(item.pts[0][0], item.pts[0][1]);
      for (var k = 1; k < item.pts.length; k++) { g.lineTo(item.pts[k][0], item.pts[k][1]); }
      g.closePath();
      g.fillStyle = active ? (isLower ? "rgba(255,176,32,.20)" : "rgba(255,214,10,.26)") :
        (isLower ? "rgba(255,255,255,.04)" : "rgba(255,255,255,.07)");
      g.fill();
    });
    items.forEach(function (item) {
      var isLower = multiFloor && item.qz < zMid;
      g.beginPath();
      for (var k = 0; k < item.quad.length; k++) {
        var p = item.quad[k], q = item.quad[(k + 1) % item.quad.length];
        if (edgeCounts[edgeKey3d(p, q)] === 1) {
          var a = item.pts[k], b = item.pts[(k + 1) % item.pts.length];
          g.moveTo(a[0], a[1]); g.lineTo(b[0], b[1]);
        }
      }
      g.setLineDash(isLower ? [5, 3] : []);
      g.strokeStyle = active ? (isLower ? "#ffb020" : "#ffd60a") :
        (isLower ? "rgba(255,255,255,.35)" : "rgba(255,255,255,.55)");
      g.lineWidth = active ? (isLower ? 2 : 2.5) : 1.5;
      g.stroke();
    });
    g.setLineDash([]);
    var cx = (minX + maxX) / 2, labelY = minY - 7;
    if (active && progress > 0) {
      var bw = Math.max(44, Math.min(maxX - minX, 90));
      g.fillStyle = "rgba(0,0,0,.75)"; g.fillRect(cx - bw / 2 - 1, minY - 10, bw + 2, 6);
      g.fillStyle = "#ffd60a"; g.fillRect(cx - bw / 2, minY - 9, bw * Math.max(0, Math.min(1, progress)), 4);
      labelY = minY - 13;
    }
    g.font = "600 12px sans-serif"; g.textBaseline = "bottom"; g.textAlign = "center";
    g.lineJoin = "round"; g.strokeStyle = "#000"; g.lineWidth = 3; g.strokeText(text, cx, labelY);
    var wide = g.measureText(text).width + 4;
    g.fillStyle = active ? "#ffd60a" : "#ddd"; g.fillText(text, cx, labelY); g.textAlign = "left";
    return { x: cx - wide / 2, y: labelY - 14, w: wide, h: 15 };
  }
  function drawObjectives(g, pl, i, to, scale) {
    var labels = [];
    pl.objectives.forEach(function (z, k) {
      var active = k === pl.stage[i], text = objectiveText(pl, k, i);
      var polys = pl.objective_polygons && pl.objective_polygons[k];
      if (polys && polys.length) {
        var box = drawObjectivePolygons(g, polys, active, pl.progress[i], to, text);
        if (box) { labels.push(box); return; }
      }
      var kind = pl.objective_kinds && pl.objective_kinds[k];
      var c = to(z), r = Math.max(z[3] * scale, 10);
      g.beginPath(); g.arc(c[0], c[1], r, 0, 2 * Math.PI);
      if (active) { g.fillStyle = "rgba(255,214,10,.18)"; g.fill(); }
      g.strokeStyle = active ? "#ffd60a" : "rgba(255,255,255,.5)"; g.lineWidth = active ? 2.5 : 1.5; g.stroke();
      if (kind === "cache") {
        var d = Math.max(4, Math.min(r * 0.5, 7));
        g.beginPath(); g.moveTo(c[0], c[1] - d); g.lineTo(c[0] + d, c[1]);
        g.lineTo(c[0], c[1] + d); g.lineTo(c[0] - d, c[1]); g.closePath();
        g.fillStyle = active ? "#ff9d00" : "rgba(255,180,100,.6)"; g.fill();
        g.strokeStyle = "#000"; g.lineWidth = 1; g.stroke();
      }
      if (active && pl.progress[i] > 0) {
        g.beginPath(); g.arc(c[0], c[1], r + 5, -Math.PI / 2, -Math.PI / 2 + 2 * Math.PI * pl.progress[i]);
        g.strokeStyle = "#ffd60a"; g.lineWidth = 5; g.stroke();
      }
      g.font = "600 12px sans-serif"; g.textBaseline = "bottom"; g.textAlign = "center";
      g.lineJoin = "round"; g.strokeStyle = "#000"; g.lineWidth = 3; g.strokeText(text, c[0], c[1] - r - 7);
      var wide = g.measureText(text).width + 4;
      labels.push({ x: c[0] - wide / 2, y: c[1] - r - 21, w: wide, h: 15 });
      g.fillStyle = active ? "#ffd60a" : "#ddd"; g.fillText(text, c[0], c[1] - r - 7); g.textAlign = "left";
    });
    return labels;
  }
  var ORD_NAMES = ["none", "frag", "smoke", "flash", "incendiary", "c4", "rocket", "gl_40mm_he", "gl_40mm_smoke"];
  var ORD_STYLES = {
    frag: { color: "#ff595e", label: "FRG", shape: "circle", radius: 750, damage: 160 },
    smoke: { color: "#b8c4cc", label: "SMK", shape: "dashed", radius: 160, damage: 0 },
    flash: { color: "#fff066", label: "FLS", shape: "star", radius: 600, damage: 0 },
    incendiary: { color: "#ff7b00", label: "INC", shape: "tri", radius: 240, damage: 100 },
    c4: { color: "#d946ef", label: "C4", shape: "square", radius: 420, damage: 260 },
    rocket: { color: "#ff2e63", label: "RKT", shape: "diamond", radius: 1000, damage: 230 },
    gl_40mm_he: { color: "#f59e0b", label: "40HE", shape: "hex", radius: 600, damage: 170 },
    gl_40mm_smoke: { color: "#7dd3fc", label: "40SMK", shape: "ringhex", radius: 160, damage: 0 }
  };
  function ordStyle(kind) { return ORD_STYLES[kind] || ORD_STYLES.frag; }
  function ordTitle(kind) { return T["ord_" + kind] || kind; }
  function drawPoly(g, cx, cy, r, sides, rot) {
    g.beginPath();
    for (var s = 0; s < sides; s++) {
      var ang = rot + (s * 2 * Math.PI) / sides;
      var x = cx + Math.cos(ang) * r, y = cy + Math.sin(ang) * r;
      if (s === 0) { g.moveTo(x, y); } else { g.lineTo(x, y); }
    }
    g.closePath();
  }
  function drawOrdnanceIcon(g, at, style) {
    var x = at[0], y = at[1];
    g.save();
    g.fillStyle = style.color;
    g.strokeStyle = "#000";
    g.lineWidth = 1.5;
    if (style.shape === "square") {
      g.fillRect(x - 5, y - 5, 10, 10);
      g.strokeRect(x - 5, y - 5, 10, 10);
    } else if (style.shape === "tri") {
      drawPoly(g, x, y, 6.5, 3, -Math.PI / 2);
      g.fill(); g.stroke();
    } else if (style.shape === "diamond") {
      g.beginPath();
      g.moveTo(x, y - 7); g.lineTo(x + 5, y); g.lineTo(x, y + 7); g.lineTo(x - 5, y);
      g.closePath(); g.fill(); g.stroke();
    } else if (style.shape === "star") {
      g.beginPath();
      for (var k = 0; k < 8; k++) {
        var r = k % 2 === 0 ? 7 : 3, ang = (k * Math.PI) / 4;
        var px = x + Math.cos(ang) * r, py = y + Math.sin(ang) * r;
        if (k === 0) { g.moveTo(px, py); } else { g.lineTo(px, py); }
      }
      g.closePath(); g.fill(); g.stroke();
    } else if (style.shape === "hex" || style.shape === "ringhex") {
      drawPoly(g, x, y, 6, 6, 0);
      g.fill(); g.stroke();
      if (style.shape === "ringhex") {
        g.beginPath(); g.arc(x, y, 9, 0, 2 * Math.PI);
        g.strokeStyle = style.color; g.lineWidth = 1.5; g.stroke();
      }
    } else {
      g.beginPath(); g.arc(x, y, 5.5, 0, 2 * Math.PI);
      g.fill();
      if (style.shape === "dashed") { g.setLineDash([3, 2]); }
      g.stroke();
    }
    g.restore();
    g.save();
    g.font = "700 9px sans-serif"; g.textAlign = "center"; g.textBaseline = "bottom";
    g.lineJoin = "round"; g.strokeStyle = "#000"; g.lineWidth = 2.5;
    g.strokeText(style.label, x, y - 8);
    g.fillStyle = style.color; g.fillText(style.label, x, y - 8);
    g.restore();
  }
  function drawOrdnance(g, pl, i, to, scale) {
    if (pl.smokes && pl.smokes[i]) {
      pl.smokes[i].forEach(function (pt) {
        var c = to(pt), r = Math.max(12, 96 * scale);
        g.save();
        g.beginPath(); g.arc(c[0], c[1], r, 0, 2 * Math.PI);
        g.fillStyle = "rgba(184,196,204,0.32)"; g.fill();
        g.setLineDash([5, 4]); g.strokeStyle = "rgba(220,230,238,0.75)"; g.lineWidth = 1.5; g.stroke();
        g.restore();
      });
    }
    if (pl.fires && pl.fires[i]) {
      pl.fires[i].forEach(function (pt) {
        var c = to(pt), r = Math.max(10, 64 * scale);
        g.save();
        g.beginPath(); g.arc(c[0], c[1], r, 0, 2 * Math.PI);
        g.fillStyle = "rgba(255,100,0,0.38)"; g.fill();
        g.strokeStyle = "#ffae00"; g.lineWidth = 1.5; g.stroke();
        g.restore();
      });
    }
    var pickup = pl.pickup_order && pl.pickup_order[i];
    if (pickup && pickup.pos) {
      var pc = to(pickup.pos), done = pickup.status === "completed";
      g.save();
      g.fillStyle = done ? "rgba(0,212,170,0.35)" : "#00d4aa";
      g.strokeStyle = "#000"; g.lineWidth = 1.5;
      g.beginPath();
      g.moveTo(pc[0], pc[1] - 8); g.lineTo(pc[0] + 8, pc[1]);
      g.lineTo(pc[0], pc[1] + 8); g.lineTo(pc[0] - 8, pc[1]);
      g.closePath(); g.fill(); g.stroke();
      var pLabel = (pickup.ordnance_kind ? ordStyle(pickup.ordnance_kind).label : pickup.item_kind.toUpperCase()) +
        (done ? " \u2713" : "");
      g.font = "700 9px sans-serif"; g.textAlign = "center"; g.textBaseline = "bottom";
      g.lineJoin = "round"; g.strokeStyle = "#000"; g.lineWidth = 2.5;
      g.strokeText(pLabel, pc[0], pc[1] - 10);
      g.fillStyle = "#00d4aa"; g.fillText(pLabel, pc[0], pc[1] - 10);
      g.restore();
    }
    if (pl.explosions && pl.explosions[i]) {
      pl.explosions[i].forEach(function (ex) {
        var c = to(ex.pos), st = ordStyle(ex.kind), r = Math.max(14, (st.radius || 72) * scale);
        g.save();
        g.beginPath(); g.arc(c[0], c[1], r, 0, 2 * Math.PI);
        if (st.damage > 0) {
          var lethalFrac = Math.max(0.05, Math.min(0.95, 1 - 100 / st.damage));
          var midFrac = Math.max(lethalFrac + 0.05, Math.min(0.98, 1 - 50 / st.damage));
          var grad = g.createRadialGradient(c[0], c[1], 0, c[0], c[1], r);
          grad.addColorStop(0, "rgba(255,32,32,0.52)");
          grad.addColorStop(lethalFrac, "rgba(255,68,34,0.34)");
          grad.addColorStop(midFrac, "rgba(255,165,0,0.20)");
          grad.addColorStop(1, "rgba(255,220,60,0.04)");
          g.fillStyle = grad;
        } else {
          g.fillStyle = st.color + "33";
        }
        g.fill();
        g.strokeStyle = st.color; g.lineWidth = 1.8; g.stroke();
        if (st.damage > 100) {
          var rLethal = r * (1 - 100 / st.damage);
          g.beginPath(); g.arc(c[0], c[1], rLethal, 0, 2 * Math.PI);
          g.setLineDash([4, 3]); g.strokeStyle = "rgba(255,40,40,0.85)"; g.lineWidth = 1.5; g.stroke();
          g.setLineDash([]);
        }
        g.font = "700 10px sans-serif"; g.textAlign = "center"; g.textBaseline = "middle";
        g.lineJoin = "round"; g.strokeStyle = "#000"; g.lineWidth = 3;
        g.strokeText(st.label, c[0], c[1]);
        g.fillStyle = "#fff"; g.fillText(st.label, c[0], c[1]);
        g.restore();
      });
    }
    if (pl.ordnance && pl.ordnance[i]) {
      pl.ordnance[i].forEach(function (item) {
        drawOrdnanceIcon(g, to(item.pos), ordStyle(item.kind));
      });
    }
  }
  // Every player at frame `i`, the dead first so that the living lie on top. Returns their screen points.
  // Standing is a disc, crouched a small disc in a ring, prone a long body with a head along the view, dead a cross.
  function drawPlayers(g, pl, i, to, picked, labels) {
    var points = pl.list.map(function (p) { return to(p.track[i]); });
    var order = pl.list.map(function (_, k) { return k; }).sort(function (a, b) { return pl.list[a].alive[i] - pl.list[b].alive[i]; });
    order.forEach(function (k) {
      var p = pl.list[k], at = points[k], colour = teamColour(pl, p);
      var a = p.yaw[i] * Math.PI / 180, dx = Math.cos(a), dy = -Math.sin(a);
      var along = function (d) { return [at[0] + d * dx, at[1] + d * dy]; };
      if (p.model) { dot(g, at, "#fff", p.stance[i] === 2 && p.alive[i] ? 15 : 12, true); }
      if (!p.alive[i]) {
        g.globalAlpha = 0.6;
        [["#000", 5], [colour, 2.5]].forEach(function (s) {
          line(g, [[at[0] - 6, at[1] - 6], [at[0] + 6, at[1] + 6]], s[0], s[1]);
          line(g, [[at[0] - 6, at[1] + 6], [at[0] + 6, at[1] - 6]], s[0], s[1]);
        });
        g.globalAlpha = 1;
        return;
      }
      var lean = p.stance[i] === 2 ? 0 : leanOf(p, i);
      var leanShift = Math.abs(lean) > LEAN_DEADZONE ? lean * 5 : 0;
      var rx = -dy, ry = dx;
      var origin = leanShift ? [at[0] + leanShift * rx, at[1] + leanShift * ry] : at;
      var fromOrigin = function (d) { return [origin[0] + d * dx, origin[1] + d * dy]; };
      if (p.shot[i]) { line(g, [origin, fromOrigin(55)], "#fff36b", 2); }
      g.lineCap = "round";
      if (p.stance[i] === 2) {
        line(g, [along(-11), along(7)], "#000", 10);
        line(g, [along(-11), along(7)], colour, 7);
        g.beginPath(); g.arc(at[0] + 13 * dx, at[1] + 13 * dy, 4, 0, 2 * Math.PI);
      } else {
        line(g, [origin, fromOrigin(17)], "#000", 4);
        line(g, [origin, fromOrigin(17)], colour, 2);
        g.beginPath(); g.arc(at[0], at[1], p.stance[i] === 1 ? 4.5 : 7, 0, 2 * Math.PI);
      }
      g.lineCap = "butt";
      g.fillStyle = colour; g.fill(); g.strokeStyle = "#000"; g.lineWidth = 1.5; g.stroke();
      if (leanShift) {
        // A white wedge on the side it leans to.
        var out = lean < 0 ? -1 : 1, side = function (d, f) { return [at[0] + out * d * rx + f * dx, at[1] + out * d * ry + f * dy]; };
        var tip = side(9 + 7 * Math.abs(lean), 0), front = side(7, 6), back = side(7, -6);
        g.beginPath(); g.moveTo(tip[0], tip[1]); g.lineTo(front[0], front[1]); g.lineTo(back[0], back[1]); g.closePath();
        g.fillStyle = "#fff"; g.fill(); g.strokeStyle = "#000"; g.lineWidth = 1.5; g.stroke();
      }
      if (p.stance[i] === 1) { dot(g, at, colour, 8.5, true); }
    });
    // The names go on top of every body.
    if (picked !== null) { dot(g, points[picked], "#000", 14, true); dot(g, points[picked], PICK_COLOUR, 12, true); }
    g.canvas._tags = drawNames(g, pl, i, points, picked, labels);
    return points;
  }
  // How the match stands at frame `i`, short: it goes in the strip at the top and, when two are compared, above each map.
  function matchParts(view, i) {
    var pl = view.ep.players, n = pl.objectives.length, stage = pl.stage[i];
    var count = function (text, side) {
      var all = pl.list.filter(function (p) { return sideOf(pl, p) === side; });
      return fill(text, { alive: all.filter(function (p) { return p.alive[i]; }).length, all: all.length });
    };
    return [["", stage < n ? fill(T.banner_objective, { letter: String.fromCharCode(65 + stage), count: n,
      percent: Math.round(pl.progress[i] * 100) }) : T.banner_all_taken],
    ["attacker", count(T.banner_attackers, "attacker")], ["defender", count(T.banner_defenders, "defender")]].concat(
      i >= view.ep.bot.length - 1 ? [["", pl.outcome]] : []);
  }
  // The held weapon: its name and its basic stats as [name, value]; null when the replay names no weapon for the
  // player's row.
  function weaponOf(pl, p, i) {
    var w = p.weapon && pl.weapons && pl.weapons[p.weapon[i]];
    if (!w) { return null; }
    var stats = [];
    if (w["class"]) { stats.push([T.gun_class, w["class"].replace(/_/g, " ")]); }
    if (w.ammo) { stats.push([T.gun_ammo, w.ammo]); }
    if (w.clip) { stats.push([T.gun_magazine, String(w.clip)]); }
    if (w.rpm) { stats.push([T.gun_rate, fill(T.gun_rpm, { rpm: w.rpm })]); }
    if (w.fire_modes) { stats.push([T.gun_modes, w.fire_modes.join(", ")]); }
    if (w.pellets > 1) { stats.push([T.gun_pellets, String(w.pellets)]); }
    if (w.spread !== undefined) { stats.push([T.gun_spread, w.spread + "°"]); }
    return { name: w.name.replace(/^weapon_/, ""), stats: stats };
  }
  function setText(node, text) { if (node.textContent !== text) { node.textContent = text; } }
  function setMeter(id, share, text) {
    var box = byId(id), fill = box.querySelector(".fill"), value = box.querySelector(".v");
    if (!fill || !value) { return; }
    fill.style.width = Math.round(Math.max(0, Math.min(1, share)) * 100) + "%";
    setText(value, text);
  }
  var card = byId("bot-card"), cardSpec = byId("card-spec"), specOf = "";
  function drawCard(ep, k, i) {
    var pl = ep.players, p = pl.list[k], alive = !!p.alive[i], badge = badgeOf(p, i), lean = leanLabel(p, i);
    setText(byId("card-id"), idsOf(pl)[k]);
    setText(byId("card-team"), sideOf(pl, p) === "attacker" ? "Attacker" : "Defender");
    card.className = sideOf(pl, p) + (alive ? "" : " dead");
    byId("card-model").hidden = !p.model;
    setMeter("card-hp", alive && p.health ? p.health[i] / 100 : 0,
      !alive ? T.dead : p.health ? String(Math.round(p.health[i])) : T.not_recorded);
    var clip = p.clip ? p.clip[i] : null, size = p.clip_size ? p.clip_size[i] : 0;
    setMeter("card-ammo", alive && clip !== null && size ? clip / size : 0,
      clip === null ? T.not_recorded : !alive ? "" : clip + (size ? "/" + size : "") + (p.reserve ? " + " + p.reserve[i] : ""));
    setText(byId("card-stance"), alive ? STANCE_NAMES[p.stance[i]] || T.stand : T.dead);
    setText(byId("card-lean"), lean || T.lean_none);
    byId("card-lean").classList.toggle("off", !lean);
    setText(byId("card-speed"), fill(T.speed, { speed: p.speed && alive ? Math.round(p.speed[i]) : "–" }));
    setText(byId("card-badge"), badge === T.tag_reload ? T.reloading : badge ? T.empty : "");
    var utilCode = p.directive_utility_kind ? p.directive_utility_kind[i] : 0;
    var utilKind = utilCode > 0 && utilCode < ORD_NAMES.length ? ORD_NAMES[utilCode] : null;
    var utilChip = byId("card-utility"), pickupChip = byId("card-pickup"), ordersRow = byId("card-orders");
    if (utilChip && pickupChip && ordersRow) {
      utilChip.hidden = !utilKind;
      if (utilKind) { setText(utilChip, fill(T.card_utility, { kind: ordTitle(utilKind) })); }
      var pickup = pl.pickup_order && pl.pickup_order[i];
      pickupChip.hidden = !pickup;
      if (pickup) {
        var pItem = pickup.ordnance_kind ? ordTitle(pickup.ordnance_kind) : pickup.item_kind;
        var pStat = pickup.status === "completed" ? T.pickup_completed : T.pickup_active;
        setText(pickupChip, fill(T.card_pickup, { item: pItem, status: pStat }));
      }
      ordersRow.hidden = !utilKind && !pickup;
    }
    var cone = byId("card-cone"), known = spreadOf(pl, p, i) !== null;
    cone.disabled = !known;
    cone.title = known ? T.cone_show : alive ? T.cone_unknown : "";
    var gun = weaponOf(pl, p, i), key = JSON.stringify(gun);
    if (specOf === key) { return; }
    specOf = key;
    setText(byId("card-weapon"), gun ? gun.name : T.no_weapon);
    byId("card-weapon").disabled = !gun || !gun.stats.length;
    cardSpec.replaceChildren();
    (gun ? gun.stats : []).forEach(function (stat) {
      var dt = document.createElement("dt"), dd = document.createElement("dd");
      dt.textContent = stat[0]; dd.textContent = stat[1];
      cardSpec.appendChild(dt); cardSpec.appendChild(dd);
    });
  }
  // The buttons of the card show what is on: the camera that the 3D view uses, and the path on the map.
  function syncCard() {
    Array.prototype.forEach.call(document.querySelectorAll("[data-card]"), function (b) {
      b.setAttribute("aria-pressed", String(shows3d() && camMode === b.getAttribute("data-card")));
    });
    byId("card-path").setAttribute("aria-pressed", String(pathSet() !== "none"));
    byId("card-cone").setAttribute("aria-pressed", String(state.cone));
    byId("cam-behind").setAttribute("aria-pressed", String(behind));
    byId("cam-behind").disabled = camMode !== "follow";
  }
  function showMatch(box, view) {
    var parts = view.ep && view.ep.players ?
      matchParts(view, Math.min(Math.floor(state.frame), view.ep.bot.length - 1)) : [];
    while (box.children.length > parts.length) { box.removeChild(box.lastChild); }
    parts.forEach(function (part, k) {
      var node = box.children[k] || box.appendChild(document.createElement("span"));
      node.className = part[0];
      setText(node, part[1]);
    });
    return parts.map(function (part) { return part[1]; }).join(" · ");
  }
  function drawBanner() {
    var banner = byId("match-banner"), match = byId("match-line");
    match.title = showMatch(match, views.a);
    banner.hidden = !match.title;
    ["a", "b"].forEach(function (side) { showMatch(byId("now-" + side), views[side]); });
    var ep = views[state.side].ep, chosen = !!(state.picked && ep && ep.players);
    card.hidden = !chosen;
    if (chosen) { drawCard(ep, state.bot, Math.min(Math.floor(state.frame), ep.bot.length - 1)); syncCard(); }
  }
  var state = { frame: 0, playing: false, last: 0, bot: 0, picked: false, cone: false, hover: null, side: "a", stepA: null, stepB: null, episode: 0 };
  var views = {
    a: { canvas: byId("canvas-a"), title: byId("title-a"),
      score: byId("score-a"), note: byId("note-a"),
      box: byId("canvas-a").parentNode, ep: null, ck: null },
    b: { canvas: byId("canvas-b"), title: byId("title-b"),
      score: byId("score-b"), note: byId("note-b"),
      box: byId("view-b"), ep: null, ck: null }
  };

  // The 3D view: the 3D map viewer in a frame. The player sends it the episode once and the frame on every draw;
  // the viewer sends back what it shows, kept in `window.view3dState` for the browser tests.
  var view3d = { box: byId("view3d-box"), frame: byId("view3d"),
    stage: byId("stage"), ready: false, sent: null, mode: "both" };
  window.view3dState = null;
  function viewerAddress() {
    var wanted = query.get("viewer") || "map3d.html";
    try {
      var url = new URL(wanted, location.href);
      if (["file:", location.protocol].indexOf(url.protocol) < 0) { return null; }
      if (query.get("map")) { url.searchParams.set("map", query.get("map")); }
      return url.href;
    } catch (e) { return null; }
  }
  function stanceOf(value) {
    var text = String(value === null || value === undefined ? "" : value).toLowerCase();
    return text.indexOf("prone") >= 0 ? "prone" : text.indexOf("crouch") >= 0 ? "crouch" : "stand";
  }
  function episode3d(ep) {
    var full = ep.state === "ok" ? ep.full : null, bots = [ep.bot, ep.target], zs = [ep.bot_z, ep.target_z];
    var look = [0, 1].map(function (b) {
      return ep.bot.map(function (_, t) {
        var row = full && full.ticks[Math.min(t, full.ticks.length - 1)][b];
        var aim = row && full.fields.indexOf("aim") >= 0 && Array.isArray(row.aim) ? row.aim : null;
        var stance = row && full.fields.indexOf("stance") >= 0 ? stanceOf(row.stance) : "stand";
        return { aim: aim, stance: stance };
      });
    });
    var ground = groundOf(views.a);
    var region = !ep.players && ep.map_name && ground && ground.area_ids ?
      { map_name: ep.map_name, anchor: ep.anchor, area_ids: ground.area_ids } : null;
    var drawn = { route: ep.route.map(function (p, t) { return [p[0], p[1], zs[1][t]]; }),
      bot: bots[0].map(function (p, t) { return [p[0], p[1], zs[0][t]]; }),
      target: ep.has_target === false ? [] : bots[1].map(function (p, t) { return [p[0], p[1], zs[1][t]]; }) };
    var paths = DATA.path_layers.filter(function (layer) { return ep.has_target !== false || layer.key !== "target"; }).map(function (layer) {
      var points = drawn[layer.key];
      return { key: layer.key, name: layer.name, points: points,
        colours: points.map(function (_, t) { return shadeAt(layer, t, ep.bot.length); }) };
    });
    return { kind: "episode", map: ep.map_name || null, players: ep.players || null, hasTarget: ep.has_target !== false, paths: paths, pathColours: ep.players ? pathColours(ep.players) : null, region: region, dt: views.a.ck ? views.a.ck.dt : 0.1, eyeHeights: DATA.eye_heights,
      bots: [0, 1].map(function (b) {
        return { points: bots[b].map(function (p, t) { return [p[0], p[1], zs[b][t]]; }), look: look[b] };
      }), hits: ep.hits, fire: ep.aim };
  }
  function shows3d() { return view3d.mode !== "2d"; }
  function sync3d() {
    if (!shows3d() || !view3d.ready) { return; }
    var v = views.a, target = view3d.frame.contentWindow;
    if (!v.ep || !target) { return; }
    if (view3d.sent !== v.ep) {
      target.postMessage(episode3d(v.ep), "*"); view3d.sent = v.ep; sendCamera(null, camMode !== "follow"); sendLayers();
    }
    target.postMessage({ kind: "frame", frame: Math.min(Math.floor(state.frame), v.ep.bot.length - 1),
      selected: state.picked ? state.bot : null, playing: !!state.playing }, "*");
  }
  // What the 3D view draws besides the players: whose paths, and the spread cone.
  function sendLayers() {
    if (!view3d.ready || !view3d.frame.contentWindow || !isCore()) { return; }
    view3d.frame.contentWindow.postMessage({ kind: "layers", paths: pathSet(), cone: state.cone }, "*");
  }
  function setCone(on) { state.cone = on; sendLayers(); draw(); }
  window.addEventListener("message", function (e) {
    if (e.source !== view3d.frame.contentWindow || !e.data) { return; }
    if (e.data.kind === "state") { window.view3dState = e.data; }
    else if (e.data.kind === "jump" && typeof e.data.frame === "number") { stop(); jump(e.data.frame); }
    else if (e.data.kind === "mode" && e.data.mode === "free") { showCamera("free"); }
    else if (e.data.kind === "behind") { behind = false; syncCard(); }
    else if (e.data.kind === "cone" && isCore()) { state.cone = !!e.data.on; draw(); }
    else if (e.data.kind === "pick" && typeof e.data.bot === "number" && views.a.ep && views.a.ep.players &&
        e.data.bot >= 0 && e.data.bot < views.a.ep.players.list.length) {
      choosePlayer(e.data.bot, "a", e.data.follow ? "follow" : null);
    }
  });
  view3d.frame.addEventListener("load", function () { view3d.ready = true; view3d.sent = null; sync3d(); });
  var camFollow = byId("cam-follow"), camEye = byId("cam-eye");
  // A replay with every player has its camera modes here; a two-bot replay has the two checkboxes.
  // `behind`: while it follows a player, the camera turns with the player's aim instead of with the mouse.
  var behind = false;
  var camMode = "follow", CAMERA_ORDER = ["free", "follow", "eye", "top"];
  var camButtons = Array.prototype.slice.call(document.querySelectorAll("[data-cam]"));
  function isCore() { return !!(views.a.ep && views.a.ep.players); }
  function sendCamera(focus, snap) {
    if (!view3d.ready || !view3d.frame.contentWindow) { return; }
    var mode = isCore() ? camMode : camEye.checked ? "eye" : camFollow.checked ? "follow" : "free";
    view3d.frame.contentWindow.postMessage({ kind: "camera", mode: mode, focus: focus || null, snap: !!snap, behind: behind }, "*");
  }
  function showCamera(mode) {
    camMode = mode;
    camButtons.forEach(function (b) { b.setAttribute("aria-pressed", String(b.getAttribute("data-cam") === mode)); });
    syncCard();
  }
  function setCamera(mode) { showCamera(mode); sendCamera(null, true); }
  camButtons.forEach(function (b) {
    b.addEventListener("click", function () { setCamera(b.getAttribute("data-cam")); });
  });
  Array.prototype.forEach.call(document.querySelectorAll("[data-card]"), function (b) {
    b.addEventListener("click", function () {
      // The card may be of the second checkpoint; the 3D view shows the first, with the same players.
      var on = b.getAttribute("aria-pressed") === "true";
      if (!shows3d()) { setMode("both"); }
      setCamera(on ? "free" : b.getAttribute("data-card"));
    });
  });
  byId("card-path").addEventListener("click", function () {
    setPaths(pathSet() !== "none" ? "none" : lastPaths);
  });
  byId("card-cone").addEventListener("click", function () { setCone(!state.cone); });
  byId("cam-behind").addEventListener("click", function () { behind = !behind; syncCard(); sendCamera(null, true); });
  function focusObjective() {
    if (!isCore() || !shows3d()) { return; }
    showCamera("free"); sendCamera("objective");
  }
  byId("focus-objective").addEventListener("click", focusObjective);
  // The next living player of the model after the picked one.
  function nextModel() {
    var ep = views[state.side].ep, list = ep && ep.players ? ep.players.list : [], n = list.length;
    var from = state.picked ? state.bot : n - 1, i = ep ? Math.min(Math.floor(state.frame), ep.bot.length - 1) : 0;
    for (var d = 1; d <= n; d++) {
      var k = (from + d) % n;
      if (list[k].model && list[k].alive[i]) { choosePlayer(k, state.side, null); return; }
    }
  }
  byId("card-inspect").addEventListener("click", function () { openDrawer(true); showTab("inspector"); });
  byId("card-close").addEventListener("click", function () { state.picked = false; fillBots(); draw(); inspect(); });
  // Pick a player, and with `camera` also move the 3D camera to it.
  function choosePlayer(bot, side, camera) {
    state.bot = bot; state.side = side; state.picked = true; fillBots(); draw(); inspect();
    if (camera) { setCamera(camera); }
  }
  camFollow.addEventListener("change", function () { if (camFollow.checked) { camEye.checked = false; } sendCamera(); });
  camEye.addEventListener("change", function () { if (camEye.checked) { camFollow.checked = false; } sendCamera(); });
  byId("focus-bot").addEventListener("click", function () {
    camEye.checked = false; camFollow.checked = true; sendCamera("bot");
  });
  byId("focus-region").addEventListener("click", function () {
    camEye.checked = false; camFollow.checked = false; sendCamera("region");
  });
  byId("focus-target").addEventListener("click", function () {
    camEye.checked = false; camFollow.checked = false; sendCamera("target");
  });
  // Switch the 3D camera to following the bot (or off); other code on the page can call this.
  window.followBot = function (on) {
    if (isCore()) { setCamera(on ? "follow" : "free"); return; }
    camFollow.checked = !!on; if (on) { camEye.checked = false; }
    sendCamera(on ? "bot" : null);
  };
  function setMode(mode) {
    if (!HAS_3D) { mode = "2d"; }
    view3d.mode = mode;
    view3d.stage.setAttribute("data-mode", mode);
    ["2d", "3d", "both"].forEach(function (m) {
      byId("mode-" + m).setAttribute("aria-pressed", String(m === mode));
    });
    byId("camera-tools").hidden = mode === "2d";
    syncCard();
    if (shows3d() && !view3d.frame.getAttribute("src")) {
      var address = viewerAddress();
      if (address) { view3d.frame.setAttribute("src", address); }
      else { byId("view3d-note").textContent = T.bad_viewer; }
    }
    sync3d();
  }
  ["2d", "3d", "both"].forEach(function (m) {
    byId("mode-" + m).addEventListener("click", function () { setMode(m); });
  });
  function option(select, value, text) {
    var o = document.createElement("option");
    o.value = String(value);
    o.textContent = text;
    select.appendChild(o);
  }
  function byStep(step) {
    for (var i = 0; i < checkpoints.length; i++) { if (checkpoints[i].step === step) { return checkpoints[i]; } }
    return null;
  }
  function episodeOf(ck, index) {
    if (!ck) { return null; }
    for (var i = 0; i < ck.episodes.length; i++) { if (ck.episodes[i].index === index) { return ck.episodes[i]; } }
    return null;
  }
  function length(view) { return view.ep ? view.ep.bot.length : 0; }
  function frames() { return Math.max(length(views.a), length(views.b), 1); }
  // The frame the shown episode ended at (the first checkpoint's, else the second's), or null when it is not recorded.
  function endOf() {
    var ep = views.a.ep || views.b.ep;
    return ep && ep.end ? ep.end : null;
  }
  // The last frame playback reaches: the end frame, unless "Play past the end" is ticked.
  function stopFrame() {
    var end = endOf();
    return end && !pastEnd.checked ? Math.min(end.tick, frames() - 1) : frames() - 1;
  }
  function endText(end) {
    var more = frames() - 1 - end.tick;
    return fill(end.kind === "goal" ? T.end_goal : T.end_limit, { frame: end.tick }) +
      (more > 0 ? fill(T.end_frozen, { count: more }) : "");
  }
  function drawEnd() {
    var end = endOf(), last = frames() - 1;
    endStrip.hidden = !end;
    endNote.textContent = endNote.title = end ? endText(end) : "";
    if (!end) { return; }
    var share = last > 0 ? Math.min(end.tick, last) / last * 100 : 100;
    endLive.style.width = share + "%";
    endFrozen.style.width = (100 - share) + "%";
    endFrozen.setAttribute("title", T.frozen);
  }
  function at(view, list) { return list[Math.min(Math.floor(state.frame), list.length - 1)]; }

  function mapsOf(ck) {
    var names = [];
    ck.episodes.forEach(function (ep) { if (ep.map_name && names.indexOf(ep.map_name) < 0) { names.push(ep.map_name); } });
    return names.sort();
  }
  function mapsLabel(ck) { var n = mapsOf(ck); return n.length ? " (" + n.join(", ") + ")" : ""; }
  function fillMapFilter() {
    var names = [], chosen = picks.map.value;
    picks.map.replaceChildren();
    checkpoints.forEach(function (ck) { mapsOf(ck).forEach(function (n) { if (names.indexOf(n) < 0) { names.push(n); } }); });
    names.sort();
    option(picks.map, "", T.all_maps);
    names.forEach(function (n) { option(picks.map, n, n); });
    picks.map.disabled = names.length === 0;
    picks.map.value = names.indexOf(chosen) < 0 ? "" : chosen;
  }
  picks.map.addEventListener("change", function () { fillEpisodes(); select(); });
  function fillSteps() {
    fillMapFilter();
    picks.a.replaceChildren();
    picks.b.replaceChildren();
    checkpoints.forEach(function (ck) {
      var label = fill(T.pick_step, { step: ck.step }) + mapsLabel(ck);
      option(picks.a, ck.step, label);
      option(picks.b, ck.step, label);
    });
    picks.b.insertBefore(Object.assign(document.createElement("option"), { value: "", textContent: T.no_compare }),
      picks.b.firstChild);
    picks.a.value = String(state.stepA);
    picks.b.value = state.stepB === null ? "" : String(state.stepB);
  }
  // The address says what is on show: `a`, `b`, `episode`, `tick` (a frame) and `bot` (the picked player's place in
  // the list, of the second checkpoint with `side=b`). `link` holds the tick and the player of the address the page
  // was opened with until their replay is here.
  function wholeNumber(name) {
    var text = query.get(name);
    return text !== null && /^[0-9]{1,9}$/.test(text) ? Number(text) : null;
  }
  var link = { tick: wholeNumber("tick"), bot: wholeNumber("bot"), side: query.get("side") === "b" ? "b" : "a",
    step: null, episode: null };
  var linkNote = "", addressTimer = null;
  function followLink() {
    var to = link;
    link = null;
    if (!to || to.step !== state.stepA || to.episode !== state.episode) { return; }
    if (to.tick !== null) { state.frame = to.tick; }
    if (to.side === "b" && views.b.ep) { state.side = "b"; }
    if (query.get("bot") && (to.bot === null || !views[state.side].ep || to.bot >= namesOf(views[state.side].ep).length)) {
      linkNote = T.link_no_player;
    } else if (to.bot !== null) { state.bot = to.bot; state.picked = true; }
  }
  function writeAddress() {
    clearTimeout(addressTimer);
    var to = new URLSearchParams();
    to.set("a", state.stepA);
    if (state.stepB !== null) { to.set("b", state.stepB); }
    to.set("episode", state.episode);
    if (state.frame >= 1) { to.set("tick", Math.floor(state.frame)); }
    if (state.picked) {
      to.set("bot", state.bot);
      if (state.side === "b") { to.set("side", "b"); }
    }
    ["viewer", "map"].forEach(function (name) { if (query.get(name)) { to.set(name, query.get(name)); } });
    if (location.search === "?" + to) { return; }
    // A browser refuses too many changes in a short time.
    try { history.replaceState(null, "", "?" + to); } catch (e) { /* the next change writes it */ }
  }
  // Waits for the end of a drag. Nothing is written while the match plays: `stop` does it.
  function addressSoon() {
    if (state.playing || link || !views.a.ck) { return; }
    clearTimeout(addressTimer);
    addressTimer = setTimeout(function () { if (!state.playing) { writeAddress(); } }, 250);
  }
  function fillPickers() {
    var a = parseInt(query.get("a"), 10);
    var b = parseInt(query.get("b"), 10);
    state.stepA = byStep(a) ? a : checkpoints[0].step;
    state.stepB = byStep(b) ? b : null;
    fillSteps();
    var wanted = parseInt(query.get("episode"), 10);
    var held = episodeOf(byStep(state.stepA), wanted) || episodeOf(byStep(state.stepB), wanted);
    state.episode = held ? wanted : (byStep(state.stepA).episodes[0] || { index: 0 }).index;
    var noStep = !!query.get("a") && !byStep(a), noEpisode = !!query.get("episode") && !held;
    // A tick and a player belong to one replay: they say nothing about the one shown in its place.
    if (noStep || noEpisode) {
      link = null;
      linkNote = fill(noStep ? T.link_no_step : T.link_no_episode, { step: state.stepA, episode: state.episode });
    } else {
      link.step = state.stepA; link.episode = state.episode;
      if (query.get("b") && !byStep(b)) { linkNote = T.link_no_second; }
    }
    fillEpisodes();
  }

  function fillEpisodes() {
    picks.episode.replaceChildren();
    var seen = {};
    [byStep(state.stepA), byStep(state.stepB)].forEach(function (ck) {
      (ck ? ck.episodes : []).forEach(function (ep) {
        if (seen[ep.index]) { return; }
        if (picks.map.value && ep.map_name !== picks.map.value) { return; }
        seen[ep.index] = true;
        option(picks.episode, ep.index, fill(ep.map_name ? T.pick_episode_map : T.pick_episode, { episode: ep.index, map: ep.map_name }));
      });
    });
    picks.episode.value = String(state.episode);
    if (picks.episode.value !== String(state.episode) && picks.episode.options.length) {
      state.episode = parseInt(picks.episode.options[0].value, 10);
      picks.episode.value = String(state.episode);
    }
  }

  function getJson(url) {
    return fetch(url, { cache: "no-store" }).then(function (r) {
      if (!r.ok) { throw new Error(url + " " + r.status); }
      return r.json();
    });
  }
  var loading = {};
  function load(ck) {
    if (!loading[ck.step]) {
      loading[ck.step] = getJson("api/replays/step-" + ck.step + ".json").then(function (data) {
        delete loading[ck.step];
        // The list may have been replaced meanwhile, so the step is looked up again.
        var now = byStep(ck.step);
        if (now) { Object.assign(now, data, { loaded: true }); }
      }, function (error) { delete loading[ck.step]; throw error; });
    }
    return loading[ck.step];
  }
  var loadNote = byId("load-note");
  // Loads the chosen checkpoints first; until they are here the views keep what they show.
  function select() {
    var missing = [byStep(state.stepA), byStep(state.stepB)].filter(function (ck) { return ck && !ck.loaded; });
    if (missing.length) {
      loadNote.setAttribute("data-state", "loading");
      loadNote.textContent = fill(missing[1] ? T.loading_two : T.loading, { step: missing[0].step, other: missing[1] && missing[1].step });
      loadNote.hidden = false;
      var wanted = state.stepA + " " + state.stepB;
      Promise.all(missing.map(load)).then(function () {
        if (wanted === state.stepA + " " + state.stepB) { select(); }
      }).catch(function () {
        if (wanted !== state.stepA + " " + state.stepB) { return; }
        loadNote.setAttribute("data-state", "error");
        loadNote.textContent = T.load_failed;
        var retry = document.createElement("button");
        retry.type = "button"; retry.className = "btn"; retry.textContent = T.retry;
        retry.addEventListener("click", select);
        loadNote.appendChild(retry);
      });
      return;
    }
    loadNote.hidden = true;
    views.a.ck = byStep(state.stepA);
    views.b.ck = byStep(state.stepB);
    views.a.ep = episodeOf(views.a.ck, state.episode);
    views.b.ep = episodeOf(views.b.ck, state.episode);
    views.b.box.hidden = !views.b.ck;
    ["a", "b"].forEach(function (side) {
      var v = views[side];
      v.title.textContent = v.ck ? fill(T.view_title, { step: v.ck.step, episode: state.episode }) : "";
      v.score.hidden = !v.ck;
      v.note.textContent = v.ck && !v.ep ? fill(T.view_empty, { episode: state.episode }) : "";
      v.score.textContent = v.ep ? ofStep(v, scoreText(v)) : "";
    });
    if (views.a.ep && views.b.ep && views.a.ep.seed !== null && views.b.ep.seed !== null &&
        views.a.ep.seed !== views.b.ep.seed) {
      views.b.note.textContent = T.no_shared_seed;
    }
    followLink();
    if (linkNote) {
      loadNote.setAttribute("data-state", "note");
      loadNote.textContent = linkNote;
      var close = document.createElement("button");
      close.type = "button"; close.className = "btn"; close.textContent = T.ok;
      close.addEventListener("click", function () { loadNote.hidden = true; });
      loadNote.appendChild(close);
      loadNote.hidden = false;
      linkNote = "";
    }
    scrub.max = String(frames() - 1);
    state.frame = Math.min(state.frame, frames() - 1);
    var shownNames = namesOf(views[state.side].ep);
    if (state.bot >= shownNames.length) { state.bot = 0; }
    fillBots();
    drawHeader();
    writeAddress();
    draw();
    inspect();
  }

  function resultText(view) {
    var s = view.ep.score, parts = [];
    if (view.ep.players) {
      return fill(T.result_players, { outcome: view.ep.players.outcome, time: (s.ticks * view.ck.dt).toFixed(1),
        reward: view.ep.return === null || view.ep.return === undefined ? T.not_recorded : view.ep.return });
    }
    if (view.ep.goal_reached !== null && view.ep.goal_reached !== undefined) {
      parts.push(view.ep.goal_reached ? T.goal : T.no_goal);
    }
    if (view.ck.kind !== "movement") { parts.push(hitText(s.hits)); }
    parts.push((s.ticks * view.ck.dt).toFixed(1) + " s");
    parts.push(fill(T.result_return, { value: view.ep.return === null || view.ep.return === undefined ? T.not_recorded : view.ep.return }));
    return parts.join(", ");
  }

  function mapText(ep) {
    if (ep.players) { return ep.map_name || T.map_unknown; }
    return ep.map_name ? fill(T.map_region, { map: ep.map_name, area: ep.anchor }) : T.map_unknown;
  }
  function drawHeader() {
    var v = views.a;
    if (!v.ck || !v.ep) {
      headerLine.textContent = fill(T.header_empty, { run: DATA.run, episode: state.episode });
      headerTask.textContent = ""; headerResult.textContent = "";
      return;
    }
    headerLine.textContent = fill(T.header, { run: DATA.run, stage: v.ck.stage || T.stage_unknown, step: v.ck.step,
      episode: state.episode, map: mapText(v.ep) });
    headerTask.textContent = fill(T.task, { task: v.ck.task });
    headerResult.textContent = fill(views.b.ep ? T.result_two : T.result, { result: resultText(v),
      step: views.b.ck && views.b.ck.step, other: views.b.ep && resultText(views.b) });
  }

  // With two checkpoints on show a text says which one it is about.
  function ofStep(v, text) { return views.b.ck ? fill(T.of_step, { step: v.ck.step, text: text }) : text; }
  function hitText(n) { return n === 1 ? T.hit_one : fill(T.hits, { count: n }); }
  function scoreText(view) {
    var s = view.ep.score;
    if (view.ck.kind === "movement") {
      var reached = view.ep.goal_reached;
      return fill(T.result_in, { result: reached === null || reached === undefined ? T.goal_unknown :
        reached ? T.goal : T.no_goal, time: (s.ticks * view.ck.dt).toFixed(1) });
    }
    var text = "Score: " + s.hits + " hit" + (s.hits === 1 ? "" : "s") + " in " + s.ticks + " ticks";
    if (s.first_hit !== null) {
      text += "; first hit at tick " + s.first_hit + " (" + (s.first_hit * view.ck.dt).toFixed(1) + " s)";
    } else { text += "; the target was not hit"; }
    return text;
  }

  function groundOf(view) {
    return view.ck && view.ep && view.ep.map !== null && view.ep.map !== undefined && view.ck.maps ?
      view.ck.maps[view.ep.map] || null : null;
  }
  function css(name, fallback) {
    var v = getComputedStyle(document.documentElement).getPropertyValue(name).trim();
    return v || fallback;
  }

  // Walls are the empty ground: walkable areas are drawn as wide strokes along the links and discs at the
  // area centres, lighter the higher the area is.
  function drawGround(g, ground, to, scale) {
    var zs = ground.areas.map(function (a) { return a[2]; });
    var lo = Math.min.apply(null, zs), hi = Math.max.apply(null, zs);
    var spans = ground.links.map(function (l) {
      return Math.hypot(ground.areas[l[0]][0] - ground.areas[l[1]][0], ground.areas[l[0]][1] - ground.areas[l[1]][1]);
    }).sort(function (x, y) { return x - y; });
    var width = Math.max((spans.length ? spans[Math.floor(spans.length / 2)] : 100) * scale * 0.55, 6);
    function shade(z) {
      var t = hi > lo ? (z - lo) / (hi - lo) : 0.5;
      var level = Math.round(70 + t * 130);
      return "rgb(" + level + "," + level + "," + Math.min(255, level + 12) + ")";
    }
    g.lineCap = "round";
    ground.links.forEach(function (l) {
      var a = ground.areas[l[0]], b = ground.areas[l[1]];
      var pa = to(a), pb = to(b);
      var grad = g.createLinearGradient(pa[0], pa[1], pb[0], pb[1]);
      grad.addColorStop(0, shade(a[2])); grad.addColorStop(1, shade(b[2]));
      line(g, [pa, pb], grad, width);
    });
    ground.areas.forEach(function (a) {
      var p = to(a);
      g.fillStyle = shade(a[2]); g.beginPath(); g.arc(p[0], p[1], width / 2, 0, 2 * Math.PI); g.fill();
    });
    g.lineCap = "butt";
  }

  var boundsOf = null;
  function bounds() {
    var a = views.a.ep, b = views.b.ep;
    if (!boundsOf || boundsOf.a !== a || boundsOf.b !== b) { boundsOf = { a: a, b: b, box: measureBounds() }; }
    return boundsOf.box;
  }
  function measureBounds() {
    var x0 = Infinity, x1 = -Infinity, y0 = Infinity, y1 = -Infinity;
    function include(x, y) {
      if (x < x0) { x0 = x; }
      if (x > x1) { x1 = x; }
      if (y < y0) { y0 = y; }
      if (y > y1) { y1 = y; }
    }
    ["a", "b"].forEach(function (side) {
      var ep = views[side].ep;
      if (!ep) { return; }
      [ep.bot, ep.target, ep.route, ep.goal ? [ep.goal] : []].concat(ep.players ?
        ep.players.list.map(function (p) { return p.track; }) : []).forEach(function (track) {
        track.forEach(function (p) { include(p[0], p[1]); });
      });
      if (ep.players && ep.players.objective_polygons) {
        ep.players.objective_polygons.forEach(function (stagePolys) {
          (stagePolys || []).forEach(function (quad) {
            (quad || []).forEach(function (p) { include(p[0], p[1]); });
          });
        });
      }
      var ground = groundOf(views[side]);
      if (ground) {
        ground.areas.forEach(function (p) { include(p[0], p[1]); });
        (ground.outside || []).concat(ground.outline || []).forEach(function (r) {
          include(r[0], r[1]); include(r[2], r[3]);
        });
      }
    });
    if (x0 === Infinity) { return { x0: 0, y0: 0, x1: 1, y1: 1 }; }
    var pad = Math.max(x1 - x0, y1 - y0, 1) * 0.08;
    return { x0: x0 - pad, y0: y0 - pad, x1: x1 + pad, y1: y1 + pad };
  }

  function project(view, b) {
    var w = view.canvas.width, h = view.canvas.height;
    var scale = Math.min(w / (b.x1 - b.x0), h / (b.y1 - b.y0));
    // Centre the box of bounds in the canvas: it fills one direction and leaves equal margins in the other.
    var ox = (w - (b.x1 - b.x0) * scale) / 2, oy = (h - (b.y1 - b.y0) * scale) / 2;
    return function (p) { return [ox + (p[0] - b.x0) * scale, h - oy - (p[1] - b.y0) * scale]; };
  }

  function dot(g, point, color, radius, ring) {
    g.beginPath();
    g.arc(point[0], point[1], radius, 0, 2 * Math.PI);
    if (ring) { g.strokeStyle = color; g.lineWidth = 2; g.stroke(); } else { g.fillStyle = color; g.fill(); }
  }

  function line(g, points, color, width) {
    if (points.length < 2) { return; }
    g.beginPath();
    g.moveTo(points[0][0], points[0][1]);
    points.slice(1).forEach(function (p) { g.lineTo(p[0], p[1]); });
    g.strokeStyle = color; g.lineWidth = width; g.stroke();
  }

  // The wall slice drawn for a bot eye height. The slice in use stays until another one is nearer by more than
  // WALL_HYSTERESIS units, so a bot walking along a slice boundary does not flip the wall layer back and forth.
  var WALL_HYSTERESIS = 24;
  function pickSlice(slices, z, current) {
    var best = 0;
    slices.forEach(function (s, k) { if (Math.abs(s.z - z) < Math.abs(slices[best].z - z)) { best = k; } });
    if (current !== null && current !== undefined && current < slices.length && current !== best &&
        Math.abs(slices[current].z - z) - Math.abs(slices[best].z - z) <= WALL_HYSTERESIS) { return current; }
    return best;
  }
  function wallPin() {
    var pin = byId("wall-pin");
    return pin && pin.value !== "follow" ? Number(pin.value) : null;
  }
  // Fills the pin choice with the slice heights of the maps on screen; "follow the bot" is the default.
  function fillWallPin() {
    var pin = byId("wall-pin");
    if (!pin) { return; }
    var heights = [];
    ["a", "b"].forEach(function (side) {
      var ground = groundOf(views[side]);
      (ground && ground.walls || []).forEach(function (s) { if (heights.indexOf(s.z) < 0) { heights.push(s.z); } });
    });
    heights.sort(function (x, y) { return x - y; });
    var key = heights.join(",");
    if (pin.getAttribute("data-heights") === key) { return; }
    var keep = pin.value;
    pin.setAttribute("data-heights", key);
    pin.textContent = "";
    var follow = document.createElement("option");
    follow.value = "follow"; follow.textContent = T.walls_follow;
    pin.appendChild(follow);
    heights.forEach(function (h) {
      var o = document.createElement("option");
      o.value = String(h); o.textContent = "z = " + Math.round(h);
      pin.appendChild(o);
    });
    pin.value = heights.map(String).indexOf(keep) >= 0 ? keep : "follow";
  }
  byId("wall-pin").addEventListener("change", function () { draw(); });
  function strokeSlice(g, slice, to, color, width) {
    g.strokeStyle = color; g.lineWidth = width;
    g.beginPath();
    slice.segments.forEach(function (s) {
      var p = to([s[0], s[1]]), q = to([s[2], s[3]]);
      g.moveTo(p[0], p[1]); g.lineTo(q[0], q[1]);
    });
    g.stroke();
  }
  // The wall slice nearest to the bot's eye (or the pinned one): its segments are the walls that block the bot.
  // The slices just above and below are drawn faintly, and a label says which slice is on screen.
  function wallSlicesOf(ground) {
    return (ground.walls || []).slice().sort(function (x, y) { return x.z - y.z; });
  }
  // The slice to draw at bot eye height `z`, or null on a map without walls.
  function wallIndex(ground, z, view) {
    var slices = wallSlicesOf(ground);
    if (!slices.length) { return null; }
    var pin = wallPin(), index;
    if (pin !== null) {
      index = pickSlice(slices, pin, null);
    } else {
      index = pickSlice(slices, z, view.wallSlice);
    }
    view.wallSlice = index;
    return index;
  }
  function drawWalls(g, ground, to, index) {
    var slices = wallSlicesOf(ground);
    if (index > 0) { strokeSlice(g, slices[index - 1], to, "rgba(242,193,78,.18)", 1.5); }
    if (index + 1 < slices.length) { strokeSlice(g, slices[index + 1], to, "rgba(242,193,78,.18)", 1.5); }
    strokeSlice(g, slices[index], to, "#f2c14e", 2.5);
  }
  function drawWallLabel(g, ground, index, z, view) {
    var slices = wallSlicesOf(ground), pin = wallPin();
    var text = fill(pin !== null ? T.walls_pinned : T.walls_at, { z: Math.round(slices[index].z), eye: Math.round(z) });
    view.wallLabel = text;
    g.font = "600 12px sans-serif"; g.textBaseline = "top"; g.textAlign = "left";
    g.fillStyle = "rgba(0,0,0,.55)"; g.fillRect(6, 6, g.measureText(text).width + 10, 20);
    g.fillStyle = "#f2c14e"; g.fillText(text, 11, 10);
  }
  // The ground, its walls and drops, drawn once on a canvas of their own and copied from there. It is drawn
  // again when the map, the canvas size, the part of the map on show or the wall slice changes.
  function groundLayer(view, ground, to, b, index) {
    var w = view.canvas.width, h = view.canvas.height;
    var key = [w, h, b.x0, b.y0, b.x1, b.y1, index].join(",");
    if (view.layer && view.layerGround === ground && view.layerKey === key) { return view.layer; }
    var layer = view.layer || document.createElement("canvas");
    layer.width = w; layer.height = h;
    var g = layer.getContext("2d");
    g.fillStyle = "#2c302b"; g.fillRect(0, 0, w, h);
    drawOutside(g, ground, to);
    drawGround(g, ground, to, Math.min(w / (b.x1 - b.x0), h / (b.y1 - b.y0)));
    drawOutline(g, ground, to);
    if (index !== null) { drawWalls(g, ground, to, index); }
    drawDrops(g, ground, to);
    view.layer = layer; view.layerGround = ground; view.layerKey = key;
    view.canvas._layerBuilds = (view.canvas._layerBuilds || 0) + 1;
    return layer;
  }
  // Walkable areas the region leaves out, faint, so that empty space only means nothing is walkable.
  function drawOutside(g, ground, to) {
    g.fillStyle = "rgba(120,170,140,.28)"; g.strokeStyle = "rgba(160,210,180,.45)"; g.lineWidth = 1;
    (ground.outside || []).forEach(function (r) {
      var p = to([r[0], r[3]]), q = to([r[2], r[1]]);
      g.fillRect(p[0], p[1], q[0] - p[0], q[1] - p[1]);
      g.strokeRect(p[0], p[1], q[0] - p[0], q[1] - p[1]);
    });
  }
  // The rectangle of each area of the region, in cyan.
  function drawOutline(g, ground, to) {
    g.strokeStyle = "#2ec4d6"; g.lineWidth = 2;
    (ground.outline || []).forEach(function (r) {
      var p = to([r[0], r[3]]), q = to([r[2], r[1]]);
      g.strokeRect(p[0], p[1], q[0] - p[0], q[1] - p[1]);
    });
  }
  // A drop is an arrow from the higher area to the lower one, dashed and red.
  function drawDrops(g, ground, to) {
    g.strokeStyle = "#d33"; g.fillStyle = "#d33"; g.lineWidth = 2; g.setLineDash([6, 4]);
    (ground.drops || []).forEach(function (d) {
      var p = to(ground.areas[d[0]]), q = to(ground.areas[d[1]]);
      g.beginPath(); g.moveTo(p[0], p[1]); g.lineTo(q[0], q[1]); g.stroke();
    });
    g.setLineDash([]);
    (ground.drops || []).forEach(function (d) {
      var p = to(ground.areas[d[0]]), q = to(ground.areas[d[1]]);
      var m = [(p[0] + q[0]) / 2, (p[1] + q[1]) / 2], a = Math.atan2(q[1] - p[1], q[0] - p[0]);
      g.beginPath(); g.moveTo(m[0] + 7 * Math.cos(a), m[1] + 7 * Math.sin(a));
      g.lineTo(m[0] + 7 * Math.cos(a + 2.5), m[1] + 7 * Math.sin(a + 2.5));
      g.lineTo(m[0] + 7 * Math.cos(a - 2.5), m[1] + 7 * Math.sin(a - 2.5)); g.closePath(); g.fill();
    });
  }
  // "bot z 310, target z 207, 103 up": what the aim line spans in height.
  function heightText(botZ, targetZ) {
    var d = Math.round(botZ - targetZ);
    return "bot z " + Math.round(botZ) + ", target z " + Math.round(targetZ) + ", " +
      (d === 0 ? "level" : Math.abs(d) + (d > 0 ? " above" : " below"));
  }
  window.playerHeightText = heightText;

  // The three path layers. Each point of a path is shaded by its frame over the whole episode, from light to dark,
  // so the order of overlapping segments shows and one shade is one moment on every path.
  var LAYERS = DATA.path_layers;
  function layerOn(key) { return byId("layer-" + key).checked; }
  function shadeAt(layer, frame, count) {
    var ramp = layer.ramp, t = count > 1 ? frame / (count - 1) : 0;
    return ramp[Math.max(0, Math.min(ramp.length - 1, Math.round(t * (ramp.length - 1))))];
  }
  window.playerShadeAt = shadeAt;
  // With every player in the replay the "Paths" choice says whose paths are drawn: of the picked player (of player 0
  // while nobody is picked), of a group, or of nobody.
  var pathPick = byId("path-set"), lastPaths = "selected";
  function pathSet() { return pathPick.value || "selected"; }
  function setPaths(set) {
    if (set !== "none") { lastPaths = set; }
    pathPick.value = set; sendLayers(); draw();
  }
  pathPick.addEventListener("change", function () { setPaths(pathPick.value); });
  function pathMembers(pl) {
    var set = pathSet(), picked = state.picked && pl.list[state.bot] ? state.bot : 0;
    return pl.list.map(function (_, k) { return k; }).filter(function (k) {
      var side = sideOf(pl, pl.list[k]);
      return set === "all" || (set === "selected" && k === picked) || (set === "model" && !!pl.list[k].model) || set === side + "s";
    });
  }
  // One colour for each player: cold ones for the attackers, warm ones for the defenders.
  var PATH_COLOURS = { A: ["#4da3ff", "#00e0e0", "#9a7bff", "#2ee68f", "#c4dcff", "#3f6bff", "#d08bff", "#8fd3a8"],
    D: ["#ff5a4d", "#ffa02e", "#ff5fb0", "#ffe04a", "#ffb49a", "#c8553d", "#ffc8dc", "#c9a227"] };
  function pathColours(pl) {
    return idsOf(pl).map(function (id) { var row = PATH_COLOURS[id.charAt(0)]; return row[Number(id.slice(1)) % row.length]; });
  }
  // The paths of the players on a canvas of their own, drawn again only when the choice, the pick or the map changes.
  function pathLayer(view, to, b, picked) {
    var pl = view.ep.players, w = view.canvas.width, h = view.canvas.height;
    var members = pathMembers(pl), alone = pathSet() === "selected";
    var key = [w, h, b.x0, b.y0, b.x1, b.y1, pathSet(), members.join(" "), picked].join(",");
    var kept = view.pathLayer;
    if (kept && kept.of === pl && kept.key === key) { return kept; }
    var layer = kept ? kept.canvas : document.createElement("canvas"), hot = [], ids = idsOf(pl), colours = pathColours(pl);
    layer.width = w; layer.height = h;
    var g = layer.getContext("2d"), shaded = LAYERS.filter(function (l) { return l.key === "bot"; })[0];
    members.sort(function (x, y) { return (x === picked) - (y === picked) || x - y; }).forEach(function (k) {
      var ramp = alone && shaded ? shaded.ramp : [colours[k]];
      hot = hot.concat(drawPath(g, { name: ids[k] + " path", ramp: ramp }, pl.list[k].track, view.ep.bot.length, to,
        alone || k === picked ? 1 : 0.55));
    });
    view.canvas._pathBuilds = (view.canvas._pathBuilds || 0) + 1;
    view.pathLayer = { canvas: layer, of: pl, key: key, hot: hot };
    return view.pathLayer;
  }
  function pathsOf(ep) {
    return { route: ep.route, bot: ep.bot, target: ep.has_target === false ? [] : ep.target };
  }
  // Draw one path as short segments, each in the shade of its frame, over a dark outline so it reads on any ground,
  // with a chevron every CHEVRON_GAP pixels along it, a filled circle at the start and a square at the last frame.
  // Returns the screen points that can be hovered.
  var CHEVRON_GAP = 90;
  function drawPath(g, layer, points, count, to, size) {
    size = size || 1;
    var screen = points.map(to), hot = [];
    if (screen.length < 1) { return hot; }
    g.lineCap = "round"; g.lineJoin = "round";
    line(g, screen, "rgba(8,8,12,.9)", 6.5 * size);
    if (layer.ramp.length === 1) { line(g, screen, layer.ramp[0], 3.5 * size); }
    for (var k = 1; k < screen.length && layer.ramp.length > 1; k++) {
      line(g, [screen[k - 1], screen[k]], shadeAt(layer, k - 1, count), 3.5);
    }
    var travelled = 0, nextAt = CHEVRON_GAP / 2;
    for (var k2 = 1; k2 < screen.length; k2++) {
      var p = screen[k2 - 1], q = screen[k2], seg = Math.hypot(q[0] - p[0], q[1] - p[1]);
      if (seg < 1e-6) { continue; }
      var a = Math.atan2(q[1] - p[1], q[0] - p[0]);
      while (travelled + seg >= nextAt) {
        var f = (nextAt - travelled) / seg, m = [p[0] + (q[0] - p[0]) * f, p[1] + (q[1] - p[1]) * f];
        g.fillStyle = shadeAt(layer, k2, count); g.strokeStyle = "rgba(8,8,12,.95)"; g.lineWidth = 1.5;
        var tip = 6 * size, wing = 5 * size;
        g.beginPath(); g.moveTo(m[0] + tip * Math.cos(a), m[1] + tip * Math.sin(a));
        g.lineTo(m[0] + wing * Math.cos(a + 2.5), m[1] + wing * Math.sin(a + 2.5));
        g.lineTo(m[0] + wing * Math.cos(a - 2.5), m[1] + wing * Math.sin(a - 2.5)); g.closePath(); g.stroke(); g.fill();
        nextAt += CHEVRON_GAP;
      }
      travelled += seg;
    }
    g.fillStyle = shadeAt(layer, 0, count); g.strokeStyle = "#000"; g.lineWidth = 1;
    g.beginPath(); g.arc(screen[0][0], screen[0][1], 5 * size, 0, 2 * Math.PI); g.fill(); g.stroke();
    var end = screen[screen.length - 1];
    g.fillStyle = shadeAt(layer, count - 1, count);
    var half = 5 * size;
    g.fillRect(end[0] - half, end[1] - half, 2 * half, 2 * half); g.strokeRect(end[0] - half, end[1] - half, 2 * half, 2 * half);
    g.lineCap = "butt"; g.lineJoin = "miter";
    screen.forEach(function (p, i) { hot.push({ p: p, frame: i, name: layer.name }); });
    return hot;
  }
  // The path point nearest to a spot on the canvas, within 8 pixels.
  function pathPointAt(canvas, px, py) {
    var best = null;
    (canvas._pathPoints || []).forEach(function (h) {
      var d = Math.hypot(h.p[0] - px, h.p[1] - py);
      if (d <= 8 && (best === null || d < best.d)) { best = { d: d, frame: h.frame, name: h.name }; }
    });
    return best;
  }
  function pathText(side, hit) {
    var dt = views[side].ck ? views[side].ck.dt : 0.1;
    return fill(T.path_point, { name: hit.name, frame: hit.frame, time: (hit.frame * dt).toFixed(1) });
  }
  LAYERS.forEach(function (layer) {
    byId("layer-" + layer.key).addEventListener("change", function () { draw(); });
  });

  // On a wide screen the map canvas takes the pixels of its box, so the map fills it with no empty band.
  function fitCanvas(canvas) {
    if (window.innerWidth <= 1000) { canvas.width = 960; canvas.height = 640; return; }
    var w = Math.round(canvas.clientWidth), h = Math.round(canvas.clientHeight);
    if (w >= 50 && h >= 50 && (canvas.width !== w || canvas.height !== h)) { canvas.width = w; canvas.height = h; }
  }
  // The style sheet gives the views the height that the strip and the dock leave. A map whose box changes its size
  // (the window, the side panel, a note above the page) is drawn again.
  if (window.ResizeObserver) {
    var fitted = new ResizeObserver(function () { draw(); });
    ["a", "b"].forEach(function (side) { fitted.observe(views[side].canvas); });
    fitted.observe(timeline);
  }
  window.addEventListener("resize", function () { draw(); });

  // The panel beside the views: three tabs, and a button that hides it.
  var sideColumn = byId("side"), drawerToggle = byId("drawer-toggle");
  var tabs = Array.prototype.slice.call(document.querySelectorAll("#tabs [role=tab]"));
  function openDrawer(open) {
    sideColumn.hidden = !open;
    drawerToggle.setAttribute("aria-expanded", String(open));
    draw();
  }
  function showTab(name) {
    tabs.forEach(function (tab) {
      var on = tab.id === "tab-" + name;
      tab.setAttribute("aria-selected", String(on));
      tab.tabIndex = on ? 0 : -1;
      byId(tab.getAttribute("aria-controls")).hidden = !on;
    });
    draw();
  }
  drawerToggle.addEventListener("click", function () { openDrawer(sideColumn.hidden); });
  tabs.forEach(function (tab, k) {
    tab.addEventListener("click", function () { showTab(tab.id.slice(4)); });
    tab.addEventListener("keydown", function (e) {
      var to = { ArrowLeft: k - 1, ArrowRight: k + 1, Home: 0, End: tabs.length - 1 }[e.key];
      if (to === undefined) { return; }
      e.preventDefault(); e.stopPropagation(); // these keys move the timeline elsewhere
      to = tabs[(to + tabs.length) % tabs.length];
      to.focus(); showTab(to.id.slice(4));
    });
  });
  // The menus of the dock: one is open at a time, and Escape or a click beside it closes it.
  var menus = Array.prototype.slice.call(document.querySelectorAll("#player-bar details.pop"));
  menus.forEach(function (menu) {
    menu.addEventListener("toggle", function () {
      if (menu.open) { menus.forEach(function (other) { if (other !== menu) { other.open = false; } }); }
    });
  });
  document.addEventListener("pointerdown", function (e) {
    menus.forEach(function (menu) { if (!menu.contains(e.target)) { menu.open = false; } });
  });
  window.addEventListener("keydown", function (e) {
    if (e.key !== "Escape") { return; }
    menus.forEach(function (menu) {
      if (menu.open && menu.contains(document.activeElement)) { menu.firstElementChild.focus(); }
    });
    closeMenus();
    if (keysHelp.open) { keysHelp.close(); }
  });
  function closeMenus() { menus.forEach(function (menu) { menu.open = false; }); }
  // Controls and legend marks that belong to the target are hidden when no episode on show has one.
  function showTargetControls() {
    var any = ["a", "b"].some(function (side) {
      var shown = side === "a" || !byId("view-b").hidden;
      return shown && views[side].ep && views[side].ep.has_target !== false;
    });
    document.querySelectorAll("[data-needs-target]").forEach(function (node) { node.hidden = !any; });
    var many = ["a", "b"].some(function (side) { return views[side].ep && !!views[side].ep.players; });
    document.querySelectorAll("[data-needs-players]").forEach(function (node) { node.hidden = !many; });
    // Controls and marks of the two-bot replays are hidden while every episode on show holds its players.
    var allMany = many && ["a", "b"].every(function (side) { return !views[side].ep || !!views[side].ep.players; });
    document.querySelectorAll("[data-old-only]").forEach(function (node) { node.hidden = allMany; });
    pickSide.hidden = allMany && state.stepB === null;
  }
  // The roster of a replay with every player: A0.. and D0.., each with its health, stance and state.
  var roster = byId("roster"), rosterRows = [], rosterOf = null;
  function span(parent, name) {
    var node = document.createElement("span");
    node.className = name; parent.appendChild(node);
    return node;
  }
  function buildRoster(pl) {
    var boxes = [byId("roster-a"), byId("roster-d")], ids = idsOf(pl);
    boxes.forEach(function (box) { box.replaceChildren(); });
    rosterRows = pl.list.map(function (p, k) {
      var row = document.createElement("button");
      row.type = "button";
      row.className = sideOf(pl, p);
      row.title = fill(p.model ? T.row_hint_model : T.row_hint, { id: ids[k] });
      var parts = { row: row, id: span(row, "id"), health: span(row, "hp"), state: span(row, "what") };
      parts.id.textContent = ids[k];
      if (p.model) { row.classList.add("model"); }
      row.addEventListener("click", function () { choosePlayer(k, state.side, null); });
      row.addEventListener("dblclick", function () { choosePlayer(k, state.side, "follow"); });
      boxes[sideOf(pl, p) === "attacker" ? 0 : 1].appendChild(row);
      return parts;
    });
  }
  function drawRoster() {
    var ep = views[state.side].ep, pl = ep && ep.players;
    roster.hidden = !pl;
    if (!pl) { return; }
    if (rosterOf !== pl) { rosterOf = pl; buildRoster(pl); }
    var i = Math.min(Math.floor(state.frame), ep.bot.length - 1);
    var members = pathMembers(pl), colours = pathColours(pl), several = pathSet() !== "selected";
    pl.list.forEach(function (p, k) {
      rosterRows[k].id.style.setProperty("--path", several && members.indexOf(k) >= 0 ? colours[k] : "transparent");
      var parts = rosterRows[k], badge = badgeOf(p, i), lean = leanLabel(p, i);
      parts.health.textContent = p.alive[i] && p.health ? String(Math.round(p.health[i])) : "";
      parts.health.style.setProperty("--hp", (p.alive[i] && p.health ? Math.max(0, Math.min(100, p.health[i])) : 0) + "%");
      parts.state.textContent = !p.alive[i] ? T.dead : (STANCE_NAMES[p.stance[i]] || T.stand) +
        (lean ? " " + lean : "") + (badge ? " " + badge : "");
      parts.row.classList.toggle("dead", !p.alive[i]);
      parts.row.setAttribute("aria-pressed", String(state.picked && state.bot === k));
    });
  }

  // The recorder writes a kill and a death as two events, and the damage of the shot as a third. This joins them, so
  // the log and the marks show one item for each. Nothing is guessed: a kill and a death are joined only when one of
  // them names the other's player. Else both stay, and the item says that the player is unknown.
  //   kill: `bot` killed `victim` (undefined: not recorded); death: `victim` died and no event names a killer.
  function pairEvents(pl) {
    var ticks = new Map(), all = [], bursts = {};
    pl.events.forEach(function (e) {
      if (!ticks.has(e.tick)) { ticks.set(e.tick, []); }
      ticks.get(e.tick).push(e);
    });
    Array.from(ticks.keys()).sort(function (x, y) { return x - y; }).forEach(function (tick) {
      var events = ticks.get(tick), items = [], killers = {}, seen = {};
      function add(order, item) {
        // A frame can stand for several ticks, so the same event can come more than once.
        var key = [item.type, item.bot, item.victim, item.stage].join(" ");
        if (seen[key]) { seen[key].times += 1; return; }
        seen[key] = Object.assign(item, { tick: tick, times: 1, order: order });
        items.push(item);
      }
      var kills = [];
      events.forEach(function (e, order) {
        if (e.type === "kill") { kills.push({ bot: e.bot, victim: e.victim, order: order, used: false }); }
      });
      events.forEach(function (e, order) {
        if (e.type !== "death") { return; }
        var match = kills.find(function (k) {
          return !k.used && k.victim === e.bot && (e.killer === undefined || e.killer === k.bot);
        });
        // One kill event without a victim stands for all deaths of its tick that name its player.
        var open = function (used) {
          return kills.find(function (k) { return k.used === used && k.victim === undefined && k.bot === e.killer; });
        };
        if (!match && e.killer !== undefined) { match = open(true) || open(false); }
        if (match) { match.used = true; }
        var killer = match ? match.bot : e.killer;
        if (killer === undefined) { add(order, { type: "death", victim: e.bot }); return; }
        killers[killer] = true;
        add(match ? match.order : order, { type: "kill", bot: killer, victim: e.bot });
      });
      kills.forEach(function (k) {
        killers[k.bot] = true;
        if (!k.used) { add(k.order, { type: "kill", bot: k.bot, victim: k.victim }); }
      });
      events.forEach(function (e, order) {
        if (e.type === "kill" || e.type === "death" || (e.type === "hit" && killers[e.bot])) { return; }
        add(order, { type: e.type, bot: e.bot, stage: e.stage });
      });
      items.sort(function (x, y) { return x.order - y.order; });
      items.forEach(function (item) {
        // The shots of a player without a pause of over BURST_GAP frames are one row, at the first of them.
        var burst = item.type === "shot" && bursts[item.bot];
        if (burst && tick - burst.end <= BURST_GAP) { burst.times += item.times; burst.end = tick; return; }
        if (item.type === "shot") { item.end = tick; bursts[item.bot] = item; }
        var by = pl.list[item.bot], of = pl.list[item.victim];
        item.self = item.type === "kill" && item.bot === item.victim;
        item.teamKill = item.type === "kill" && !item.self && !!by && !!of && by.team === of.team;
        all.push(item);
      });
    });
    return all;
  }
  var BURST_GAP = 2;
  var pairedOf = null, paired = [];
  function itemsOf(pl) {
    if (pairedOf !== pl) { pairedOf = pl; paired = pairEvents(pl); }
    return paired;
  }
  // The words of an item, in parts: a number is a player.
  function itemParts(pl, item) {
    var p = pl.list[item.bot], held = p && p.weapon && pl.weapons && pl.weapons[p.weapon[item.tick]];
    var key = item.self ? "suicide" : item.type === "capture" && item.stage === undefined ? "capture_unknown" :
      item.type === "kill" && item.victim === undefined ? "kill_unknown" : item.type === "switch" && !held ? "switch_unknown" : item.type;
    return String(T[key]).split(/(\{\w+\})/).filter(Boolean).map(function (part) {
      return part === "{bot}" ? item.bot : part === "{victim}" ? item.victim :
        fill(part, { letter: String.fromCharCode(65 + item.stage), weapon: held ? held.name.replace(/^weapon_/, "") : "" });
    });
  }
  function itemText(pl, item, dt) {
    var ids = idsOf(pl);
    return fill(item.teamKill ? T.mark_team_kill : T.mark, { time: (item.tick * dt).toFixed(1),
      text: itemParts(pl, item).map(function (part) { return typeof part === "number" ? ids[part] || T.a_player : part; }).join("") });
  }

  // The log of the match beside the views: the items in order of time, behind a row of filters. The rows of the
  // latest moment at or before the frame are marked and kept in sight.
  var logRows = byId("log-rows"), logNote = byId("log-note");
  var logTypes = Array.prototype.slice.call(document.querySelectorAll("[data-log]"));
  var logChips = Array.prototype.slice.call(document.querySelectorAll("[data-filter]"));
  var logFilter = "all", logSeen = false, logOf = null, logKey = "", logDt = 0, logShown = [], logRowOf = [], logNow = [0, 0];
  var COMBAT = ["kill", "death", "hit", "shot"];
  function passes(pl, item) {
    var who = [item.bot, item.victim];
    if (logFilter === "combat") { return COMBAT.indexOf(item.type) >= 0; }
    if (logFilter === "objectives") { return item.type === "capture"; }
    if (logFilter === "selected") { return state.picked && item.type !== "capture" && who.indexOf(state.bot) >= 0; }
    if (logFilter === "tk") { return item.teamKill; }
    if (logFilter === "model") {
      // Only the attackers capture, so a capture is the model's when it plays them.
      return pl.list.some(function (p, k) {
        return p.model && (item.type === "capture" ? sideOf(pl, p) === "attacker" : who.indexOf(k) >= 0);
      });
    }
    return true;
  }
  function emptyText(pl) {
    if (!pl.events.length) { return T.log_empty; }
    if (logFilter === "selected" && !state.picked) { return T.log_pick; }
    if (logFilter !== "tk") { return T.log_none; }
    var open = itemsOf(pl).filter(function (item) { return item.type === "death"; }).length;
    return open === 0 ? T.log_no_team_kill : open === 1 ? T.log_open_death : fill(T.log_open_deaths, { count: open });
  }
  function buildLog(ep) {
    var pl = ep.players, ids = idsOf(pl), held = {}, hidden = {};
    logNow = [0, 0];
    logRows.replaceChildren();
    logRows.scrollTop = 0;
    itemsOf(pl).forEach(function (item) { held[item.type] = true; });
    logTypes.forEach(function (box) {
      var kind = box.getAttribute("data-log");
      box.parentNode.hidden = !held[kind];
      box.disabled = logFilter === "tk" || logFilter === "objectives" || (logFilter === "combat" && COMBAT.indexOf(kind) < 0);
      hidden[kind] = !box.checked;
    });
    logShown = itemsOf(pl).filter(function (item) { return !hidden[item.type] && passes(pl, item); });
    logRowOf = logShown.map(function (item) {
      var row = document.createElement("button"), side = pl.list[item.type === "death" ? item.victim : item.bot];
      row.type = "button";
      row.className = item.type + (side && item.type !== "capture" ? " " + sideOf(pl, side) : "") + (item.teamKill ? " tk" : "");
      span(row, "when").textContent = (item.tick * logDt).toFixed(1) + " s";
      var what = span(row, "what");
      itemParts(pl, item).forEach(function (part) {
        var p = typeof part === "number" ? pl.list[part] : null;
        span(what, p ? "who " + sideOf(pl, p) : "").textContent = typeof part === "number" ? ids[part] || T.a_player : part;
      });
      if (item.times > 1) { span(what, "").textContent = " \u00d7" + item.times; }
      if (item.teamKill) {
        var badge = span(row, "badge");
        badge.textContent = T.team_kill; badge.title = T.team_kill_hint;
      }
      row.addEventListener("click", function () { stop(); jump(item.tick); });
      logRows.appendChild(row);
      return row;
    });
    logNote.textContent = logShown.length ? "" : emptyText(pl);
  }
  function drawLog() {
    var view = views[state.side], ep = view.ep, core = !!(ep && ep.players);
    byId("log-types").hidden = byId("log-filter").hidden = !core;
    if (!core) {
      logOf = null; logShown = []; logRowOf = []; logNow = [0, 0]; logRows.replaceChildren();
      logNote.textContent = T.log_old;
      return;
    }
    var key = [logFilter, logFilter === "selected" && state.picked ? state.bot : ""].concat(
      logTypes.map(function (box) { return box.checked; })).join(" ");
    if (logOf !== ep || logKey !== key) {
      logOf = ep; logKey = key; logDt = view.ck.dt;
      buildLog(ep);
    }
    // The marked rows are those of the last moment the frame has reached.
    var frame = Math.floor(state.frame), low = 0, high = logShown.length;
    while (low < high) {
      var middle = (low + high) >> 1;
      if (logShown[middle].tick <= frame) { low = middle + 1; } else { high = middle; }
    }
    var from = low;
    while (from > 0 && logShown[from - 1].tick === logShown[low - 1].tick) { from -= 1; }
    // A hidden list has no place to scroll to, so it catches up when its tab opens.
    var seen = logRows.clientHeight > 0;
    if (from === logNow[0] && low === logNow[1] && logSeen === seen) { return; }
    logSeen = seen;
    logRowOf.slice(logNow[0], logNow[1]).forEach(function (row) { row.removeAttribute("aria-current"); });
    logNow = [from, low];
    logRowOf.slice(from, low).forEach(function (row) { row.setAttribute("aria-current", "true"); });
    // Only the list scrolls, never the page.
    if (low > from && seen) {
      var box = logRows.getBoundingClientRect(), top = logRowOf[from].getBoundingClientRect().top;
      var bottom = logRowOf[low - 1].getBoundingClientRect().bottom;
      if (top < box.top || bottom > box.bottom) { logRows.scrollTop += top - box.top - box.height / 3; }
    }
  }
  logTypes.forEach(function (box) { box.addEventListener("change", drawLog); });
  logChips.forEach(function (chip) {
    chip.addEventListener("click", function () {
      logFilter = chip.getAttribute("data-filter");
      logChips.forEach(function (other) { other.setAttribute("aria-pressed", String(other === chip)); });
      drawLog();
    });
  });

  // The kills, deaths and captures of the whole match, under the timeline: the same items as in the log.
  var eventBox = byId("event-marks"), eventsOf = null, eventsLast = 0;
  var MATCH_EVENTS = ["kill", "death", "capture"];
  function matchEvents() {
    var ep = views[state.side].ep;
    return ep && ep.players ? itemsOf(ep.players).filter(function (item) { return MATCH_EVENTS.indexOf(item.type) >= 0; }) : [];
  }
  function drawEvents() {
    var ep = views[state.side].ep, pl = ep && ep.players;
    eventBox.hidden = !pl;
    if (!pl) { return; }
    var last = Math.max(frames() - 1, 1);
    if (eventsOf !== pl || eventsLast !== last) {
      eventsOf = pl; eventsLast = last;
      eventBox.replaceChildren();
      var dt = views[state.side].ck.dt, titles = {}, found = matchEvents();
      // Marks of one frame lie on each other, so each of them names them all.
      found.forEach(function (item) { (titles[item.tick] = titles[item.tick] || []).push(itemText(pl, item, dt)); });
      found.forEach(function (item) {
        var mark = document.createElement("button");
        mark.type = "button"; mark.tabIndex = -1; // N and P step through them
        mark.className = "ev " + item.type + (item.teamKill ? " tk" : "");
        // A triangle in the colour of the killer over a cross in the colour of the one who died.
        [["by", item.type === "capture" ? undefined : item.bot], ["of", item.victim]].forEach(function (part) {
          if (part[1] !== undefined) { span(mark, part[0] + (pl.list[part[1]] ? " " + sideOf(pl, pl.list[part[1]]) : "")); }
        });
        mark.title = titles[item.tick].join("\n");
        mark.setAttribute("aria-label", titles[item.tick].join(", "));
        mark.setAttribute("data-frame", String(item.tick));
        mark.style.setProperty("--at", Math.max(0, Math.min(1, item.tick / last)));
        // The timeline takes the focus, so that Space plays from here and does not press the mark again.
        mark.addEventListener("click", function () { stop(); jump(item.tick); scrub.focus(); });
        eventBox.appendChild(mark);
      });
    }
  }
  function toEvent(direction) {
    var here = Math.floor(state.frame);
    var found = matchEvents().map(function (e) { return e.tick; }).filter(function (t) { return (t - here) * direction > 0; });
    stop();
    if (found.length) { jump(direction > 0 ? Math.min.apply(null, found) : Math.max.apply(null, found)); }
  }
  function draw() {
    addressSoon();
    showTargetControls();
    drawBanner();
    drawRoster();
    drawEvents();
    drawLog();
    var b = bounds();
    ["a", "b"].forEach(function (side) {
      var v = views[side];
      fitCanvas(v.canvas);
      var g = v.canvas.getContext("2d");
      g.clearRect(0, 0, v.canvas.width, v.canvas.height);
      var ground = groundOf(v);
      fillWallPin();
      if (!v.ep) {
        g.fillStyle = ground ? "#2c302b" : css("--panel-2", "#fafafa");
        g.fillRect(0, 0, v.canvas.width, v.canvas.height);
        return;
      }
      var to = project(v, b);
      var i = Math.min(Math.floor(state.frame), v.ep.bot.length - 1);
      if (ground) {
        var eye = v.ep.bot_z[i] + (DATA.eye_heights.stand || 0), slice = wallIndex(ground, eye, v);
        g.drawImage(groundLayer(v, ground, to, b, slice), 0, 0);
        if (slice !== null) { drawWallLabel(g, ground, slice, eye, v); }
      } else {
        g.fillStyle = css("--panel-2", "#fafafa");
        g.fillRect(0, 0, v.canvas.width, v.canvas.height);
      }
      var count = v.ep.bot.length, drawn = pathsOf(v.ep), hot = [];
      var targetShown = v.ep.has_target !== false;
      if (v.ep.players) {
        var paths = pathLayer(v, to, b, state.picked && state.side === side ? state.bot : null);
        g.drawImage(paths.canvas, 0, 0);
        hot = paths.hot;
      } else {
        LAYERS.forEach(function (layer) {
          if (layerOn(layer.key) && (layer.key !== "target" || targetShown)) {
            hot = hot.concat(drawPath(g, layer, drawn[layer.key], count, to));
          }
        });
      }
      v.canvas._pathPoints = hot;
      var bot = to(v.ep.bot[i]), hasTarget = v.ep.has_target !== false;
      var target = hasTarget ? to(v.ep.target[i]) : bot;
      var start = to(v.ep.bot[0]);
      if (!v.ep.players) { dot(g, start, "#1a8a3a", 11, true); }
      var goalAt = v.ep.goal || (v.ep.route.length ? v.ep.route[v.ep.route.length - 1] : null);
      var goal = goalAt ? to(goalAt) : null;
      if (goal) {
        g.fillStyle = "#7b3fa0"; g.beginPath();
        g.moveTo(goal[0], goal[1] - 11); g.lineTo(goal[0] + 11, goal[1]);
        g.lineTo(goal[0], goal[1] + 11); g.lineTo(goal[0] - 11, goal[1]); g.closePath(); g.fill();
      }
      if (hasTarget && v.ep.aim[i]) {
        // The line follows the learner's view, as far as the target; a record without a view draws it to the target.
        var view = v.ep.view && v.ep.view[i], hidden = v.ep.seen && !v.ep.seen[i], end = target;
        if (view) {
          var reach = Math.max(Math.hypot(target[0] - bot[0], target[1] - bot[1]), 30), rad = view[0] * Math.PI / 180;
          end = [bot[0] + Math.cos(rad) * reach, bot[1] - Math.sin(rad) * reach];
        }
        if (hidden) { g.setLineDash([6, 4]); }
        line(g, [bot, end], hidden ? "#888" : "#e08a00", 2);
        g.setLineDash([]);
        if (v.ck.kind !== "movement") {
          var label = heightText(v.ep.bot_z[i], v.ep.target_z[i]);
          g.font = "600 12px sans-serif"; g.textBaseline = "middle";
          var lx = (bot[0] + target[0]) / 2 + 6, ly = (bot[1] + target[1]) / 2 - 8;
          g.fillStyle = "rgba(255,255,255,.88)"; g.fillRect(lx - 3, ly - 8, g.measureText(label).width + 6, 16);
          g.fillStyle = "#222"; g.fillText(label, lx, ly);
        }
      }
      if (hasTarget) { g.fillStyle = "#c33"; g.fillRect(target[0] - 6, target[1] - 6, 12, 12); }
      var points = [bot, target];
      if (v.ep.players) {
        var pl = v.ep.players, mine = state.picked && state.side === side ? state.bot : null;
        var scale = Math.min(v.canvas.width / (b.x1 - b.x0), v.canvas.height / (b.y1 - b.y0));
        var spread = mine !== null && state.cone ? spreadOf(pl, pl.list[mine], i) : null;
        v.canvas._spread = spread;
        var labels = drawObjectives(g, pl, i, to, scale);
        drawOrdnance(g, pl, i, to, scale);
        if (spread !== null) { drawSpread(g, pl.list[mine], i, spread, to(pl.list[mine].track[i]), scale); }
        points = drawPlayers(g, pl, i, to, mine, labels);
        setText(v.score, ofStep(v, playersText(v.ep, i)));
      } else { dot(g, bot, "#2a5db0", 6, false); }
      if (hasTarget && v.ep.hits[i]) { dot(g, target, "#1a8a3a", 12, true); }
      var chosen = state.picked && state.side === side ? points[state.bot] : null;
      if (chosen && !v.ep.players) { dot(g, chosen, "#000", 11, true); }
      if (state.hover && state.hover.side === side && (state.hover.bot !== null)) {
        dot(g, points[state.hover.bot] || bot, "#666", 15, true);
      }
      v.canvas._points = points;
      v.canvas._marks = (v.ep.players ? namesOf(v.ep).map(function (name, k) {
        return { p: points[k], text: fill(T.point_bot, { name: name }) };
      }) : [
        { p: bot, text: fill(T.point_bot, { name: T.bot_0 }) }
      ].concat(hasTarget ? [{ p: target, text: T.point_target }] : [])).concat(v.ep.players ? [] : [
        { p: start, text: T.point_start }
      ]).concat(goal ? [{ p: goal, text: v.ep.goal ? T.point_goal : T.point_goal_drawn }] : []);
    });
    scrub.value = String(Math.floor(state.frame));
    byId("track").style.setProperty("--now", frames() > 1 ? Math.floor(state.frame) / (frames() - 1) : 0);
    var dtNow = (views.a.ck || views.b.ck || { dt: 0.1 }).dt;
    var endNow = endOf();
    frameText.textContent = fill(T.frame, { frame: Math.floor(state.frame), last: frames() - 1,
      time: (Math.floor(state.frame) * dtNow).toFixed(1) }) + " · " + speed.options[speed.selectedIndex].text +
      (endNow && Math.floor(state.frame) === endNow.tick ? (endNow.kind === "goal" ? T.frame_goal : T.frame_limit) :
        endNow && endNow.kind === "goal" && state.frame > endNow.tick ? T.frame_frozen : "");
    scrub.setAttribute("aria-valuetext", fill(T.frame_spoken, { frame: Math.floor(state.frame),
      time: (Math.floor(state.frame) * dtNow).toFixed(1) }));
    drawEnd();
    drawTimeline();
    sync3d();
  }

  function fillBots() {
    pickBot.replaceChildren();
    if (!state.picked) { option(pickBot, "", T.pick_bot); }
    namesOf(views[state.side].ep).forEach(function (name, i) { option(pickBot, i, name); });
    pickBot.value = state.picked ? String(state.bot) : "";
    pickSide.value = state.side;
  }

  function current() {
    var ep = views[state.side].ep;
    return ep && ep.state === "ok" ? ep : null;
  }

  function inspect() {
    fieldsBox.replaceChildren();
    if (rebuild) { rebuild.hidden = true; }
    timelineBox.hidden = !current() || !state.picked;
    var ep = views[state.side].ep;
    if (!state.picked) {
      inspectorNote.textContent = T.inspect_none;
      return;
    }
    if (!ep) { inspectorNote.textContent = T.inspect_nothing; return; }
    var step = views[state.side].ck.step;
    var full = ep.state === "ok" ? ep.full : null;
    if (ep.state === "drifted") {
      inspectorNote.textContent = fill(T.inspect_drift, { drift: ep.drift });
    } else if (ep.state === "cannot-rebuild") {
      inspectorNote.textContent = fill(T.inspect_gone, { step: step });
    } else if (ep.state === "not-built" || ep.state === "no-record") {
      inspectorNote.textContent = ep.state === "no-record" ? T.inspect_no_record :
        CAN_REBUILD ? T.inspect_not_built : T.inspect_static;
      if (rebuild) { rebuild.hidden = !(CAN_REBUILD && ep.state === "not-built"); }
    } else {
      inspectorNote.textContent = fill(T.inspect_now, { stage: full.stage, bot: namesOf(ep)[state.bot], tick: Math.floor(state.frame) });
    }
    if (!full) { return; }
    var row = full.ticks[Math.min(Math.floor(state.frame), full.ticks.length - 1)][state.bot];
    DATA.groups.forEach(function (group) {
      var names = full.fields.filter(function (name) {
        return (DATA.fields[name] ? DATA.fields[name][0] : "other") === group;
      });
      if (!names.length) { return; }
      var h = document.createElement("h4");
      h.textContent = group;
      var dl = document.createElement("dl");
      names.forEach(function (name) {
        var dt = document.createElement("dt"), dd = document.createElement("dd");
        dt.textContent = DATA.fields[name] ? DATA.fields[name][1] : name;
        dd.textContent = JSON.stringify(row[name]);
        dl.appendChild(dt); dl.appendChild(dd);
      });
      fieldsBox.appendChild(h); fieldsBox.appendChild(dl);
    });
  }

  function jump(frame) {
    state.frame = Math.max(0, Math.min(frame, frames() - 1));
    draw(); inspect();
  }

  // The marks of the picked player. Of a replay with every player the shots are left out unless asked for: there
  // are far too many of them to read.
  var showShots = byId("show-shots");
  function marksOf(ep) {
    var list = ep.marks[String(state.bot)] || [];
    return ep.players && !showShots.checked ? list.filter(function (m) { return m.type !== "shot"; }) : list;
  }
  showShots.addEventListener("change", function () { drawTimeline(); });
  var marksOn = "";
  function drawTimeline() {
    if (timeline.clientWidth > 0) { timeline.width = timeline.clientWidth; }
    var g = timeline.getContext("2d");
    var w = timeline.width, h = timeline.height;
    g.clearRect(0, 0, w, h);
    g.fillStyle = css("--panel-2", "#fafafa"); g.fillRect(0, 0, w, h);
    var ep = current();
    if (!ep || !state.picked) { marksBox.replaceChildren(); marksOn = ""; return; }
    showShots.parentNode.hidden = !ep.players;
    var shown = (ep.marks[String(state.bot)] || []).length > 0 ||
      ["health", "magazine"].some(function (name) { return ep.full.fields.indexOf(name) >= 0; });
    timelineBox.hidden = !shown;
    if (!shown) { return; }
    var n = ep.full.ticks.length;
    var x = function (t) { return n > 1 ? t / (n - 1) * (w - 1) : 0; };
    [["health", "#2a5db0"], ["magazine", "#e08a00"]].forEach(function (pair) {
      if (ep.full.fields.indexOf(pair[0]) < 0) { return; }
      var values = ep.full.ticks.map(function (tick) { return Number(tick[state.bot][pair[0]]) || 0; });
      var top = 1;
      for (var vi = 0; vi < values.length; vi++) { if (values[vi] > top) { top = values[vi]; } }
      line(g, values.map(function (v, t) { return [x(t), h - 14 - v / top * (h - 30)]; }), pair[1], 2);
    });
    // The buttons stay while the marks are the same, so a click while the replay plays still meets its button.
    var marks = marksOf(ep), key = JSON.stringify(marks), fresh = key !== marksOn;
    if (fresh) { marksBox.replaceChildren(); marksOn = key; }
    marks.forEach(function (mark) {
      g.fillStyle = "#c33"; g.fillRect(x(mark.frame) - 1, h - 12, 3, 12);
      if (!fresh) { return; }
      var b = document.createElement("button");
      b.type = "button";
      b.textContent = fill(T.inspect_mark, { type: mark.type, tick: mark.frame });
      b.setAttribute("data-frame", String(mark.frame));
      b.addEventListener("click", function () { jump(mark.frame); });
      marksBox.appendChild(b);
    });
    g.fillStyle = "#000"; g.fillRect(x(Math.min(Math.floor(state.frame), n - 1)), 0, 1, h);
  }

  timeline.addEventListener("mousemove", function (e) {
    if (!(e.buttons & 1)) { return; }
    var n = frames(), rect = timeline.getBoundingClientRect();
    jump(Math.round((e.clientX - rect.left) / rect.width * (n - 1)));
  });
  timeline.addEventListener("click", function (e) {
    var ep = current();
    if (!ep) { return; }
    var rect = timeline.getBoundingClientRect();
    var n = ep.full.ticks.length;
    var px = (e.clientX - rect.left) / rect.width * timeline.width;
    var frame = Math.round(px / (timeline.width - 1) * (n - 1));
    var best = null;
    marksOf(ep).forEach(function (mark) {
      var d = Math.abs(mark.frame - frame) / Math.max(n - 1, 1) * timeline.width;
      if (d <= 6 && (best === null || d < best.d)) { best = { d: d, frame: mark.frame }; }
    });
    jump(best ? best.frame : frame);
  });

  ["a", "b"].forEach(function (side) {
    views[side].canvas.addEventListener("click", function (e) {
      var points = views[side].canvas._points;
      if (!points) { return; }
      var rect = views[side].canvas.getBoundingClientRect();
      var px = (e.clientX - rect.left) / rect.width * views[side].canvas.width;
      var py = (e.clientY - rect.top) / rect.height * views[side].canvas.height;
      var best = null;
      points.forEach(function (p, i) {
        var d = Math.hypot(p[0] - px, p[1] - py);
        if (d <= 20 && (best === null || d < best.d)) { best = { d: d, bot: i }; }
      });
      if (best) { choosePlayer(best.bot, side, null); return; }
      var onPath = pathPointAt(views[side].canvas, px, py);
      if (onPath) { stop(); jump(onPath.frame); }
    });
    views[side].canvas.addEventListener("mousemove", function (e) {
      var canvas = views[side].canvas;
      var rect = canvas.getBoundingClientRect();
      var px = (e.clientX - rect.left) / rect.width * canvas.width;
      var py = (e.clientY - rect.top) / rect.height * canvas.height;
      var near = null, bot = null;
      (canvas._marks || []).forEach(function (m, i) {
        var d = Math.hypot(m.p[0] - px, m.p[1] - py);
        if (d <= 20 && (near === null || d < near.d)) { near = { d: d, text: m.text }; bot = i < (canvas._points || []).length ? i : null; }
      });
      var onPath = near ? null : pathPointAt(canvas, px, py);
      canvas.style.cursor = bot !== null || onPath ? "pointer" : "default";
      canvas.title = near ? near.text : onPath ? pathText(side, onPath) : T.map_hint;
      var same = (state.hover === null && bot === null) ||
        (state.hover !== null && state.hover.side === side && state.hover.bot === bot);
      if (!same) { state.hover = bot === null ? null : { side: side, bot: bot }; draw(); }
    });
    views[side].canvas.addEventListener("mouseleave", function () {
      if (state.hover) { state.hover = null; draw(); }
    });
  });

  pickBot.addEventListener("change", function () {
    if (pickBot.value === "") { return; }
    state.bot = parseInt(pickBot.value, 10); state.picked = true; fillBots(); draw(); inspect();
  });
  pickSide.addEventListener("change", function () {
    state.side = pickSide.value;
    if (state.bot >= namesOf(views[state.side].ep).length) { state.bot = 0; }
    fillBots(); draw(); inspect();
  });
  picks.a.addEventListener("change", function () { state.stepA = parseInt(picks.a.value, 10); fillEpisodes(); select(); });
  picks.b.addEventListener("change", function () {
    state.stepB = picks.b.value === "" ? null : parseInt(picks.b.value, 10);
    if (state.stepB === null && state.side === "b") { state.side = "a"; }
    fillEpisodes(); select();
  });
  picks.episode.addEventListener("change", function () { state.episode = parseInt(picks.episode.value, 10); select(); });
  scrub.addEventListener("input", function () { jump(parseInt(scrub.value, 10)); });
  byId("back").addEventListener("click", function () { stop(); jump(Math.floor(state.frame) - 1); });
  byId("forward").addEventListener("click", function () { stop(); jump(Math.floor(state.frame) + 1); });


  // Keyboard controls, as in a video player; the 3D viewer forwards the same keys from its frame, so both views
  // follow. Shortcuts are ignored while typing in a field.
  function seconds(n) { return Math.round(n / (views.a.ck || views.b.ck || { dt: 0.1 }).dt); }
  function faster(direction) {
    var next = Math.max(0, Math.min(speed.options.length - 1, speed.selectedIndex + direction));
    speed.selectedIndex = next; draw();
  }
  // What each key does, by the action that the page's list of keys gives it (`SHORTCUTS` in `mapgen.report.copy`).
  function tell3d(kind) {
    if (view3d.frame.contentWindow) { view3d.frame.contentWindow.postMessage({ kind: kind }, "*"); }
  }
  function nextPlayer(step) {
    var count = namesOf(views[state.side].ep).length;
    choosePlayer(state.picked ? (state.bot + step + count) % count : step > 0 ? 0 : count - 1, state.side, null);
  }
  function move(n) { jump(Math.floor(state.frame) + n); }
  var ACTIONS = {
    play: function () { playButton.click(); },
    slower: function () { faster(-1); },
    faster: function () { faster(1); },
    frame_back: function () { stop(); move(-1); },
    frame_on: function () { stop(); move(1); },
    second_back: function () { move(-seconds(1)); },
    second_on: function () { move(seconds(1)); },
    five_back: function () { move(-seconds(5)); },
    five_on: function () { move(seconds(5)); },
    first: function () { jump(0); },
    last: function () { jump(frames() - 1); },
    tenth: function (key) { jump(Math.round((frames() - 1) * parseInt(key, 10) / 10)); },
    help: function () { if (keysHelp.open) { keysHelp.close(); } else { openKeys(); } }
  };
  // These need a replay that holds every player.
  var PLAYER_ACTIONS = {
    next_event: function () { toEvent(1); },
    last_event: function () { toEvent(-1); },
    player_back: function () { nextPlayer(-1); },
    player_on: function () { nextPlayer(1); },
    model: function () { nextModel(); },
    camera: function () { setCamera(CAMERA_ORDER[(CAMERA_ORDER.indexOf(camMode) + 1) % CAMERA_ORDER.length]); },
    objective: function () { focusObjective(); },
    cut: function () { tell3d("cut"); }
  };
  function handleKey(key) {
    var name = T.keys && T.keys[key.toLowerCase()];
    // The window of keys lies over the page, so only its own key works.
    if (!name || (keysHelp.open && name !== "help")) { return false; }
    if (name === "reset") { if (!shows3d()) { return false; } tell3d("reset"); return true; }
    var action = ACTIONS[name] || (isCore() && PLAYER_ACTIONS[name]);
    if (!action) { return false; }
    action(key);
    return true;
  }
  window.playerKey = handleKey;
  // A modal dialog: the browser keeps the focus inside, closes it on Escape and gives the focus back.
  var keysHelp = byId("keys-help");
  function openKeys() {
    closeMenus();
    if (keysHelp.isConnected && !keysHelp.open) { keysHelp.showModal(); }
  }
  byId("keys-button").addEventListener("click", openKeys);
  byId("keys-close").addEventListener("click", function () { keysHelp.close(); });
  // Its content fills it, so a click on the dialog itself is one beside the content.
  keysHelp.addEventListener("click", function (e) { if (e.target === keysHelp) { keysHelp.close(); } });
  window.addEventListener("keydown", function (e) {
    var tag = e.target && e.target.tagName;
    if (e.ctrlKey || e.metaKey || e.altKey || tag === "SELECT" || tag === "TEXTAREA" ||
        (tag === "INPUT" && e.target.type !== "range" && e.target.type !== "checkbox")) { return; }
    // A focused button keeps its own Space and Enter.
    if (tag === "BUTTON" && (e.key === " " || e.key === "Enter")) { return; }
    if (handleKey(e.key)) { e.preventDefault(); }
  });
  window.addEventListener("message", function (e) {
    if (e.source === view3d.frame.contentWindow && e.data && e.data.kind === "key" && typeof e.data.key === "string") {
      handleKey(e.data.key);
    }
  });

  function stop() { state.playing = false; playButton.textContent = T.play; addressSoon(); }
  function tickLoop(now) {
    if (!state.playing) { return; }
    var dt = (views.a.ck || views.b.ck).dt;
    // The first animation timestamp can be earlier than the click's `performance.now()`; a negative step would
    // put the frame before 0 and stop the loop in `draw`.
    var before = state.frame;
    state.frame = Math.max(0, state.frame + Math.max(0, now - state.last) / 1000 / dt * parseFloat(speed.value));
    state.last = now;
    // Playback stops on the end frame unless it started past it.
    var limit = stopFrame();
    if (state.frame >= frames() - 1) { state.frame = frames() - 1; stop(); }
    else if (before < limit && state.frame >= limit) { state.frame = limit; stop(); }
    draw();
    inspect();
    if (state.playing) { requestAnimationFrame(tickLoop); }
  }
  playButton.addEventListener("click", function () {
    if (state.playing) { stop(); return; }
    if (!views.a.ck && !views.b.ck) { return; } // nothing is loaded yet
    if (state.frame >= stopFrame()) { state.frame = 0; }
    state.playing = true; playButton.textContent = T.pause; state.last = performance.now();
    requestAnimationFrame(tickLoop);
  });

  if (rebuild) { rebuild.addEventListener("click", function () {
    var view = views[state.side];
    rebuild.hidden = true;
    inspectorNote.textContent = T.rebuilding;
    var url = "api/resim?step=" + encodeURIComponent(view.ck.step) + "&episode=" + encodeURIComponent(view.ep.index);
    fetch(url, { cache: "no-store" }).then(function (r) { return r.json(); }).then(function (doc) {
      Object.keys(doc).forEach(function (key) { view.ep[key] = doc[key]; });
      inspect(); drawTimeline();
      if (doc.message && doc.state !== "ok") { inspectorNote.textContent = doc.message; }
    }).catch(function (error) {
      inspectorNote.textContent = fill(T.rebuild_failed, { error: error.message });
    });
  }); }

  // The live page asks this every few seconds (`live.js`): the list again, and a shown checkpoint whose files
  // changed is loaded again. Nothing is drawn when the list is the same. `false` keeps the failure note.
  var listed = null, asking = null;
  function refreshList() {
    return getJson("api/replays/index.json").then(function (doc) {
      if (doc.revision === listed) { return true; }
      // Keep what is shown while the folder briefly holds no replay.
      if (!doc.checkpoints.length) { return false; }
      var old = {};
      checkpoints.forEach(function (ck) { old[ck.step] = ck; });
      var next = doc.checkpoints.map(function (ck) {
        var had = old[ck.step];
        return had && had.rev === ck.rev ? had : ck;
      });
      var first = listed === null;
      listed = doc.revision;
      checkpoints.length = 0;
      Array.prototype.push.apply(checkpoints, next);
      if (first) { fillPickers(); select(); return true; }
      if (!byStep(state.stepA)) { state.stepA = checkpoints[0].step; }
      if (state.stepB !== null && !byStep(state.stepB)) { state.stepB = null; state.side = "a"; }
      fillSteps();
      fillEpisodes();
      var changed = byStep(state.stepA) !== views.a.ck || byStep(state.stepB) !== views.b.ck;
      if (changed) { select(); }
      return true;
    });
  }
  window.playerRefresh = LAZY ? function () {
    if (!asking) {
      asking = refreshList().then(function (ok) { asking = null; return ok; },
        function (error) { asking = null; throw error; });
    }
    return asking;
  } : null;

  if (LAZY) {
    loadNote.setAttribute("data-state", "loading"); loadNote.textContent = T.loading_list;
    loadNote.hidden = false;
    window.playerRefresh().catch(function () { loadNote.setAttribute("data-state", "error"); loadNote.textContent = T.list_failed; });
  } else {
    fillPickers();
    select();
  }
  if (!HAS_3D) {
    [byId("mode-3d"), byId("mode-both"), byId("focus-objective"), byId("cam-behind")].concat(Array.prototype.slice.call(document.querySelectorAll("[data-card]")))
      .forEach(function (button) { button.disabled = true; button.title = T.no_3d; });
  }
  setMode("both");
  draw();
})();
