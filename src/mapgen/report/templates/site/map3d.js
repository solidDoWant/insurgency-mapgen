"use strict";
// The 3D map viewer. Map data arrives through MAP3D.register (one script file per map); text from the data is
// written with textContent only. `window.map3d` exposes the state for the browser tests.
(function () {
  // A node that the page lacks (an older or newer page than this script) is stood in for by a detached one, so no
  // step throws. The check boxes that a fresh page ticks are ticked in the stand-in too.
  var TICKED = ["show-mesh", "show-props", "show-areas", "show-regions", "show-path-route", "show-path-bot",
    "show-path-target", "cut-on", "cut-auto"];
  var stubs = {};
  function byId(id) {
    var node = document.getElementById(id) || stubs[id];
    if (node) { return node; }
    node = stubs[id] = document.createElement(id === "pick-map" ? "select" : /^(info|cut-value)$/.test(id) ? "span" : "input");
    if (node.tagName === "INPUT") {
      node.type = id === "cut-height" ? "range" : "checkbox";
      node.checked = TICKED.indexOf(id) >= 0;
    }
    // Some steps go to the parent and write the text after the node, so it has both.
    var parent = document.createElement("div");
    parent.appendChild(node); parent.appendChild(document.createTextNode(""));
    return node;
  }
  var maps = {};
  window.MAP3D = { register: function (name, doc) { maps[name] = doc; if (window.map3d) { window.map3d.onData(name); } } };
  var holder = document.getElementById("view");
  if (!holder || !window.THREE) { return; }
  var T = window.THREE, TEXT = UI.texts("map3d"), fill = UI.fill;
  var info = byId("info");
  var renderer = new T.WebGLRenderer({ antialias: true, preserveDrawingBuffer: true });
  renderer.setPixelRatio(Math.min(window.devicePixelRatio || 1, 2));
  holder.appendChild(renderer.domElement);
  var canvas = renderer.domElement;
  var scene = new T.Scene();
  scene.background = new T.Color(0x14161a);
  var sky = new T.HemisphereLight(0xdde6ff, 0x586070, 0.55);
  sky.position.set(0, 0, 1);
  scene.add(sky);
  var sun = new T.DirectionalLight(0xffffff, 0.35);
  sun.position.set(0.4, -0.6, 1); sun.target.position.set(0, 0, 0); scene.add(sun.target);
  scene.add(sun);
  var camera = new T.PerspectiveCamera(60, 1, 5, 60000);
  camera.up.set(0, 0, 1); // Hammer units: z is up
  var EDGE_COLOURS = { walk: 0x6ec1ff, stairs: 0xffd166, drop: 0xff8c42, jump: 0xc792ea, ladder: 0x7ee787 };
  var state = { map: null, doc: null, area: null, target: null, visibleCount: 0, kinds: {}, meshFaces: 0,
    areaCount: 0, edgeCounts: {}, rayResult: null, regions: [] };
  var REGION_COLOURS = { 0: 0xff3df2, 1: 0x19e6ff };
  var view = { target: new T.Vector3(), yaw: 0.8, pitch: 0.9, dist: 2000 };
  var meshBox = null;
  var groups = { mesh: null, props: null, areas: null, edges: {}, sight: null, ray: null, regions: null };
  var rows = null;
  // Geometry above the cut height is clipped from the mesh materials only, so the area overlay and the bots stay.
  var CUT_ABOVE_FLOOR = 72;
  var cutPlane = new T.Plane(new T.Vector3(0, 0, -1), 1e9);
  // Four vertical planes that keep only the ground inside a region's box; open (far away) until a region is focused
  // with "hide outside" on.
  var boxPlanes = [new T.Plane(new T.Vector3(1, 0, 0), 1e9), new T.Plane(new T.Vector3(-1, 0, 0), 1e9),
    new T.Plane(new T.Vector3(0, 1, 0), 1e9), new T.Plane(new T.Vector3(0, -1, 0), 1e9)];
  var BOX_MARGIN = 150;
  var regionIds = []; // the area indices of each entry of state.regions
  renderer.localClippingEnabled = true;
  function cutOn() { return byId("cut-on").checked; }
  function onTop() { return byId("areas-on-top").checked; }
  // With every player in the replay the automatic cut, to the floor of the followed one, is kept apart from the
  // slider: it applies while the camera follows or looks through a player, and the slider keeps its value.
  function autoCut() {
    return coreMode && byId("cut-auto").checked && replay.autoZ !== null && !replay.focus &&
      (replay.mode === "follow" || replay.mode === "eye");
  }
  function applyCut() {
    redraw();
    var slider = byId("cut-height");
    var height = autoCut() ? replay.autoZ : parseFloat(slider.value);
    cutPlane.constant = cutOn() ? height : 1e9;
    byId("cut-value").textContent = Math.round(height);
  }
  // A picture is drawn only after something changed it: `redraw` asks for the next frame to draw.
  var stale = true;
  function redraw() { stale = true; }
  function setCut(z) {
    var slider = byId("cut-height");
    slider.value = Math.max(parseFloat(slider.min), Math.min(parseFloat(slider.max), z));
    applyCut();
  }
  function applyOnTop() {
    redraw();
    if (groups.areas) { groups.areas.material.depthTest = !onTop(); groups.areas.renderOrder = onTop() ? 10 : 0; }
    if (groups.ray) { groups.ray.material.depthTest = !onTop(); groups.ray.renderOrder = 11; }
  }

  function decode(b64, Type) {
    var bin = atob(b64);
    var bytes = new Uint8Array(bin.length);
    for (var i = 0; i < bin.length; i++) { bytes[i] = bin.charCodeAt(i); }
    return new Type(bytes.buffer);
  }
  function clear(key) {
    var g = groups[key];
    if (g) { scene.remove(g); g.traverse(function (o) { if (o.geometry) { o.geometry.dispose(); } }); groups[key] = null; }
  }
  function clearAll() {
    clear("mesh"); clear("props"); clear("areas"); clear("sight"); clear("ray"); clear("regions");
    Object.keys(groups.edges).forEach(function (k) { scene.remove(groups.edges[k]); });
    groups.edges = {};
  }
  function heightColour(z, lo, hi) {
    var t = hi > lo ? (z - lo) / (hi - lo) : 0.5;
    return new T.Color().setHSL(0.62 - 0.6 * t, 0.7, 0.5);
  }
  function sees(i, j) { return (rows.data[i * rows.stride + (j >> 3)] >> (7 - (j & 7))) & 1; }
  function eye(i) { var c = state.doc.areas[i].center; return new T.Vector3(c[0], c[1], c[2] + state.doc.eye_heights[i]); }

  function buildMesh(doc) {
    var positions = decode(doc.positions, Float32Array);
    function part(indices, colour) {
      var geometry = new T.BufferGeometry();
      geometry.setAttribute("position", new T.BufferAttribute(positions, 3));
      geometry.setIndex(new T.BufferAttribute(indices, 1));
      geometry.computeVertexNormals();
      var mesh = new T.Mesh(geometry, new T.MeshLambertMaterial({ color: colour,
        side: T.DoubleSide, polygonOffset: true, polygonOffsetFactor: 1, polygonOffsetUnits: 1,
        clippingPlanes: [cutPlane].concat(boxPlanes) }));
      scene.add(mesh);
      return mesh;
    }
    groups.mesh = part(decode(doc.indices, Uint32Array), 0xb8bcc4);
    groups.props = part(decode(doc.prop_indices, Uint32Array), 0xc4b8a0);
    state.worldFaces = groups.mesh.geometry.index.count / 3;
    state.propFaces = groups.props.geometry.index.count / 3;
    state.meshFaces = state.worldFaces + state.propFaces;
    var all = new T.BufferGeometry();
    all.setAttribute("position", new T.BufferAttribute(positions, 3));
    all.computeBoundingBox();
    meshBox = all.boundingBox;
    var slider = byId("cut-height");
    slider.min = Math.floor(meshBox.min.z); slider.max = Math.ceil(meshBox.max.z);
    setCut(meshBox.max.z);
    return meshBox;
  }
  function areaColours(doc) {
    var zs = doc.areas.map(function (a) { return a.center[2]; });
    var lo = Math.min.apply(null, zs), hi = Math.max.apply(null, zs);
    return doc.areas.map(function (a) { return heightColour(a.center[2], lo, hi); });
  }
  function buildAreas(doc) {
    var n = doc.areas.length;
    var pos = new Float32Array(n * 6 * 3), col = new Float32Array(n * 6 * 3);
    var colours = areaColours(doc);
    doc.areas.forEach(function (a, i) {
      var c = a.corners, order = [0, 1, 2, 0, 2, 3];
      for (var k = 0; k < 6; k++) {
        var p = c[order[k]], o = (i * 6 + k) * 3;
        pos[o] = p[0]; pos[o + 1] = p[1]; pos[o + 2] = p[2] + 0.5;
        col[o] = colours[i].r; col[o + 1] = colours[i].g; col[o + 2] = colours[i].b;
      }
    });
    var geometry = new T.BufferGeometry();
    geometry.setAttribute("position", new T.BufferAttribute(pos, 3));
    geometry.setAttribute("color", new T.BufferAttribute(col, 3));
    var mesh = new T.Mesh(geometry, new T.MeshBasicMaterial({ vertexColors: true, side: T.DoubleSide, transparent: true,
      opacity: 0.85, depthWrite: false }));
    mesh.userData.base = col.slice();
    groups.areas = mesh;
    mesh.visible = byId("show-areas").checked;
    scene.add(mesh);
    applyOnTop();
    state.areaCount = n;
  }
  function buildEdges(doc) {
    var by = {};
    doc.edges.forEach(function (e) { (by[e[2]] = by[e[2]] || []).push(e); });
    Object.keys(by).forEach(function (kind) {
      var list = by[kind], pos = new Float32Array(list.length * 6);
      list.forEach(function (e, i) {
        var a = doc.areas[e[0]].center, b = doc.areas[e[1]].center;
        pos.set([a[0], a[1], a[2] + 4, b[0], b[1], b[2] + 4], i * 6);
      });
      var geometry = new T.BufferGeometry();
      geometry.setAttribute("position", new T.BufferAttribute(pos, 3));
      var lines = new T.LineSegments(geometry, new T.LineBasicMaterial({ color: EDGE_COLOURS[kind] || 0xffffff }));
      lines.userData.allPositions = pos;
      var box = document.querySelector('[data-kind="' + kind + '"]');
      lines.visible = box ? box.checked : true;
      groups.edges[kind] = lines;
      scene.add(lines);
      state.edgeCounts[kind] = list.length;
    });
  }

  // Each region of an episode: its areas outlined in the colour of its level and the anchor marked with a pole and
  // a diamond above its centre.
  function buildRegions(doc) {
    var group = new T.Group(), index = {};
    regionIds = [];
    doc.areas.forEach(function (a, i) { index[a.id] = i; });
    var listed = (doc.regions || []).slice();
    var own = replay.region;
    if (own && own.map_name === state.map && index[own.anchor] !== undefined &&
        !listed.some(function (r) { return r.level === 0 && r.anchor === own.anchor; })) {
      listed.push({ level: 0, anchor: own.anchor, area_ids: own.area_ids.filter(function (id) { return index[id] !== undefined; }) });
    }
    listed.forEach(function (region) {
      var colour = REGION_COLOURS[region.level] || 0xffffff, lift = 2 + 2 * region.level, pos = [];
      region.area_ids.forEach(function (id) {
        var c = doc.areas[index[id]].corners;
        for (var k = 0; k < 4; k++) {
          var p = c[k], q = c[(k + 1) % 4];
          pos.push(p[0], p[1], p[2] + lift, q[0], q[1], q[2] + lift);
        }
      });
      var geometry = new T.BufferGeometry();
      geometry.setAttribute("position", new T.BufferAttribute(new Float32Array(pos), 3));
      group.add(new T.LineSegments(geometry, new T.LineBasicMaterial({ color: colour, depthTest: false })));
      var centre = doc.areas[index[region.anchor]].center;
      var pole = new T.BufferGeometry().setFromPoints([new T.Vector3(centre[0], centre[1], centre[2]),
        new T.Vector3(centre[0], centre[1], centre[2] + 120)]);
      group.add(new T.Line(pole, new T.LineBasicMaterial({ color: colour, depthTest: false })));
      var diamond = new T.Mesh(new T.OctahedronGeometry(14), new T.MeshBasicMaterial({ color: colour, depthTest: false }));
      diamond.position.set(centre[0], centre[1], centre[2] + 134);
      group.add(diamond);
      state.regions.push({ level: region.level, anchor: region.anchor, areaCount: region.area_ids.length,
        anchorIndex: index[region.anchor] });
      regionIds.push(region.area_ids.map(function (id) { return index[id]; }));
    });
    group.visible = byId("show-regions").checked;
    groups.regions = group;
    scene.add(group);
  }
  function paintAreas(selected, seen) {
    var mesh = groups.areas;
    if (!mesh) { return; }
    var colour = mesh.geometry.getAttribute("color");
    colour.array.set(mesh.userData.base);
    var n = state.doc.areas.length;
    for (var i = 0; i < n; i++) {
      var tint = null;
      if (i === selected) { tint = [1, 0.9, 0.2]; } else if (seen && seen[i]) { tint = [0.2, 1, 0.3]; }
      else if (selected !== null) { tint = [0.12, 0.12, 0.14]; }
      if (!tint) { continue; }
      for (var k = 0; k < 6; k++) { colour.array.set(tint, (i * 6 + k) * 3); }
    }
    colour.needsUpdate = true;
  }
  function say(text) { info.textContent = text; }

  function pickArea(i) {
    redraw();
    if (!state.doc || i === null || i < 0 || i >= state.doc.areas.length) { return; }
    clear("ray");
    state.area = i; state.target = null; state.rayResult = null;
    var seen = [], count = 0;
    for (var j = 0; j < state.doc.areas.length; j++) { seen[j] = j === i ? 0 : sees(i, j); count += seen[j]; }
    state.visibleCount = count;
    paintAreas(i, seen);
    var c = state.doc.areas[i].center;
    view.target.set(c[0], c[1], c[2]);
    placeCamera();
    if (cutOn()) { setCut(c[2] + CUT_ABOVE_FLOOR); }
    say(fill(TEXT.area_sees, { area: state.doc.areas[i].id, count: count, others: state.doc.areas.length - 1, source: state.doc.sight_source }));
  }
  function samples(i) {
    var area = state.doc.areas[i], c = area.center, h = state.doc.eye_heights[i], out = [eye(i)];
    for (var k = 0; k < area.corners.length; k++) {
      var q = area.corners[k];
      out.push(new T.Vector3((c[0] + q[0]) / 2, (c[1] + q[1]) / 2, (c[2] + q[2]) / 2 + h));
    }
    return out;
  }
  function rayClear(a, b) {
    var dir = b.clone().sub(a), dist = dir.length();
    if (dist < 1e-6) { return true; }
    var hits = new T.Raycaster(a, dir.clone().normalize(), 0, dist).intersectObjects([groups.mesh, groups.props], false);
    return !(hits.length > 0 && hits[0].distance < dist - 1);
  }
  function pickTarget(j) {
    redraw();
    if (state.area === null || j === state.area) { return; }
    clear("ray");
    state.target = j;
    // The matrix counts a pair as seen when any of the 5 x 5 pairs of sample points (area centre and the
    // points halfway to each corner, at eye height) has a clear ray, and only within its sight range.
    var a = eye(state.area), b = eye(j), dist = b.clone().sub(a).length();
    var reached = null, from = samples(state.area), to = samples(j);
    for (var p = 0; p < from.length && !reached; p++) {
      for (var q = 0; q < to.length; q++) {
        if (rayClear(from[p], to[q])) { reached = [from[p], to[q]]; break; }
      }
    }
    var inRange = dist <= state.doc.max_range;
    var blocked = !reached || !inRange;
    if (reached) { a = reached[0]; b = reached[1]; }
    var says = !!sees(state.area, j);
    state.rayResult = { blocked: blocked, matrix: says };
    var g = new T.BufferGeometry().setFromPoints([a, b]);
    var line = new T.Line(g, new T.LineBasicMaterial({ color: blocked ? 0xff4d4d : 0x39ff7a }));
    groups.ray = line;
    applyOnTop();
    scene.add(line);
    say(fill(blocked === !says ? TEXT.ray : TEXT.ray_disagrees, { area: state.doc.areas[state.area].id, other: state.doc.areas[j].id,
      ray: blocked ? (inRange ? TEXT.ray_blocked : TEXT.ray_far) : TEXT.ray_clear, distance: Math.round(dist),
      matrix: says ? TEXT.visible : TEXT.not_visible }));
  }

  function areaAt(event) {
    if (!groups.areas) { return null; }
    var rect = canvas.getBoundingClientRect();
    var ndc = new T.Vector2(((event.clientX - rect.left) / rect.width) * 2 - 1, -((event.clientY - rect.top) / rect.height) * 2 + 1);
    var ray = new T.Raycaster();
    ray.setFromCamera(ndc, camera);
    var hits = ray.intersectObject(groups.areas, false);
    return hits.length ? Math.floor(hits[0].faceIndex / 2) : null;
  }
  function screenOf(i) {
    var c = state.doc.areas[i].center;
    var v = new T.Vector3(c[0], c[1], c[2] + 0.5).project(camera), rect = canvas.getBoundingClientRect();
    return { x: rect.left + (v.x + 1) / 2 * rect.width, y: rect.top + (1 - v.y) / 2 * rect.height };
  }

  function placeCamera() {
    redraw();
    if (replay.mode === "eye" && replay.eyeCam) {
      camera.position.copy(replay.eyeCam.pos);
      camera.lookAt(replay.eyeCam.pos.clone().add(replay.eyeCam.dir));
      return;
    }
    var cp = Math.cos(view.pitch);
    camera.position.set(view.target.x + view.dist * cp * Math.cos(view.yaw), view.target.y + view.dist * cp * Math.sin(view.yaw),
      view.target.z + view.dist * Math.sin(view.pitch));
    camera.lookAt(view.target);
  }
  function resetView() {
    var box = meshBox;
    if (!box) { return; }
    var size = box.getSize(new T.Vector3());
    box.getCenter(view.target);
    view.dist = Math.max(size.x, size.y, size.z) * 1.1;
    view.yaw = 0.8; view.pitch = 0.9;
    placeCamera();
  }
  // The data of a map is a script file, added to the page the first time the map is picked; a plain file page
  // cannot fetch, but it can load a script.
  var requested = {};
  // Said over the view when the data file of a map does not arrive, with a button that asks for it again.
  function clearFailure() {
    var old = document.querySelector("#map-error");
    if (old) { old.remove(); }
  }
  function loadFailed(name) {
    var box = document.createElement("div"), retry = document.createElement("button");
    clearFailure();
    box.id = "map-error";
    box.style.cssText = "position:absolute;top:.6rem;left:.6rem;z-index:20;color:#fff;background:#14161a;padding:.4rem .6rem";
    box.textContent = fill(TEXT.load_failed, { map: name }) + " ";
    retry.type = "button"; retry.className = "btn"; retry.textContent = TEXT.retry;
    retry.addEventListener("click", function () { load(name); });
    box.appendChild(retry);
    holder.appendChild(box);
    say("");
  }
  function load(name) {
    var doc = maps[name];
    clearFailure();
    if (!doc) {
      if (!requested[name] && /^[A-Za-z0-9_.-]+$/.test(name)) {
        requested[name] = true;
        var tag = document.createElement("script");
        tag.src = "map3d-data/" + name + ".js";
        tag.onerror = function () {
          requested[name] = false;
          tag.remove();
          if (byId("pick-map").value === name) { loadFailed(name); }
        };
        document.body.appendChild(tag);
        say(fill(TEXT.loading, { map: name }));
      }
      return;
    }
    clearAll();
    applyHideOutside(null);
    state = { map: name, doc: doc, area: null, target: null, visibleCount: 0, kinds: {}, meshFaces: 0, areaCount: 0,
      edgeCounts: {}, rayResult: null, regions: [] };
    rows = { data: decode(doc.sight, Uint8Array), stride: doc.sight_row_bytes };
    buildMesh(doc);
    groups.mesh.visible = byId("show-mesh").checked;
    groups.props.visible = byId("show-props").checked;
    buildAreas(doc);
    buildEdges(doc);
    buildRegions(doc);
    resetView();
    say(fill(TEXT.ready, { areas: doc.areas.length, faces: state.meshFaces }));
    if (replay.ep) { frameEpisode(); showFrame(); }
    redraw();
  }

  // The replay of an episode, driven by the player page that holds this page in a frame: it sends the episode
  // once ("episode") and the frame to show ("frame"); the page answers with what it shows ("state").
  var replay = { ep: null, frame: 0, selected: null, group: null, parts: null, last: null, mode: "follow", eyeCam: null, region: null, focus: false,
    pathSet: "selected", behind: false };
  var BOT_COLOURS = [0x2f8cff, 0xff3b3b]; // the blue and red of the bot and the target in the top-down view
  function haloTexture(colour) {
    var c = document.createElement("canvas"); c.width = c.height = 64;
    var g = c.getContext("2d"), css = "#" + ("000000" + colour.toString(16)).slice(-6);
    var grad = g.createRadialGradient(32, 32, 4, 32, 32, 30);
    grad.addColorStop(0, css); grad.addColorStop(0.45, css); grad.addColorStop(1, "rgba(0,0,0,0)");
    g.fillStyle = grad; g.fillRect(0, 0, 64, 64);
    return new T.CanvasTexture(c);
  }
  // The region's areas as a box: its corners (8 points) and the highest area centre in it.
  function regionBox(region) {
    var box = new T.Box3(), top = -1e9;
    regionIds[state.regions.indexOf(region)].forEach(function (i) {
      var a = state.doc.areas[i];
      a.corners.forEach(function (c) { box.expandByPoint(new T.Vector3(c[0], c[1], c[2])); });
      top = Math.max(top, a.center[2]);
    });
    return { box: box, top: top };
  }
  function boxCorners(box) {
    var out = [];
    [box.min.x, box.max.x].forEach(function (x) { [box.min.y, box.max.y].forEach(function (y) {
      [box.min.z, box.max.z].forEach(function (z) { out.push(new T.Vector3(x, y, z)); }); }); });
    return out;
  }
  function cornersOnScreen(points, limit) {
    camera.updateMatrixWorld();
    return points.every(function (p) {
      var v = p.clone().project(camera);
      return v.z < 1 && Math.abs(v.x) <= limit && Math.abs(v.y) <= limit;
    });
  }
  function applyHideOutside(region) {
    var on = byId("hide-outside").checked && region, b = region ? regionBox(region).box : null;
    var far = 1e9;
    boxPlanes[0].constant = on ? -(b.min.x - BOX_MARGIN) : far; boxPlanes[1].constant = on ? b.max.x + BOX_MARGIN : far;
    boxPlanes[2].constant = on ? -(b.min.y - BOX_MARGIN) : far; boxPlanes[3].constant = on ? b.max.y + BOX_MARGIN : far;
    // A connection is drawn only when at least one end is inside the box.
    var inside = function (a, k) {
      return !on || (a[k] >= b.min.x - BOX_MARGIN && a[k] <= b.max.x + BOX_MARGIN &&
        a[k + 1] >= b.min.y - BOX_MARGIN && a[k + 1] <= b.max.y + BOX_MARGIN);
    };
    Object.keys(groups.edges).forEach(function (kind) {
      var lines = groups.edges[kind], all = lines.userData.allPositions, keep = [];
      for (var i = 0; i < all.length; i += 6) {
        if (inside(all, i) || inside(all, i + 3)) { keep.push(all[i], all[i + 1], all[i + 2], all[i + 3], all[i + 4], all[i + 5]); }
      }
      lines.geometry.setAttribute("position", new T.BufferAttribute(new Float32Array(keep), 3));
      lines.geometry.computeBoundingSphere();
    });
  }
  // Frame a region: its box from above and aside, the roof cut away over its height band, and (when the switch is on)
  // the ground outside it hidden.
  function focusRegion(index) {
    redraw();
    var region = state.regions[index === undefined ? 0 : index];
    if (!region || !regionIds[state.regions.indexOf(region)].length) { return false; }
    var info = regionBox(region), centre = info.box.getCenter(new T.Vector3()), rect = canvas.getBoundingClientRect();
    camera.aspect = rect.width > 0 && rect.height > 0 ? rect.width / rect.height : 1.6;
    camera.updateProjectionMatrix();
    view.target.copy(centre); view.yaw = 0.8; view.pitch = 1.0;
    var points = boxCorners(info.box), size = info.box.getSize(new T.Vector3());
    view.dist = Math.max(size.x, size.y, 200);
    for (var n = 0; n < 60; n++) {
      placeCamera();
      if (cornersOnScreen(points, 0.92)) { break; }
      view.dist *= 1.12;
    }
    byId("cut-on").checked = true;
    setCut(info.top + CUT_ABOVE_FLOOR);
    applyHideOutside(region);
    state.focused = index === undefined ? 0 : index;
    placeCamera();
    return true;
  }
  function regionOnScreen() {
    var region = state.regions[state.focused === undefined ? 0 : state.focused];
    return !!region && cornersOnScreen(boxCorners(regionBox(region).box), 1);
  }
  // Frame the bot from behind and above, looking towards the target, with the roof cut away around it.
  function frameEpisode() {
    if (replay.ep.players) { frameCore(); return; }
    var p = replay.ep.bots[0].points[0], q = replay.ep.bots[1].points[0];
    var gap = Math.hypot(q[0] - p[0], q[1] - p[1]);
    view.target.set(p[0], p[1], p[2] + 40); view.dist = Math.max(350, Math.min(900, gap * 0.6));
    view.yaw = Math.atan2(p[1] - q[1], p[0] - q[0]); view.pitch = 0.5;
    byId("cut-on").checked = true;
    placeCamera();
    // A replay on a region opens in the region view; it follows the bot once it plays.
    replay.focus = false;
    if (replay.region && state.regions.length && focusRegion(0)) { replay.focus = true; }
  }
  function wrap(angle) { return ((angle + 540) % 360) - 180; }
  // A tube round a polyline, shaded vertex by vertex, so a path has thickness and reads from any angle.
  function tubeGeometry(pts, cols, radius, sides) {
    var pos = [], col = [], index = [], n = pts.length;
    for (var i = 0; i < n; i++) {
      var a = pts[Math.max(0, i - 1)], c = pts[Math.min(n - 1, i + 1)];
      var d = new T.Vector3(c[0] - a[0], c[1] - a[1], c[2] - a[2]);
      if (d.lengthSq() < 1e-6) { d.set(1, 0, 0); }
      d.normalize();
      var u = new T.Vector3(0, 0, 1);
      if (Math.abs(d.z) > 0.95) { u.set(1, 0, 0); }
      var side = new T.Vector3().crossVectors(d, u).normalize(), up = new T.Vector3().crossVectors(side, d).normalize();
      for (var k = 0; k < sides; k++) {
        var ang = 2 * Math.PI * k / sides, cs = Math.cos(ang) * radius, sn = Math.sin(ang) * radius;
        pos.push(pts[i][0] + side.x * cs + up.x * sn, pts[i][1] + side.y * cs + up.y * sn, pts[i][2] + side.z * cs + up.z * sn);
        col.push(cols[i].r, cols[i].g, cols[i].b);
      }
    }
    for (var j = 0; j + 1 < n; j++) {
      for (var m = 0; m < sides; m++) {
        var p0 = j * sides + m, p1 = j * sides + (m + 1) % sides, p2 = p0 + sides, p3 = p1 + sides;
        index.push(p0, p2, p1, p1, p2, p3);
      }
    }
    var g = new T.BufferGeometry();
    g.setAttribute("position", new T.Float32BufferAttribute(pos, 3));
    g.setAttribute("color", new T.Float32BufferAttribute(col, 3));
    g.setIndex(index);
    return g;
  }
  // The path layers: each is a tube shaded vertex by vertex (dark at the first frame, bright at the last) inside a
  // dark outline, with a chevron at a fixed distance along it pointing the way it went, a ball at the start and a
  // cube at the last frame.
  var CHEVRON_GAP = 700;
  function buildPaths(parent) {
    return (replay.ep.paths || []).map(function (path) { return buildPath(parent, path); }).filter(Boolean);
  }
  // `size` scales the thickness and the marks. All chevrons of a path are one mesh.
  function buildPath(parent, path, size) {
      size = size || 1;
      var pts = path.points, cols = path.colours.map(function (c) { return new T.Color(c); }), holder = new T.Group();
      if (!pts.length) { return null; }
      var lifted = pts.map(function (p) { return [p[0], p[1], p[2] + 4]; });
      var pos = [], col = [];
      lifted.forEach(function (p, i) { pos.push(p[0], p[1], p[2]); col.push(cols[i].r, cols[i].g, cols[i].b); });
      // The line is for the mouse, and keeps a path whole from far away, where the tube is thinner than a pixel.
      var geometry = new T.BufferGeometry();
      geometry.setAttribute("position", new T.Float32BufferAttribute(pos, 3));
      var lineObject = new T.Line(geometry, new T.LineBasicMaterial({ vertexColors: true, depthTest: false }));
      lineObject.renderOrder = 18; holder.add(lineObject);
      if (pts.length > 1) {
        var dark = cols.map(function () { return new T.Color(0x0b0b10); });
        var outline = new T.Mesh(tubeGeometry(lifted, dark, 6.5 * size, 6), new T.MeshBasicMaterial({ vertexColors: true, depthTest: false, depthWrite: false }));
        outline.renderOrder = 17; holder.add(outline);
        var tube = new T.Mesh(tubeGeometry(lifted, cols, 3.5 * size, 6), new T.MeshBasicMaterial({ vertexColors: true, depthTest: false }));
        tube.renderOrder = 18; holder.add(tube);
      }
      var travelled = 0, nextAt = CHEVRON_GAP / 2, marks = [];
      for (var k = 1; k < lifted.length; k++) {
        var p = lifted[k - 1], q = lifted[k], seg = Math.hypot(q[0] - p[0], q[1] - p[1], q[2] - p[2]);
        if (seg < 1e-6) { continue; }
        while (travelled + seg >= nextAt) {
          var f = (nextAt - travelled) / seg;
          marks.push({ colour: cols[k], at: new T.Matrix4().compose(
            new T.Vector3(p[0] + (q[0] - p[0]) * f, p[1] + (q[1] - p[1]) * f, p[2] + (q[2] - p[2]) * f),
            new T.Quaternion().setFromUnitVectors(new T.Vector3(0, 1, 0), new T.Vector3(q[0] - p[0], q[1] - p[1], q[2] - p[2]).normalize()),
            new T.Vector3(size, size, size)) });
          nextAt += CHEVRON_GAP;
        }
        travelled += seg;
      }
      if (marks.length) {
        var chevrons = new T.InstancedMesh(new T.ConeGeometry(8, 20, 8), new T.MeshBasicMaterial({ depthTest: false }), marks.length);
        marks.forEach(function (m, i) { chevrons.setMatrixAt(i, m.at); chevrons.setColorAt(i, m.colour); });
        chevrons.renderOrder = 19; chevrons.frustumCulled = false; holder.add(chevrons);
      }
      var first = pts[0], last = pts[pts.length - 1];
      var startMark = new T.Mesh(new T.SphereGeometry(9, 12, 8), new T.MeshBasicMaterial({ color: cols[0], depthTest: false }));
      startMark.renderOrder = 20;
      startMark.position.set(first[0], first[1], first[2] + 4);
      var endMark = new T.Mesh(new T.BoxGeometry(14, 14, 14), new T.MeshBasicMaterial({ color: cols[cols.length - 1] }));
      endMark.position.set(last[0], last[1], last[2] + 4);
      holder.add(startMark); holder.add(endMark);
      startMark.scale.setScalar(size); endMark.scale.setScalar(size);
      holder.visible = path.key === "player" || byId("show-path-" + path.key).checked;
      parent.add(holder);
      return { key: path.key, name: path.name, holder: holder, line: lineObject };
  }
  // With every player in the replay the player page says whose paths to show. One path alone is shaded from its first
  // frame to its last. Of several, each has the colour of its player, and the picked one is thick.
  function pathMembers() {
    var pl = replay.ep.players, set = replay.pathSet, picked = followed();
    return pl.list.map(function (_, k) { return k; }).filter(function (k) {
      var p = pl.list[k], attacks = p.team === pl.attacking_team;
      return set === "all" || (set === "selected" && k === picked) || (set === "model" && !!p.model) ||
        (set === "attackers" && attacks) || (set === "defenders" && !attacks);
    });
  }
  // From close by, bodies and walls hide what lies on the floor behind them; from afar it shows through the roofs.
  function nearView() { return replay.mode === "eye" || (replay.mode === "follow" && replay.behind); }
  function hideBehindBodies(o) {
    if (!o) { return; }
    if (o.material) { o.material.depthTest = nearView(); }
    else if (o.children) { o.children.forEach(hideBehindBodies); }
  }
  // A path is built the first time it is shown and kept until the replay changes.
  function showPaths() {
    var parts = replay.parts, ep = replay.ep, members = pathMembers();
    parts.paths.forEach(function (path) { path.holder.visible = false; });
    members.forEach(function (k) {
      var style = replay.pathSet === "selected" ? "shaded" : k === replay.selected ? "thick" : "thin", key = k + style;
      if (!parts.pathCache[key]) {
        var source = (ep.paths || []).filter(function (p) { return p.key === "bot"; })[0], own = (ep.pathColours || [])[k];
        var points = ep.players.list[k].track, plain = own || "#" + new T.Color(teamColour(ep.players.list[k])).getHexString();
        var path = buildPath(replay.group, { key: "player", name: parts.ids[k] + " path", points: points,
          colours: style === "shaded" && source ? source.colours : points.map(function () { return plain; }) }, style === "thin" ? 0.8 : 1);
        if (!path) { return; }
        parts.pathCache[key] = path; parts.paths.push(path);
      }
      parts.pathCache[key].holder.visible = true;
      parts.pathCache[key].holder.children.forEach(hideBehindBodies);
    });
    return members;
  }
  // The meshes and pictures of a replay are given back when another one takes its place.
  function dropReplay() {
    if (!replay.group) { return; }
    scene.remove(replay.group);
    replay.group.traverse(function (o) {
      if (o.geometry && !o.isSprite) { o.geometry.dispose(); } // three.js shares one geometry between all sprites
      if (o.material) { if (o.material.map) { o.material.map.dispose(); } o.material.dispose(); }
      if (o.isInstancedMesh) { o.dispose(); }
    });
    replay.group = null; replay.parts = null;
  }
  // The path vertex under the mouse: its layer name and frame, or null.
  function pathPointAt(event) {
    if (!replay.parts || !replay.parts.paths) { return null; }
    var rect = canvas.getBoundingClientRect();
    var ndc = new T.Vector2(((event.clientX - rect.left) / rect.width) * 2 - 1, -((event.clientY - rect.top) / rect.height) * 2 + 1);
    var ray = new T.Raycaster();
    ray.params.Line.threshold = 8;
    ray.setFromCamera(ndc, camera);
    var best = null;
    replay.parts.paths.forEach(function (path) {
      if (!path.holder.visible) { return; }
      var hit = ray.intersectObject(path.line, false)[0];
      if (!hit) { return; }
      var n = path.line.geometry.getAttribute("position").count;
      var frame = Math.max(0, Math.min(n - 1, hit.index));
      if (best === null || hit.distanceToRay < best.d) { best = { d: hit.distanceToRay, frame: frame, name: path.name }; }
    });
    return best;
  }
  function buildReplayParts() {
    var g = new T.Group(), parts = { bodies: [], eyes: [], views: [], ring: null, sight: null, shot: null, hit: null };
    if (replay.ep.players) {
      parts.paths = []; parts.pathCache = {};
      buildPlayers(g, parts);
      scene.add(g);
      replay.group = g; replay.parts = parts;
      return;
    }
    BOT_COLOURS.forEach(function (colour) {
      var body = new T.Mesh(new T.CylinderGeometry(1, 1, 1, 16), new T.MeshBasicMaterial({ color: colour }));
      body.rotation.x = Math.PI / 2; // the cylinder runs along z, not y
      var holderBody = new T.Group(); holderBody.add(body);
      var eyeBall = new T.Mesh(new T.SphereGeometry(6, 12, 8), new T.MeshBasicMaterial({ color: 0xffffff }));
      var viewLine = new T.Line(new T.BufferGeometry().setFromPoints([new T.Vector3(), new T.Vector3(1, 0, 0)]),
        new T.LineBasicMaterial({ color: colour }));
      // A halo that shows through walls, so the bot is easy to find indoors.
      var halo = new T.Sprite(new T.SpriteMaterial({ map: haloTexture(colour), depthTest: false, transparent: true, opacity: 0.8 }));
      halo.scale.set(70, 70, 1); halo.renderOrder = 21;
      g.add(holderBody); g.add(eyeBall); g.add(viewLine); g.add(halo);
      parts.halos = (parts.halos || []).concat([halo]);
      parts.bodies.push({ holder: holderBody, mesh: body }); parts.eyes.push(eyeBall); parts.views.push(viewLine);
    });
    parts.ring = new T.Mesh(new T.TorusGeometry(14, 1.5, 6, 20), new T.MeshBasicMaterial({ color: 0xffffff }));
    parts.ring.visible = false; g.add(parts.ring);
    parts.sight = new T.Line(new T.BufferGeometry().setFromPoints([new T.Vector3(), new T.Vector3(1, 0, 0)]),
      new T.LineBasicMaterial({ color: 0x39ff7a, depthTest: false }));
    parts.sight.renderOrder = 19;
    parts.paths = buildPaths(g);
    g.add(parts.sight);
    parts.shot = new T.Line(new T.BufferGeometry().setFromPoints([new T.Vector3(), new T.Vector3(1, 0, 0)]),
      new T.LineBasicMaterial({ color: 0xffa500 }));
    parts.shot.visible = false; g.add(parts.shot);
    parts.hit = new T.Mesh(new T.SphereGeometry(18, 12, 8), new T.MeshBasicMaterial({ color: 0xff2020, wireframe: true }));
    parts.hit.visible = false; g.add(parts.hit);
    scene.add(g);
    replay.group = g; replay.parts = parts;
  }
  // A replay of a core run holds every player: these are drawn in team colours instead of the two bots above,
  // each with a shape for its stance and a name tag, a white ring under those the model plays, and each objective
  // as a ring on the ground with its letter.
  function teamColour(p) { return p.team === replay.ep.players.attacking_team ? BOT_COLOURS[0] : BOT_COLOURS[1]; }
  // A0, A1, ... for the attacking team and D0, D1, ... for the defending one, as the player page names them.
  function idsOf(pl) {
    var n = { A: 0, D: 0 };
    return pl.list.map(function (p) { var side = p.team === pl.attacking_team ? "A" : "D"; return side + n[side]++; });
  }
  function badgeOf(p, f) {
    if (!p.alive[f]) { return ""; }
    if (p.reload_kind && p.reload_kind[f]) { return TEXT.tag_reload; }
    return p.clip && p.clip[f] === 0 && !(p.clip_size && p.clip_size[f] === 0) ? TEXT.tag_empty : "";
  }
  function stanceName(p, f) { return ["stand", "crouch", "prone"][p.stance[f]] || "stand"; }
  // The health of a player dropped within the last three frames.
  function hurt(p, f) {
    for (var k = Math.max(1, f - 2); p.health && k <= f; k++) { if (p.health[k] < p.health[k - 1]) { return true; } }
    return false;
  }
  function segment(colour) {
    return new T.Line(new T.BufferGeometry().setFromPoints([new T.Vector3(), new T.Vector3(1, 0, 0)]),
      new T.LineBasicMaterial({ color: colour, depthTest: false, transparent: true }));
  }
  function ring(radius, tube, colour) {
    var mesh = new T.Mesh(new T.TorusGeometry(radius, tube, 6, 48), new T.MeshBasicMaterial({ color: colour, depthTest: false }));
    mesh.renderOrder = 22;
    return mesh;
  }
  // A sprite of constant size on screen, `w` by `h` CSS pixels, with its own canvas of twice that size.
  function tag(w, h) {
    var c = document.createElement("canvas"); c.width = 2 * w; c.height = 2 * h;
    var sprite = new T.Sprite(new T.SpriteMaterial({ map: new T.CanvasTexture(c), depthTest: false, transparent: true,
      sizeAttenuation: false }));
    sprite.center.set(0.5, 0); sprite.renderOrder = 30;
    sprite.userData = { canvas: c, w: w, h: h, key: null };
    return sprite;
  }
  function sizeTags() {
    if (!replay.parts || !replay.parts.tags) { return; }
    var per = 2 * Math.tan(camera.fov * Math.PI / 360) / Math.max(holder.clientHeight, 1);
    replay.parts.tags.forEach(function (t) { t.scale.set(t.userData.w * per, t.userData.h * per, 1); });
  }
  // The name tag of a player: its name, S, C or P for its stance, L or R in a white field while it leans, and a bar of
  // its health. The text is yellow while it reloads or has no round; the picked player's tag is larger and says which.
  // Returns its text.
  var STANCE_LETTERS = { stand: "S", crouch: "C", prone: "P" };
  function paintTag(sprite, t) {
    var text = t.name + (t.alive ? " " + STANCE_LETTERS[t.stance] : ""), extra = t.big && t.badge ? " " + t.badge : "";
    var key = [text, t.lean, t.badge, t.hp, t.alive, t.big].join("|"), data = sprite.userData;
    if (data.key === key) { return data.text; }
    data.key = key; data.text = text + (t.lean ? " " + t.lean : "") + extra;
    var c = data.canvas, g = c.getContext("2d"), h = c.height, zoom = t.big ? 1 : 0.68, pill = t.lean ? 32 : 0;
    g.setTransform(1, 0, 0, 1, 0, 0);
    g.clearRect(0, 0, c.width, h);
    g.setTransform(zoom, 0, 0, zoom, c.width / 2, h * (1 - zoom)); // the tag stands on the lower edge of its canvas
    g.font = "bold 26px sans-serif"; g.textAlign = "left"; g.textBaseline = "middle";
    var first = g.measureText(text).width, wide = first + pill + g.measureText(extra).width + 24, left = -wide / 2;
    var line = t.alive && t.hp !== null ? h / 2 - 5 : h / 2 + 1;
    g.globalAlpha = t.alive ? 1 : 0.55;
    g.fillStyle = "rgba(10,12,16,.86)"; g.fillRect(left, 2, wide, h - 4);
    g.fillStyle = "#" + ("000000" + t.colour.toString(16)).slice(-6); g.fillRect(left, 2, 7, h - 4);
    if (t.big) { g.strokeStyle = "#19e6ff"; g.lineWidth = 4; g.strokeRect(left, 2, wide, h - 4); }
    g.fillStyle = !t.alive ? "#aaa" : t.badge ? "#ffd60a" : "#fff";
    g.fillText(text, left + 14, line); g.fillText(extra, left + 14 + first + pill, line);
    if (t.lean) {
      g.fillStyle = "#fff"; g.fillRect(left + 22 + first, line - 14, 22, 27);
      g.fillStyle = "#111"; g.textAlign = "center"; g.fillText(t.lean, left + 33 + first, line + 1);
    }
    if (t.alive && t.hp !== null) {
      g.fillStyle = "#444"; g.fillRect(left + 12, h - 12, wide - 18, 6);
      g.fillStyle = t.hp > 50 ? "#3ddc68" : t.hp > 25 ? "#ffb020" : "#ff5050";
      g.fillRect(left + 12, h - 12, (wide - 18) * Math.max(0, Math.min(1, t.hp / 100)), 6);
    }
    g.globalAlpha = 1;
    data.wide = wide * zoom / 2; data.high = h * zoom / 2; // in CSS pixels
    sprite.material.map.needsUpdate = true;
    return data.text;
  }
  // The places a tag can move to, nearest first, in steps of its own size: above its player or beside that.
  var TAG_PLACES = [];
  for (var row = 0; row < 9; row++) { for (var col = -3; col <= 3; col++) { TAG_PLACES.push([col, row]); } }
  TAG_PLACES.sort(function (a, b) { return Math.hypot(a[0] * 2.2, a[1]) - Math.hypot(b[0] * 2.2, b[1]); });
  // Moves tags that would cover each other apart, on the screen, and draws a line from a moved tag to its player. The
  // objective comes first, then the picked player, the living and the dead.
  function placeTags() {
    var parts = replay.parts;
    if (!parts || !parts.players) { return; }
    var W = holder.clientWidth, H = holder.clientHeight, placed = [], lines = parts.leaders, at = lines.geometry.getAttribute("position"), n = 0;
    parts.tagBoxes = placed;
    var rank = function (k) { return k === replay.selected ? 0 : replay.ep.players.list[k].alive[parts.frame] ? 1 : 2; };
    var todo = parts.players.map(function (item, k) { return { tag: item.tag, bot: k, rank: rank(k) }; });
    parts.objectives.forEach(function (o) { todo.push({ tag: o.userData.letter, bot: null, rank: o.userData.active ? -1 : 3 }); });
    todo.sort(function (a, b) { return a.rank - b.rank; }).forEach(function (t) {
      if (!t.tag.visible) { return; }
      var data = t.tag.userData, v = t.tag.position.clone().project(camera);
      t.tag.center.set(0.5, 0);
      if (v.z >= 1 || Math.abs(v.x) > 1.1 || Math.abs(v.y) > 1.1) { return; }
      var x = (v.x + 1) / 2 * W, y = (1 - v.y) / 2 * H, w = data.wide + 2, h = data.high + 2, box = null, move = null;
      box = UI.freeBox(TAG_PLACES, function (p) {
        move = [p[0] * w, p[1] * h];
        return { x: x + move[0] - w / 2, y: y - move[1] - h, w: w, h: h, bot: t.bot };
      }, placed);
      placed.push(box);
      if (!move[0] && !move[1]) { return; }
      t.tag.center.set(0.5 - move[0] / data.w, -move[1] / data.h);
      if (t.bot === null) { return; }
      var end = new T.Vector3((x + move[0]) / W * 2 - 1, 1 - (y - move[1]) / H * 2, v.z).unproject(camera);
      at.setXYZ(n++, t.tag.position.x, t.tag.position.y, t.tag.position.z); at.setXYZ(n++, end.x, end.y, end.z);
    });
    lines.geometry.setDrawRange(0, n); at.needsUpdate = true; lines.visible = n > 0;
  }
  function solid(geometry, colour) {
    return new T.Mesh(geometry, new T.MeshLambertMaterial({ color: colour, emissive: new T.Color(colour).multiplyScalar(0.3) }));
  }
  function shade(colour, factor) {
    return new T.Color(colour).multiplyScalar(factor).getHex();
  }
  function tint(colour, amount) {
    return new T.Color(colour).lerp(new T.Color(0xffffff), amount).getHex();
  }
  // Measured per-stance hitbox proportions (Hammer units, z from floor).
  var STANCE_HITBOX = {
    stand: {
      head: { r: 3.9, z0: 65, z1: 75 },
      chest: { r: 9.1, z0: 51, z1: 65 },
      stomach: { r: 9.5, z0: 35, z1: 51 },
      legs: { r: 7.0, z0: 0, z1: 35 }
    },
    crouch: {
      head: { r: 4.0, z0: 39, z1: 49 },
      chest: { r: 9.8, z0: 27, z1: 39 },
      stomach: { r: 11.8, z0: 13, z1: 27 },
      legs: { r: 11.0, z0: 0, z1: 13 }
    },
    crouchAds: {
      head: { r: 4.0, z0: 52, z1: 61 },
      chest: { r: 9.8, z0: 27, z1: 52 },
      stomach: { r: 11.8, z0: 13, z1: 27 },
      legs: { r: 11.0, z0: 0, z1: 13 }
    },
    prone: {
      head: { r: 3.7, z0: 15, z1: 21 },
      chest: { r: 12.1, z0: 7, z1: 15 },
      legs: { r: 26.4, z0: 0, z1: 7 }
    }
  };
  function fitBand(mesh, band) {
    var h = band.z1 - band.z0;
    mesh.scale.set(band.r, h, band.r);
    mesh.position.z = band.z0 + h / 2;
  }
  function sightsOf(p, f) {
    if (p.sights_up && typeof p.sights_up[f] === "number") { return p.sights_up[f]; }
    if (p.sights && typeof p.sights[f] === "number") { return p.sights[f]; }
    if (p.ads && typeof p.ads[f] === "number") { return p.ads[f]; }
    return 0;
  }
  function stanceHitbox(stance, sights) {
    if (stance === "crouch") { return sights > 0 ? STANCE_HITBOX.crouchAds : STANCE_HITBOX.crouch; }
    return STANCE_HITBOX[stance] || STANCE_HITBOX.stand;
  }
  // One player: `upright` (standing or crouched: legs, stomach, chest, head, facing cone and arms/weapon sized to
  // measured hitbox bands), `prone` (layered along the floor in z=[0,21]) and `dead` (a flat cross), all in `body`,
  // which stands on the floor and turns with the yaw.
  function buildPlayer(colour) {
    var body = new T.Group(), upright = new T.Group(), prone = new T.Group(), dead = new T.Group();
    var legs = solid(new T.CylinderGeometry(1, 1, 1, 16), shade(colour, 0.72));
    legs.rotation.x = Math.PI / 2;
    var stomach = solid(new T.CylinderGeometry(1, 1, 1, 16), shade(colour, 0.88));
    stomach.rotation.x = Math.PI / 2;
    var chest = solid(new T.CylinderGeometry(1, 1, 1, 16), colour);
    chest.rotation.x = Math.PI / 2;
    var head = solid(new T.SphereGeometry(1, 16, 12), tint(colour, 0.14));
    var nose = solid(new T.ConeGeometry(3.0, 9, 12), 0xffffff);
    nose.rotation.z = -Math.PI / 2;
    // The shoulders and the weapon tilt further than the body, so a lean shows from any side.
    var arms = new T.Group(), shoulders = solid(new T.BoxGeometry(7, 22, 6), colour);
    var gun = new T.Mesh(new T.BoxGeometry(28, 3, 4.5), new T.MeshBasicMaterial({ color: 0x15181d }));
    gun.position.set(16, -6, 2); arms.add(shoulders); arms.add(gun);
    upright.add(legs); upright.add(stomach); upright.add(chest); upright.add(head); upright.add(nose); upright.add(arms);
    var pBox = STANCE_HITBOX.prone;
    var pLegsH = pBox.legs.z1 - pBox.legs.z0, pChestH = pBox.chest.z1 - pBox.chest.z0, pHeadH = pBox.head.z1 - pBox.head.z0;
    var proneLegs = solid(new T.CylinderGeometry(1, 1, 1, 16), shade(colour, 0.76));
    proneLegs.rotation.x = Math.PI / 2;
    proneLegs.scale.set(22, pLegsH, 10);
    proneLegs.position.set(-4, 0, pBox.legs.z0 + pLegsH / 2);
    var proneChest = solid(new T.CylinderGeometry(1, 1, 1, 16), colour);
    proneChest.rotation.x = Math.PI / 2;
    proneChest.scale.set(pBox.chest.r, pChestH, pBox.chest.r);
    proneChest.position.set(2, 0, pBox.chest.z0 + pChestH / 2);
    var skull = solid(new T.SphereGeometry(1, 16, 12), tint(colour, 0.14));
    skull.scale.set(pBox.head.r, pBox.head.r, pHeadH / 2);
    skull.position.set(11, 0, pBox.head.z0 + pHeadH / 2);
    var muzzle = solid(new T.ConeGeometry(3.0, 9, 12), 0xffffff);
    muzzle.rotation.z = -Math.PI / 2;
    muzzle.position.set(11 + pBox.head.r + 4.5, 0, pBox.head.z0 + pHeadH / 2);
    var proneGun = new T.Mesh(new T.BoxGeometry(28, 3, 4), new T.MeshBasicMaterial({ color: 0x15181d }));
    proneGun.position.set(18, -5, pBox.chest.z0 + pChestH / 2);
    prone.add(proneLegs); prone.add(proneChest); prone.add(skull); prone.add(muzzle); prone.add(proneGun);
    [Math.PI / 4, -Math.PI / 4].forEach(function (turn) {
      var bar = new T.Mesh(new T.BoxGeometry(52, 9, 3), new T.MeshBasicMaterial({ color: colour, transparent: true,
        opacity: 0.45, depthWrite: false }));
      bar.rotation.z = turn; bar.position.z = 3; dead.add(bar);
    });
    body.add(upright); body.add(prone); body.add(dead);
    return { body: body, upright: upright, prone: prone, dead: dead, legs: legs, stomach: stomach, chest: chest,
      head: head, nose: nose, arms: arms, gun: gun };
  }
  var BEACON_HEIGHT = 130;
  // The tag of an objective: "A · 42%" while it is the active one, "A ✓" once taken, else its letter.
  function paintObjective(o, text, active) {
    var data = o.userData.letter.userData;
    o.userData.active = active;
    if (data.key === text + active) { return text; }
    data.key = text + active;
    var c = data.canvas, g = c.getContext("2d"), w = c.width, h = c.height;
    g.clearRect(0, 0, w, h);
    g.font = "bold 30px sans-serif"; g.textAlign = "center"; g.textBaseline = "middle";
    var wide = Math.max(h, g.measureText(text).width + 26);
    g.beginPath(); g.arc(w / 2 - wide / 2 + h / 2, h / 2, h / 2 - 1, Math.PI / 2, 1.5 * Math.PI);
    g.arc(w / 2 + wide / 2 - h / 2, h / 2, h / 2 - 1, -Math.PI / 2, Math.PI / 2); g.closePath();
    g.fillStyle = active ? "#ffd60a" : "rgba(40,44,52,.85)"; g.fill();
    g.fillStyle = active ? "#111" : "#ddd"; g.fillText(text, w / 2, h / 2 + 2);
    data.wide = wide / 2; data.high = h / 2;
    o.userData.letter.material.map.needsUpdate = true;
    return text;
  }
  function buildObjectivePolygons(polys) {
    var g = new T.Group();
    var fillPos = [], edgeCounts = {}, allEdges = [];
    polys.forEach(function (quad) {
      if (!quad || quad.length < 3) { return; }
      for (var t = 1; t + 1 < quad.length; t++) {
        var a = quad[0], b = quad[t], c = quad[t + 1];
        fillPos.push(a[0], a[1], a[2] + 2.5, b[0], b[1], b[2] + 2.5, c[0], c[1], c[2] + 2.5);
      }
      for (var k = 0; k < quad.length; k++) {
        var p = quad[k], q = quad[(k + 1) % quad.length];
        var kp = p[0] + "," + p[1] + "," + p[2], kq = q[0] + "," + q[1] + "," + q[2];
        var key = kp < kq ? kp + "|" + kq : kq + "|" + kp;
        edgeCounts[key] = (edgeCounts[key] || 0) + 1;
        allEdges.push([p, q, key]);
      }
    });
    var edgePos = [];
    allEdges.forEach(function (e) {
      if (edgeCounts[e[2]] === 1) {
        edgePos.push(e[0][0], e[0][1], e[0][2] + 3.5, e[1][0], e[1][1], e[1][2] + 3.5);
      }
    });
    var fillGeo = new T.BufferGeometry();
    fillGeo.setAttribute("position", new T.Float32BufferAttribute(fillPos, 3));
    var fillMesh = new T.Mesh(fillGeo, new T.MeshBasicMaterial({
      color: 0xffd60a, transparent: true, opacity: 0.25, side: T.DoubleSide, depthWrite: false
    }));
    fillMesh.renderOrder = 21;
    var outlineGeo = new T.BufferGeometry();
    outlineGeo.setAttribute("position", new T.Float32BufferAttribute(edgePos, 3));
    var outlineLines = new T.LineSegments(outlineGeo, new T.LineBasicMaterial({
      color: 0xffffff, depthTest: false, transparent: true
    }));
    outlineLines.renderOrder = 22;
    g.add(fillMesh);
    g.add(outlineLines);
    g.userData = { fill: fillMesh, outline: outlineLines };
    return g;
  }
  function buildPlayers(group, parts) {
    var pl = replay.ep.players;
    parts.tags = []; parts.ids = idsOf(pl);
    parts.players = pl.list.map(function (p) {
      var colour = teamColour(p), item = buildPlayer(colour);
      item.view = segment(colour); item.shot = segment(0xfff36b); item.tag = tag(132, 28);
      item.halo = new T.Sprite(new T.SpriteMaterial({ map: haloTexture(colour), depthTest: false, transparent: true, opacity: 0.35 }));
      item.halo.scale.set(36, 36, 1); item.halo.renderOrder = 21;
      item.flash = new T.Mesh(new T.SphereGeometry(7, 10, 8), new T.MeshBasicMaterial({ color: 0xfff36b }));
      item.hurt = ring(30, 4, 0xff9d00);
      item.mark = p.model ? ring(26, 2, 0xffffff) : null;
      parts.tags.push(item.tag);
      [item.body, item.view, item.shot, item.tag, item.halo, item.flash, item.hurt, item.mark].forEach(function (o) {
        if (o) { group.add(o); }
      });
      return item;
    });
    parts.objectives = pl.objectives.map(function (z, k) {
      var polys = pl.objective_polygons && pl.objective_polygons[k];
      var kind = pl.objective_kinds && pl.objective_kinds[k];
      var letter = tag(96, 26);
      var o;
      if (polys && polys.length) {
        o = buildObjectivePolygons(polys);
        var maxZ = z[2];
        polys.forEach(function (quad) {
          (quad || []).forEach(function (p) { if (p[2] > maxZ) { maxZ = p[2]; } });
        });
        letter.position.set(z[0], z[1], maxZ + BEACON_HEIGHT);
      } else {
        o = ring(z[3], 4, 0xffffff);
        o.position.set(z[0], z[1], z[2] + 4);
        letter.position.set(z[0], z[1], z[2] + BEACON_HEIGHT);
      }
      group.add(o); group.add(letter); parts.tags.push(letter);
      o.userData.letter = letter;
      o.userData.active = false;
      o.userData.isPolygon = !!(polys && polys.length);
      o.userData.kind = kind || null;
      return o;
    });
    // The beacon of the active objective: a clear column with a fuller one in it that rises with the capture, and the
    // same share as a band on the ground. All have size 1 and are scaled, so a capture makes no new geometry.
    parts.beacon = new T.Group(); parts.beacon.visible = false; group.add(parts.beacon);
    var column = function (opacity) {
      var shape = new T.CylinderGeometry(1, 1, 1, 48, 1, true);
      shape.rotateX(Math.PI / 2); shape.translate(0, 0, 0.5);
      var mesh = new T.Mesh(shape, new T.MeshBasicMaterial({ color: 0xffd60a, transparent: true, opacity: opacity,
        side: T.DoubleSide, depthWrite: false }));
      parts.beacon.add(mesh);
      return mesh;
    };
    parts.column = column(0.13); parts.fill = column(0.3);
    parts.arc = new T.Mesh(new T.RingGeometry(1.06, 1.22, 100, 1), new T.MeshBasicMaterial({ color: 0xffd60a,
      side: T.DoubleSide, depthTest: false, transparent: true }));
    parts.arc.renderOrder = 22; parts.arc.position.z = 6; parts.beacon.add(parts.arc);
    parts.leaders = new T.LineSegments(new T.BufferGeometry(), new T.LineBasicMaterial({ color: 0xffffff, depthTest: false,
      transparent: true, opacity: 0.55 }));
    parts.leaders.geometry.setAttribute("position", new T.Float32BufferAttribute(new Float32Array(pl.list.length * 6), 3));
    parts.leaders.frustumCulled = false; parts.leaders.renderOrder = 29; group.add(parts.leaders);
    parts.ring = ring(40, 4, 0x19e6ff);
    parts.ring.visible = false; group.add(parts.ring);
    parts.cone = buildCone();
    group.add(parts.cone);
    parts.ordnanceGroup = new T.Group();
    group.add(parts.ordnanceGroup);
    parts.ordnancePool = [];
    parts.explosionPool = [];
    parts.smokePool = [];
    parts.firePool = [];
    parts.pickupMarker = null;
  }
  var ORD_NAMES = ["none", "frag", "smoke", "flash", "incendiary", "c4", "rocket", "gl_40mm_he", "gl_40mm_smoke"];
  var ORD_STYLES = {
    frag: { hex: 0xff595e, css: "#ff595e", label: "FRG", radius: 750, damage: 160 },
    smoke: { hex: 0xb8c4cc, css: "#b8c4cc", label: "SMK", radius: 160, damage: 0 },
    flash: { hex: 0xfff066, css: "#fff066", label: "FLS", radius: 600, damage: 0 },
    incendiary: { hex: 0xff7b00, css: "#ff7b00", label: "INC", radius: 240, damage: 100 },
    c4: { hex: 0xd946ef, css: "#d946ef", label: "C4", radius: 420, damage: 260 },
    rocket: { hex: 0xff2e63, css: "#ff2e63", label: "RKT", radius: 1000, damage: 230 },
    gl_40mm_he: { hex: 0xf59e0b, css: "#f59e0b", label: "40HE", radius: 600, damage: 170 },
    gl_40mm_smoke: { hex: 0x7dd3fc, css: "#7dd3fc", label: "40SMK", radius: 160, damage: 0 }
  };
  function ordStyle(kind) { return ORD_STYLES[kind] || ORD_STYLES.frag; }
  function ordTitle(kind) { return TEXT["ord_" + kind] || kind; }
  function buildOrdnanceMesh(kind) {
    var st = ordStyle(kind), mat = new T.MeshBasicMaterial({ color: st.hex }), mesh;
    if (kind === "c4") {
      mesh = new T.Mesh(new T.BoxGeometry(14, 10, 6), mat);
    } else if (kind === "flash") {
      mesh = new T.Mesh(new T.OctahedronGeometry(8, 0), mat);
    } else if (kind === "incendiary") {
      mesh = new T.Mesh(new T.ConeGeometry(7, 16, 10), mat);
      mesh.rotation.x = Math.PI / 2;
    } else if (kind === "rocket") {
      mesh = new T.Mesh(new T.ConeGeometry(5, 22, 10), mat);
      mesh.rotation.x = Math.PI / 2;
    } else if (kind === "gl_40mm_he" || kind === "gl_40mm_smoke") {
      mesh = new T.Mesh(new T.CylinderGeometry(5, 5, 14, 10), mat);
      mesh.rotation.x = Math.PI / 2;
      if (kind === "gl_40mm_smoke") {
        var band = ring(11, 1.5, st.hex);
        mesh.add(band);
      }
    } else if (kind === "smoke") {
      mesh = new T.Mesh(new T.SphereGeometry(8, 12, 10),
        new T.MeshBasicMaterial({ color: st.hex, transparent: true, opacity: 0.85 }));
    } else {
      mesh = new T.Mesh(new T.SphereGeometry(7, 12, 10), mat);
    }
    var g = new T.Group();
    g.add(mesh);
    var lbl = tag(64, 22);
    paintOrdnanceTag(lbl, st.label, st.css);
    lbl.position.set(0, 0, 18);
    g.add(lbl);
    g.userData.kind = kind;
    g.userData.label = lbl;
    return g;
  }
  function paintOrdnanceTag(sprite, text, colour) {
    var c = sprite.material.map.image, g = c.getContext("2d");
    g.clearRect(0, 0, c.width, c.height);
    g.fillStyle = "rgba(10,12,16,0.85)";
    g.fillRect(2, 2, c.width - 4, c.height - 4);
    g.strokeStyle = colour; g.lineWidth = 2;
    g.strokeRect(2, 2, c.width - 4, c.height - 4);
    g.font = "700 13px sans-serif"; g.textAlign = "center"; g.textBaseline = "middle";
    g.fillStyle = colour; g.fillText(text, c.width / 2, c.height / 2 + 1);
    sprite.material.map.needsUpdate = true;
  }
  function showOrdnance(f) {
    var parts = replay.parts, pl = replay.ep.players, grp = parts.ordnanceGroup;
    if (!grp) { return []; }
    var activeKinds = [];
    // Active projectiles (matched by kind so each of the 8 kinds keeps its distinct 3D geometry).
    var ordList = (pl.ordnance && pl.ordnance[f]) || [];
    parts.ordnancePool.forEach(function (o) { o.visible = false; });
    ordList.forEach(function (item) {
      var kind = item.kind || "frag";
      activeKinds.push(kind);
      var slot = null;
      for (var j = 0; j < parts.ordnancePool.length; j++) {
        if (!parts.ordnancePool[j].visible && parts.ordnancePool[j].userData.kind === kind) {
          slot = parts.ordnancePool[j]; break;
        }
      }
      if (!slot) {
        slot = buildOrdnanceMesh(kind);
        grp.add(slot);
        parts.ordnancePool.push(slot);
        parts.tags.push(slot.userData.label);
      }
      slot.position.set(item.pos[0], item.pos[1], item.pos[2] + 6);
      slot.visible = true;
    });
    // Detonation bursts (scaled to true blast radius + inner lethal-damage core sphere).
    var expList = (pl.explosions && pl.explosions[f]) || [];
    parts.explosionPool.forEach(function (o) { o.visible = false; });
    expList.forEach(function (ex, idx) {
      var st = ordStyle(ex.kind), rad = st.radius || 56;
      var entry = parts.explosionPool[idx];
      if (!entry) {
        entry = new T.Group();
        var outer = new T.Mesh(new T.SphereGeometry(1, 20, 14),
          new T.MeshBasicMaterial({ color: st.hex, transparent: true, opacity: 0.15, depthWrite: false }));
        var lethal = new T.Mesh(new T.SphereGeometry(1, 16, 12),
          new T.MeshBasicMaterial({ color: 0xff2020, transparent: true, opacity: 0.28, depthWrite: false }));
        entry.add(outer);
        entry.add(lethal);
        entry.userData = { outer: outer, lethal: lethal };
        grp.add(entry);
        parts.explosionPool.push(entry);
      }
      entry.userData.outer.material.color.setHex(st.hex);
      entry.userData.outer.scale.setScalar(rad);
      if (st.damage > 100) {
        entry.userData.lethal.scale.setScalar(rad * (1 - 100 / st.damage));
        entry.userData.lethal.visible = true;
      } else {
        entry.userData.lethal.visible = false;
      }
      entry.position.set(ex.pos[0], ex.pos[1], ex.pos[2] + 12);
      entry.visible = true;
    });
    // Smoke clouds.
    var smkList = (pl.smokes && pl.smokes[f]) || [];
    parts.smokePool.forEach(function (o) { o.visible = false; });
    smkList.forEach(function (pt, idx) {
      var mesh = parts.smokePool[idx];
      if (!mesh) {
        mesh = new T.Mesh(new T.SphereGeometry(96, 16, 12),
          new T.MeshBasicMaterial({ color: 0xb8c4cc, transparent: true, opacity: 0.3, depthWrite: false }));
        grp.add(mesh);
        parts.smokePool.push(mesh);
      }
      mesh.position.set(pt[0], pt[1], pt[2] + 48);
      mesh.visible = true;
    });
    // Fire patches.
    var fireList = (pl.fires && pl.fires[f]) || [];
    parts.firePool.forEach(function (o) { o.visible = false; });
    fireList.forEach(function (pt, idx) {
      var mesh = parts.firePool[idx];
      if (!mesh) {
        var geo = new T.CylinderGeometry(64, 64, 18, 16);
        geo.rotateX(Math.PI / 2);
        mesh = new T.Mesh(geo,
          new T.MeshBasicMaterial({ color: 0xff6400, transparent: true, opacity: 0.42, depthWrite: false }));
        grp.add(mesh);
        parts.firePool.push(mesh);
      }
      mesh.position.set(pt[0], pt[1], pt[2] + 10);
      mesh.visible = true;
    });
    // Pickup order marker.
    var pickup = pl.pickup_order && pl.pickup_order[f];
    if (pickup && pickup.pos) {
      if (!parts.pickupMarker) {
        parts.pickupMarker = new T.Mesh(new T.OctahedronGeometry(14, 0),
          new T.MeshBasicMaterial({ color: 0x00d4aa, transparent: true, opacity: 0.85 }));
        grp.add(parts.pickupMarker);
      }
      parts.pickupMarker.position.set(pickup.pos[0], pickup.pos[1], pickup.pos[2] + 18);
      parts.pickupMarker.material.opacity = pickup.status === "completed" ? 0.3 : 0.85;
      parts.pickupMarker.visible = true;
    } else if (parts.pickupMarker) {
      parts.pickupMarker.visible = false;
    }
    return activeKinds;
  }
  // A cone of length 1 and end radius 1 from the origin along x: faint sides, with the end circle and four edges
  // drawn through walls.
  function buildCone() {
    var shell = new T.ConeGeometry(1, 1, 32, 1, true);
    shell.translate(0, -0.5, 0);
    shell.rotateZ(Math.PI / 2);
    var cone = new T.Mesh(shell, new T.MeshBasicMaterial({ color: 0x19e6ff, transparent: true, opacity: 0.18,
      side: T.DoubleSide, depthWrite: false }));
    var points = [], at = function (k) { return new T.Vector3(1, Math.cos(k * Math.PI / 16), Math.sin(k * Math.PI / 16)); };
    for (var k = 0; k < 32; k++) { points.push(at(k), at(k + 1)); }
    for (var e = 0; e < 32; e += 8) { points.push(new T.Vector3(), at(e)); }
    var edges = new T.LineSegments(new T.BufferGeometry().setFromPoints(points),
      new T.LineBasicMaterial({ color: 0x19e6ff, depthTest: false, transparent: true }));
    edges.renderOrder = 19;
    cone.add(edges);
    cone.visible = false;
    return cone;
  }
  // The spread of the picked player's weapon as the replay gives it, degrees from the aim to the edge of the cone;
  // null when nobody is picked, the player is dead or the replay has no spread for the weapon.
  var CONE_LENGTH = 1500;
  function spreadOf(f) {
    var pl = replay.ep.players, p = replay.selected === null ? null : pl.list[replay.selected];
    var w = p && p.alive[f] && p.weapon && pl.weapons && pl.weapons[p.weapon[f]];
    return w && w.spread > 0 && w.spread < 90 ? w.spread : null;
  }
  function showCone(f) {
    var cone = replay.parts.cone, spread = byId("show-cone").checked ? spreadOf(f) : null;
    cone.visible = spread !== null && replay.mode !== "eye"; // the eye view has a circle for it
    if (spread === null) { return null; }
    var p = replay.ep.players.list[replay.selected], radius = CONE_LENGTH * Math.tan(spread * Math.PI / 180);
    cone.position.copy(eyeOf(p, f));
    cone.quaternion.setFromUnitVectors(new T.Vector3(1, 0, 0), lookOf(p, f));
    cone.scale.set(CONE_LENGTH, radius, radius);
    return { spread: spread, length: CONE_LENGTH, radius: Math.round(radius * 100) / 100 };
  }
  function showObjectives(f) {
    var parts = replay.parts, pl = replay.ep.players, stage = pl.stage[f], zone = pl.objectives[stage];
    var activeObj = parts.objectives[stage];
    var progress = zone ? Math.max(0, Math.min(1, pl.progress[f])) : 0;
    parts.beacon.visible = !!(zone && (!activeObj || !activeObj.userData.isPolygon));
    if (parts.beacon.visible) {
      parts.beacon.position.set(zone[0], zone[1], zone[2]);
      parts.column.scale.set(zone[3], zone[3], BEACON_HEIGHT);
      parts.fill.visible = progress > 0; parts.fill.scale.set(zone[3] * 0.98, zone[3] * 0.98, Math.max(1, BEACON_HEIGHT * progress));
      parts.arc.visible = progress > 0; parts.arc.scale.set(zone[3], zone[3], 1);
      parts.arc.geometry.setDrawRange(0, Math.round(100 * progress) * 6);
    }
    return parts.objectives.map(function (o, k) {
      var letter = String.fromCharCode(65 + k), active = k === stage;
      if (o.userData.isPolygon) {
        o.userData.fill.material.color.setHex(active ? 0xffd60a : 0x8a8f99);
        o.userData.fill.material.opacity = active ? 0.22 + 0.33 * progress : 0.06;
        o.userData.outline.material.color.setHex(active ? 0xffd60a : 0x8a8f99);
        o.userData.outline.material.opacity = active ? 0.95 : 0.55;
      } else {
        o.material.color.setHex(active ? 0xffd60a : 0x8a8f99);
      }
      return paintObjective(o, active ? letter + " \u00b7 " + Math.round(progress * 100) + "%" : k < stage ? letter + " \u2713" : letter, active);
    });
  }
  var LEAN_DEADZONE = 0.05;
  function leanOf(p, f) {
    return p.lean && typeof p.lean[f] === "number" ? p.lean[f] : 0;
  }
  // "L", "R" or nothing.
  function leanSide(lean) { return lean < -LEAN_DEADZONE ? "L" : lean > LEAN_DEADZONE ? "R" : ""; }
  function leanTag(lean) { return { L: TEXT.lean_left, R: TEXT.lean_right }[leanSide(lean)] || ""; }
  // Matches sim/core/movement.py LEAN_SHOT_LEFT / LEAN_SHOT_RIGHT: (left-axis y, z) by stance.
  function leanOffset(lean, stance) {
    if (stance === "prone" || Math.abs(lean) <= LEAN_DEADZONE) { return { y: 0, z: 0 }; }
    var crouch = stance === "crouch", mag = Math.abs(lean), left = lean < 0;
    var shotY = (left ? (crouch ? 11 : 14) : (crouch ? -25 : -27)) * mag;
    var shotZ = (crouch ? -2 : -11) * mag;
    return { y: shotY, z: shotZ };
  }
  function eyeOf(p, f) {
    var at = p.track[f], heights = replay.ep.eyeHeights, stance = stanceName(p, f);
    var baseH = heights[stance] || heights.stand;
    var off = leanOffset(leanOf(p, f), stance);
    if (!off.y && !off.z) { return new T.Vector3(at[0], at[1], at[2] + baseH); }
    var ry = p.yaw[f] * Math.PI / 180;
    return new T.Vector3(at[0] - Math.sin(ry) * off.y, at[1] + Math.cos(ry) * off.y, at[2] + baseH + off.z);
  }
  function lookOf(p, f) {
    var ry = p.yaw[f] * Math.PI / 180, rp = p.pitch[f] * Math.PI / 180;
    return new T.Vector3(Math.cos(rp) * Math.cos(ry), Math.cos(rp) * Math.sin(ry), Math.sin(rp));
  }
  // Draws every player at frame `f`; returns the shape of each: its stance, or "dead".
  function showPlayers(f) {
    var parts = replay.parts, pl = replay.ep.players, hideDead = byId("hide-dead").checked;
    parts.frame = f; parts.objectiveTexts = showObjectives(f);
    return pl.list.map(function (p, k) {
      var item = parts.players[k], at = p.track[f], alive = !!p.alive[f], stance = stanceName(p, f);
      var eye = eyeOf(p, f), dir = lookOf(p, f);
      var baseHeight = replay.ep.eyeHeights[stance] || replay.ep.eyeHeights.stand;
      var lean = alive ? leanOf(p, f) : 0, off = leanOffset(lean, stance);
      var roll = alive && stance !== "prone" && Math.abs(lean) > LEAN_DEADZONE ? Math.atan2(-off.y, Math.max(baseHeight, 20)) : 0;
      var mine = !(k === followed() && replay.mode === "eye");  // the eye view hides whoever it looks through
      var shown = mine && (alive || !hideDead);
      item.body.position.set(at[0], at[1], at[2]);
      item.body.rotation.z = p.yaw[f] * Math.PI / 180;
      item.body.visible = shown;
      item.upright.visible = alive && stance !== "prone";
      item.upright.rotation.x = roll;
      item.prone.visible = alive && stance === "prone";
      item.dead.visible = !alive;
      var box = stanceHitbox(stance, sightsOf(p, f));
      if (stance !== "prone") {
        fitBand(item.legs, box.legs);
        fitBand(item.stomach, box.stomach);
        fitBand(item.chest, box.chest);
        var headH = box.head.z1 - box.head.z0, headZ = box.head.z0 + headH / 2;
        item.head.scale.set(box.head.r, box.head.r, headH / 2);
        item.head.position.z = headZ;
        item.nose.position.set(box.head.r + 4.5, 0, headZ);
        item.arms.position.z = box.chest.z1 - 4; item.arms.rotation.x = roll * 1.2;
        item.gun.rotation.y = -p.pitch[f] * Math.PI / 180;
      }
      setLine(item.view, eye, eye.clone().addScaledVector(dir, 90));
      item.view.visible = alive && mine;
      // A shot stays for a second frame, fainter, so that it can be seen while the replay runs.
      var fired = alive && !!p.shot[f], trace = fired || (alive && f > 0 && !!p.shot[f - 1]);
      item.shot.visible = trace;
      if (trace) {
        var from = fired ? eye : eyeOf(p, f - 1);
        setLine(item.shot, from, from.clone().addScaledVector(fired ? dir : lookOf(p, f - 1), 500));
        item.shot.material.opacity = fired ? 1 : 0.4;
      }
      item.flash.visible = fired && mine;
      item.flash.position.copy(eye).addScaledVector(dir, 34);
      item.hurt.visible = alive && mine && hurt(p, f);
      item.hurt.position.set(at[0], at[1], at[2] + 6);
      var hp = p.health ? Math.round(p.health[f]) : null;
      item.text = paintTag(item.tag, { name: parts.ids[k], stance: stance, badge: badgeOf(p, f), colour: teamColour(p), hp: hp,
        alive: alive, big: k === replay.selected, lean: alive ? leanSide(stance === "prone" ? 0 : lean) : "" });
      item.tag.renderOrder = k === replay.selected ? 31 : 30;
      item.tag.position.set(alive ? eye.x : at[0], alive ? eye.y : at[1], at[2] + (!alive ? 14 : box.head.z1 + 10));
      item.tag.visible = shown;
      item.halo.position.set(at[0], at[1], at[2] + (stance === "prone" ? 11 : box.chest.z0));
      item.halo.visible = alive && mine;
      if (item.mark) { item.mark.position.set(at[0], at[1], at[2] + 3); item.mark.visible = alive && mine; }
      return alive ? stance : "dead";
    });
  }
  // The player the camera follows and looks through: the picked one, else player 0.
  function followed() { return replay.selected === null ? 0 : replay.selected; }
  // The frame of a replay that holds every player.
  // What lies over the picture in the eye view: a cross where the player aims, the circle of the spread, and a panel
  // with the player's state. It sits at the lower right, because the card of the player page covers the lower left.
  var hud = null;
  function buildHud() {
    hud = { box: document.createElement("div"), spread: null };
    hud.box.id = "eye-hud"; hud.box.hidden = true;
    ["eye-circle", "eye-cross", "eye-panel"].forEach(function (id) {
      var node = document.createElement("div");
      node.id = id; hud.box.appendChild(node); hud[id.slice(4)] = node;
    });
    ["who", "state", "gun", "order"].forEach(function (name) {
      hud[name] = document.createElement("div"); hud[name].id = "eye-" + name; hud.panel.appendChild(hud[name]);
    });
    holder.appendChild(hud.box);
  }
  function setText(node, text) { if (node.textContent !== text) { node.textContent = text; } }
  function showHud(f, cone) {
    if (!hud) { buildHud(); }
    hud.box.hidden = replay.mode !== "eye";
    if (hud.box.hidden) { return; }
    var pl = replay.ep.players, k = followed(), p = pl.list[k], alive = !!p.alive[f], lean = leanTag(leanOf(p, f));
    var stance = { stand: "Standing", crouch: "Crouched", prone: "Prone" }[stanceName(p, f)], badge = badgeOf(p, f);
    var held = p.weapon && pl.weapons && pl.weapons[p.weapon[f]];
    hud.panel.className = p.team === pl.attacking_team ? "attacker" : "defender";
    hud.cross.hidden = !alive;
    hud.cross.classList.toggle("firing", alive && !!(p.shot && p.shot[f]));
    hud.spread = alive && cone ? cone.spread : null;
    setText(hud.who, fill(!alive ? TEXT.hud_dead : p.health ? TEXT.hud_health : "{id}", { id: replay.parts.ids[k], health: p.health && Math.round(p.health[f]) }));
    setText(hud.state, alive ? stance + (lean ? " \u00b7 " + lean : "") : "");
    setText(hud.gun, !alive ? "" : [held ? held.name.replace(/^weapon_/, "") : "",
      p.clip ? p.clip[f] + (p.reserve ? " + " + p.reserve[f] : "") : "",
      badge === TEXT.tag_reload ? TEXT.reloading : badge ? TEXT.empty : "", hud.spread ? fill(TEXT.hud_spread, { spread: hud.spread }) : ""].filter(Boolean).join(" \u00b7 "));
    var orderParts = [];
    var uCode = p.directive_utility_kind ? p.directive_utility_kind[f] : 0;
    if (uCode > 0 && uCode < ORD_NAMES.length) {
      orderParts.push(fill(TEXT.card_utility, { kind: ordTitle(ORD_NAMES[uCode]) }));
    }
    var pOrd = pl.pickup_order && pl.pickup_order[f];
    if (pOrd) {
      var pItem = pOrd.ordnance_kind ? ordTitle(pOrd.ordnance_kind) : pOrd.item_kind;
      var pStat = pOrd.status === "completed" ? TEXT.pickup_completed : TEXT.pickup_active;
      orderParts.push(fill(TEXT.card_pickup, { item: pItem, status: pStat }));
    }
    hud.order.hidden = !orderParts.length;
    setText(hud.order, orderParts.join(" \u00b7 "));
    sizeHud();
  }
  // The circle is the edge of the spread as the camera sees it.
  function sizeHud() {
    if (!hud || hud.box.hidden) { return; }
    hud.circle.hidden = hud.spread === null;
    if (hud.spread === null) { return; }
    var radius = Math.tan(hud.spread * Math.PI / 180) / Math.tan(camera.fov * Math.PI / 360) * holder.clientHeight / 2;
    hud.circle.style.width = hud.circle.style.height = Math.round(radius * 20) / 10 + "px";
  }
  function showCore(f) {
    var ep = replay.ep, pl = ep.players, parts = replay.parts, me = pl.list[followed()];
    var shapes = showPlayers(f), cone = showCone(f), activeOrdnance = showOrdnance(f);
    [parts.ring, parts.arc].concat(parts.objectives, parts.players.map(function (item) { return item.mark; })).forEach(hideBehindBodies);
    var members = showPaths(), end = me.track[me.track.length - 1];
    showHud(f, cone);
    parts.ring.visible = replay.selected !== null && replay.mode !== "eye";
    if (replay.selected !== null) {
      var q = pl.list[replay.selected].track[f];
      parts.ring.position.set(q[0], q[1], q[2] + 2);
    }
    var eye = eyeOf(me, f), pb = me.track[f];
    if (replay.mode === "eye") { replay.eyeCam = { pos: eye.clone(), dir: lookOf(me, f) }; }
    else if (replay.mode === "follow" && !replay.focus) {
      view.target.set(pb[0], pb[1], pb[2] + 40);
      if (replay.behind) {
        view.target.copy(eye);
        view.yaw = (me.yaw[f] + 180) * Math.PI / 180;
        view.pitch = Math.max(-1.2, Math.min(1.4, 0.3 - me.pitch[f] * Math.PI / 180));
      }
    }
    replay.autoZ = pb[2] + CUT_ABOVE_FLOOR;
    applyCut();
    placeCamera();
    camera.updateMatrixWorld();
    sizeTags();
    var shown = new T.Vector3(pb[0], pb[1], pb[2] + 40).project(camera);
    var turn = f > 0 ? wrap(me.yaw[f] - me.yaw[f - 1]) : 0;
    replay.last = { kind: "state", frame: f, camera: replay.mode,
      look: [view.target.x, view.target.y, view.target.z].map(function (v) { return Math.round(v * 100) / 100; }),
      botOnScreen: shown.z < 1 && Math.abs(shown.x) <= 1 && Math.abs(shown.y) <= 1,
      cut: cutOn() ? cutPlane.constant : null, map: state.map, focus: !!replay.focus, regionOnScreen: regionOnScreen(),
      halos: parts.players.length, sight: null, selected: replay.selected, followed: followed(), cone: cone,
      path: { name: parts.ids[followed()] + " path", shown: members.indexOf(followed()) >= 0, end: [end[0], end[1], end[2] + 4] },
      paths: members.map(function (k) { return parts.ids[k]; }), behind: replay.behind,
      tags: parts.players.map(function (item) { return item.text; }), objectives: parts.objectiveTexts,
      hidden: parts.players.map(function (item) { return !item.body.visible; }), stances: [stanceName(me, f)], fired: !!me.shot[f],
      players: pl.list.map(function (p) { return p.track[f].concat(p.alive[f]); }), ids: parts.ids, shapes: shapes,
      badges: pl.list.map(function (p) { return badgeOf(p, f); }),
      leans: pl.list.map(function (p) { return leanOf(p, f); }),
      rolls: parts.players.map(function (item) { return Math.round(item.upright.rotation.x * 1000) / 1000; }),
      ordnance: activeOrdnance,
      hit: !!ep.hits[f], yaw: [me.yaw[f]],
      turn: Math.round(turn * 100) / 100,
      eyes: [[eye.x, eye.y, eye.z].map(function (v) { return Math.round(v * 100) / 100; })] };
    if (window.parent !== window) { window.parent.postMessage(replay.last, "*"); }
    var attackers = aliveOf(f, true), defenders = aliveOf(f, false), picked = replay.selected !== null;
    say(fill(picked ? TEXT.info_player : TEXT.info, { frame: f, attackers: attackers[0], all_attackers: attackers[1],
      defenders: defenders[0], all_defenders: defenders[1], player: picked ? botText(replay.selected, f) : "" }));
  }
  // How many of a team are alive, and how many it has.
  function aliveOf(f, attacking) {
    var pl = replay.ep.players;
    var side = pl.list.filter(function (p) { return (p.team === pl.attacking_team) === attacking; });
    return [side.filter(function (p) { return p.alive[f]; }).length, side.length];
  }
  function botText(k, f) {
    var p = replay.ep.players.list[k], name = replay.parts.ids[k];
    if (!p.alive[f]) { return fill(TEXT.player_dead, { id: name }); }
    var lean = leanTag(leanOf(p, f));
    return fill(TEXT.player, { id: name, state: [p.health ? fill(TEXT.player_health, { health: Math.round(p.health[f]) }) : "",
      TEXT[stanceName(p, f)], lean].filter(Boolean).join(", ") });
  }
  // A replay with every player hides what belongs to the two-bot replays, and starts without the nav overlay.
  var coreMode = false, navShown = null;
  function setCoreMode(on) {
    ["focus-region", "pick-map", "show-regions", "show-path-route", "hide-outside", "hide-dead", "show-cone"].forEach(function (id) {
      var node = byId(id);
      var coreOnly = id === "hide-dead" || id === "show-cone";
      (id === "focus-region" ? node : node.parentNode).hidden = coreOnly ? !on : on;
    });
    // The player page chooses the paths of such a replay.
    byId("show-path-bot").parentNode.hidden = on;
    if (hud) { hud.box.hidden = true; }
    ["cut-auto", "sight-debug"].forEach(function (id) { byId(id).parentNode.hidden = !on; });
    if (on === coreMode) { return; }
    coreMode = on;
    var boxes = [byId("show-areas")].concat(
      Array.prototype.slice.call(document.querySelectorAll("[data-kind]")));
    if (on) {
      navShown = boxes.map(function (b) { return b.checked; });
      byId("hide-outside").checked = false;
    }
    boxes.forEach(function (box, i) {
      box.checked = on ? false : navShown[i];
      box.dispatchEvent(new Event("change"));
    });
  }
  // Frame the active objective, far enough out to hold every player, with the roof cut away above the highest one.
  // The camera follows player 0 once the replay plays.
  function frameCore() {
    var pl = replay.ep.players, at = pl.list.map(function (p) { return p.track[0]; });
    var mean = function (k) { return at.reduce(function (sum, p) { return sum + p[k]; }, 0) / at.length; };
    var zone = pl.objectives[pl.stage[0]], centre = zone || [mean(0), mean(1), mean(2)];
    var reach = Math.max.apply(null, at.map(function (p) { return Math.hypot(p[0] - centre[0], p[1] - centre[1]); }));
    view.target.set(centre[0], centre[1], centre[2] + 40);
    view.dist = Math.max(600, Math.min(6000, reach * 2));
    view.yaw = 0.8; view.pitch = 1.0;
    byId("cut-on").checked = true;
    setCut(Math.max.apply(null, at.map(function (p) { return p[2]; })) + CUT_ABOVE_FLOOR);
    replay.focus = true;
    placeCamera();
  }
  // The camera modes of a replay with every player. A change keeps the picture where it can: leaving the automatic
  // cut leaves its height on the slider, and leaving the eye leaves the camera at the eye.
  var FOLLOW_DIST = 450;
  function setCamera(mode, snap) {
    var wasEye = replay.mode === "eye" && replay.eyeCam;
    if ((mode === "free" || mode === "top") && autoCut()) { setCut(replay.autoZ); }
    if (mode === "free" && wasEye) {
      var dir = replay.eyeCam.dir;
      view.target.copy(replay.eyeCam.pos).addScaledVector(dir, 200);
      view.dist = 200; view.pitch = Math.asin(-dir.z); view.yaw = Math.atan2(-dir.y, -dir.x);
    }
    replay.mode = mode;
    if (!snap) { return; }
    replay.focus = false;
    var pl = replay.ep.players, f = Math.min(replay.frame, pl.stage.length - 1), me = pl.list[followed()];
    if (mode === "follow") {
      view.target.set(me.track[f][0], me.track[f][1], me.track[f][2] + 40);
      view.dist = FOLLOW_DIST; view.pitch = 0.55; view.yaw = (me.yaw[f] + 180) * Math.PI / 180;
    } else if (mode === "top") {
      var box = new T.Box3();
      pl.list.forEach(function (p) { box.expandByPoint(new T.Vector3(p.track[f][0], p.track[f][1], p.track[f][2])); });
      pl.objectives.slice(pl.stage[f], pl.stage[f] + 1).forEach(function (z) { box.expandByPoint(new T.Vector3(z[0], z[1], z[2])); });
      var size = box.getSize(new T.Vector3());
      box.getCenter(view.target);
      view.dist = Math.max(600, Math.min(20000, Math.max(size.x, size.y) * 1.25));
      view.yaw = -Math.PI / 2; view.pitch = 1.5; // north up, as in the top-down 2D view
      setCut(box.max.z + CUT_ABOVE_FLOOR);
    }
  }
  var BEHIND_DIST = 220;
  // Behind the aim: the camera turns with the view of the player it follows. Off, the hand turns it.
  function setBehind(on) {
    if (replay.behind === on) { return; }
    replay.behind = on;
    view.dist = on ? BEHIND_DIST : FOLLOW_DIST;
  }
  function focusObjective() {
    var pl = replay.ep.players, f = Math.min(replay.frame, pl.stage.length - 1);
    var stage = Math.min(pl.stage[f], pl.objectives.length - 1);
    var zone = pl.objectives[stage];
    if (!zone) { return; }
    setCamera("free", true);
    var polys = pl.objective_polygons && pl.objective_polygons[stage];
    if (polys && polys.length) {
      var box = new T.Box3();
      polys.forEach(function (quad) {
        (quad || []).forEach(function (p) { box.expandByPoint(new T.Vector3(p[0], p[1], p[2])); });
      });
      var size = box.getSize(new T.Vector3());
      box.getCenter(view.target);
      view.target.z += 40;
      view.dist = Math.max(700, Math.max(size.x, size.y) * 2.2);
      view.pitch = 0.9;
      setCut(box.max.z + BEACON_HEIGHT);
      return;
    }
    view.target.set(zone[0], zone[1], zone[2] + 40);
    view.dist = Math.max(700, zone[3] * 5); view.pitch = 0.9;
    setCut(zone[2] + BEACON_HEIGHT);
  }
  // A move of the camera by hand wins: it ends whatever would move the camera back.
  function userMoved(kind) {
    if (!coreMode || !replay.ep || replay.mode === "free") { return; }
    var mode = replay.mode;
    if (kind === "orbit" && mode === "follow" && replay.behind) {
      replay.behind = false;
      if (window.parent !== window) { window.parent.postMessage({ kind: "behind", on: false }, "*"); }
    }
    if (kind === "pan" || (kind === "orbit" && mode !== "follow") || (kind === "wheel" && mode === "eye")) {
      setCamera("free");
      if (window.parent !== window) { window.parent.postMessage({ kind: "mode", mode: "free" }, "*"); }
      showFrame();
    }
  }
  function onScreen(position) {
    var v = position.clone().project(camera), rect = canvas.getBoundingClientRect();
    return v.z < 1 ? { x: rect.left + (v.x + 1) / 2 * rect.width, y: rect.top + (1 - v.y) / 2 * rect.height } : null;
  }
  function bodyOnScreen(k) {
    var item = replay.parts.players[k], at = item.body.position;
    var midZ = item.prone.visible ? STANCE_HITBOX.prone.head.z1 / 2 : item.head.position.z / 2;
    return onScreen(new T.Vector3(at.x, at.y, at.z + midZ));
  }
  function tagBoxOf(k) { return (replay.parts.tagBoxes || []).filter(function (b) { return b.bot === k; })[0]; }
  // The player under the mouse, by its body or its name tag, or null.
  function botAt(event) {
    if (!coreMode || !replay.parts || !replay.parts.players) { return null; }
    var best = null;
    replay.parts.players.forEach(function (item, k) {
      var body = item.body.visible ? bodyOnScreen(k) : null, label = item.tag.visible ? tagBoxOf(k) : null;
      var d = body ? Math.hypot(body.x - event.clientX, body.y - event.clientY) : 1e9;
      if (d > 18) {
        var left = canvas.getBoundingClientRect().left, top = canvas.getBoundingClientRect().top;
        d = label && event.clientX - left >= label.x && event.clientX - left <= label.x + label.w &&
          event.clientY - top >= label.y && event.clientY - top <= label.y + label.h ? 0 : 1e9;
      }
      if (d <= 18 && (best === null || d < best.d)) { best = { d: d, bot: k }; }
    });
    return best ? best.bot : null;
  }
  function pickBot(k, follow) {
    if (window.parent !== window) { window.parent.postMessage({ kind: "pick", bot: k, follow: follow }, "*"); return; }
    replay.selected = k;
    if (follow) { setCamera("follow", true); }
    showFrame();
  }
  function setLine(line, a, b) {
    line.geometry.setFromPoints([a, b]);
    line.geometry.computeBoundingSphere();
  }
  function yawOf(b, f) {
    var look = replay.ep.bots[b].look[f];
    if (look.aim) { return look.aim[0]; }
    var p = replay.ep.bots[b].points[f], q = replay.ep.bots[1 - b].points[f];
    return Math.atan2(q[1] - p[1], q[0] - p[0]) * 180 / Math.PI;
  }
  function showFrame() {
    redraw();
    var ep = replay.ep;
    if (!ep) { return; }
    if (!replay.parts) { buildReplayParts(); }
    var parts = replay.parts, f = Math.max(0, Math.min(replay.frame, ep.bots[0].points.length - 1));
    if (ep.players) { showCore(f); return; }
    var eyes = [], yaws = [], stances = [];
    ep.bots.forEach(function (bot, b) {
      var p = bot.points[f], look = bot.look[f], stance = look.stance;
      var eyeZ = p[2] + (ep.eyeHeights[stance] || ep.eyeHeights.stand);
      eyes.push(new T.Vector3(p[0], p[1], eyeZ)); stances.push(stance);
    });
    ep.bots.forEach(function (bot, b) {
      var look = bot.look[f], other = eyes[1 - b], dir;
      var yaw, pitch;
      if (look.aim) { yaw = look.aim[0]; pitch = look.aim[1]; }
      else {
        var d = other.clone().sub(eyes[b]);
        yaw = Math.atan2(d.y, d.x) * 180 / Math.PI; pitch = Math.atan2(d.z, Math.hypot(d.x, d.y)) * 180 / Math.PI;
      }
      yaws.push(yaw);
      var ry = yaw * Math.PI / 180, rp = pitch * Math.PI / 180;
      dir = new T.Vector3(Math.cos(rp) * Math.cos(ry), Math.cos(rp) * Math.sin(ry), Math.sin(rp));
      var p = bot.points[f], box = stanceHitbox(look.stance, 0);
      var height = box.head.z1, radius = box.stomach ? box.stomach.r : box.chest.r;
      parts.bodies[b].holder.position.set(p[0], p[1], p[2] + height / 2);
      parts.bodies[b].mesh.scale.set(radius, height, radius);
      parts.eyes[b].position.copy(eyes[b]);
      setLine(parts.views[b], eyes[b], eyes[b].clone().addScaledVector(dir, 90));
      parts.views[b].userData.dir = dir;
    });
    var a = eyes[0], c = eyes[1], dist = a.distanceTo(c), sight = "unknown";
    if (groups.mesh) {
      var hits = new T.Raycaster(a, c.clone().sub(a).normalize(), 0, dist).intersectObject(groups.mesh, false);
      sight = hits.length > 0 && hits[0].distance < dist - 1 ? "blocked" : "visible";
    }
    parts.sight.material.color.setHex(sight === "blocked" ? 0xff4d4d : sight === "visible" ? 0x39ff7a : 0xaaaaaa);
    setLine(parts.sight, a, c);
    var fired = !!ep.fire[f], hit = !!ep.hits[f];
    parts.shot.visible = fired;
    if (fired) { setLine(parts.shot, a, a.clone().addScaledVector(parts.views[0].userData.dir, hit ? dist : Math.min(dist, 600))); }
    parts.hit.visible = hit;
    if (hit) { parts.hit.position.copy(c); }
    parts.ring.visible = replay.selected !== null;
    if (replay.selected !== null) {
      var q = ep.bots[replay.selected].points[f];
      parts.ring.position.set(q[0], q[1], q[2] + 1);
    }
    var absent = ep.hasTarget === false;
    parts.bodies[1].holder.visible = !absent; parts.eyes[1].visible = !absent; parts.views[1].visible = !absent;
    parts.sight.visible = !absent; parts.halos[1].visible = !absent;
    if (absent) { parts.hit.visible = false; parts.shot.visible = false; }
    for (var k = 0; k < 2; k++) {
      var pk = ep.bots[k].points[f];
      parts.halos[k].position.set(pk[0], pk[1], pk[2] + 40);
    }
    parts.bodies[0].holder.visible = replay.mode !== "eye";
    var pb = ep.bots[0].points[f];
    if (replay.mode === "eye") { replay.eyeCam = { pos: eyes[0].clone(), dir: parts.views[0].userData.dir.clone() }; }
    else if (replay.mode === "follow" && !replay.focus) { view.target.set(pb[0], pb[1], pb[2] + 40); }
    if (replay.mode !== "free" && !replay.focus && cutOn()) { setCut(pb[2] + CUT_ABOVE_FLOOR); }
    placeCamera();
    camera.updateMatrixWorld();
    var shown = new T.Vector3(pb[0], pb[1], pb[2] + 40).project(camera);
    var turn = f > 0 ? wrap(yawOf(0, f) - yawOf(0, f - 1)) : 0;
    replay.last = { kind: "state", frame: f, camera: replay.mode,
      look: [view.target.x, view.target.y, view.target.z].map(function (v) { return Math.round(v * 100) / 100; }),
      botOnScreen: shown.z < 1 && Math.abs(shown.x) <= 1 && Math.abs(shown.y) <= 1,
      cut: cutOn() ? cutPlane.constant : null, map: state.map, focus: !!replay.focus, regionOnScreen: regionOnScreen(), halos: parts.halos.length, sight: sight, selected: replay.selected, stances: stances, fired: fired,
      players: null,
      hit: hit, yaw: yaws.map(function (y) { return Math.round(y * 100) / 100; }), turn: Math.round(turn * 100) / 100,
      eyes: eyes.map(function (e) { return [e.x, e.y, e.z].map(function (v) { return Math.round(v * 100) / 100; }); }) };
    if (window.parent !== window) { window.parent.postMessage(replay.last, "*"); }
    say(fill(TEXT.info_two, { frame: f, parts: [fill(TEXT.part_sight, { sight: sight }), stances[0],
      fill(TEXT.part_view, { yaw: Math.round(yaws[0]) }), turn ? fill(TEXT.part_turned, { turn: Math.round(turn) }) : "",
      fired ? TEXT.part_shot : "", hit ? TEXT.part_hit : ""].filter(Boolean).join(", ") }));
  }
  window.addEventListener("message", function (e) {
    var m = e.data;
    if (!m || typeof m !== "object" || e.source !== window.parent) { return; }
    if (m.kind === "episode" && Array.isArray(m.bots) && m.bots.length === 2) {
      dropReplay();
      replay.ep = m; replay.frame = 0; replay.mode = "follow"; replay.eyeCam = null; replay.selected = null; replay.autoZ = null;
      byId("show-path-target").parentNode.hidden = m.hasTarget === false;
      setCoreMode(!!m.players);
      replay.region = m.region && typeof m.region.map_name === "string" && Array.isArray(m.region.area_ids) ? m.region : null;
      var pick = byId("pick-map");
      var wanted = replay.region ? replay.region.map_name : typeof m.map === "string" ? m.map : null;
      var known = wanted && Array.prototype.some.call(pick.options, function (o) { return o.value === wanted; });
      if (known && state.map !== wanted) { pick.value = wanted; load(wanted); }
      else if (known) { clear("regions"); state.regions = []; buildRegions(state.doc); }
      frameEpisode();
    } else if (m.kind === "camera" && replay.ep && replay.ep.players) {
      if (m.focus === "region" || m.focus === "target") { return; }
      if (typeof m.behind === "boolean") { setBehind(m.behind); }
      if (m.focus === "objective") { focusObjective(); }
      else if (["free", "follow", "eye", "top"].indexOf(m.mode) >= 0) {
        setCamera(m.mode, !!m.snap);
        if (m.snap && m.mode === "follow" && replay.behind) { view.dist = BEHIND_DIST; }
      }
      placeCamera(); showFrame();
    } else if (m.kind === "layers") {
      if (typeof m.paths === "string") { replay.pathSet = m.paths; }
      if (typeof m.cone === "boolean") { byId("show-cone").checked = m.cone; }
      showFrame();
    } else if (m.kind === "reset") {
      byId("reset-view").click();
    } else if (m.kind === "cut" && replay.ep) {
      var cutBox = byId("cut-on");
      cutBox.checked = !cutBox.checked; applyCut(); showFrame();
    } else if (m.kind === "camera" && replay.ep) {
      if (m.mode === "follow" || m.mode === "eye" || m.mode === "free") { replay.mode = m.mode; }
      if (m.mode !== "follow" || m.focus) { replay.focus = false; }
      if (m.focus === "region") { replay.focus = focusRegion(0); }
      if (m.focus === "target" || m.focus === "bot") {
        var pf = replay.ep.bots[m.focus === "bot" ? 0 : 1].points[replay.frame];
        view.target.set(pf[0], pf[1], pf[2] + 40);
        if (m.focus === "bot") { replay.mode = "follow"; } else { replay.mode = "free"; }
      }
      placeCamera(); showFrame();
    } else if (m.kind === "frame" && replay.ep) {
      if ((m.frame | 0) !== 0 || m.playing) { replay.focus = false; }
      replay.frame = m.frame | 0; var count = replay.ep.players ? replay.ep.players.list.length : 2;
      replay.selected = m.selected >= 0 && m.selected < count && m.selected !== null ? m.selected : null;
      showFrame();
    }
  });

  var drag = null;
  canvas.addEventListener("pointerdown", function (e) {
    drag = { x: e.clientX, y: e.clientY, x0: e.clientX, y0: e.clientY, pan: e.button === 2 || e.shiftKey, moved: false };
    canvas.setPointerCapture(e.pointerId);
  });
  canvas.addEventListener("pointermove", function (e) {
    if (!drag) {
      var bot = botAt(e), onPath = bot === null ? pathPointAt(e) : null;
      canvas.title = bot !== null ? fill(TEXT.row_hint, { id: replay.parts.ids[bot] }) :
        onPath ? fill(TEXT.path_point, { name: onPath.name, frame: onPath.frame, time: (onPath.frame * (replay.ep.dt || 0.1)).toFixed(1) }) : "";
      canvas.style.cursor = bot !== null || onPath ? "pointer" : "";
      return;
    }
    var dx = e.clientX - drag.x, dy = e.clientY - drag.y;
    if (Math.abs(e.clientX - drag.x0) + Math.abs(e.clientY - drag.y0) > 3) { drag.moved = true; }
    // A click that trembles a little is not a move of the camera.
    if (coreMode && !drag.moved) { return; }
    drag.x = e.clientX; drag.y = e.clientY;
    userMoved(drag.pan ? "pan" : "orbit");
    if (drag.pan) {
      var s = view.dist * 0.0016, right = new T.Vector3().setFromMatrixColumn(camera.matrix, 0);
      var up = new T.Vector3().setFromMatrixColumn(camera.matrix, 1);
      view.target.addScaledVector(right, -dx * s).addScaledVector(up, dy * s);
    } else {
      view.yaw -= dx * 0.006;
      view.pitch = Math.max(-1.5, Math.min(1.5, view.pitch + dy * 0.006));
    }
    placeCamera();
  });
  canvas.addEventListener("pointerup", function () { drag = null; });
  canvas.addEventListener("contextmenu", function (e) { e.preventDefault(); });
  canvas.addEventListener("click", function (e) {
    if (drag && drag.moved) { return; }
    var bot = botAt(e);
    if (bot !== null) { pickBot(bot, false); return; }
    var onPath = pathPointAt(e);
    if (onPath && window.parent !== window) { window.parent.postMessage({ kind: "jump", frame: onPath.frame }, "*"); return; }
    // A click on the ground of a replay would take the camera away from the players: only on request.
    if (coreMode && !byId("sight-debug").checked) { return; }
    var i = areaAt(e);
    if (i === null) { return; }
    if (e.altKey) { pickTarget(i); } else { userMoved("pan"); pickArea(i); }
  });
  canvas.addEventListener("dblclick", function (e) {
    var bot = botAt(e);
    if (bot !== null) { pickBot(bot, true); }
  });
  canvas.addEventListener("wheel", function (e) {
    e.preventDefault();
    userMoved("wheel");
    view.dist = Math.max(20, Math.min(50000, view.dist * Math.exp(e.deltaY * 0.001)));
    placeCamera();
  }, { passive: false });
  // The page that holds this viewer changes the theme; the other pages of the site hear of it here.
  window.addEventListener("storage", function (e) {
    if (e.key !== "theme") { return; }
    if (e.newValue) { document.documentElement.setAttribute("data-theme", e.newValue); } else { document.documentElement.removeAttribute("data-theme"); }
  });
  var held = {};
  // The player page that holds this viewer in a frame handles the playback keys.
  var PLAYBACK_KEYS = TEXT.keys || {};
  window.addEventListener("keydown", function (e) {
    var tag = e.target && e.target.tagName;
    if (window.parent !== window && !e.ctrlKey && !e.metaKey && !e.altKey && tag !== "INPUT" && tag !== "SELECT" &&
        tag !== "TEXTAREA" && PLAYBACK_KEYS[e.key.toLowerCase()]) {
      e.preventDefault(); window.parent.postMessage({ kind: "key", key: e.key }, "*");
    }
    var typing = tag === "SELECT" || tag === "TEXTAREA" || (tag === "INPUT" && e.target.type !== "range" && e.target.type !== "checkbox");
    if (!typing && !e.ctrlKey && !e.metaKey && !e.altKey) { held[e.key.toLowerCase()] = true; }
  });
  window.addEventListener("keyup", function (e) { held[e.key.toLowerCase()] = false; });
  function fly() {
    var speed = view.dist * 0.01, forward = new T.Vector3();
    camera.getWorldDirection(forward);
    var right = new T.Vector3().crossVectors(forward, camera.up).normalize(), move = new T.Vector3();
    if (held.w) { move.add(forward); } if (held.s) { move.sub(forward); }
    if (held.d) { move.add(right); } if (held.a) { move.sub(right); }
    if (held.e) { move.z += 1; } if (held.q) { move.z -= 1; }
    if (move.lengthSq() > 0) { userMoved("pan"); view.target.addScaledVector(move, speed); placeCamera(); }
  }
  function frame() {
    var w = holder.clientWidth, h = holder.clientHeight;
    if (canvas.width !== Math.floor(w * renderer.getPixelRatio()) || canvas.height !== Math.floor(h * renderer.getPixelRatio())) {
      renderer.setSize(w, h, false);
      camera.aspect = w / h;
      camera.updateProjectionMatrix();
      redraw();
    }
    fly();
    if (stale) {
      stale = false;
      sizeTags(); sizeHud();
      camera.updateMatrixWorld(); placeTags();
      renderer.render(scene, camera);
    }
    requestAnimationFrame(frame);
  }
  // Every switch, button, message from the player and finished data file may change the scene; the camera moves
  // through `placeCamera`. These listeners run before the handlers, and the picture is drawn after them.
  ["change", "input", "click", "dblclick", "message", "load"].forEach(function (type) {
    window.addEventListener(type, redraw, true);
  });
  canvas.addEventListener("webglcontextrestored", redraw);

  byId("pick-map").addEventListener("change", function (e) { load(e.target.value); });
  byId("show-mesh").addEventListener("change", function (e) { if (groups.mesh) { groups.mesh.visible = e.target.checked; } });
  byId("show-props").addEventListener("change", function (e) { if (groups.props) { groups.props.visible = e.target.checked; } });
  byId("show-areas").addEventListener("change", function (e) { if (groups.areas) { groups.areas.visible = e.target.checked; } });
  ["route", "bot", "target"].forEach(function (key) {
    byId("show-path-" + key).addEventListener("change", function (e) {
      ((replay.parts && replay.parts.paths) || []).forEach(function (path) {
        if (path.key === key) { path.holder.visible = e.target.checked; }
      });
    });
  });
  byId("show-regions").addEventListener("change", function (e) { if (groups.regions) { groups.regions.visible = e.target.checked; } });
  ["hide-dead", "show-cone"].forEach(function (id) {
    byId(id).addEventListener("change", function () { showFrame(); });
  });
  byId("show-cone").addEventListener("change", function (e) {
    if (window.parent !== window) { window.parent.postMessage({ kind: "cone", on: e.target.checked }, "*"); }
  });
  byId("cut-on").addEventListener("change", function (e) {
    var c = state.area === null ? null : state.doc.areas[state.area].center;
    if (e.target.checked && c) { setCut(c[2] + CUT_ABOVE_FLOOR); } else { applyCut(); }
  });
  // The slider moved by hand wins over the automatic cut.
  byId("cut-height").addEventListener("input", function () {
    byId("cut-auto").checked = false; applyCut();
  });
  byId("cut-auto").addEventListener("change", applyCut);
  byId("areas-on-top").addEventListener("change", applyOnTop);
  byId("reset-view").addEventListener("click", function () { userMoved("pan"); resetView(); });
  byId("focus-region").addEventListener("click", function () { replay.focus = focusRegion(0); });
  byId("hide-outside").addEventListener("change", function () {
    applyHideOutside(state.focused === undefined ? null : state.regions[state.focused]);
  });
  Array.prototype.forEach.call(document.querySelectorAll("[data-kind]"), function (box) {
    box.addEventListener("change", function () {
      var g = groups.edges[box.getAttribute("data-kind")];
      if (g) { g.visible = box.checked; }
    });
  });

  window.map3d = {
    state: function () { return state; },
    propsShown: function () { return groups.props.visible; },
    worldShown: function () { return groups.mesh.visible; },
    cameraMode: function () { return replay.mode; },
    botScreen: bodyOnScreen,
    tagBoxes: function () { return (replay.parts && replay.parts.tagBoxes) || []; },
    geometries: function () { return renderer.info.memory.geometries; },
    cameraPosition: function () { return [camera.position.x, camera.position.y, camera.position.z]; },
    cameraTarget: function () { return [view.target.x, view.target.y, view.target.z]; },
    setView: function (yaw, pitch, dist) { view.yaw = yaw; view.pitch = pitch; view.dist = dist; placeCamera(); },
    cutHeight: function () { return cutOn() ? cutPlane.constant : null; },
    pickArea: pickArea, pickTarget: pickTarget, screenOf: screenOf, load: load,
    areaAt: areaAt,
    replayState: function () { return replay.last; },
    regionOnScreen: regionOnScreen,
    edgeSegments: function () {
      var out = [];
      Object.keys(groups.edges).forEach(function (kind) {
        var a = groups.edges[kind].geometry.getAttribute("position").array;
        for (var i = 0; i < a.length; i += 6) { out.push(Array.prototype.slice.call(a, i, i + 6)); }
      });
      return out;
    },
    boxPlaneConstants: function () { return boxPlanes.map(function (p) { return p.constant; }); },
    focusRegion: function () { return focusRegion(0); },
    regionVisible: function () { return !!groups.regions && groups.regions.visible; },
    regionSegments: function () {
      var out = [];
      if (groups.regions) { groups.regions.children.forEach(function (o) { if (o.isLineSegments) { out.push(o.geometry.getAttribute("position").count / 2); } }); }
      return out;
    },
    regionOutline: function (n) {
      var lines = groups.regions.children.filter(function (o) { return o.isLineSegments; });
      return Array.prototype.slice.call(lines[n].geometry.getAttribute("position").array);
    },
    seenFlags: function () {
      var out = [];
      if (state.area === null) { return out; }
      var mesh = groups.areas, colour = mesh.geometry.getAttribute("color");
      for (var i = 0; i < state.doc.areas.length; i++) { out.push(colour.array[i * 18 + 1] > 0.9 && colour.array[i * 18] < 0.3); }
      return out;
    },
    drawCalls: function () { return renderer.info.render.calls; },
    onData: function (name) { var pick = byId("pick-map"); if (state.map !== name && pick.value === name) { load(name); } }
  };
  window.addEventListener("load", function () {
    var pick = byId("pick-map");
    var wanted = new URLSearchParams(location.search).get("map");
    if (wanted && Array.prototype.some.call(pick.options, function (o) { return o.value === wanted; })) { pick.value = wanted; }
    if (pick.value) { load(pick.value); }
  });
  requestAnimationFrame(frame);
})();
