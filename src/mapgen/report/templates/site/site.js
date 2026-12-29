"use strict";
/* Training dashboard: theme toggle, data-driven SVG charts, checkpoint compare, copy buttons.
   Charts read their numbers from the figure's own "Values" table (single source of truth)
   and their reference lines from data-* attributes on the <figure>. No network, no deps. */
(function () {
  var NS = "http://www.w3.org/2000/svg";
  var root = document.documentElement;

  /* ---------------- theme ---------------- */
  var THEMES = ["auto", "light", "dark"];
  function currentTheme() { return root.getAttribute("data-theme") || "auto"; }
  function applyTheme(t) {
    if (t === "auto") root.removeAttribute("data-theme"); else root.setAttribute("data-theme", t);
    try { if (t === "auto") localStorage.removeItem("theme"); else localStorage.setItem("theme", t); } catch (e) { /* file:// */ }
    document.querySelectorAll(".theme-toggle").forEach(function (b) { b.textContent = "Theme: " + t; });
  }
  document.querySelectorAll(".theme-toggle").forEach(function (b) {
    b.textContent = "Theme: " + currentTheme();
    b.addEventListener("click", function () {
      applyTheme(THEMES[(THEMES.indexOf(currentTheme()) + 1) % THEMES.length]);
    });
  });


  /* ---------------- local times ----------------
     The server writes "YYYY-MM-DD HH:MM UTC". Inside [data-when] that text is shown in the browser's
     time zone, and the UTC original stays in the title so it can be matched against logs. */
  var UTC_STAMP = /(\d{4})-(\d\d)-(\d\d) (\d\d):(\d\d) UTC/g;
  function localTimes(scope) {
    (scope || document).querySelectorAll("[data-when]").forEach(function (el) {
      var text = el.textContent;
      var shown = text.replace(UTC_STAMP, function (all, y, mo, d, h, mi) {
        var when = new Date(Date.UTC(+y, +mo - 1, +d, +h, +mi));
        return when.toLocaleString(undefined, { dateStyle: "medium", timeStyle: "short" });
      });
      if (shown === text) { return; }
      el.title = text;
      el.textContent = shown;
    });
  }
  window.localTimes = localTimes;
  localTimes(document);

  /* ---------------- helpers ---------------- */
  function svgEl(tag, attrs, parent, text) {
    var e = document.createElementNS(NS, tag);
    for (var k in attrs) if (attrs[k] !== undefined && attrs[k] !== null) e.setAttribute(k, attrs[k]);
    if (text !== undefined) e.textContent = text;
    if (parent) parent.appendChild(e);
    return e;
  }
  function niceStep(span, n) {
    var raw = span / Math.max(n, 1);
    var p = Math.pow(10, Math.floor(Math.log10(raw)));
    var f = raw / p;
    return (f < 1.5 ? 1 : f < 3 ? 2 : f < 7 ? 5 : 10) * p;
  }
  function decimals(step) { return Math.min(4, Math.max(0, -Math.floor(Math.log10(step) + 1e-9))); }
  function num(s) { var v = parseFloat(String(s).replace(/[^0-9eE+.\-]/g, "")); return isFinite(v) ? v : null; }
  function esc(s) { return String(s).replace(/[&<>"]/g, function (c) { return { "&": "&amp;", "<": "&lt;", ">": "&gt;", '"': "&quot;" }[c]; }); }

  var REF_ORDER = ["idle", "random", "bench", "warm", "thr"]; // of equal lines, the later one gives the style
  var REF_NAMES = { idle: "Idle baseline", random: "Random baseline", bench: "Scripted benchmark", warm: "Warm start", thr: "Pass threshold" };
  var REF_LABELS = { idle: "idle baseline", random: "random baseline", bench: "scripted benchmark", warm: "warm start", thr: "pass threshold" };

  function swatch(kind, isRef) {
    var s = '<svg viewBox="0 0 26 12" aria-hidden="true">';
    if (isRef) s += '<line class="ref ref-' + kind + '" x1="1" x2="25" y1="6" y2="6"/>';
    else {
      s += '<line class="ln s-' + kind + '" x1="1" x2="25" y1="6" y2="6"/>';
      s += kind === "hold"
        ? '<path class="mk hollow s-hold" d="M13 1.5 L17.5 6 L13 10.5 L8.5 6 Z"/>'
        : '<circle class="mk f-' + kind + '" cx="13" cy="6" r="3.5"/>';
    }
    return s + "</svg>";
  }
  function marker(g, kind, x, y, big) {
    if (kind === "hold") {
      var r = big ? 6.5 : 4.6;
      return svgEl("path", { "class": "mk hollow s-hold", d: "M" + x + " " + (y - r) + " L" + (x + r) + " " + y + " L" + x + " " + (y + r) + " L" + (x - r) + " " + y + " Z" }, g);
    }
    return svgEl("circle", { "class": "mk f-" + kind, cx: x, cy: y, r: big ? 5.5 : 3.6 }, g);
  }

  /* ---------------- tooltip ---------------- */
  function tipFor(plot) {
    var t = plot.querySelector(".tip");
    if (!t) { t = document.createElement("div"); t.className = "tip"; t.setAttribute("aria-hidden", "true"); plot.appendChild(t); }
    return t;
  }
  function showTip(plot, html, px, py) {
    var t = tipFor(plot);
    t.innerHTML = html;
    t.classList.add("on");
    var w = plot.clientWidth, tw = t.offsetWidth, th = t.offsetHeight;
    var left = px + 14; if (left + tw > w) left = px - tw - 14; if (left < 0) left = Math.max(0, Math.min(w - tw, px - tw / 2));
    var top = Math.max(0, py - th / 2);
    t.style.left = left + "px"; t.style.top = top + "px";
  }
  function hideTip(plot) { var t = plot.querySelector(".tip"); if (t) t.classList.remove("on"); }

  /* ---------------- read data ---------------- */
  function readTable(fig) {
    var table = fig.querySelector("table.data");
    if (!table) return null;
    var head = table.rows[0].cells;
    var series = [];
    for (var i = 1; i < head.length; i++) {
      series.push({ key: head[i].getAttribute("data-s") || "train", name: head[i].textContent.trim(), pts: [] });
    }
    var xs = [];
    for (var r = 1; r < table.rows.length; r++) {
      var c = table.rows[r].cells;
      var x = num(c[0].textContent);
      if (x === null) continue;
      xs.push({ x: x, label: c[0].textContent.trim(), row: table.rows[r] });
      for (var j = 1; j < c.length; j++) {
        var v = num(c[j].textContent);
        if (v !== null) series[j - 1].pts.push({ x: x, y: v, raw: c[j].textContent.trim() });
      }
    }
    return { xName: head[0].textContent.trim(), series: series, xs: xs };
  }

  /* ---------------- line chart ---------------- */
  function drawLine(fig) {
    var d = fig._data || (fig._data = readTable(fig));
    var plot = fig.querySelector(".plot");
    if (!d || !plot) return;
    var W = Math.max(260, plot.clientWidth);
    var narrow = W < 480;
    var H = narrow ? 210 : 250;
    // the full-window view fills the panel, so axes and labels stay at their normal size
    if (fig.classList.contains("expanded")) H = Math.max(300, plot.clientHeight);
    var ds = fig.dataset;
    var unit = ds.unit || "";

    // reference lines, merged when they coincide
    var refs = [];
    REF_ORDER.forEach(function (k) {
      var v = num(ds["ref" + k.charAt(0).toUpperCase() + k.slice(1)]);
      if (v === null) return;
      var custom = ds["ref" + k.charAt(0).toUpperCase() + k.slice(1) + "Label"];
      var label = custom || REF_LABELS[k] + " " + v;
      var same = refs.filter(function (r) { return Math.abs(r.v - v) < 1e-9; })[0];
      if (same) { same.labels.push(label); same.kinds.push(k); same.kind = k; } // threshold style wins (drawn last)
      else refs.push({ v: v, kind: k, kinds: [k], labels: [label], custom: !!custom });
    });
    refs.forEach(function (r) {
      // "pass threshold = scripted benchmark 0.7": one value, names joined
      r.label = r.labels.length > 1 ? r.labels.map(function (l) { return l.replace(/ [-0-9.]+$/, ""); }).reverse().join(" = ") + " " + r.v : r.labels[0];
    });

    var all = [];
    d.series.forEach(function (s) { s.pts.forEach(function (p) { all.push(p.y); }); });
    refs.forEach(function (r) { all.push(r.v); });
    var lo = Math.min.apply(null, all), hi = Math.max.apply(null, all);
    // a chart of a share or a count that cannot be negative starts at zero, unless a value is below it
    var fromZero = ds.floorZero !== undefined && lo >= 0;
    if (fromZero) { lo = 0; if (hi === 0) hi = 1; }
    // a flat line is not zoomed into its noise: the axis spans at least 10 % of the largest value
    var span = Math.max(hi - lo, 0.1 * Math.max(Math.abs(hi), Math.abs(lo)), 1e-9);
    var st = niceStep(span * 1.15, narrow ? 4 : 5);
    var y0 = Math.floor((lo - span * 0.06) / st) * st, y1 = Math.ceil((hi + span * 0.06) / st) * st;
    if (fromZero) y0 = 0;
    var dec = decimals(st);

    var xmin = d.xs[0].x, xmax = d.xs[d.xs.length - 1].x;
    var single = d.series.length === 1;
    var endW = narrow ? 58 : (single ? 70 : 118);
    // a chart with a warm-start switch gets its own label row above the rows of the regression and cursor labels
    var swVal = num(ds["switch"]);
    var m = { l: 8 + (String(y1.toFixed(dec)).length + unit.length) * 7, r: endW, t: swVal !== null ? 32 : 18, b: 40 };
    var pw = W - m.l - m.r, ph = H - m.t - m.b;
    function X(v) { return m.l + (xmax === xmin ? pw / 2 : (v - xmin) / (xmax - xmin) * pw); }
    function Y(v) { return m.t + (1 - (v - y0) / (y1 - y0)) * ph; }

    var svg = svgEl("svg", { viewBox: "0 0 " + W + " " + H, width: W, height: H, role: "img", "aria-label": fig.querySelector("figcaption").textContent, tabindex: "0" });
    var gGrid = svgEl("g", {}, svg);
    for (var v = y0; v <= y1 + st / 1e6; v += st) {
      var yy = Y(v);
      svgEl("line", { "class": "gridline", x1: m.l, x2: m.l + pw, y1: yy, y2: yy }, gGrid);
      svgEl("text", { x: m.l - 7, y: yy + 3.5, "text-anchor": "end" }, gGrid, (+v.toFixed(dec)).toFixed(dec) + unit);
    }
    // x ticks: data points if few, nice ticks otherwise
    var xticks;
    if (d.xs.length <= Math.floor(pw / 46)) xticks = d.xs.map(function (p) { return p.x; });
    else {
      var xs = niceStep(xmax - xmin || 1, Math.max(2, Math.floor(pw / 80)));
      xticks = []; for (var t = Math.ceil(xmin / xs) * xs; t <= xmax + 1e-9; t += xs) xticks.push(+t.toFixed(6));
    }
    svgEl("line", { "class": "axisline", x1: m.l, x2: m.l + pw, y1: m.t + ph, y2: m.t + ph }, gGrid);
    xticks.forEach(function (t) {
      svgEl("line", { "class": "tickmark", x1: X(t), x2: X(t), y1: m.t + ph, y2: m.t + ph + 4 }, gGrid);
      svgEl("text", { x: X(t), y: m.t + ph + 16, "text-anchor": "middle" }, gGrid, String(t));
    });
    svgEl("text", { x: m.l + pw, y: m.t + ph + 31, "text-anchor": "end" }, gGrid, d.xName.split(" ")[0] + " →");

    // shaded spans of the step axis (plateaus of the metrics page)
    JSON.parse(ds.bands || "[]").forEach(function (b) {
      var from = X(Math.max(b.from, xmin)), to = X(Math.min(b.to, xmax));
      if (to <= from) return;
      var band = svgEl("rect", { "class": "band", x: from, y: m.t, width: to - from, height: ph }, gGrid);
      svgEl("title", {}, band, b.text);
    });

    // pass zone
    var thr = refs.filter(function (r) { return r.kinds.indexOf("thr") >= 0; })[0];
    if (thr && (ds.better === "higher" || ds.better === "lower")) {
      var zy = Y(thr.v);
      var zr = ds.better === "higher" ? { y: m.t, h: zy - m.t } : { y: zy, h: m.t + ph - zy };
      if (zr.h > 0) {
        svgEl("rect", { "class": "passzone", x: m.l, width: pw, y: zr.y, height: zr.h }, svg);
        if (zr.h > 16) svgEl("text", { "class": "passzone-label", x: m.l + pw - 4, y: ds.better === "higher" ? zy - 6 : zy + 14, "text-anchor": "end" }, svg, "PASS ZONE " + (ds.better === "higher" ? "↑" : "↓"));
      }
    }
    // reference lines with labels just above, left-aligned
    refs.forEach(function (r) {
      var yy = Y(r.v);
      svgEl("line", { "class": "ref ref-" + r.kind, x1: m.l, x2: m.l + pw, y1: yy, y2: yy }, svg);
      var isThr = r.kinds.indexOf("thr") >= 0;
      // threshold label sits on the failing side so "PASS ZONE" can sit on the passing side
      var below = isThr && ds.better === "higher" ? true : isThr && ds.better === "lower" ? false : yy - m.t < 14;
      if (below && m.t + ph - yy < 16) below = false;
      svgEl("text", { "class": r.kinds.indexOf("thr") >= 0 ? "t-strong" : "t-ink", x: m.l + 5, y: below ? yy + 13 : yy - 5 }, svg, r.label);
    });
    // regression and cursor markers
    // only the marks of this chart's own metric, and only those inside its x range
    var regInfo = {};
    var regs = [];
    try { JSON.parse(ds.regress || "[]").forEach(function (r) { if (r.x >= xmin && r.x <= xmax) { regs.push(r.x); regInfo[r.x] = r.text; } }); } catch (e) { regs = []; }
    var lastLabel = -1e9;
    regs.sort(function (a, b) { return a - b; }).forEach(function (rx) {
      var ln = svgEl("line", { "class": "reg-line", x1: X(rx), x2: X(rx), y1: m.t - 6, y2: m.t + ph }, svg);
      svgEl("title", {}, ln, regInfo[rx]);
      // marks that fall close together share one glyph, so the labels never pile up; each line keeps its tooltip
      if (X(rx) - lastLabel >= 14) { svgEl("text", { "class": "reg-label", x: X(rx), y: m.t - 8, "text-anchor": "middle" }, svg, "✘"); lastLabel = X(rx); }
    });
    if (ds.better === "higher" || ds.better === "lower") {
      svgEl("text", { "class": "better-label", x: m.l + 4, y: m.t - 6 }, svg, "better " + (ds.better === "higher" ? "↑" : "↓"));
    }
    var sw = swVal;
    if (sw !== null && sw >= xmin && sw <= xmax) {
      var swLine = svgEl("line", { "class": "switch-line", x1: X(sw), x2: X(sw), y1: 14, y2: m.t + ph }, svg);
      svgEl("title", {}, swLine, "Left of the line: warm start, cloning the scripted controller. Right of it: PPO.");
      // the labels have the top row to themselves; each is drawn only if its estimated width fits inside the plot
      var charW = 6.2;
      var leftRoom = X(sw) - 4 - m.l, rightRoom = m.l + pw - (X(sw) + 4);
      var warmText = ["warm start: cloning the scripted controller", "cloning"]
        .filter(function (t) { return t.length * charW <= leftRoom; })[0];
      if (warmText) {
        svgEl("text", { "class": "switch-label", x: X(sw) - 4, y: 11, "text-anchor": "end" }, svg, warmText);
      }
      if (3 * charW <= rightRoom) svgEl("text", { "class": "switch-label", x: X(sw) + 4, y: 11 }, svg, "PPO");
    }
    var cur = num(ds.cursor);
    if (cur !== null) {
      svgEl("line", { "class": "cursor-line", x1: X(cur), x2: X(cur), y1: m.t - 4, y2: m.t + ph }, svg);
      svgEl("text", { "class": "cursor-label", x: X(cur), y: m.t - 7, "text-anchor": "middle" }, svg, "tick " + cur);
    }
    // series
    var dense = d.xs.length > 24;
    d.series.forEach(function (s) {
      var g = svgEl("g", {}, svg);
      svgEl("polyline", { "class": "ln s-" + s.key, points: s.pts.map(function (p) { return X(p.x).toFixed(1) + "," + Y(p.y).toFixed(1); }).join(" ") }, g);
      s.pts.forEach(function (p, i) {
        if (!dense || i === s.pts.length - 1) marker(g, s.key, X(p.x), Y(p.y));
        if (regs.indexOf(p.x) >= 0 && (s.key === "hold" || single)) svgEl("circle", { "class": "reg-ring", cx: X(p.x), cy: Y(p.y), r: 9 }, g);
      });
    });
    // end labels, de-collided
    var ends = d.series.filter(function (s) { return s.pts.length; }).map(function (s) {
      var p = s.pts[s.pts.length - 1];
      return { s: s, p: p, y: Y(p.y) };
    }).sort(function (a, b) { return a.y - b.y; });
    for (var i = 1; i < ends.length; i++) if (ends[i].y - ends[i - 1].y < 26) ends[i].y = ends[i - 1].y + 26;
    // keep the labels above the x axis ticks; push the stack up when it ends below the plot
    var floor = m.t + ph - (narrow ? 6 : 18);
    for (var j = ends.length - 1; j >= 0; j--) {
      var cap = j === ends.length - 1 ? floor : ends[j + 1].y - 26;
      if (ends[j].y > cap) ends[j].y = cap;
    }
    ends.forEach(function (e) {
      var ex = X(e.p.x) + 9;
      svgEl("text", { "class": "t-strong", x: ex, y: e.y + (narrow || single ? 4 : -1) }, svg, e.p.raw + unit);
      if (!narrow) svgEl("text", { x: ex, y: e.y + (single ? 16 : 11) }, svg, e.s.name.replace(/ maps$/, ""));
    });

    // hover layer
    var hover = svgEl("g", { visibility: "hidden" }, svg);
    var hl = svgEl("line", { "class": "hover-line", y1: m.t, y2: m.t + ph }, hover);
    var dots = d.series.map(function (s) { return svgEl("g", {}, hover); });
    svgEl("rect", { "class": "hit", x: m.l - 10, y: 0, width: pw + 20, height: H }, svg);

    var idx = -1;
    function show(i) {
      idx = i;
      var px = d.xs[i].x, cx = X(px);
      hover.setAttribute("visibility", "visible");
      hl.setAttribute("x1", cx); hl.setAttribute("x2", cx);
      var html = '<div class="th">' + esc(d.xName.split(" ")[0]) + " " + esc(d.xs[i].label) + "</div>";
      var ys = [];
      d.series.forEach(function (s, si) {
        var g = dots[si]; while (g.firstChild) g.removeChild(g.firstChild);
        var p = s.pts.filter(function (q) { return q.x === px; })[0];
        if (!p) return;
        marker(g, s.key, cx, Y(p.y), true);
        ys.push(Y(p.y));
        html += '<div class="row"><i class="sw" style="color:var(--s-' + s.key + ')"></i><span>' + esc(s.name) + "</span><b>" + esc(p.raw + unit) + "</b></div>";
      });
      refs.forEach(function (r) { html += '<div class="row"><i></i><span>' + esc(r.kinds.map(function (k) { return REF_NAMES[k]; }).reverse().join(" = ")) + "</span><b>" + r.v + "</b></div>"; });
      if (regs.indexOf(px) >= 0) html += '<div class="warn">' + esc(regInfo[px]) + "</div>";
      var scale = svg.getBoundingClientRect().width / W || 1;
      var my = ys.length ? ys.reduce(function (a, b) { return a + b; }, 0) / ys.length : m.t + ph / 2;
      showTip(plot, html, cx * scale, my * scale);
    }
    function hide() { hover.setAttribute("visibility", "hidden"); hideTip(plot); }
    function nearest(clientX) {
      var rect = svg.getBoundingClientRect();
      var sx = (clientX - rect.left) * (W / rect.width);
      var best = 0, bd = Infinity;
      d.xs.forEach(function (p, i) { var dd = Math.abs(X(p.x) - sx); if (dd < bd) { bd = dd; best = i; } });
      return best;
    }
    svg.addEventListener("pointermove", function (e) { show(nearest(e.clientX)); });
    svg.addEventListener("pointerdown", function (e) { show(nearest(e.clientX)); });
    svg.addEventListener("pointerleave", hide);
    svg.addEventListener("blur", hide);
    svg.addEventListener("keydown", function (e) {
      if (e.key === "ArrowRight" || e.key === "ArrowLeft") {
        e.preventDefault();
        var n = idx < 0 ? (e.key === "ArrowRight" ? 0 : d.xs.length - 1) : Math.max(0, Math.min(d.xs.length - 1, idx + (e.key === "ArrowRight" ? 1 : -1)));
        show(n);
      } else if (e.key === "Escape") hide();
    });

    // legend (>= 2 entries), built once
    if (!fig.querySelector(".legend")) {
      var items = d.series.filter(function (s) { return s.pts.length; }).map(function (s) {
        return '<span>' + swatch(s.key, false) + esc(s.name) + "</span>"; });
      REF_ORDER.forEach(function (k) {
        refs.forEach(function (r) { if (r.kinds.indexOf(k) >= 0) items.push('<span>' + swatch(k, true) + REF_NAMES[k] + "</span>"); });
      });
      if (items.length > 1) {
        var lg = document.createElement("div"); lg.className = "legend"; lg.innerHTML = items.join("");
        plot.parentNode.insertBefore(lg, plot);
      }
    }
    plot.replaceChildren(svg);
  }

  /* ---------------- horizontal bars ---------------- */
  function drawBars(fig) {
    var table = fig.querySelector("table.data");
    var plot = fig.querySelector(".plot");
    if (!table || !plot) return;
    var rows = [];
    for (var r = 1; r < table.rows.length; r++) {
      var c = table.rows[r].cells;
      rows.push({ name: c[0].textContent.trim(), raw: c[1].textContent.replace(/\s*\(weak\)/, "").trim(), v: num(c[1].textContent), weak: table.rows[r].hasAttribute("data-weak") });
    }
    var W = Math.max(260, plot.clientWidth), narrow = W < 480;
    var labelW = narrow ? 0 : Math.min(190, 14 + Math.max.apply(null, rows.map(function (r) { return r.name.length; })) * 7.3);
    var rowH = narrow ? 44 : 32, H = rows.length * rowH + 6;
    var valW = 124, bw = W - labelW - valW;
    var vmax = Math.max.apply(null, rows.map(function (r) { return r.v; })) || 1;
    var svg = svgEl("svg", { viewBox: "0 0 " + W + " " + H, width: W, height: H, role: "img", "aria-label": fig.querySelector("figcaption").textContent });
    rows.forEach(function (r, i) {
      var y = i * rowH + (narrow ? 18 : 6);
      if (narrow) svgEl("text", { "class": "bar-label", x: 0, y: y - 5 }, svg, r.name);
      else svgEl("text", { "class": "bar-label", x: labelW - 10, y: y + 13, "text-anchor": "end" }, svg, r.name);
      var w = Math.max(3, r.v / vmax * bw);
      var g = svgEl("g", {}, svg);
      svgEl("rect", { "class": "bar" + (r.weak ? " weak" : ""), x: labelW, y: y, width: w, height: 18, rx: 3 }, g);
      svgEl("text", { "class": "bar-val" + (r.weak ? " weak" : ""), x: labelW + w + 7, y: y + 13 }, g, r.raw + (r.weak ? "  ⚠ weak" : ""));
      svgEl("rect", { "class": "hit", x: 0, y: y - (narrow ? 16 : 6), width: W, height: rowH }, g);
      g.addEventListener("pointerenter", function () {
        var s = svg.getBoundingClientRect().width / W || 1;
        showTip(plot, '<div class="th">skill setting</div><div class="row"><i class="sw" style="color:var(' + (r.weak ? "--warn" : "--bar") + ')"></i><span>' + esc(r.name) + "</span><b>" + esc(r.raw) + "</b></div>" + (r.weak ? '<div class="warn">⚠ weak</div>' : ""), (labelW + w) * s, (y + 9) * s);
      });
      g.addEventListener("pointerleave", function () { hideTip(plot); });
    });
    svgEl("line", { "class": "axisline", x1: labelW, x2: labelW, y1: 0, y2: H }, svg);
    plot.replaceChildren(svg);
  }

  function draw(fig) {
    var kind = fig.getAttribute("data-kind");
    try { if (kind === "line") drawLine(fig); else if (kind === "bars") drawBars(fig); }
    catch (e) { if (window.console) console.error("chart failed", e); }
  }
  var ro = "ResizeObserver" in window ? new ResizeObserver(function (entries) {
    entries.forEach(function (en) {
      var f = en.target, w = Math.round(en.contentRect.width);
      if (f._w !== w) { f._w = w; draw(f); }
    });
  }) : null;
  // Names every chart (the full-window view links to it by name) and draws the ones with data. Runs again
  // after a live refresh replaces the page's content, which arrives from the server without drawn charts.
  function charts() {
    if (ro) ro.disconnect();
    document.querySelectorAll("figure.chart").forEach(function (f, i) {
      if (!f.getAttribute("data-chart-id")) f.setAttribute("data-chart-id", f.id || "chart-" + (i + 1));
    });
    document.querySelectorAll("figure.chart[data-kind]").forEach(function (f) {
      draw(f);
      if (ro) ro.observe(f);
    });
  }
  charts();

  /* ---------------- full-window chart view ---------------- */
  // Click a chart to open it in an overlay that fills the window. A figure with data is redrawn at the new
  // size; any other chart (server-drawn SVG, live explorer) is shown as vector graphics scaled up.
  // The URL fragment "#view=<id>" names the open chart, so Back closes it and a link reopens it.
  (function () {
    var SELECTOR = "figure.chart";
    var overlay = null, openId = null, pushed = false, viewRo = null;
    function chartId(el) {
      return el.getAttribute("data-chart-id");
    }
    function find(id) {
      var all = document.querySelectorAll(SELECTOR);
      for (var i = 0; i < all.length; i++) if (chartId(all[i]) === id) return all[i];
      return null;
    }
    function hashId() {
      var m = /^#view=(.+)$/.exec(window.location.hash);
      if (!m) return null;
      try { return decodeURIComponent(m[1]); } catch (e) { return m[1]; }
    }
    function show(id) {
      var src = find(id);
      if (!src) return;
      hide();
      overlay = document.createElement("div");
      overlay.className = "chart-overlay";
      var panel = document.createElement("div");
      panel.className = "chart-overlay-panel";
      panel.setAttribute("role", "dialog");
      panel.setAttribute("aria-modal", "true");
      var close = document.createElement("button");
      close.type = "button"; close.className = "chart-close"; close.setAttribute("aria-label", "Close"); close.textContent = "✕";
      close.addEventListener("click", function () { requestClose(); });
      var copy = src.cloneNode(true);
      copy.removeAttribute("id");
      copy.classList.add("expanded");
      copy.querySelectorAll(".legend").forEach(function (n) { n.remove(); });
      var kind = copy.getAttribute("data-kind");
      var plot = copy.querySelector(".plot");
      if (kind && plot) plot.replaceChildren();
      panel.appendChild(close);
      panel.appendChild(copy);
      overlay.appendChild(panel);
      overlay.addEventListener("click", function (e) { if (e.target === overlay) requestClose(); });
      document.body.appendChild(overlay);
      document.body.classList.add("chart-open");
      openId = id;
      if (kind && plot) {
        draw(copy);
        if ("ResizeObserver" in window) {
          var last = "";
          viewRo = new ResizeObserver(function () {
            var size = plot.clientWidth + "x" + plot.clientHeight;
            if (size !== last) { last = size; draw(copy); }
          });
          viewRo.observe(plot);
        }
      }
      close.focus();
    }
    function hide() {
      if (viewRo) { viewRo.disconnect(); viewRo = null; }
      if (overlay) { overlay.remove(); overlay = null; }
      document.body.classList.remove("chart-open");
      openId = null;
    }
    function requestClose() {
      if (!overlay) return;
      if (pushed) { pushed = false; window.history.back(); return; }
      hide();
      if (hashId() !== null) window.history.replaceState(null, "", window.location.pathname + window.location.search);
    }
    function open(id) {
      if (openId === id) return;
      show(id);
      if (overlay && hashId() !== id) { window.location.hash = "view=" + encodeURIComponent(id); pushed = true; }
    }
    window.addEventListener("hashchange", function () {
      var id = hashId();
      if (id === null) { pushed = false; hide(); } else if (id !== openId) show(id);
    });
    document.addEventListener("keydown", function (e) { if (e.key === "Escape" && overlay) requestClose(); });
    document.addEventListener("click", function (e) {
      if (overlay && overlay.contains(e.target)) return;
      var t = e.target;
      if (!t.closest || t.closest("details, summary, a, button, input, select, label")) return;
      var el = t.closest(SELECTOR);
      var id = el && chartId(el);
      if (id) open(id);
    });
    var initial = hashId();
    if (initial !== null) show(initial);
  })();

  /* ---------------- checkpoint explorer ---------------- */
  function explorer(first) {
    var picks = Array.prototype.slice.call(document.querySelectorAll("input.pick"));
    var grid = document.querySelector(".ckpts");
    var bar = document.querySelector(".compare-bar");
    var status = bar && bar.querySelector(".status");
    var clear = document.getElementById("clear-picks");
    if (!picks.length || !grid) return;
    function refresh() {
      var steps = picks.filter(function (p) { return p.checked; }).map(function (p) { return p.value; });
      grid.querySelectorAll(".ckpt").forEach(function (card) {
        card.classList.toggle("hidden", steps.indexOf(card.getAttribute("data-step")) < 0);
      });
      picks.forEach(function (p) { p.closest("tr").classList.toggle("picked", p.checked); });
      if (bar) bar.classList.toggle("on", steps.length > 0);
      if (status) {
        status.textContent = steps.length === 0 ? "Tick a checkpoint to see all its scores."
          : steps.length === 1 ? "Showing step " + steps[0] + " below. Tick another to compare them."
          : "Comparing " + steps.length + " below: steps " + steps.join(" · ") + ".";
      }
    }
    // A link to a checkpoint (from this page or from another) ticks it, opens its stage and goes to its scores.
    function follow() {
      var step = (/^#ckpt-(\d+)$/.exec(window.location.hash) || [])[1];
      var pick = step && picks.filter(function (p) { return p.value === step; })[0];
      if (!pick) return;
      pick.checked = true;
      pick.closest("details").open = true;
      refresh();
      document.getElementById("ckpt-" + step).scrollIntoView();
    }
    picks.forEach(function (p) { p.addEventListener("change", refresh); });
    if (clear) clear.addEventListener("click", function () { picks.forEach(function (p) { p.checked = false; }); refresh(); });
    refresh();
    if (first) follow();
    window.onhashchange = follow;
    document.querySelectorAll('.stage-group a[href^="#ckpt-"]').forEach(function (a) {
      a.addEventListener("click", function () { if (a.hash === window.location.hash) follow(); });
    });
  }
  explorer(true);

  /* ---------------- episode picker ---------------- */
  function pickers(scope) {
    scope.querySelectorAll(".ep-picker").forEach(function (box) {
      var sel = box.querySelector("select");
      sel.addEventListener("change", function () { if (sel.value) window.location.href = sel.value; });
      box.querySelectorAll("button[data-ep-step]").forEach(function (b) {
        b.addEventListener("click", function () {
          var i = Math.min(sel.options.length - 1, Math.max(1, sel.selectedIndex + Number(b.dataset.epStep)));
          sel.selectedIndex = i;
          window.location.href = sel.value;
        });
      });
    });
  }
  pickers(document);

  /* ---------------- copy buttons ---------------- */
  function copies(scope) {
    scope.querySelectorAll("button.copy").forEach(function (b) {
      b.addEventListener("click", function () {
        var code = b.parentNode.querySelector("code");
        if (!code || !navigator.clipboard) return;
        navigator.clipboard.writeText(code.textContent).then(function () {
          var old = b.textContent; b.textContent = "Copied"; setTimeout(function () { b.textContent = old; }, 1200);
        });
      });
    });
  }
  copies(document);

  // After a live refresh puts new server HTML into `scope`: draw its charts and wire its controls again.
  window.siteRefresh = function (scope) {
    localTimes(scope);
    charts();
    explorer(false);
    pickers(scope);
    copies(scope);
  };
})();
