"use strict";
// Live mode: poll the JSON endpoints and update the page in place. Run-folder text is only ever written
// with textContent or parsed from server-escaped HTML, never built into markup here.
(function () {
  var EVERY_MS = 3000;
  var SVG = "http://www.w3.org/2000/svg";
  var page = document.querySelector("main");
  var revision = page ? page.getAttribute("data-revision") : null;

  // The asset version this page was loaded with, from the address of this script.
  var loaded = document.currentScript ? new URL(document.currentScript.src).searchParams.get("v") : null;

  // Outside `main`, so that a redraw of the page keeps it.
  function checkVersion(doc) {
    if (!loaded || !doc.asset_version || doc.asset_version === loaded || document.getElementById("live-reload")) {
      return;
    }
    var note = document.createElement("p"), button = document.createElement("button");
    note.id = "live-reload";
    note.className = "panel";
    note.textContent = "The dashboard was updated. ";
    button.type = "button";
    button.className = "btn";
    button.textContent = "Reload";
    button.addEventListener("click", function () { location.reload(); });
    note.appendChild(button);
    page.parentNode.insertBefore(note, page);
  }

  function get(url) {
    return fetch(url, { cache: "no-store" }).then(function (r) {
      if (!r.ok) { throw new Error(url + " " + r.status); }
      return r.json();
    });
  }

  function stale() {
    if (document.getElementById("live-stale")) { return; }
    var note = document.createElement("p");
    note.id = "live-stale";
    note.className = "panel";
    note.textContent = "New data is available. Reload the page to see it (this clears your selection).";
    page.insertBefore(note, page.firstChild);
  }

  // A small note while the page keeps its old charts because the new copy lost them.
  function failed(show) {
    var note = document.getElementById("live-failed");
    if (!show) { if (note) { note.remove(); } return; }
    if (note) { return; }
    note = document.createElement("p");
    note.id = "live-failed";
    note.className = "panel";
    note.textContent = "Update failed, retrying.";
    page.insertBefore(note, page.firstChild);
  }

  // Redraw the page only when its own revision changed, and keep the scroll position.
  function pollPage() {
    if (!page || page.querySelector("[data-live=self]")) { return Promise.resolve(); }
    return fetch(location.href, { cache: "no-store" }).then(function (r) {
      if (!r.ok) { throw new Error(location.href + " " + r.status); }
      return r.text();
    }).then(function (text) {
      var fresh = new DOMParser().parseFromString(text, "text/html").querySelector("main");
      var next = fresh ? fresh.getAttribute("data-revision") : null;
      if (!fresh || next === null || next === revision) { return; }
      // A copy built from half-written files has fewer charts: keep what is drawn and try again. Count the
      // chart figures, not their SVGs: site.js draws most charts in the browser, so the server's HTML has none.
      if (fresh.querySelectorAll("figure.chart").length < page.querySelectorAll("figure.chart").length) {
        return false;
      }
      if (document.querySelector("input.pick:checked")) { stale(); return; }
      var x = window.scrollX, y = window.scrollY;
      // The reader's open and closed groups stay as they are.
      page.querySelectorAll("details[id]").forEach(function (old) {
        var same = fresh.querySelector("#" + CSS.escape(old.id));
        if (same) { same.open = old.open; }
      });
      revision = next;
      page.setAttribute("data-revision", next);
      page.replaceChildren.apply(page, Array.prototype.slice.call(fresh.childNodes));
      window.siteRefresh(page);
      window.scrollTo(x, y);
    });
  }

  function pollProgress() {
    return get("api/progress").then(function (doc) {
      checkVersion(doc);
      Object.keys(doc.text).forEach(function (key) {
        var cell = document.querySelector('[data-field="' + key + '"]');
        if (cell) { cell.removeAttribute("title"); cell.textContent = doc.text[key]; }
      });
      window.localTimes(document);
    });
  }

  // The metric explorer: any numeric field of metrics.jsonl, with a smoothing control.
  var explorer = document.getElementById("metric-explorer");
  var chosen = {};
  var lastDoc = null;

  function smooth(values, window) {
    var out = [];
    for (var i = 0; i < values.length; i++) {
      var sum = 0, n = 0;
      for (var j = Math.max(0, i - window + 1); j <= i; j++) {
        if (values[j] !== null) { sum += values[j]; n++; }
      }
      out.push(values[i] === null || n === 0 ? null : sum / n);
    }
    return out;
  }

  function el(name, attrs, text) {
    var node = document.createElementNS(SVG, name);
    Object.keys(attrs).forEach(function (k) { node.setAttribute(k, attrs[k]); });
    if (text !== undefined) { node.textContent = text; }
    return node;
  }

  function chart(doc, key, window) {
    var w = 420, h = 160, pad = 10;
    var values = smooth(doc.series[key], window);
    var xs = doc.steps;
    var points = [];
    for (var i = 0; i < xs.length; i++) { if (values[i] !== null) { points.push([xs[i], values[i]]); } }
    var svg = el("svg", { viewBox: "0 0 " + w + " " + h, width: w, height: h, role: "img" });
    svg.appendChild(el("title", {}, key));
    if (!points.length) { return svg; }
    var x0 = xs[0], x1 = xs[xs.length - 1];
    var ys = points.map(function (p) { return p[1]; });
    var y0 = Math.min.apply(null, ys), y1 = Math.max.apply(null, ys);
    function sx(x) { return pad + (w - 2 * pad) * (x1 === x0 ? 0.5 : (x - x0) / (x1 - x0)); }
    function sy(y) { return h - pad - (h - 2 * pad) * (y1 === y0 ? 0.5 : (y - y0) / (y1 - y0)); }
    doc.plateaus.forEach(function (p) {
      var a = sx(Math.max(p.from, x0)), b = sx(Math.min(p.to, x1));
      if (b > a) {
        var band = el("rect", { x: a, y: pad, width: b - a, height: h - 2 * pad, fill: "currentColor", opacity: "0.12" });
        band.appendChild(el("title", {}, "plateau of " + p.stage));
        svg.appendChild(band);
      }
    });
    svg.appendChild(el("polyline", {
      points: points.map(function (p) { return sx(p[0]).toFixed(1) + "," + sy(p[1]).toFixed(1); }).join(" "),
      fill: "none", stroke: "currentColor", "stroke-width": "1.5"
    }));
    svg.appendChild(el("text", { x: pad, y: 12, "font-size": "10" }, "max " + y1.toPrecision(4)));
    svg.appendChild(el("text", { x: pad, y: h - 2, "font-size": "10" }, "min " + y0.toPrecision(4)));
    return svg;
  }

  function drawExplorer(doc) {
    lastDoc = doc;
    var list = document.getElementById("metric-list");
    var charts = document.getElementById("metric-charts");
    var window = parseInt(document.getElementById("smooth").value, 10) || 1;
    document.getElementById("smooth-value").textContent = String(window);
    if (!list.childNodes.length) {
      doc.keys.forEach(function (key) {
        var label = document.createElement("label");
        var box = document.createElement("input");
        box.type = "checkbox";
        box.checked = chosen[key] !== false;
        box.addEventListener("change", function () { chosen[key] = box.checked; drawExplorer(lastDoc); });
        label.appendChild(box);
        label.appendChild(document.createTextNode(" " + key + "  "));
        list.appendChild(label);
      });
    }
    charts.replaceChildren();
    doc.keys.forEach(function (key) {
      if (chosen[key] === false) { return; }
      var box = document.createElement("div");
      var title = document.createElement("h3");
      title.textContent = key;
      box.appendChild(title);
      box.appendChild(chart(doc, key, window));
      charts.appendChild(box);
    });
    document.getElementById("metric-missing").textContent =
      doc.missing.length ? "Not recorded in this folder: " + doc.missing.join(", ") : "";
  }

  function pollMetrics() {
    if (!explorer) { return Promise.resolve(); }
    return get("api/metrics").then(function (doc) {
      if (!doc.keys.length && lastDoc && lastDoc.keys.length) { throw new Error("empty metrics"); }
      drawExplorer(doc);
    });
  }

  if (explorer) {
    document.getElementById("smooth").addEventListener("input", function () { if (lastDoc) { drawExplorer(lastDoc); } });
  }

  // The list of levels has no run of its own to poll: it asks whether the list changed.
  function pollLevels() {
    return get("api/levels").then(function (doc) {
      checkVersion(doc);
      return doc.revision === revision ? true : pollPage();
    });
  }

  // The player asks for its list of replays itself; the page script loads after this one.
  function pollReplays() {
    return window.playerRefresh ? window.playerRefresh() : Promise.resolve();
  }

  function tick() {
    var work = page && page.hasAttribute("data-levels") ? [pollLevels()] : [pollProgress(), pollMetrics(), pollPage(), pollReplays()];
    // A round without an error takes the failure note away; `false` says a page was left as it was.
    Promise.all(work).then(
      function (done) { failed(done.indexOf(false) >= 0); },
      function () { failed(true); }
    ).then(function () { setTimeout(tick, EVERY_MS); });
  }
  tick();
})();
