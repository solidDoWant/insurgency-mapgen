"use strict";
// Live mode: poll the JSON endpoints and update the page in place. Run-folder text is only ever written
// with textContent or parsed from server-escaped HTML, never built into markup here.
(function () {
  var EVERY_MS = 3000;
  var T = UI.texts("live");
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
    note.textContent = T.updated;
    button.type = "button";
    button.className = "btn";
    button.textContent = T.reload;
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
    note.textContent = T.stale;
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
    note.textContent = T.failed;
    page.insertBefore(note, page.firstChild);
  }

  // The list of runs grows while the page is open.
  function swapSwitcher(fresh) {
    var old = document.querySelector("nav.switcher");
    if (!old || !fresh || old.innerHTML === fresh.innerHTML) { return; }
    var list = old.querySelector("details"), next = fresh.querySelector("details");
    if (list && next) { next.open = list.open; }
    if (old.innerHTML !== fresh.innerHTML) { old.replaceWith(fresh); }
  }

  // Redraw the page only when its own revision changed, and keep the scroll position.
  function pollPage() {
    if (!page || page.querySelector("[data-live=self]")) { return Promise.resolve(); }
    return fetch(location.href, { cache: "no-store" }).then(function (r) {
      if (!r.ok) { throw new Error(location.href + " " + r.status); }
      return r.text();
    }).then(function (text) {
      var parsed = new DOMParser().parseFromString(text, "text/html");
      swapSwitcher(parsed.querySelector("nav.switcher"));
      var fresh = parsed.querySelector("main");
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
  var lastDrawn = "";

  function smooth(values, width) {
    var out = [];
    for (var i = 0; i < values.length; i++) {
      var sum = 0, n = 0;
      for (var j = Math.max(0, i - width + 1); j <= i; j++) {
        if (values[j] !== null) { sum += values[j]; n++; }
      }
      out.push(values[i] === null || n === 0 ? null : sum / n);
    }
    return out;
  }

  function node(name, text, parent) {
    var made = document.createElement(name);
    if (text !== null) { made.textContent = text; }
    if (parent) { parent.appendChild(made); }
    return made;
  }

  // A figure that site.js draws from its table of values, like the charts of the other pages.
  function chart(doc, key, width) {
    var values = smooth(doc.series[key], width);
    var figure = node("figure", null);
    figure.className = "chart";
    figure.setAttribute("data-chart-id", "metric-" + key);
    node("figcaption", key, figure);
    var found = values.filter(function (v) { return v !== null; });
    if (!found.length) {
      node("div", T.no_data, figure).className = "empty-chart";
      return figure;
    }
    var low = found.reduce(function (a, b) { return Math.min(a, b); });
    var high = found.reduce(function (a, b) { return Math.max(a, b); });
    node("p", UI.fill(T.range, { low: low.toPrecision(4), high: high.toPrecision(4) }), figure).className = "sub";
    figure.setAttribute("data-kind", "line");
    figure.setAttribute("data-bands", JSON.stringify(doc.plateaus.map(function (p) {
      return { from: p.from, to: p.to, text: UI.fill(T.plateau, { stage: p.stage }) };
    })));
    node("div", null, figure).className = "plot";
    var details = node("details", null, figure);
    details.className = "values";
    node("summary", T.values, details);
    var scroll = node("div", null, details);
    scroll.className = "scroll";
    var table = node("table", null, scroll);
    table.className = "data";
    var head = table.insertRow();
    node("th", T.step, head);
    node("th", key, head).setAttribute("data-s", "train");
    doc.steps.forEach(function (step, i) {
      var row = table.insertRow();
      node("td", String(step), row);
      node("td", values[i] === null ? "" : String(Number.isInteger(values[i]) ? values[i] : Number(values[i].toPrecision(4))), row);
    });
    return figure;
  }

  function drawExplorer(doc) {
    lastDoc = doc;
    var list = document.getElementById("metric-list");
    var charts = document.getElementById("metric-charts");
    var width = parseInt(document.getElementById("smooth").value, 10) || 1;
    document.getElementById("smooth-value").textContent = String(width);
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
    var drawn = JSON.stringify([doc.steps, doc.series, doc.plateaus, chosen, width]);
    // An unchanged set is left alone, so that a poll does not take the pointer's tooltip away.
    if (drawn !== lastDrawn) {
      lastDrawn = drawn;
      charts.className = "charts";
      charts.replaceChildren();
      doc.keys.forEach(function (key) {
        if (chosen[key] !== false) { charts.appendChild(chart(doc, key, width)); }
      });
      window.siteRefresh(charts);
    }
    document.getElementById("metric-missing").textContent =
      doc.missing.length ? UI.fill(T.missing, { names: doc.missing.join(", ") }) : "";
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
