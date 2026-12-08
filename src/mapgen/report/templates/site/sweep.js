/* The sweep pages: a sortable trial table, the choice of trials to compare, and (on the live server) a reload
   when the sweep changed. The pages show without this script; it only adds these three things. */
(function () {
  "use strict";
  var KEY = "sweep-selected";

  function saved() {
    try { return JSON.parse(sessionStorage.getItem(KEY) || "[]"); } catch (e) { return []; }
  }
  function save(list) {
    try { sessionStorage.setItem(KEY, JSON.stringify(list)); } catch (e) { /* private mode */ }
  }
  function fromUrl() {
    var m = /[?&]t=([0-9,]+)/.exec(location.search);
    return m ? m[1].split(",").map(Number) : null;
  }

  function sortTable(table) {
    var body = table.tBodies[0];
    table.querySelectorAll("button.sort").forEach(function (button) {
      button.addEventListener("click", function () {
        var col = Number(button.getAttribute("data-col"));
        var down = button.getAttribute("aria-sort") !== "ascending";
        table.querySelectorAll("button.sort").forEach(function (b) { b.removeAttribute("aria-sort"); });
        button.setAttribute("aria-sort", down ? "ascending" : "descending");
        var rows = Array.prototype.slice.call(body.rows);
        function value(row) {
          var cell = row.cells[col];
          var v = cell.getAttribute("data-v");
          if (v === null) v = cell.textContent;
          return v === "" ? null : (isNaN(Number(v)) ? v : Number(v));
        }
        rows.sort(function (a, b) {
          var x = value(a), y = value(b);
          if (x === null || y === null) return x === y ? 0 : (x === null ? 1 : -1);
          var r = x < y ? -1 : x > y ? 1 : 0;
          return down ? r : -r;
        });
        rows.forEach(function (row) { body.appendChild(row); });
      });
    });
  }

  function checkboxes() {
    return Array.prototype.slice.call(document.querySelectorAll("input[type=checkbox][data-trial]"));
  }

  function chosen() {
    return checkboxes().filter(function (c) { return c.checked; }).map(function (c) { return Number(c.getAttribute("data-trial")); });
  }

  function trialsPage() {
    var link = document.getElementById("compare-link");
    var picked = saved();
    checkboxes().forEach(function (c) {
      c.checked = picked.indexOf(Number(c.getAttribute("data-trial"))) >= 0;
      c.addEventListener("change", update);
    });
    function update() {
      var list = chosen();
      save(list);
      link.setAttribute("href", "compare.html" + (list.length ? "?t=" + list.join(",") : ""));
    }
    update();
  }

  function comparePage() {
    var all = checkboxes();
    var numbers = all.map(function (c) { return Number(c.getAttribute("data-trial")); });
    var picked = fromUrl() || saved();
    picked = picked.filter(function (n) { return numbers.indexOf(n) >= 0; });
    if (picked.length === 0) picked = numbers.slice(0, 2);
    all.forEach(function (c) {
      c.checked = picked.indexOf(Number(c.getAttribute("data-trial"))) >= 0;
      c.addEventListener("change", apply);
    });
    function apply() {
      var list = chosen();
      save(list);
      document.querySelectorAll("#compare-table [data-trial], #compare-chart [data-trial]").forEach(function (el) {
        var n = Number(el.getAttribute("data-trial"));
        el.classList.toggle("js-hidden", list.indexOf(n) < 0);
      });
    }
    apply();
  }

  var LIVE = false; // the server that serves the site sets this to true

  function live() {
    var revision = null;
    function poll() {
      fetch("/api/revision", { cache: "no-store" }).then(function (r) { return r.json(); }).then(function (d) {
        if (revision !== null && d.revision !== revision) { location.reload(); return; }
        revision = d.revision;
      }).catch(function () { /* a static page has no server */ });
    }
    if (LIVE) { poll(); setInterval(poll, 3000); }
  }

  var table = document.getElementById("trial-table");
  if (table) { sortTable(table); trialsPage(); }
  if (document.getElementById("compare-table")) comparePage();
  live();
})();
