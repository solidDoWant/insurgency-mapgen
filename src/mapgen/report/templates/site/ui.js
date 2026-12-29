"use strict";
// What the scripts of the pages share: their texts and the placing of name tags.
window.UI = (function () {
  // The table of texts that the page holds for a script (`mapgen.report.copy`).
  function texts(name) {
    var node = document.getElementById("text-" + name);
    return node ? JSON.parse(node.textContent) : {};
  }
  // `text` with each {name} replaced by the value of that name.
  function fill(text, values) {
    return String(text).replace(/\{(\w+)\}/g, function (_, name) { return String(values[name]); });
  }
  // The box of the first of `places` that covers none of `taken`, or that of the last place. `boxAt` gives the box
  // {x, y, w, h} of a place.
  function freeBox(places, boxAt, taken) {
    var box = null;
    places.some(function (place) {
      box = boxAt(place);
      return !taken.some(function (b) { return box.x < b.x + b.w && b.x < box.x + box.w && box.y < b.y + b.h && b.y < box.y + box.h; });
    });
    return box;
  }
  return { texts: texts, fill: fill, freeBox: freeBox };
})();
