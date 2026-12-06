"use strict";
// Checkpoint explorer: tick two or more checkpoints to show only those side by side.
(function () {
  var picks = document.querySelectorAll("input.pick");
  var cards = document.querySelectorAll(".ckpt");
  var clear = document.getElementById("clear-picks");
  function refresh() {
    var chosen = Array.prototype.filter.call(picks, function (p) { return p.checked; });
    cards.forEach(function (card) {
      var mine = card.querySelector("input.pick");
      card.classList.toggle("hidden", chosen.length > 0 && !(mine && mine.checked));
    });
  }
  picks.forEach(function (p) { p.addEventListener("change", refresh); });
  if (clear) {
    clear.addEventListener("click", function () {
      picks.forEach(function (p) { p.checked = false; });
      refresh();
    });
  }
})();
