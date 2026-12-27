// Filter the GPU list while typing. Every typed word must appear in the GPU name.
(function () {
  var input = document.getElementById("gpu-search");
  var list = document.getElementById("gpu-list");
  var empty = document.getElementById("gpu-empty");
  if (!input || !list) return;
  var items = Array.prototype.slice.call(list.querySelectorAll("li"));
  var box = document.getElementById("gpu-search-box");
  if (box) box.hidden = false;
  input.addEventListener("input", function () {
    var words = input.value.toLowerCase().split(/\s+/).filter(function (w) { return w.length > 0; });
    var shown = 0;
    items.forEach(function (li) {
      var name = li.querySelector("a").textContent.toLowerCase();
      var match = words.every(function (w) { return name.indexOf(w) !== -1; });
      li.hidden = !match;
      if (match) shown += 1;
    });
    if (empty) empty.hidden = shown !== 0;
  });
})();
