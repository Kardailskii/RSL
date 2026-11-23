(function () {
  "use strict";

  var M = window.RSL_MANIFEST;
  var $ = function (s) { return document.querySelector(s); };

  var content = $("#content");
  var chipsEl = $("#chips");
  var info = $("#resultInfo");
  var empty = $("#empty");
  var search = $("#q");
  var sheet = $("#sheet");
  var sheetTitle = $("#sheetTitle");
  var sheetSub = $("#sheetSub");
  var sheetBody = $("#sheetBody");
  var backdrop = $("#backdrop");

  var state = { q: "", cat: "all" };
  var lastFocus = null;

  var CATS = [
    { id: "all", label: "Все" },
    { id: "core", label: "Основные жесты" },
    { id: "greeting", label: "Приветствия" },
    { id: "letters", label: "Дактиль" }
  ];

  function plural(n, forms) {
    var a = Math.abs(n) % 100, b = a % 10;
    if (a > 10 && a < 20) return forms[2];
    if (b > 1 && b < 5) return forms[1];
    if (b === 1) return forms[0];
    return forms[2];
  }

  function norm(s) {
    return String(s).toLowerCase().replace(/ё/g, "е").replace(/\s+/g, " ").trim();
  }

  function categoryOf(word) {
    return word.category === "greeting" ? "greeting" : "core";
  }

  function matches(text, q) {
    return !q || norm(text).indexOf(q) !== -1;
  }

  /* ---------- шапка и категории ---------- */

  $("#topStats").textContent = M.counts.words + " " + plural(M.counts.words, ["жест", "жеста", "жестов"]) +
    " · " + M.counts.letters + " " + plural(M.counts.letters, ["буква", "буквы", "букв"]);

  var catCounts = {
    all: M.counts.words + M.counts.letters,
    core: M.counts.core,
    greeting: M.counts.greeting,
    letters: M.counts.letters
  };

  function setCat(id) {
    state.cat = id;
    Array.prototype.forEach.call(chipsEl.children, function (el) {
      el.setAttribute("aria-pressed", String(el.dataset.cat === id));
    });
    render();
  }

  CATS.forEach(function (c) {
    var b = document.createElement("button");
    b.className = "chip";
    b.type = "button";
    b.dataset.cat = c.id;
    b.setAttribute("aria-pressed", String(c.id === state.cat));
    b.innerHTML = c.label + ' <span class="n">' + catCounts[c.id] + "</span>";
    b.addEventListener("click", function () { setCat(c.id); });
    chipsEl.appendChild(b);
  });

  $("#emptyAll").addEventListener("click", function () { setCat("all"); });

  /* ---------- рендер ---------- */

  function wordCard(w) {
    var b = document.createElement("button");
    b.type = "button";
    b.className = "card word " + categoryOf(w);
    b.dataset.kind = "word";
    b.dataset.label = w.label;
    b.innerHTML =
      '<span class="card-title">' + w.label + "</span>" +
      '<span class="card-meta"><span>' + w.clips.length + " " +
      plural(w.clips.length, ["клип", "клипа", "клипов"]) + " · " +
      w.videos.length + " " + plural(w.videos.length, ["видео", "видео", "видео"]) +
      '</span><span class="play" aria-hidden="true">▶</span></span>';
    return b;
  }

  function letterCard(l) {
    var b = document.createElement("button");
    b.type = "button";
    b.className = "card letter";
    b.dataset.kind = "letter";
    b.dataset.label = l.label;
    b.innerHTML =
      '<span class="glyph">' + l.label + "</span>" +
      '<span class="card-name">' + l.name + "</span>" +
      '<span class="card-n">' + l.clips.length + " " +
      plural(l.clips.length, ["запись", "записи", "записей"]) + "</span>";
    return b;
  }

  function section(title, note, items, letterMode) {
    var sec = document.createElement("section");
    sec.className = "section";
    if (!items.length) return null;
    var head = document.createElement("div");
    head.className = "section-head";
    head.innerHTML = "<h2>" + title + "</h2><span>" + note + "</span>";
    var grid = document.createElement("div");
    grid.className = "grid" + (letterMode ? " letters" : "");
    items.forEach(function (it) {
      grid.appendChild(letterMode ? letterCard(it) : wordCard(it));
    });
    sec.appendChild(head);
    sec.appendChild(grid);
    return sec;
  }

  function render() {
    var q = norm(state.q);
    var words = M.words.filter(function (w) { return matches(w.label, q); });
    var letters = M.letters.filter(function (l) {
      return matches(l.label, q) || matches(l.name, q);
    });

    content.innerHTML = "";
    var total = 0;

    if (state.cat === "all" || state.cat === "core") {
      var core = words.filter(function (w) { return categoryOf(w) === "core"; });
      var s1 = section("Основные жесты", core.length + " " +
        plural(core.length, ["слово", "слова", "слов"]), core, false);
      if (s1) { content.appendChild(s1); total += core.length; }
    }
    if (state.cat === "all" || state.cat === "greeting") {
      var greet = words.filter(function (w) { return categoryOf(w) === "greeting"; });
      var s2 = section("Приветствия", greet.length + " " +
        plural(greet.length, ["слово", "слова", "слов"]), greet, false);
      if (s2) { content.appendChild(s2); total += greet.length; }
    }
    if (state.cat === "all" || state.cat === "letters") {
      var s3 = section("Дактиль", letters.length + " " +
        plural(letters.length, ["буква", "буквы", "букв"]), letters, true);
      if (s3) { content.appendChild(s3); total += letters.length; }
    }

    empty.hidden = total > 0;
    $("#emptyAll").hidden = !(total === 0 && q && state.cat !== "all");

    if (q) {
      info.textContent = total
        ? "Найдено: " + total + " " + plural(total, ["карточка", "карточки", "карточек"])
        : "Ничего не найдено";
    } else if (state.cat === "letters") {
      info.textContent = "33 буквы дактиля, по 9 исполнителей на каждую";
    } else if (state.cat === "greeting") {
      info.textContent = "4 слова приветствия";
    } else if (state.cat === "core") {
      info.textContent = "20 основных слов";
    } else {
      info.textContent = "Слова и дактиль в одном справочнике";
    }
  }

  /* ---------- панель ---------- */

  function clipCaption(c) {
    return c.user.slice(0, 8) + "…" + (c.frames ? " · " + c.frames + " кадров" : "");
  }

  function openWord(w) {
    sheetTitle.textContent = w.label;
    sheetSub.textContent = (categoryOf(w) === "greeting" ? "Приветствие" : "Основной жест") +
      " · " + w.clips.length + " " + plural(w.clips.length, ["клип", "клипа", "клипов"]) +
      " · " + w.videos.length + " " + plural(w.videos.length, ["видео", "видео", "видео"]);

    var body = document.createElement("div");
    var grid = document.createElement("div");
    grid.className = "videos";
    w.videos.forEach(function (src, i) {
      var fig = document.createElement("figure");
      var v = document.createElement("video");
      v.src = src;
      v.controls = true;
      v.loop = true;
      v.muted = true;
      v.playsInline = true;
      v.preload = i === 0 ? "auto" : "metadata";
      if (i === 0) v.autoplay = true;
      var cap = document.createElement("figcaption");
      var from = i * 4 + 1, to = Math.min(from + 3, w.clips.length);
      cap.innerHTML = "<span>клипы " + from + "–" + to + "</span><span>" + (i + 1) + " / " + w.videos.length + "</span>";
      fig.appendChild(v);
      fig.appendChild(cap);
      grid.appendChild(fig);
    });
    body.appendChild(grid);

    var det = document.createElement("details");
    det.className = "clips";
    var sum = document.createElement("summary");
    sum.textContent = "Все клипы по отдельности (" + w.clips.length + ")";
    det.appendChild(sum);
    var list = document.createElement("div");
    list.className = "clip-grid";
    w.clips.forEach(function (c, i) {
      var a = document.createElement("a");
      a.className = "clip";
      a.href = c.src;
      a.target = "_blank";
      a.rel = "noopener";
      a.innerHTML = "<b>Клип " + (i + 1) + "</b><span>" + c.user.slice(0, 8) + "… · " +
        (c.split === "test" ? "тест" : "обучение") + "</span>";
      list.appendChild(a);
    });
    det.appendChild(list);
    body.appendChild(det);

    sheetBody.innerHTML = "";
    sheetBody.appendChild(body);
    show();
  }

  function openLetter(l) {
    sheetTitle.textContent = l.label;
    sheetSub.textContent = "Буква «" + l.name + "» · " + l.clips.length + " " +
      plural(l.clips.length, ["запись", "записи", "записей"]) + " разных людей";

    var grid = document.createElement("div");
    grid.className = "videos letters-grid";
    l.clips.forEach(function (c) {
      var fig = document.createElement("figure");
      var v = document.createElement("video");
      v.src = c.src;
      v.controls = true;
      v.loop = true;
      v.muted = true;
      v.playsInline = true;
      v.preload = "metadata";
      var cap = document.createElement("figcaption");
      cap.innerHTML = "<span>" + c.user.slice(0, 8) + "…</span><span>" + c.frames + " кадров</span>";
      fig.appendChild(v);
      fig.appendChild(cap);
      grid.appendChild(fig);
    });
    sheetBody.innerHTML = "";
    sheetBody.appendChild(grid);
    show();
  }

  function show() {
    lastFocus = document.activeElement;
    backdrop.hidden = false;
    sheet.setAttribute("aria-hidden", "false");
    requestAnimationFrame(function () {
      backdrop.classList.add("show");
      sheet.classList.add("open");
    });
    document.body.style.overflow = "hidden";
    $("#close").focus();
  }

  function close() {
    sheet.classList.remove("open");
    backdrop.classList.remove("show");
    sheet.setAttribute("aria-hidden", "true");
    document.body.style.overflow = "";
    var vids = sheetBody.querySelectorAll("video");
    Array.prototype.forEach.call(vids, function (v) { v.pause(); });
    setTimeout(function () {
      backdrop.hidden = true;
      sheetBody.innerHTML = "";
    }, 260);
    if (lastFocus && lastFocus.focus) lastFocus.focus();
    setHash(null);
  }

  function setHash(kind, label) {
    try {
      if (kind) {
        history.replaceState(null, "", "#/" + kind + "/" + encodeURIComponent(label));
      } else if (location.hash) {
        history.replaceState(null, "", location.pathname + location.search);
      }
    } catch (e) { /* file:// без history — не критично */ }
  }

  function openFromHash() {
    var m = /^#\/(word|letter)\/(.+)$/.exec(location.hash);
    if (!m) return false;
    var label = decodeURIComponent(m[2]);
    if (m[1] === "word") {
      var w = M.words.filter(function (x) { return x.label === label; })[0];
      if (w) { openWord(w); return true; }
    } else {
      var l = M.letters.filter(function (x) { return x.label === label; })[0];
      if (l) { openLetter(l); return true; }
    }
    return false;
  }

  /* ---------- события ---------- */

  content.addEventListener("click", function (e) {
    var card = e.target.closest(".card");
    if (!card) return;
    var label = card.dataset.label;
    if (card.dataset.kind === "word") {
      var w = M.words.filter(function (x) { return x.label === label; })[0];
      if (w) { openWord(w); setHash("word", label); }
    } else {
      var l = M.letters.filter(function (x) { return x.label === label; })[0];
      if (l) { openLetter(l); setHash("letter", label); }
    }
  });

  $("#close").addEventListener("click", close);
  backdrop.addEventListener("click", close);

  document.addEventListener("keydown", function (e) {
    if (e.key === "Escape" && sheet.classList.contains("open")) {
      close();
      return;
    }
    if (e.key === "/" && document.activeElement !== search) {
      e.preventDefault();
      search.focus();
      search.select();
    }
  });

  var t;
  search.addEventListener("input", function () {
    clearTimeout(t);
    t = setTimeout(function () {
      state.q = search.value;
      render();
    }, 70);
  });

  window.addEventListener("hashchange", function () {
    if (!location.hash || location.hash === "#/") {
      if (sheet.classList.contains("open")) close();
      return;
    }
    openFromHash();
  });

  render();
  openFromHash();
})();
