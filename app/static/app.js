const $ = id => document.getElementById(id);
const CONTOUR = 0.6;      // İşaretlenen bölge: haritanın en yüksek %40'lık değer aralığı
const ZOOM = 1.7;
const NAMES = {PNEUMONIA: "Pnömoni", NORMAL: "Normal"};

const state = {models: [], model: null, films: [], current: null, mode: "mark", alpha: 0.62, tilt: {x: .95, y: -.25}, invert: false, lens: {x: .5, y: .45}};

const pct = p => p < .001 ? "<%0,1" : p > .999 ? ">%99,9" : "%" + (p * 100).toFixed(1).replace(".", ",");
const selected = () => state.current?.results[state.model];

/* ---------- Renk ---------- */
const STOPS = [[0, 40, 70, 255], [.5, 255, 107, 51], [1, 255, 230, 128]];
const LUT = Array.from({length: 256}, (_, i) => {
  const v = i / 255, k = Math.max(1, STOPS.findIndex(s => s[0] >= v));
  const a = STOPS[k - 1], b = STOPS[k], t = (v - a[0]) / (b[0] - a[0]);
  return [1, 2, 3].map(c => Math.round(a[c] + (b[c] - a[c]) * t));
});

function camGrid(result, cls) {
  return Uint8Array.from(atob(result.cams[cls]), c => c.charCodeAt(0));
}

function heatCanvas(film, result) {
  const id = result.model + film.cls;
  if (film.heat[id]) return film.heat[id];
  const n = result.grid, grid = camGrid(result, film.cls), c = document.createElement("canvas");
  c.width = c.height = n;
  const ctx = c.getContext("2d"), img = ctx.createImageData(n, n);
  grid.forEach((v, i) => img.data.set([...LUT[v], Math.min(255, v * 1.5)], i * 4));
  ctx.putImageData(img, 0, 0);
  return film.heat[id] = c;
}

/* ---------- Kontur (marching squares) ---------- */
const smooth = (loop, k = 3) => loop.map((_, i) => [0, 1].map(c => {
  let sum = 0;
  for (let j = -k; j <= k; j++) sum += loop[(i + j + loop.length) % loop.length][c];
  return sum / (2 * k + 1);
}));

function contours(result, cls) {
  const n = result.grid, src = camGrid(result, cls), m = n + 2, level = Math.floor(CONTOUR * 255) + .5;   // Yarım değer: eşitlik oluşmaz

  const at = (x, y) => x < 1 || y < 1 || x > n || y > n ? 0 : src[(y - 1) * n + x - 1];
  const next = new Map(), key = p => p.map(v => v.toFixed(3)).join();
  const mix = (a, b) => (level - a) / (b - a);
  for (let y = 0; y < m - 1; y++) for (let x = 0; x < m - 1; x++) {
    const a = at(x, y), b = at(x + 1, y), c = at(x + 1, y + 1), d = at(x, y + 1);
    const code = (a >= level) * 8 + (b >= level) * 4 + (c >= level) * 2 + (d >= level) * 1;
    const T = () => [x + mix(a, b), y], R = () => [x + 1, y + mix(b, c)], B = () => [x + mix(d, c), y + 1], L = () => [x, y + mix(a, d)];
    const seg = {1: [[L, B]], 2: [[B, R]], 3: [[L, R]], 4: [[R, T]], 5: [[L, T], [R, B]], 6: [[B, T]], 7: [[L, T]], 8: [[T, L]], 9: [[T, B]], 10: [[T, R], [B, L]], 11: [[T, R]], 12: [[R, L]], 13: [[R, B]], 14: [[B, L]]}[code];
    seg?.forEach(([p, q]) => { const s = p(), e = q(); next.set(key(s), [s, e]); });
  }
  const loops = [];
  while (next.size) {
    let [k, s] = next.entries().next().value; const loop = [];
    while (s) { next.delete(k); loop.push(s[0]); k = key(s[1]); s = next.get(k); }
    if (loop.length > 14) loops.push(smooth(loop).map(([x, y]) => [Math.min(1, Math.max(0, (x - .5) / n)), Math.min(1, Math.max(0, (y - .5) / n))]));
  }
  return loops;
}

/* ---------- Sahne ---------- */
function layout() {
  const film = state.current; if (!film) return;
  const box = $("stage"), narrow = matchMedia("(max-width:980px)").matches;
  const h = narrow ? innerHeight * .52 : box.clientHeight;
  const k = Math.min(box.clientWidth / film.img.naturalWidth, h / film.img.naturalHeight);
  $("film").style.width = Math.round(film.img.naturalWidth * k) + "px";
  $("film").style.height = Math.round(film.img.naturalHeight * k) + "px";
  draw(); marks(false); thumb();
}

/* Parçacıklar yerine oturunca ve sonuç gelince net röntgen görünür */
function veil() {
  const film = state.current, P = Particles; if (!film) return;
  const relief = state.mode === "relief" && !!selected(), landed = !P.ok || P.s.morph > .985;
  const sharp = landed && !relief && (!!selected() || !!film.error);
  if ($("film").classList.contains("veiled") === sharp) { $("film").classList.toggle("veiled", !sharp); if (sharp) marks(); }
  P.goal.morph = 1; P.goal.alpha = sharp ? 0 : 1; P.goal.scan = selected() || film.error ? 0 : 1;
  P.goal.lift = relief ? 1 : 0; P.goal.rx = relief ? state.tilt.x : 0; P.goal.ry = relief ? state.tilt.y : 0;
}

function loop(now) {
  let rect = [0, 0, 1, 1];
  if (state.current) { const b = $("film").getBoundingClientRect(); rect = [b.left + b.width / 2, b.top + b.height / 2, b.width, b.height]; veil(); }
  const narrow = innerWidth <= 980;
  const lung = narrow ? [innerWidth / 2, innerHeight * .36 - scrollY, Math.min(innerWidth * .36, innerHeight * .2)] : [innerWidth * .735, innerHeight * .54, Math.min(innerWidth * .2, innerHeight * .32)];
  Particles.frame(now, rect, lung, state.invert);
  requestAnimationFrame(loop);
}

function thumb() {
  const on = document.querySelector("[name=mode]:checked").nextElementSibling, box = $("thumb").parentElement;
  if (!on.offsetWidth) return;
  $("thumb").style.width = on.offsetWidth + "px";
  $("thumb").style.transform = `translateX(${on.getBoundingClientRect().left - box.getBoundingClientRect().left}px)`;
}

function heatTexture() { const r = selected(); if (r) Particles.heat(camGrid(r, state.current.cls), r.grid); }

function prep(canvas) {
  const r = devicePixelRatio || 1, w = $("film").clientWidth, h = $("film").clientHeight;
  canvas.width = w * r; canvas.height = h * r;
  const ctx = canvas.getContext("2d"); ctx.scale(r, r); ctx.imageSmoothingQuality = "high";
  return [ctx, w, h];
}

function paint(ctx, w, h, heat) {
  const film = state.current, result = selected();
  ctx.filter = film.rejected ? "none" : state.invert ? "invert(1) grayscale(1)" : "grayscale(1)";
  ctx.drawImage(film.img, 0, 0, w, h);
  ctx.filter = "none";
  if (heat && result) { ctx.globalAlpha = heat; ctx.drawImage(heatCanvas(film, result), 0, 0, w, h); ctx.globalAlpha = 1; }
}

function draw() {
  if (!state.current) return;
  const [ctx, w, h] = prep($("base"));
  paint(ctx, w, h, state.mode === "heat" ? state.alpha : 0);
  const lensOn = state.mode === "lens" && !!selected();
  $("film").classList.toggle("lensing", lensOn); $("film").classList.toggle("turning", state.mode === "relief");
  $("lens").hidden = !lensOn;
  if (lensOn) lens();
}

function lens() {
  const [ctx, w, h] = prep($("lens")), r = Math.min(w, h) * .24, x = state.lens.x * w, y = state.lens.y * h;
  ctx.save();
  ctx.beginPath(); ctx.arc(x, y, r, 0, 7); ctx.clip();
  ctx.fillStyle = "#020d33"; ctx.fillRect(0, 0, w, h);
  ctx.translate(x, y); ctx.scale(ZOOM, ZOOM); ctx.translate(-x, -y);
  paint(ctx, w, h, .72);
  ctx.restore();
  ctx.beginPath(); ctx.arc(x, y, r, 0, 7); ctx.lineWidth = 3; ctx.strokeStyle = "#fff"; ctx.stroke();
}

function marks(animate = true) {
  const g = $("marks"), result = selected(); g.replaceChildren(); g.classList.toggle("still", !animate);
  if (state.mode !== "mark" || !result) return;
  const w = $("film").clientWidth, h = $("film").clientHeight;
  g.setAttribute("viewBox", `0 0 ${w} ${h}`);
  for (const loop of contours(result, state.current.cls)) {
    const p = document.createElementNS("http://www.w3.org/2000/svg", "path");
    p.setAttribute("d", "M" + loop.map(([x, y]) => `${(x * w).toFixed(1)} ${(y * h).toFixed(1)}`).join("L") + "Z");
    p.setAttribute("pathLength", "1"); g.append(p);
  }
  const big = contours(result, state.current.cls).sort((a, b) => b.length - a.length)[0];
  if (!big) return;
  const xs = big.map(q => q[0]), ys = big.map(q => q[1]), tag = document.createElementNS("http://www.w3.org/2000/svg", "g");
  const tw = 212, below = Math.max(...ys) * h + 44 < h;
  const tx = Math.min(w - tw - 8, Math.max(8, (Math.min(...xs) + Math.max(...xs)) / 2 * w - tw / 2));
  const ty = below ? Math.max(...ys) * h + 10 : Math.max(8, Math.min(...ys) * h - 42);
  tag.innerHTML = `<rect x="${tx}" y="${ty}" width="${tw}" height="32" rx="16"/><text x="${tx + tw / 2}" y="${ty + 21}">En çok buraya baktı</text>`;
  g.append(tag);
}

/* ---------- Okuma sütunu ---------- */
function show(part) { for (const id of ["busy", "fail", "result"]) $(id).hidden = id !== part; }

function hint() {
  const film = state.current, r = selected();
  if (!film || !r) { $("hint").textContent = ""; $("legend").hidden = true; return; }
  const cls = NAMES[film.cls].toLocaleLowerCase("tr"), empty = !camGrid(r, film.cls).some(v => v > 0);
  $("legend").hidden = empty || !["lens", "heat", "relief"].includes(state.mode);
  $("hint").textContent = empty ? `Bu modelde "${cls}" sınıfı için harita boş çıktı.` : {
    mark: `Model "${cls}" kararını en çok çizginin içindeki yere bakarak verdi. Bu, orada hastalık olduğu anlamına gelmez.`,
    lens: "Fareyi röntgenin üzerinde gezdirin; altındaki ısı haritası görünür.",
    heat: `Renkler, "${cls}" kararını hangi yerlerin etkilediğini gösterir.`,
    relief: "Çevirmek için sürükleyin. Tepeler, modelin en çok baktığı yerlerdir; akciğerin gerçek şekli değildir.",
    plain: "Röntgenin işaretsiz görünümü."}[state.mode];
}

function render() {
  const film = state.current;
  document.body.dataset.view = film ? "film" : "empty";
  $("empty").hidden = !!film; $("viewer").hidden = $("reading").hidden = !film; $("tools").hidden = !selected();
  if (!film) return;
  strip();
  if (film.error) {
    $("failTitle").textContent = film.rejected ? "Bu, göğüs röntgenine benzemiyor" : "Görüntü okunamadı";
    $("failText").textContent = film.rejected ? "Bu yüzden okunmadı. Modeller yalnızca önden çekilmiş göğüs röntgenlerini tanır; yan dönmüş, ters ya da negatif röntgenler de kabul edilmez." : film.error;
    $("rejectActions").hidden = !film.rejected;
    show("fail"); hint(); return;
  }
  const r = selected();
  if (!r) { show("busy"); hint(); return; }
  show("result");

  const meta = state.models.find(m => m.key === r.model), pos = r.label === "PNEUMONIA";
  const word = film.name + r.model;
  if ($("verdict").dataset.word !== word) {
    $("verdict").dataset.word = word; $("verdict").setAttribute("aria-label", NAMES[r.label]);
    $("verdict").replaceChildren(...[...NAMES[r.label]].map((c, i) => { const e = document.createElement("span"); e.textContent = c; e.style.setProperty("--i", i); e.ariaHidden = "true"; return e; }));
  }
  $("verdict").className = "verdict " + (pos ? "pos" : "neg");
  $("lead").textContent = `${meta.title} modeli bu röntgene ${pct(r.p)} pnömoni olasılığı verdi. %${Math.round(r.threshold * 100)} sınırının ${pos ? "üstünde olduğu için sonuç pnömoni" : "altında kaldığı için sonuç normal"}.`;

  const notes = [];
  if (!r.suitable) notes.push("Bu görüntü göğüs röntgenine benzemiyor, sonuç anlamsız olabilir.");
  if (Math.abs(r.p - r.threshold) < .1) notes.push("Olasılık sınıra çok yakın, sonuç kesin değil.");
  $("warn").textContent = notes.join(" "); $("warn").hidden = !notes.length;

  const done = state.models.map(m => film.results[m.key]).filter(Boolean), n = done.filter(x => x.label === "PNEUMONIA").length;
  $("agree").textContent = done.length < state.models.length ? "Diğer modeller de okuyor" :
    done.length === 1 ? "Tek model okudu" :
    n === done.length ? `${n} modelin hepsi pnömoni dedi` : n === 0 ? `${done.length} modelin hepsi normal dedi` :
    `Modeller anlaşamadı: ${n} pnömoni, ${done.length - n} normal`;
  $("agreeNote").textContent = "Birine tıklayın, nereye baktığını görün.";
  $("agreeNote").hidden = state.models.length < 2;

  $("rows").replaceChildren(...state.models.map(m => {
    const x = film.results[m.key], b = document.createElement("button");
    b.setAttribute("aria-pressed", m.key === state.model); b.disabled = !x; b.dataset.key = m.key;
    b.innerHTML = `<div><span></span><output>${x ? `${pct(x.p)} pnömoni` : "Okuyor"}</output></div><div class="scale">${x ? `<b></b><i></i>${m.key === state.model ? `<small>sınır %${Math.round(x.threshold * 100)}</small>` : ""}` : ""}</div>`;
    b.querySelector("span").textContent = m.title;
    if (x) {
      const s = b.querySelector(".scale").style;
      s.setProperty("--p", x.p * 100 + "%"); s.setProperty("--t", x.threshold * 100 + "%");
      s.setProperty("--c", x.label === "PNEUMONIA" ? "var(--pos)" : "var(--neg)");
      b.style.setProperty("--tone", x.label === "PNEUMONIA" ? "var(--pos)" : "var(--neg)");
      b.setAttribute("aria-label", `${m.title}: ${NAMES[x.label]}, olasılık ${pct(x.p)}, eşik ${pct(x.threshold)}`);
    }
    b.onclick = () => { state.model = m.key; if (film.auto) film.cls = selected().label; refresh(); $("rows").querySelector(`[data-key=${m.key}]`).focus({preventScroll: true}); };
    return b;
  }));
  document.querySelectorAll("[name=cls]").forEach(i => i.checked = i.value === film.cls);
  $("limits").textContent = `Çubuktaki beyaz çizgi sınırdır: geçerse pnömoni, geçmezse normal. ${meta.title} her zaman doğru bilmez: testte ${meta.test_normal} sağlıklı röntgenin ${meta.test_fp} tanesine yanlışlıkla pnömoni dedi.`;
  hint();
}

function strip() {
  $("strip").hidden = state.films.length < 2;
  $("strip").replaceChildren(...state.films.map(f => {
    const b = document.createElement("button"), i = new Image(), s = document.createElement("i"), r = f.results[state.model];
    i.src = f.url; i.alt = f.name; if (r) s.style.setProperty("--c", r.label === "PNEUMONIA" ? "var(--pos)" : "var(--neg)");
    b.title = b.ariaLabel = `${f.name}: ${f.rejected ? "göğüs röntgeni değil" : f.error ? "okunamadı" : r ? NAMES[r.label] : "bekliyor"}`;
    b.setAttribute("aria-current", f === state.current); b.append(i, s); b.onclick = () => open(f);
    return b;
  }));
}

function refresh() { render(); heatTexture(); draw(); marks(); thumb(); }

/* ---------- Akış ---------- */
let queue = Promise.resolve();

async function analyze(film) {
  const order = [state.model, ...state.models.map(m => m.key).filter(k => k !== state.model)];
  for (const key of order) {
    try {
      const res = await fetch("api/analiz/" + key + (film.force ? "?zorla=true" : ""), {method: "POST", body: film.file});
      const data = await res.json();
      if (!res.ok) { film.rejected = !!data.rejected; throw new Error(data.detail); }
      film.results[key] = data;
      if (!film.cls) film.cls = data.label;
    } catch (e) {
      film.error = e instanceof TypeError ? "Sunucuya ulaşılamıyor. Terminalde uvicorn'un çalıştığını kontrol edin." : e.message;
    }
    if (film === state.current) { key === state.model || film.error ? refresh() : render(); } else strip();
    if (film.error) return;
  }
}

function open(film) {
  if (state.current !== film) {
    const first = !state.current;
    $("film").classList.add("veiled"); state.current = film;
    Particles.image(film.img); Particles.s.alpha = 1; Particles.s.lift = 0; Particles.s.rx = Particles.s.ry = 0;
    if (!first) Particles.s.morph = Math.min(Particles.s.morph, .5);
  }
  render(); layout(); heatTexture();
}

async function add(files) {
  let first = true;
  for (const file of files) {
    const film = {file, name: file.name, url: URL.createObjectURL(file), img: new Image(), results: {}, heat: {}, cls: null, auto: true};
    film.img.src = film.url;
    try { await film.img.decode(); } catch {
      if (!state.current) $("note").textContent = `${file.name} açılamadı. JPEG veya PNG bir görüntü seçin.`;
      else $("hint").textContent = `${file.name} açılamadı. JPEG veya PNG bir görüntü seçin.`;
      continue;
    }
    state.films.push(film);
    if (first) { open(film); first = false; } else strip();
    queue = queue.then(() => analyze(film));
  }
}

function save() {
  const film = state.current, r = selected(), W = 1200, H = Math.round(W * film.img.naturalHeight / film.img.naturalWidth), c = document.createElement("canvas");
  c.width = W; c.height = H + 120;
  const ctx = c.getContext("2d");
  ctx.fillStyle = "#031659"; ctx.fillRect(0, 0, W, H + 120);
  paint(ctx, W, H, ["heat", "lens", "relief"].includes(state.mode) ? state.alpha : 0);
  if (state.mode === "mark") { ctx.strokeStyle = "#ffb84d"; ctx.lineWidth = 5; ctx.lineJoin = "round";
    for (const loop of contours(r, film.cls)) { ctx.beginPath(); loop.forEach(([x, y]) => ctx.lineTo(x * W, y * H)); ctx.closePath(); ctx.stroke(); } }
  ctx.fillStyle = "#fff"; ctx.font = "600 34px Display, sans-serif";
  ctx.fillText(`${NAMES[r.label]}, pnömoni olasılığı ${pct(r.p)} (${state.models.find(m => m.key === r.model).title})`, 28, H + 52);
  ctx.font = "400 22px Text, sans-serif";
  ctx.fillText(`Nefes AI. Araştırma amaçlıdır, tıbbi tanı değildir. Harita sınıfı: ${NAMES[film.cls]}`, 28, H + 92);
  const a = document.createElement("a"); a.download = film.name.replace(/\.\w+$/, "") + "_nefes.png"; a.href = c.toDataURL("image/png"); a.click();
}

/* ---------- Olaylar ---------- */
$("pick").onclick = $("add").onclick = () => $("file").click();
$("file").onchange = e => { add([...e.target.files]); e.target.value = ""; };
$("demo").onclick = async () => {
  $("demo").disabled = true;
  try {
    add(await Promise.all([1, 2, 3, 4].map(async i => {
      const res = await fetch(`ornekler/ornek-${i}.jpg`);
      if (!res.ok) throw new Error();
      return new File([await res.blob()], `ornek-${i}.jpg`, {type: "image/jpeg"});
    })));
  } catch { $("note").textContent = "Örnekler açılamadı. Sunucunun çalıştığını kontrol edin."; }
  $("demo").disabled = false;
};
$("other").onclick = () => $("file").click();
$("force").onclick = () => {
  const film = state.current;
  film.error = null; film.rejected = false; film.force = true;
  refresh(); queue = queue.then(() => analyze(film));
};
$("save").onclick = save;
document.querySelectorAll("[name=mode]").forEach(i => i.onchange = () => { state.mode = i.value; thumb(); draw(); marks(); hint(); });
document.querySelectorAll("[name=cls]").forEach(i => i.onchange = () => { state.current.cls = i.value; state.current.auto = false; heatTexture(); draw(); marks(); hint(); });
$("invert").onchange = e => { state.invert = e.target.checked; draw(); };
const clamp = (v, a, b) => Math.min(b, Math.max(a, v));
let grab = null;
function move(e) {
  if (!selected()) return;
  if (state.mode === "relief" && grab) { state.tilt = {x: clamp(grab.x - (e.clientY - grab.py) * .006, -.2, 1.35), y: grab.y + (e.clientX - grab.px) * .006}; return; }
  if (state.mode !== "lens") return;
  const b = $("film").getBoundingClientRect(); state.lens = {x: clamp((e.clientX - b.left) / b.width, 0, 1), y: clamp((e.clientY - b.top) / b.height, 0, 1)}; lens();
}
$("film").addEventListener("pointerdown", e => { grab = {...state.tilt, px: e.clientX, py: e.clientY}; $("film").setPointerCapture(e.pointerId); move(e); });
$("film").addEventListener("pointermove", move);
for (const n of ["pointerup", "pointercancel"]) $("film").addEventListener(n, () => grab = null);
$("film").onkeydown = e => {
  const d = {ArrowLeft: [-1, 0], ArrowRight: [1, 0], ArrowUp: [0, -1], ArrowDown: [0, 1]}[e.key];
  if (!d || !selected() || !["lens", "relief"].includes(state.mode)) return;
  e.preventDefault();
  if (state.mode === "relief") { state.tilt = {x: clamp(state.tilt.x - d[1] * .1, -.2, 1.35), y: state.tilt.y + d[0] * .12}; return; }
  state.lens = {x: clamp(state.lens.x + d[0] * .03, 0, 1), y: clamp(state.lens.y + d[1] * .03, 0, 1)}; lens();
};
addEventListener("dragover", e => { e.preventDefault(); document.body.classList.add("over"); });
addEventListener("dragleave", e => { if (!e.relatedTarget) document.body.classList.remove("over"); });
addEventListener("drop", e => { e.preventDefault(); document.body.classList.remove("over"); if (state.models.length) add([...e.dataTransfer.files]); });
new ResizeObserver(layout).observe($("stage"));

fetch("api/modeller").then(r => r.json()).then(d => {
  state.models = d.models; state.model = d.default;
  if (!d.models.length) { $("pick").disabled = $("demo").disabled = true; $("note").textContent = "checkpoints klasöründe model dosyası yok. Üç .pth dosyasını oraya koyup sayfayı yenileyin."; }
});
document.fonts.ready.then(thumb);
requestAnimationFrame(loop);
