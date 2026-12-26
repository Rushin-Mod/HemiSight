// HemiSight demo: shows one saved result. Nothing is analyzed here.
const $ = id => document.getElementById(id);

// ---- page parts that need no scan ----
if (window.HEMISIGHT_DOWNLOAD) { $('dl').href = window.HEMISIGHT_DOWNLOAD; $('dl').hidden = false; $('soon').hidden = true; }
for (const b of document.querySelectorAll('.pages button')) b.onclick = () => {
  const im = b.firstElementChild; $('zoom-img').src = im.src; $('zoom-img').alt = im.alt; $('zoom').showModal(); $('zoom').scrollTop = 0;
};
$('zoom-close').onclick = () => $('zoom').close();
$('zoom').onclick = e => { if (e.target === $('zoom')) $('zoom').close(); };

const VIEWS = [
  { name: 'Axial', axis: 0, sides: 'RLAP' },
  { name: 'Coronal', axis: 1, sides: 'RLSI' },
  { name: 'Sagittal', axis: 2, sides: 'APSI' },
];
$('slices').innerHTML = VIEWS.map((v, i) => `<figure><figcaption>${v.name}<output id="n${i}"></output></figcaption>
  <div class="pic"><canvas id="v${i}" role="img" aria-label="${v.name} slice"></canvas>${[...v.sides].map(s => `<i>${s}</i>`).join('')}</div>
  <input type="range" id="s${i}" min="0" value="0" aria-label="${v.name} slice"></figure>`).join('');

// ---- load ----
const get = async (u, kind) => { const r = await fetch(u); if (!r.ok) throw Error(u + ' ' + r.status); return r[kind](); };
const picture = async u => createImageBitmap(await get(u, 'blob'));

// The volumes are stored as one picture holding every axial slice side by side.
function unpack(img, [nz, ny, nx], cols) {
  const c = document.createElement('canvas'); c.width = img.width; c.height = img.height;
  const g = c.getContext('2d', { willReadFrequently: true }); g.drawImage(img, 0, 0);
  const px = g.getImageData(0, 0, c.width, c.height).data, out = new Uint8Array(nz * ny * nx);
  let k = 0;
  for (let z = 0; z < nz; z++) for (let y = 0; y < ny; y++) {
    let p = (((z / cols | 0) * ny + y) * c.width + (z % cols) * nx) * 4;
    for (let x = 0; x < nx; x++, p += 4) out[k++] = px[p];
  }
  c.width = 0; return out;
}

async function start() {
  const [info, si, mi] = await Promise.all([get('data/case.json', 'json'), picture('data/scan.jpg'), picture('data/mask.png')]);
  const D = info.dims, [nz, ny, nx] = D, sp = info.spacing;
  const vol = unpack(si, D, info.cols), lab = unpack(mi, D, info.cols);
  const pos = [...info.center], show = { tumor: true, outline: true, core: true, cross: true };
  results(info.report);

  // ---- slices. Rows and columns run the way a radiologist expects: patient's right on the left. ----
  const Z = nx * ny, SCALE = 3;
  const plan = [
    { w: nx, h: ny, col: 2, row: 1, mm: [sp[2], sp[1]], at: (u, v) => pos[0] * Z + (ny - 1 - v) * nx + nx - 1 - u },
    { w: nx, h: nz, col: 2, row: 0, mm: [sp[2], sp[0]], at: (u, v) => (nz - 1 - v) * Z + pos[1] * nx + nx - 1 - u },
    { w: ny, h: nz, col: 1, row: 0, mm: [sp[1], sp[0]], at: (u, v) => (nz - 1 - v) * Z + (ny - 1 - u) * nx + pos[2] },
  ];
  for (const [i, p] of plan.entries()) {
    p.cv = $('v' + i); p.cv.width = p.w * SCALE; p.cv.height = Math.round(p.h * SCALE * p.mm[1] / p.mm[0]);
    p.g = p.cv.getContext('2d', { willReadFrequently: true });
    p.small = Object.assign(document.createElement('canvas'), { width: p.w, height: p.h }); p.sg = p.small.getContext('2d');
    p.big = Object.assign(document.createElement('canvas'), { width: p.cv.width, height: p.cv.height }); p.bg = p.big.getContext('2d', { willReadFrequently: true });
    const s = $('s' + i); s.max = D[i] - 1; s.oninput = () => { pos[i] = +s.value; draw(); };
    const pick = e => {
      const r = p.cv.getBoundingClientRect(), k = Math.min(r.width / p.cv.width, r.height / p.cv.height);
      const u = ((e.clientX - r.left - (r.width - p.cv.width * k) / 2) / (p.cv.width * k)) * p.w;
      const v = ((e.clientY - r.top - (r.height - p.cv.height * k) / 2) / (p.cv.height * k)) * p.h;
      const lim = (a, n) => Math.max(0, Math.min(n - 1, Math.floor(a)));
      pos[p.col] = D[p.col] - 1 - lim(u, p.w); pos[p.row] = D[p.row] - 1 - lim(v, p.h); draw();
    };
    p.cv.onpointerdown = e => { if (e.pointerType === 'mouse') p.cv.setPointerCapture(e.pointerId); pick(e); };
    p.cv.onpointermove = e => { if (e.buttons && e.pointerType === 'mouse') pick(e); };
  }
  function slice(p) {
    const { w, h, g, sg, bg, cv } = p, a = sg.createImageData(w, h), m = sg.createImageData(w, h);
    for (let v = 0, k = 0; v < h; v++) for (let u = 0; u < w; u++, k += 4) {
      const q = p.at(u, v);
      a.data[k] = a.data[k + 1] = a.data[k + 2] = vol[q]; a.data[k + 3] = 255;
      m.data[k] = lab[q] > 60 ? 255 : 0; m.data[k + 1] = lab[q] > 190 ? 255 : 0; m.data[k + 3] = 255;
    }
    g.imageSmoothingQuality = 'high';
    sg.putImageData(a, 0, 0); g.drawImage(p.small, 0, 0, cv.width, cv.height);
    sg.putImageData(m, 0, 0); bg.drawImage(p.small, 0, 0, cv.width, cv.height);
    // colour the enlarged mask so its edge stays smooth
    const base = g.getImageData(0, 0, cv.width, cv.height), o = base.data, t = bg.getImageData(0, 0, cv.width, cv.height).data;
    const mix = (k, r, gr, b, f) => { o[k] += (r - o[k]) * f; o[k + 1] += (gr - o[k + 1]) * f; o[k + 2] += (b - o[k + 2]) * f; };
    const W = cv.width * 4;
    for (let k = W; k < o.length - W; k += 4) {
      if (t[k] < 100) continue;
      const inside = t[k] > 127;
      if (inside && show.core && t[k + 1] > 127) mix(k, 255, 175, 40, .46);
      else if (inside && show.tumor) mix(k, 255, 80, 55, .5);
      if (show.outline && inside && (t[k - 4] < 128 || t[k + 4] < 128 || t[k - W] < 128 || t[k + W] < 128)) mix(k, 255, 228, 92, 1);
    }
    g.putImageData(base, 0, 0);
    if (show.cross) {
      const x = (D[p.col] - .5 - pos[p.col]) / p.w * cv.width, y = (D[p.row] - .5 - pos[p.row]) / p.h * cv.height;
      g.strokeStyle = '#6cc5e8'; g.lineWidth = 1.5; g.setLineDash([7, 6]);
      g.beginPath(); g.moveTo(x, 0); g.lineTo(x, cv.height); g.moveTo(0, y); g.lineTo(cv.width, y); g.stroke(); g.setLineDash([]);
    }
  }
  let three = null, queued = false;
  function draw() {
    if (queued) return; queued = true;
    requestAnimationFrame(() => {
      queued = false;
      plan.forEach((p, i) => { slice(p); $('s' + i).value = pos[i]; $('n' + i).textContent = `${pos[i] + info.origin[i] + 1} of ${info.full[i]}`; });
      three?.update();
    });
  }
  for (const k of Object.keys(show)) $('t-' + k).onclick = e => { show[k] = !show[k]; e.currentTarget.setAttribute('aria-pressed', show[k]); draw(); };
  $('find').onclick = () => { info.center.forEach((c, i) => pos[i] = c); three?.home(); draw(); };
  draw();
  try { three = await brain3d(info, vol, pos, show); $('msg').textContent = ''; draw(); }
  catch (e) { console.error(e); $('msg').textContent = 'The 3D view needs WebGL, which this browser has turned off. The slices still work.'; }
}

// ---- 3D: the brain is cut at the axial slice, with a faint shell above the cut ----
async function brain3d(info, vol, pos, show) {
  const [T, bin] = await Promise.all([import('./three.module.min.js'), get('data/mesh.bin', 'arrayBuffer')]);
  const cv = $('c3d'), [nz, ny, nx] = info.dims, sp = info.spacing;
  const gl = new T.WebGLRenderer({ canvas: cv, antialias: true, alpha: true });
  gl.setPixelRatio(Math.min(devicePixelRatio, 2)); gl.localClippingEnabled = true;
  const scene = new T.Scene(), cam = new T.PerspectiveCamera(30, 1, 10, 2000), cut = new T.Plane(new T.Vector3(0, -1, 0), 0);
  scene.add(new T.HemisphereLight(0xfff4e0, 0x2a2620, 1.5));
  const sun = new T.DirectionalLight(0xffffff, 2.4); scene.add(sun);
  // file is x right, y front, z up, in 1/100 mm. three.js wants y up.
  const geo = m => {
    const v = new Int16Array(bin, m.v[0], m.v[1]), p = new Float32Array(v.length);
    for (let i = 0; i < v.length; i += 3) { p[i] = v[i] / 100; p[i + 1] = v[i + 2] / 100; p[i + 2] = -v[i + 1] / 100; }
    const g = new T.BufferGeometry(); g.setAttribute('position', new T.BufferAttribute(p, 3));
    g.setIndex(new T.BufferAttribute(new Uint16Array(bin, m.t[0], m.t[1]), 1)); g.computeVertexNormals(); return g;
  };
  const add = (g, o) => { const m = new T.Mesh(g, new T.MeshStandardMaterial({ roughness: .62, ...o })); scene.add(m); return m; };
  const bg = geo(info.mesh.brain);
  add(bg, { color: 0xb8ad9c, clippingPlanes: [cut], side: T.DoubleSide });
  const shell = add(bg, { color: 0xf5dfb0, transparent: true, opacity: .07, depthWrite: false }); shell.renderOrder = 3;
  const tumor = add(geo(info.mesh.tumor), { color: 0xff5f45, roughness: .4 });
  const core = add(geo(info.mesh.core), { color: 0xffc94f, roughness: .4 });
  // cut face
  const tex = new T.DataTexture(new Uint8Array(nx * ny * 4), nx, ny); tex.magFilter = tex.minFilter = T.LinearFilter; tex.colorSpace = T.SRGBColorSpace;
  const face = new T.Mesh(new T.PlaneGeometry(nx * sp[2], ny * sp[1]), new T.MeshBasicMaterial({ map: tex, alphaTest: .5, side: T.DoubleSide }));
  face.rotation.x = -Math.PI / 2; scene.add(face);
  const out = new Uint8Array(nx * ny), stack = new Int32Array(nx * ny);
  let last = -1, yaw, tilt;
  function paint(z) {
    if (z === last) return; last = z;
    const o = z * nx * ny, d = tex.image.data; let n = 0;
    out.fill(0);
    const push = q => { if (!out[q] && vol[o + q] < 95) { out[q] = 1; stack[n++] = q; } };   // clear the outside, keep dark inner spaces
    for (let x = 0; x < nx; x++) { push(x); push((ny - 1) * nx + x); }
    for (let y = 0; y < ny; y++) { push(y * nx); push(y * nx + nx - 1); }
    while (n) { const q = stack[--n], x = q % nx, y = q / nx | 0; if (x) push(q - 1); if (x < nx - 1) push(q + 1); if (y) push(q - nx); if (y < ny - 1) push(q + nx); }
    for (let q = 0; q < nx * ny; q++) { d[q * 4] = d[q * 4 + 1] = d[q * 4 + 2] = vol[o + q]; d[q * 4 + 3] = out[q] ? 0 : 255; }
    tex.needsUpdate = true;
  }
  function update() {
    paint(pos[0]);
    const h = (pos[0] - (nz - 1) / 2) * sp[0]; face.position.y = h; cut.constant = h;
    tumor.visible = show.tumor; core.visible = show.core;
    tumor.material.transparent = show.core; tumor.material.opacity = show.core ? .55 : 1; tumor.material.depthWrite = !show.core;
    const w = cv.clientWidth, H = cv.clientHeight; if (!w) return;
    const s = gl.getSize(new T.Vector2()); if (s.x !== w || s.y !== H) gl.setSize(w, H, false);
    cam.aspect = w / H; const dist = 395 * Math.max(1, 1.05 / cam.aspect);
    cam.position.setFromSphericalCoords(dist, tilt, yaw); cam.lookAt(0, -4, 0); cam.updateProjectionMatrix();
    sun.position.copy(cam.position).add(new T.Vector3(-120, 260, 60));
    gl.render(scene, cam);
  }
  const home = () => { yaw = Math.PI + .62; tilt = .82; };
  home();
  let from = null, wait = false;
  const later = () => { if (!wait) { wait = true; requestAnimationFrame(() => { wait = false; update(); }); } };
  const turn = (a, b) => { yaw -= a; tilt = Math.max(.08, Math.min(3, tilt - b)); later(); };
  cv.onpointerdown = e => { from = [e.clientX, e.clientY]; cv.setPointerCapture(e.pointerId); };
  cv.onpointermove = e => { if (from) { turn((e.clientX - from[0]) * .008, (e.clientY - from[1]) * .008); from = [e.clientX, e.clientY]; } };
  cv.onpointerup = cv.onpointercancel = () => { from = null; };
  cv.onkeydown = e => { const k = { ArrowLeft: [-.12, 0], ArrowRight: [.12, 0], ArrowUp: [0, -.12], ArrowDown: [0, .12] }[e.key]; if (k) { e.preventDefault(); turn(...k); } };
  new ResizeObserver(later).observe(cv);
  return { update, home };
}

function results(r) {
  const m = r.metrics, cap = s => s[0].toUpperCase() + s.slice(1), n = (v, d) => v.toFixed(d);
  const lobes = Object.entries(r.lobe_overlap_fraction).filter(([, v]) => v >= .01).sort((a, b) => b[1] - a[1]);
  $('results').innerHTML = `<h3>Tumor found</h3><p class="small">${r.detected_hemisphere} hemisphere</p>
  <p class="big">${n(r.observed_volume_ml, 2)} <small>mL</small></p><p class="small">${n(m.pct_brain, 2)}% of the brain</p>
  <dl><div><dt>Longest diameter</dt><dd>${n(m.max_diameter_mm, 1)} mm</dd></div><div><dt>Surface</dt><dd>${n(m.surface_cm2, 1)} cm²</dd></div>
  <div><dt>Extent</dt><dd>${m.extent_mm.map(v => n(v, 0)).join(' × ')} mm</dd></div><div><dt>Sphericity</dt><dd>${n(m.sphericity, 2)}</dd></div>
  <div><dt>Inner core</dt><dd>${n(m.core_pct, 0)}%</dd></div><div><dt>Confidence</dt><dd>${Math.round(m.confidence * 100)} / 100</dd></div></dl>
  <h3>Where it sits</h3><div class="rows">${lobes.map(([k, v]) => `<div>${cap(k)}<span><b class="${v < .15 ? 'low' : ''}" style="width:${v * 100}%"></b></span><em>${n(v * 100, 0)}%</em></div>`).join('')}</div>
  <p class="small">Regions overlap, so shares can pass 100%. Confidence is a rule of thumb, not a probability.</p>`;
}

start().catch(e => { console.error(e); $('msg').textContent = 'The sample scan did not load. Reload the page to try again.'; });
