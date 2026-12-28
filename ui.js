// Segmented controls with one thumb that slides from choice to choice (28 Dec, the author: "滑动过去的感觉 … 变小然后放大 … 很苹果").
// The thumb is a second, inked copy of the whole row, cut out in the shape of a pill: letters change colour exactly where its
// edge passes them. Its four edges are springs; the one in front is quicker, so the pill stretches on its way, gets lower the
// faster it goes, and grows back with a small bounce when it arrives. It can be held and dragged; letting go chooses the nearest.
// Pictures (kind 'ring') have a ring instead of a pill, which slides in the same way.
const LEAD = 23, TRAIL = 17, HELD = 40, GROW = 20, STEP = 1 / 240;        // spring rates (rad/s): 23 arrives in about a quarter of a second
// always on, as the author asked for it (the browser pane of the desktop app reports 'prefers-reduced-motion' although Windows' animations are on)
const moving = new Set(); let last = 0;
function run(now) {
  const dt = Math.max(0, Math.min(0.05, (now - last) / 1000)); last = now;
  for (const s of moving) if (!s.step(dt)) moving.delete(s);
  if (moving.size) requestAnimationFrame(run);
}
function wake(s) {
  if (!moving.size) { last = performance.now(); requestAnimationFrame(run); }
  moving.add(s);
}
const el = (tag, cls) => { const e = document.createElement(tag); if (cls) e.className = cls; return e; };

class Segment {
  constructor(host, kind) {
    this.host = host; this.kind = kind; this.x = [0, 0, 0, 0]; this.v = [0, 0, 0, 0]; this.goal = [0, 0, 0, 0]; this.s = this.vs = 0; this.down = 0; this.fresh = true;
    new ResizeObserver(() => { if (host.offsetWidth !== this.w || host.offsetHeight !== this.h) this.place(true); }).observe(host);
    if (kind === 'pill') this.drag();
  }
  build(items) {
    const make = (it) => { const b = el('button'); b.textContent = it.label; b.title = it.title || ''; b.disabled = !!it.disabled; return b; };
    this.items = items; this.host.innerHTML = ''; this.fresh = true;
    this.btns = items.map((it) => {
      const b = make(it);
      if (it.picture) { b.textContent = ''; b.style.backgroundImage = `url(${it.picture})`; b.appendChild(el('span')).textContent = it.label; }
      b.onclick = (e) => { if (this.kind === 'ring' || e.detail === 0) this.choose(it.id); };     // a pointer on a pill: see drag()
      return this.host.appendChild(b);
    });
    this.thumb = this.host.appendChild(el('div', this.kind === 'ring' ? 'ringthumb' : 'thumb')); this.thumb.inert = true; this.thumb.setAttribute('aria-hidden', 'true');
    if (this.kind === 'pill') this.thumb.append(...items.map((it) => { const b = make(it); b.title = ''; return b; }));
  }
  set(now) {
    const none = this.now === undefined || this.now === null; this.now = now;
    this.btns.forEach((b, i) => { const on = this.items[i].id === now; b.classList.toggle('on', on); b.setAttribute('aria-pressed', on); });
    this.place(this.fresh || none);
  }
  // the thumb goes to the chosen button; jump: at once (new content, a new size, or shown again)
  place(jump) {
    const i = this.items.findIndex((it) => it.id === this.now), h = this.host; this.w = h.offsetWidth; this.h = h.offsetHeight;
    this.thumb.style.opacity = i < 0 ? 0 : 1; if (i < 0 || !this.w) { this.fresh = !this.w || this.fresh; return; }
    if (this.held) return;
    this.goal = this.rect(this.btns[i]); if (jump) this.snap(); else if (this.goal.some((g, k) => Math.abs(g - this.x[k]) > 0.05)) wake(this);
  }
  rect(b) { return [b.offsetLeft, b.offsetLeft + b.offsetWidth, b.offsetTop, b.offsetTop + b.offsetHeight]; }
  snap() { this.x = this.goal.slice(); this.v.fill(0); this.s = this.vs = 0; this.fresh = false; moving.delete(this); this.paint(); }
  step(dt) {
    const n = Math.max(1, Math.round(dt / STEP)), h = dt / n, { x, v, goal: g } = this;
    for (let i = 0; i < n; i++) {
      const way = [g[0] + g[1] - x[0] - x[1], g[2] + g[3] - x[2] - x[3]];
      for (let k = 0; k < 4; k++) {
        const w = this.held === 'drag' ? HELD : (k & 1) === (way[k >> 1] > 0 ? 1 : 0) ? LEAD : TRAIL;
        v[k] += (w * w * (g[k] - x[k]) - 2 * (this.held === 'drag' ? 1 : 0.86) * w * v[k]) * h; x[k] += v[k] * h;
      }
      const speed = Math.hypot(v[0] + v[1], v[2] + v[3]) / 2, low = 0.36 * speed / (speed + 300) + 0.14 * this.down;
      this.vs += (GROW * GROW * (low - this.s) - 2 * 0.3 * GROW * this.vs) * h; this.s += this.vs * h;
    }
    const done = !this.held && x.every((a, k) => Math.abs(g[k] - a) < 0.05 && Math.abs(v[k]) < 1) && Math.abs(this.s) < 2e-3 && Math.abs(this.vs) < 0.02;
    if (done) { this.snap(); return false; }
    this.paint(); return true;
  }
  paint() {
    const [l, r, t, b] = this.x, d = this.s * (b - t) / 2, p = (v) => `${v.toFixed(2)}px`, s = this.thumb.style;
    if (this.kind === 'ring') { s.transform = `translate(${p(l + d)}, ${p(t + d)})`; s.width = p(r - l - 2 * d); s.height = p(b - t - 2 * d); return; }
    s.clipPath = `inset(${p(t + d)} ${p(this.host.clientWidth - r + d)} ${p(this.host.clientHeight - b + d)} ${p(l + d)} round 999px)`;
  }
  choose(id) {
    this.set(id); this.pick(id);
    if (this.now !== id) this.place(false);                       // the page chose otherwise: back
  }
  // the button at or nearest to the pointer (rows count first)
  near(e) {
    const q = this.host.getBoundingClientRect(), px = e.clientX - q.left - this.host.clientLeft, py = e.clientY - q.top - this.host.clientTop; let best = null, far = 1e9;
    this.btns.forEach((b, i) => {
      if (b.disabled) return; const [l, r, t, u] = this.rect(b), f = Math.max(l - px, px - r, 0) + 4 * Math.max(t - py, py - u, 0);
      if (f < far) { far = f; best = i; }
    });
    return { i: best, px };
  }
  drag() {
    const h = this.host; let from = 0, off = 0;
    const end = (e, keep) => {
      if (!this.held) return; this.held = null; this.down = 0; h.classList.remove('held');
      if (keep) { const { i } = this.near(e), id = this.items[i].id; if (id !== this.now || this.again) { this.choose(id); wake(this); return; } }
      this.place(false); wake(this);
    };
    h.addEventListener('pointerdown', (e) => {
      if (e.button || !e.isPrimary) return; const { i, px } = this.near(e); if (i === null) return;
      h.setPointerCapture(e.pointerId); const g = this.rect(this.btns[i]), on = this.items[i].id === this.now;
      this.held = 'press'; this.down = 1; from = e.clientX; off = on ? px - (g[0] + g[1]) / 2 : 0; h.classList.add('held');
      if (this.now === null || this.now === undefined) { this.goal = g; this.snap(); this.thumb.style.opacity = 1; } else this.goal = g;
      wake(this);
    });
    h.addEventListener('pointermove', (e) => {
      if (!this.held || (this.held === 'press' && Math.abs(e.clientX - from) < 4)) return; this.held = 'drag';
      const { i, px } = this.near(e), g = this.rect(this.btns[i]), row = this.btns.map((b) => this.rect(b)).filter((r) => Math.abs(r[2] - g[2]) < 2).map((r) => (r[0] + r[1]) / 2);
      const c = Math.max(Math.min(...row), Math.min(Math.max(...row), px - off)), w = (g[1] - g[0]) / 2;
      this.goal = [c - w, c + w, g[2], g[3]];
    });
    h.addEventListener('pointerup', (e) => end(e, true));
    h.addEventListener('pointercancel', (e) => end(e, false));
  }
}

// items: [{ id, label, title, disabled, picture }]; now: the chosen id, or null; pick(id): called when the person chooses
// again: choosing the current one counts too (a motion starts anew)
export function segment(host, items, now, pick, { kind = 'pill', again = false } = {}) {
  if (!host) return;
  const s = host._seg ||= new Segment(host, kind), key = JSON.stringify(items);
  s.pick = pick; s.again = again; if (s.key !== key) { s.key = key; s.build(items); }
  s.set(now);
}
