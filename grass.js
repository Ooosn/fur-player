// Real grass around the dog (28 Dec): every blade is a bent, tapering strip that stands at a fixed place in the world.
//  - Compute: five square grids around the camera, each with cells 1.6 times as wide as the one before, so a blade is about as wide on
//    the screen everywhere. Within a grid ever fewer and wider blades stand, down to the density at which the next one takes over,
//    so no ring shows. Cells in the picture become blades: place, height, lean, width, colour, the dog's shadow, how far a
//    paw presses them down. Farther than 11 m it is the photograph's own grass.
//  - Draw: 9 vertices per blade, four samples per pixel, over the body's depth; the result is laid over the picture and its
//    depth is kept, so that the fur of the paws disappears between the blades.
//  - Light: the photograph's colour at that spot, times the light on the blade against that on the open lawn (sky from its side,
//    sun on it and through it, dark towards the root).
import { BODY, FRAME_STRUCT } from './shaders.js?v=48';
import { RECC_WORDS, SPLAT2 } from './shaders_infra.js?v=48';
import { GROUND, LIGHT_STRUCT } from './shaders_light.js?v=49';

const REACH = 2.1, CELL = 0.0055, LODS = 5, GROW = 1.6, PRESS = 40, MAX = 400000, SAMPLES = 4;
const AGES = [0, 0.08, 0.2, 0.4, 0.7, 1.1];                                    // s: how long ago a paw stood there
const HEAD = /* wgsl */`
struct Grass { lod: array<vec4<f32>, ${LODS}>,       // cell (m), radius (m), first cell x, y
  press: array<vec4<f32>, ${PRESS}>,                 // x, y, radius (m), how much
  misc: vec4<f32> };                                 // height (m), time (s), cells per side, width
struct Blade { p: vec2<f32>, h: f32, w: f32, dir: vec2<f32>, lean: f32, turn: f32, base: vec3<f32>, sun: f32, hue: f32, sky: f32, far: f32, spare: f32 };
`;
const CULL = FRAME_STRUCT + LIGHT_STRUCT + HEAD + /* wgsl */`
@group(0) @binding(0) var<uniform> F: Frame;
@group(0) @binding(1) var<uniform> G: Grass;
@group(0) @binding(2) var<storage, read_write> blades: array<Blade>;
@group(0) @binding(3) var<storage, read_write> draw: array<atomic<u32>>;
@group(0) @binding(10) var<uniform> L: Light;
@group(0) @binding(13) var lightmap: texture_2d<f32>;
@group(0) @binding(14) var smooth_: sampler;
@group(0) @binding(16) var picture: texture_2d<f32>;
@group(0) @binding(17) var round_: sampler;
` + GROUND + /* wgsl */`
fn pcg(a: vec4<u32>) -> vec4<f32> {
  var v = a * 1664525u + 1013904223u;
  v.x += v.y * v.w; v.y += v.z * v.x; v.z += v.x * v.y; v.w += v.y * v.z; v ^= v >> vec4<u32>(16u);
  v.x += v.y * v.w; v.y += v.z * v.x; v.z += v.x * v.y; v.w += v.y * v.z;
  return vec4<f32>(v >> vec4<u32>(8u)) / 16777216.0;
}
@compute @workgroup_size(8, 8)
fn main(@builtin(global_invocation_id) id: vec3<u32>) {
  let g = G.lod[id.z]; let q = vec2<i32>(id.xy) + vec2<i32>(g.zw); let gz = F.shadow.z;
  var p = (vec2<f32>(q) + 0.5) * g.x;
  let from_ = g.y / ${GROW}; let near = select(from_, 0.0, id.z == 0u);
  let t = distance(vec3<f32>(p, gz), F.cam.xyz);
  if (t > g.y || t < 0.8 * near || f32(max(id.x, id.y)) >= G.misc.z) { return; }
  let e = (F.view * vec4<f32>(p, gz + 0.02, 1.0)).xyz;
  if (e.z < 0.05) { return; }
  let s = F.intr.xy * e.xy / e.z + F.intr.zw; let rim = 0.09 * F.intr.x / e.z;
  if (s.x < F.region.x - rim || s.x > F.region.y + rim || s.y < -rim || s.y > F.vp.y + rim) { return; }
  let a = pcg(vec4<u32>(bitcast<u32>(q.x), bitcast<u32>(q.y), id.z, 7u)); let b = pcg(vec4<u32>(bitcast<u32>(q.x), bitcast<u32>(q.y), id.z, 91u));
  p += (a.xy - 0.5) * 0.95 * g.x;
  var b0: Blade;
  let keep = min(from_ * from_ / (t * t), 1.0) * (1.0 - smoothstep(0.8 * g.y, g.y, t)) * select(smoothstep(0.8 * near, near, t), 1.0, id.z == 0u);
  let part = clamp((1.1 * keep - b.x) / 0.1, 0.0, 1.0); if (part <= 0.0) { return; }
  let tuft = noise(p / 0.07) + 0.6 * noise(p / 0.21 + 31.0); let patch_ = noise(p / 0.55 + 77.0);
  b0.p = p; b0.far = near_(t);
  b0.h = G.misc.x * (0.62 + 0.62 * a.z) * (1.0 + 0.45 * tuft + 0.25 * patch_) * sqrt(part) * (0.35 + 0.65 * b0.far);
  // tufts lean together, every blade a little its own way
  let ang = 6.2832 * (a.w + 0.8 * noise(p / 0.09 + 13.0)) ; var dir = vec2<f32>(cos(ang), sin(ang)) * (0.30 + 0.55 * fract(7.0 * b.x + 3.0 * b.w));
  let wind = sin(1.7 * G.misc.y + 2.1 * p.x + 1.3 * p.y + 1.5 * noise(p / 0.8)) + 0.5 * sin(3.1 * G.misc.y + 5.0 * p.y + 6.28 * b.y);
  dir += vec2<f32>(0.05, 0.03) * wind;
  var down = 0.0;
  for (var i = 0u; i < ${PRESS}u; i++) {
    let d = G.press[i]; let v = p - d.xy; let r = length(v);
    if (d.w > 0.0 && r < d.z) { let k = d.w * smoothstep(1.0, 0.55, r / d.z); down = max(down, k); dir += 0.9 * k * v / max(r, 1e-3); }
  }
  b0.h *= 1.0 - 0.80 * down;
  if (b0.h < 0.002) { return; }
  let m = length(dir); b0.dir = dir / max(m, 1e-4); b0.lean = min(m, 0.93); b0.turn = 1.3 * (b.z - 0.5);
  b0.w = 0.0019 * G.misc.w * max(t / 1.3, 1.0) * (0.7 + 0.6 * b.w); b0.w = max(b0.w, 1.05 * t / F.intr.x);
  let at = vec3<f32>(p, gz); let shade = ground_light(at, 14); b0.sun = shade.x; b0.sky = shade.y * (1.0 - 0.35 * down);
  b0.base = lin3(textureSampleLevel(picture, round_, mapuv(normalize(at - F.cam.xyz)), 0.0).rgb);
  b0.hue = a.w + 0.35 * patch_; b0.spare = b.y;
  let n = atomicAdd(&draw[1], 1u);
  if (n < ${MAX}u) { blades[n] = b0; }
}
`;
const CLAMP = /* wgsl */`
@group(0) @binding(0) var<storage, read_write> draw: array<u32>;
@compute @workgroup_size(1) fn main() { draw[1] = min(draw[1], ${MAX}u); }
`;
const DRAW = FRAME_STRUCT + LIGHT_STRUCT + HEAD + /* wgsl */`
@group(0) @binding(0) var<uniform> F: Frame;
@group(0) @binding(2) var<storage, read> blades: array<Blade>;
@group(0) @binding(10) var<uniform> L: Light;
struct V { @builtin(position) pos: vec4<f32>, @location(0) n: vec3<f32>, @location(1) at: vec2<f32>, @location(2) p: vec3<f32>, @location(3) @interpolate(flat) i: u32, @location(4) side: vec3<f32> };
@vertex
fn vs(@builtin(vertex_index) vi: u32, @builtin(instance_index) i: u32) -> V {
  let b = blades[i]; let u = f32(vi >> 1u) / 4.0; let s = select(f32(vi & 1u) * 2.0 - 1.0, 0.0, vi == 8u);
  let root = vec3<f32>(b.p, F.shadow.z - 0.006); let top = vec3<f32>(b.dir * b.lean, sqrt(1.0 - b.lean * b.lean)) * b.h; let mid = vec3<f32>(b.dir * b.lean * 0.18 * b.h, 0.66 * b.h);
  let c = 2.0 * u * (1.0 - u) * mid + u * u * top; let along = normalize(2.0 * (1.0 - u) * mid + 2.0 * u * (top - mid));
  let co = cos(b.turn); let si = sin(b.turn); let side = vec3<f32>(-b.dir.y * co - b.dir.x * si, b.dir.x * co - b.dir.y * si, 0.0);
  let w = 0.5 * b.w * (0.72 + 0.9 * u) * sqrt(max(1.0 - u * u, 0.0));
  let p = root + c + side * s * w; let t = (F.view * vec4<f32>(p, 1.0)).xyz; let n = F.sortz.z; let f = F.sortz.w;
  var o: V;
  o.pos = vec4<f32>((2.0 * F.intr.x * F.vp.z) * t.x + (2.0 * F.intr.z * F.vp.z - 1.0) * t.z, -(2.0 * F.intr.y * F.vp.w) * t.y - (2.0 * F.intr.w * F.vp.w - 1.0) * t.z, f / (f - n) * (t.z - n), t.z);
  o.n = cross(side, along); o.side = side; o.at = vec2<f32>(u, s); o.p = p; o.i = i;
  return o;
}
@fragment
fn fs(v: V) -> @location(0) vec4<f32> {
  let b = blades[v.i]; let see = normalize(F.cam.xyz - v.p);
  var n = normalize(v.n + 0.55 * v.at.y * v.side); if (dot(n, see) < 0.0) { n = -n; }                          // a blade is folded along its middle
  let up = vec3<f32>(0.0, 0.0, 1.0); let m = normalize(n + 0.45 * up); let l = L.dir.xyz; let deep = mix(0.20, 1.0, smoothstep(0.0, 0.85, v.at.x));
  let on = max(dot(m, l), 0.0); let through = max(dot(-n, l), 0.0) * 0.55 * v.at.x;
  let sky = around(m) * deep * b.sky; let sun = L.key.rgb * b.sun * deep;
  let open = around(up) + L.key.rgb * max(l.z, 0.15);                                                          // light on the open lawn, already in the photograph
  let half = normalize(see + l); let shine = pow(max(dot(n, half), 0.0), 28.0) * 0.30 * v.at.x + 0.05 * pow(1.0 - max(dot(n, see), 0.0), 4.0) * v.at.x;
  // from blue-green to yellow-green; a few dry ones; tips a little lighter, a pale rib in the middle
  var tint = mix(vec3<f32>(0.74, 0.88, 0.86), vec3<f32>(1.22, 1.06, 0.84), clamp(b.hue, 0.0, 1.0));
  tint = select(tint, vec3<f32>(1.75, 1.32, 1.05), b.spare > 0.97) * (0.88 + 0.30 * v.at.x) * (1.0 + 0.12 * (1.0 - smoothstep(0.0, 0.25, abs(v.at.y))));
  let lit = (sky + sun * on + sun * through * vec3<f32>(1.15, 1.20, 0.55)) / open;
  var c = b.base * tint * lit * 1.38 + sun * shine * 0.10;
  c = mix(b.base * (0.7 * b.sun * L.key.w + b.sky * (1.0 - L.key.w) + 0.3 * L.key.w), c, 0.25 + 0.75 * b.far);
  return vec4<f32>(shown(c), 1.0);
}
`;
// over the picture; keeps the depth of the grass alone (not the body's), against which the fur is drawn
const LAY = /* wgsl */`
@group(0) @binding(0) var col: texture_multisampled_2d<f32>;
@group(0) @binding(1) var deep: texture_depth_multisampled_2d;
@vertex fn vs(@builtin(vertex_index) i: u32) -> @builtin(position) vec4<f32> { return vec4<f32>(f32(i & 1u) * 4.0 - 1.0, f32(i >> 1u) * 4.0 - 1.0, 0.0, 1.0); }
struct O { @location(0) c: vec4<f32>, @builtin(frag_depth) z: f32 };
@fragment fn fs(@builtin(position) at: vec4<f32>) -> O {
  let q = vec2<i32>(at.xy); var c = vec4<f32>(0.0); var z = 1.0;
  for (var i = 0; i < ${SAMPLES}; i++) { let s = textureLoad(col, q, i); c += s / ${SAMPLES}.0; if (s.a > 0.5) { z = min(z, textureLoad(deep, q, i)); } }
  if (c.a < 0.1) { discard; }
  var o: O; o.c = c; o.z = select(1.0, z, c.a > 0.49); return o;
}
`;
// the fur, hidden by the blades before it
const SPLAT = (() => { const a = '1.0 - p.y * F.vp.w * 2.0, 0.0, 1.0);'; if (!SPLAT2.includes(a)) throw new Error('grass: splat position');
  return SPLAT2.replace(a, `1.0 - p.y * F.vp.w * 2.0, clamp(F.sortz.w / (F.sortz.w - F.sortz.z) * (1.0 - F.sortz.z / max(bitcast<f32>(recc[${RECC_WORDS}u * g + 2u]) - 0.004, 1e-3)), 0.0, 1.0), 1.0);`); })();

export class Grass {
  constructor(rnd) {
    const d = this.d = rnd.device, B = GPUBufferUsage; this.r = rnd;
    this.u = d.createBuffer({ size: 16 * (LODS + PRESS + 1), usage: B.UNIFORM | B.COPY_DST });
    this.blades = d.createBuffer({ size: 64 * MAX, usage: B.STORAGE }); this.draw = d.createBuffer({ size: 16, usage: B.STORAGE | B.INDIRECT | B.COPY_DST | B.COPY_SRC });
    d.queue.writeBuffer(this.draw, 0, new Uint32Array([9, 0, 0, 0]));
    const mod = (code, label) => { const m = d.createShaderModule({ code, label }); m.getCompilationInfo().then((i) => { for (const x of i.messages) if (x.type === 'error') console.error(label, x.lineNum, x.message); }); return m; };
    const cp = (code, label) => d.createComputePipeline({ label, layout: 'auto', compute: { module: mod(code, label), entryPoint: 'main' } }), format = rnd.format, multisample = { count: SAMPLES };
    const deep = (w, c) => ({ format: 'depth24plus', depthWriteEnabled: w, depthCompare: c }), b = mod(BODY, 'grass: body'), g = mod(DRAW, 'grass'), l = mod(LAY, 'grass: lay');
    this.pCull = cp(CULL, 'grass: cull'); this.pClamp = cp(CLAMP, 'grass: clamp');
    this.pBody = d.createRenderPipeline({ label: 'grass: body', layout: 'auto', vertex: { module: b, entryPoint: 'vs' }, fragment: { module: d.createShaderModule({ code: '@fragment fn fs() -> @location(0) vec4<f32> { return vec4<f32>(0.0); }' }), entryPoint: 'fs', targets: [{ format, writeMask: 0 }] }, primitive: { topology: 'triangle-list' }, depthStencil: deep(true, 'less'), multisample });
    this.pDraw = d.createRenderPipeline({ label: 'grass', layout: 'auto', vertex: { module: g, entryPoint: 'vs' }, fragment: { module: g, entryPoint: 'fs', targets: [{ format }] }, primitive: { topology: 'triangle-strip' }, depthStencil: deep(true, 'less'), multisample });
    const over = { srcFactor: 'one', dstFactor: 'one-minus-src-alpha' };
    this.pLay = d.createRenderPipeline({ label: 'grass: lay', layout: 'auto', vertex: { module: l, entryPoint: 'vs' }, fragment: { module: l, entryPoint: 'fs', targets: [{ format, blend: { color: over, alpha: over } }] }, primitive: { topology: 'triangle-list' }, depthStencil: deep(true, 'always') });
    const f = mod(SPLAT, 'grass: fur');
    this.pFur = d.createRenderPipeline({ label: 'grass: fur', layout: 'auto', vertex: { module: f, entryPoint: 'vs' }, fragment: { module: f, entryPoint: 'fs', targets: [{ format, blend: { color: over, alpha: over } }] }, primitive: { topology: 'triangle-strip' }, depthStencil: deep(false, 'less-equal') });
    this.bgClamp = this.bind(this.pClamp, [[0, this.draw]]); this.buf = new Float32Array(4 * (LODS + PRESS + 1));
  }
  bind(p, e) { return this.r.bind(p, e); }
  // after a change of window, clip, map or side of the picture
  groups() {
    const r = this.r, L = r.lt, E = L.envs[L.env];
    this.bgCull = [0, 1].map((i) => this.bind(this.pCull, [[0, r.bFrame[i]], [1, this.u], [2, this.blades], [3, this.draw], [10, L.u], [13, L.map], [14, L.sampler], [16, E.picture], [17, L.round]]));
    this.bgDraw = [0, 1].map((i) => this.bind(this.pDraw, [[0, r.bFrame[i]], [2, this.blades], [10, L.u]]));
    this.bgFur = [0, 1].map((i) => this.bind(this.pFur, [[0, r.bFrame[i]], [1, r.bRecG], [2, r.bRecC], [3, r.bSorted]]));
    this.bgBody = [0, 1].map((i) => this.bind(this.pBody, [[0, r.bFrame[i]], [1, r.clip.bJoints], [2, r.bBodyV], [3, r.bBodyJ], [4, r.bBodyF], [5, r.bBodyRgb]]));
  }
  targets(W, H) {
    if (this.W === W && this.H === H) return;
    this.W = W; this.H = H; for (const t of [this.col4, this.z4, this.front]) if (t) t.destroy();
    const U = GPUTextureUsage, d = this.d, format = this.r.format;
    this.col4 = d.createTexture({ size: [W, H], format, sampleCount: SAMPLES, usage: U.RENDER_ATTACHMENT | U.TEXTURE_BINDING }); this.front = d.createTexture({ size: [W, H], format: 'depth24plus', usage: U.RENDER_ATTACHMENT });
    this.z4 = d.createTexture({ size: [W, H], format: 'depth24plus', sampleCount: SAMPLES, usage: U.RENDER_ATTACHMENT | U.TEXTURE_BINDING }); this.bgLay = this.bind(this.pLay, [[0, this.col4], [1, this.z4]]);
  }
  // what stands or lies on the grass at frame f (paws: also where they stood a moment ago, the blades rise again)
  pressed(f) {
    const r = this.r, c = r.clip, J = r.rig.length, fps = r.man.guides.fps, out = [];
    const at = (fr, j, p) => { const s = r.slotAt(Math.max(0, fr)), o = (s * J + j) * 12, m = c.jm; return [0, 1, 2].map((k) => m[o + 4 * k] * p[0] + m[o + 4 * k + 1] * p[1] + m[o + 4 * k + 2] * p[2] + m[o + 4 * k + 3]); };
    const add = (p, radius, low, high, k) => { const w = k * Math.max(0, Math.min(1, (high - p[2]) / (high - low))); if (w > 0.03 && out.length < PRESS) out.push([p[0], p[1], radius, w]); };
    const h = c.restHead ||= (() => { const a = r.rig[5], b = r.rig[8], n = Math.hypot(b[0] - a[0], b[1] - a[1]); return [(b[0] - a[0]) / n, (b[1] - a[1]) / n]; })();
    for (const j of [19, 24, 32, 36]) for (const s of AGES) add(at(f - s * fps, j, [r.rig[j][0] + 0.015 * h[0], r.rig[j][1] + 0.015 * h[1], 0]), 0.034, r.groundZ + 0.012, r.groundZ + 0.05, Math.exp(-s / 0.45));
    for (const j of [31, 35, 18, 23]) add(at(f, j, r.rig[j]), 0.045, r.groundZ + 0.055, r.groundZ + 0.085, 1);
    for (const [j, w, z] of [[0, 0.14, 0.13], [2, 0.11, 0.10], [3, 0.075, 0.07], [4, 0.075, 0.07]]) add(at(f, j, r.rig[j]), w, r.groundZ + z, r.groundZ + z + 0.05, 1);
    return out;
  }
  encode(enc, i, view, x, w, tall, cam, thin = 1, timing = {}) {
    const r = this.r, b = this.buf.fill(0), W = r.W, H = r.H; this.targets(W, H);
    // thin: 1 = all blades, 2 = cells twice as wide (blades wider too)
    const side = Math.ceil(2 * REACH / (CELL * thin) / 8) * 8;
    for (let l = 0; l < LODS; l++) { const c = CELL * thin * GROW ** l; b.set([c, c * side / 2, Math.round(cam[0] / c) - side / 2, Math.round(cam[1] / c) - side / 2], 4 * l); }
    this.pressed(r.frame).forEach((p, k) => b.set(p, 4 * (LODS + k))); b.set([tall, r.frame / r.man.guides.fps, side, thin], 4 * (LODS + PRESS));
    this.d.queue.writeBuffer(this.u, 0, b); enc.clearBuffer(this.draw, 4, 4);
    const ps = enc.beginComputePass(); ps.setPipeline(this.pCull); ps.setBindGroup(0, this.bgCull[i]); ps.dispatchWorkgroups(side / 8, side / 8, LODS); ps.setPipeline(this.pClamp); ps.setBindGroup(0, this.bgClamp); ps.dispatchWorkgroups(1); ps.end();
    const rp = enc.beginRenderPass({ colorAttachments: [{ view: this.col4.createView(), clearValue: [0, 0, 0, 0], loadOp: 'clear', storeOp: 'store' }],
      depthStencilAttachment: { view: this.z4.createView(), depthClearValue: 1, depthLoadOp: 'clear', depthStoreOp: 'store' } });
    rp.setScissorRect(x, 0, w, H); rp.setPipeline(this.pBody); rp.setBindGroup(0, this.bgBody[i]); rp.draw(r.bodyF.length); rp.setPipeline(this.pDraw); rp.setBindGroup(0, this.bgDraw[i]); rp.drawIndirect(this.draw, 0); rp.end();
    const lp = enc.beginRenderPass({ ...timing, colorAttachments: [{ view, loadOp: 'load', storeOp: 'store' }], depthStencilAttachment: { view: this.front.createView(), depthClearValue: 1, depthLoadOp: 'clear', depthStoreOp: 'store' } });
    lp.setScissorRect(x, 0, w, H); lp.setPipeline(this.pLay); lp.setBindGroup(0, this.bgLay); lp.draw(3); lp.end();
  }
}
