// The meadow around the dog (28 Dec). Everything in it stands at a fixed place in the world and keeps still; only what the dog's body
// touches bends, by as much as it is touched, and rises again.
//  - Contact: the body seen from below gives, for every 7 mm of ground, how high the lowest part of the dog is above it. What is
//    taller than that is bent down to it. A map of the last contact (how low, how long ago) lets it rise again, each plant in its own time.
//  - What grows where: `meadow` (shaders_light.js) gives high and low patches, clover, worn spots, drifts of flowers. Grass: fine and broad
//    blades in tufts that lean outwards, tall tufts, stalks with seed heads, dry blades near the soil. Clover with three leaflets and white
//    heads, daisies, buttercups.
//  - Grass blades: one per 7 mm cell near the camera, then one of every four, of every sixteen ... always the same ones, so that nothing is
//    rearranged when the camera or the quality changes; those left out grow thin first, those left grow a little wider.
//  - Draw: strips, four samples per pixel, over the body's depth; the result is laid over the picture and its depth is kept, so that the
//    fur of the paws disappears in the grass. Farther than 22 m it is the photograph's own meadow.
import { BODY, FRAME_STRUCT } from './shaders.js?v=56';
import { RECC_WORDS, SPLAT2 } from './shaders_infra.js?v=56';
import { GROUND, LIGHT_STRUCT } from './shaders_light.js?v=105';

export const SAMPLES = 4;
const CELL = 0.0068, FULL = 3.4, FAR = 22, LODS = 4, MAX = 400000, MAXL = 160000, VERTS = 11, LEAF = 10;   // one blade per cell up to 0.6 FULL (m), then ever fewer
const PLANTS = [[0.026, 9], [0.075, FAR]];                                         // clover, flowers: one place per cell (m), drawn up to (m)
const TN = 640, REST = 0.25;                                                       // contact map: 640 x 640 cells of 7 mm around the dog; 0.25 m: free
const NU = 2 * LODS + 2 + 4;                                                       // vec4 in the uniform buffer
const HEAD = /* wgsl */`
struct Grass { box: array<vec4<f32>, ${LODS}>,       // for each step: first cell x, y, cells in x, y
  ring: array<vec4<f32>, ${LODS}>,                   // cell (m), from, to (m from the camera), -
  plot: array<vec4<f32>, 2>,                         // clover, flowers: first cell x, y, cells in x, y
  misc: vec4<f32>,                                   // height (m), width of a blade (m), full density up to (m), seconds since the last picture
  at: vec4<f32>,                                     // contact map: first cell x, y now; before
  more: vec4<f32>,                                   // 1: forget earlier contacts, radius of the hand (m; 0: none), -, -
  hand: vec4<f32> };                                 // the hand of the Stroke tool on the ground: now, before
struct Blade { p: vec2<f32>, len: f32, w: f32, dir: vec2<f32>, lean: f32, bow: f32, col: vec3<f32>, sun: f32, turn: f32, sky: f32, far: f32, top: f32, tip: f32, down: f32, a: f32, b: f32 };
struct Leaf { p: vec3<f32>, len: f32, ax: vec3<f32>, w: f32, up: vec3<f32>, kind: f32, col: vec3<f32>, sun: f32, sky: f32, high: f32, far: f32, a: f32 };
fn cellof(q: vec2<i32>) -> u32 { let m = ((q % vec2<i32>(${TN})) + vec2<i32>(${TN})) % vec2<i32>(${TN}); return u32(m.y * ${TN} + m.x); }
`;
// the dog from below: the lowest height (m above the ground) in every cell
const BELOW = BODY.slice(0, BODY.indexOf('struct VOut')).replace('@group(0) @binding(5) var<storage, read> brgb: array<u32>;', '@group(0) @binding(5) var<uniform> G: Grass;')
  .replace('fn unorm16', HEAD + 'fn unorm16') + /* wgsl */`
struct V { @builtin(position) pos: vec4<f32>, @location(0) h: f32 };
@vertex fn vs(@builtin(vertex_index) vi: u32) -> V {
  let p = skinned(bf[vi]); let q = (p.xy / ${CELL} - G.at.xy) / ${TN}.0 * 2.0 - 1.0; var o: V;
  o.h = p.z - F.shadow.z; o.pos = vec4<f32>(q.x, -q.y, (o.h + 0.05) / ${REST + 0.05}, 1.0); return o;
}
@fragment fn fs(v: V) -> @location(0) vec4<f32> { return vec4<f32>(max(v.h, 0.0), 0.0, 0.0, 0.0); }
`;
// the memory of contacts: x how low the grass was pressed, y seconds since, z w which way it was pushed
const TOUCH = FRAME_STRUCT + HEAD + /* wgsl */`
@group(0) @binding(1) var<uniform> G: Grass;
@group(0) @binding(2) var<storage, read_write> mem: array<vec4<f32>>;
@group(0) @binding(3) var low: texture_2d<f32>;
fn at(q: vec2<i32>) -> f32 { return textureLoad(low, clamp(q, vec2<i32>(0), vec2<i32>(${TN - 1})), 0).x; }
@compute @workgroup_size(8, 8) fn main(@builtin(global_invocation_id) id: vec3<u32>) {
  let q = vec2<i32>(id.xy); let w = q + vec2<i32>(G.at.xy); let k = cellof(w); var m = mem[k];
  let old = w - vec2<i32>(G.at.zw);
  if (G.more.x > 0.5 || any(old < vec2<i32>(0)) || any(old >= vec2<i32>(${TN}))) { m = vec4<f32>(${REST}, 9.0, 0.0, 0.0); }
  m.y = min(m.y + G.misc.w, 9.0);
  let now = mix(m.x, 0.10, smoothstep(0.2, 2.4, m.y));
  let h = min(at(q), min(min(at(q + vec2<i32>(1, 0)), at(q - vec2<i32>(1, 0))), min(at(q + vec2<i32>(0, 1)), at(q - vec2<i32>(0, 1))))) - 0.004;      // the fur is a little thicker than the skin
  if (h < ${REST - 0.02}) {
    if (h <= now) {
      var g = vec2<f32>(0.0);                                       // away from what presses: towards where the dog is higher
      for (var i = 0; i < 8; i++) { let a = f32(i) * 0.7854; let d = vec2<f32>(cos(a), sin(a)); g += d * (min(at(q + vec2<i32>(round(d * 4.0))), 0.12) + 0.5 * min(at(q + vec2<i32>(round(d * 8.0))), 0.12)); }
      let n = length(g); let d = select(m.zw, g / max(n, 1e-5), n > 0.02);
      m = vec4<f32>(max(h, 0.0), 0.0, d);
    }
  }
  if (G.more.y > 0.0) {                                             // the hand brushes the grass aside, all along its way since the last picture
    let c = (vec2<f32>(w) + 0.5) * ${CELL}; let way = G.hand.xy - G.hand.zw; let s = clamp(dot(c - G.hand.zw, way) / max(dot(way, way), 1e-8), 0.0, 1.0);
    let v = (c - G.hand.zw - s * way) / G.more.y; let r = length(v); let z = 0.02 + 0.13 * r * r;
    if (r < 1.0 && z <= min(now, m.x + 0.02)) { let d = v + 2.0 * way / max(length(way), 0.004) * smoothstep(0.0, 0.004, length(way)) + 0.4 * m.zw; m = vec4<f32>(z, 0.0, d / max(length(d), 1e-4)); }
  }
  mem[k] = m;
}
`;
const GROW = FRAME_STRUCT + LIGHT_STRUCT + HEAD + /* wgsl */`
@group(0) @binding(0) var<uniform> F: Frame;
@group(0) @binding(1) var<uniform> G: Grass;
@group(0) @binding(2) var<storage, read_write> blades: array<Blade>;
@group(0) @binding(3) var<storage, read_write> draw: array<atomic<u32>>;
@group(0) @binding(4) var<storage, read> mem: array<vec4<f32>>;
@group(0) @binding(5) var<storage, read_write> leaves: array<Leaf>;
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
fn dice4(q: vec2<i32>, seed: u32) -> vec4<f32> { return pcg(vec4<u32>(bitcast<u32>(q.x), bitcast<u32>(q.y), seed, 7u)); }
// which of its four cells stands for the cell q of step l
fn child(q: vec2<i32>, l: u32) -> vec2<i32> { let h = u32(dice4(q, 100u + l).x * 4.0); return 2 * q + vec2<i32>(i32(h & 1u), i32(h >> 1u)); }
struct Tuft { v: vec2<f32>, r: f32, d: vec4<f32> };
fn tuft(p: vec2<f32>, size: f32, seed: u32) -> Tuft {              // the nearest tuft: from its middle to p, how far, its four dice
  let i = vec2<i32>(floor(p / size)); var o: Tuft; o.r = 1e9;
  for (var y = -1; y <= 1; y++) { for (var x = -1; x <= 1; x++) {
    let q = i + vec2<i32>(x, y); let d = dice4(q, seed); let v = p - (vec2<f32>(q) + 0.15 + 0.7 * d.xy) * size; let r = length(v);
    if (r < o.r) { o.v = v; o.r = r; o.d = dice4(q, seed + 1u); }
  } }
  return o;
}
struct Big { much: f32, wide: f32, v: vec2<f32> };
fn tall(p: vec2<f32>) -> Big {                                     // tall tufts here and there
  let v = tuft(p, 0.40, 21u); let wide = 0.055 + 0.15 * v.d.y * v.d.y;
  return Big(select(0.0, 1.0 - smoothstep(0.15 * wide, wide, v.r), v.d.x < 0.55) * (0.35 + 1.15 * v.d.z), wide, v.v);
}
// in the picture? (mid: a place on the ground, room: how far (m) what stands there reaches)
fn seen(mid: vec2<f32>, room: f32) -> bool {
  let e = (F.view * vec4<f32>(mid, F.shadow.z + 0.03, 1.0)).xyz; if (e.z < 0.03) { return false; }
  let s = F.intr.xy * e.xy / e.z + F.intr.zw; let rim = room * F.intr.x / e.z;
  return s.x > F.region.x - rim && s.x < F.region.y + rim && s.y > -rim && s.y < F.vp.y + rim;
}
// a stem or blade of length len that leans by .lean towards .dir: pressed down by the dog, or rising again
struct Pose { dir: vec2<f32>, lean: f32, bow: f32, down: f32 };
fn pressed(p: vec2<f32>, len: f32, lean: f32, dir: vec2<f32>, bow: f32, d: f32) -> Pose {
  var o = Pose(dir, lean, bow, 0.0);
  let c = vec2<i32>(floor(p / ${CELL})); let i = c - vec2<i32>(G.at.xy);
  if (all(i >= vec2<i32>(0)) && all(i < vec2<i32>(${TN}))) {
    let z = len * cos(lean); let hit = mem[cellof(c)]; var lim = mix(hit.x, z, smoothstep(0.0, 1.0, hit.y / (1.5 + 2.0 * d)));
    let rim = f32(min(min(i.x, i.y), ${TN - 1} - max(i.x, i.y))); lim = mix(z, lim, clamp(rim / 40.0, 0.0, 1.0));
    if (hit.x < z && lim < z) {
      o.down = 1.0 - lim / z; o.lean = acos(clamp(max(lim, 0.004) / len, 0.0, 1.0)); o.bow = mix(bow, 0.95, o.down);
      o.dir = normalize(mix(dir, hit.zw, 0.85 * smoothstep(0.0, 0.5, o.down) * step(0.5, dot(hit.zw, hit.zw))) + 1e-4);
    }
  }
  return o;
}
// the photograph's green: near the dog its mean, which does not change with the camera; far away what lies behind the blade
fn green(at: vec3<f32>, far: f32) -> vec3<f32> {
  var g = vec3<f32>(0.0); for (var k = 0; k < 8; k++) { g += lin3(textureSampleLevel(picture, round_, vec2<f32>((f32(k) + 0.5) / 8.0, 0.66), 0.0).rgb) / 8.0; }
  let y = dot(g, vec3<f32>(0.25, 0.65, 0.10)); g = mix(g, y * vec3<f32>(0.80, 1.18, 0.36), 0.45);
  return mix(lin3(textureSampleLevel(picture, round_, mapuv(normalize(at - F.cam.xyz)), 0.0).rgb), g, far);
}
fn put(b: Blade) { let n = atomicAdd(&draw[1], 1u); if (n < ${MAX}u) { blades[n] = b; } }
fn leaf(l: Leaf) { let n = atomicAdd(&draw[5], 1u); if (n < ${MAXL}u) { leaves[n] = l; } }
fn across(n: vec3<f32>, a: f32) -> vec3<f32> {                     // a direction square to n, turned by a
  let x = normalize(cross(n, select(vec3<f32>(1.0, 0.0, 0.0), vec3<f32>(0.0, 1.0, 0.0), abs(n.x) > 0.7))); return x * cos(a) + cross(n, x) * sin(a);
}

@compute @workgroup_size(8, 8)
fn grass(@builtin(global_invocation_id) id: vec3<u32>) {
  let l = id.z; let ring = G.ring[l]; let box = G.box[l]; if (f32(id.x) >= box.z || f32(id.y) >= box.w) { return; }
  let cell = vec2<i32>(id.xy) + vec2<i32>(box.xy); let gz = F.shadow.z;
  let mid = (vec2<f32>(cell) + 0.5) * ring.x; let tm = distance(vec3<f32>(mid, gz), F.cam.xyz);
  if (tm > ring.z + ring.x || tm < ring.y - ring.x || !seen(mid, 0.24 + ring.x)) { return; }
  var q = cell; for (var k = l; k > 0u; k--) { q = child(q, k); }
  let a = dice4(q, 1u); let b = dice4(q, 2u); let p = (vec2<f32>(q) + a.xy) * ${CELL};
  let t = distance(vec3<f32>(p, gz), F.cam.xyz); if (t >= ring.z || t < ring.y) { return; }
  let stays = l + 1u < ${LODS}u && all(child(cell >> vec2<u32>(1u), l + 1u) == cell); let px = t / F.intr.x;
  let there = select(1.0 - smoothstep(0.6 * ring.z, ring.z, t), 1.0, stays); if (there < 0.05) { return; }
  let far = near_(t); let g = meadow(p); let c = dice4(q, 3u);
  if (c.x < 0.80 * g.z || c.y < 0.45 * g.y) { return; }                                                       // thin on worn spots, half as many among clover
  let u = tuft(p, 0.085, 11u); let big = tall(p); let much = big.much * (1.0 - g.z);
  let mean = G.misc.x * (0.62 + 0.76 * u.d.x) * (1.0 + 1.15 * g.x) * (1.0 + 2.3 * much) * (1.0 - 0.45 * g.z);
  let stalk = c.z < 0.0014 + 0.012 * much * smoothstep(-0.1, 0.3, noise(p / 0.7 + 200.0)); let dry = !stalk && c.z > 0.92; let broad = !stalk && !dry && c.z > 0.74;
  var o: Blade; o.p = p; o.far = far; o.tip = select(0.0, b.x, c.w > 0.80);
  o.len = mean * (0.55 + 0.70 * a.z * a.z + 0.20 * b.x) * (0.5 + 0.5 * far); o.top = mean * 0.95 * (0.5 + 0.5 * far);
  let ang = 6.2832 * a.w; let sway = 6.2832 * noise(p / 1.7 + 3.0);
  var dir = 0.75 * u.v / 0.06 + much * 0.8 * big.v / big.wide + 0.40 * vec2<f32>(cos(ang), sin(ang)) + 0.22 * vec2<f32>(cos(sway), sin(sway));
  let m = length(dir); dir /= max(m, 1e-4); var lean = clamp(0.62 * m * (0.55 + 0.9 * b.y), 0.08, 1.15); var bow = 0.25; var wide = 0.78 + 0.4 * b.w;
  if (stalk) { o.len = min(mean * (1.7 + 0.8 * a.z), 0.23); lean *= 0.35; wide *= 0.55; bow = 0.1; }
  if (broad) { o.len *= 0.92; wide *= 1.6; lean *= 1.15; }
  if (dry) { o.len = 0.030 + 0.035 * b.x; lean = 1.22 + 0.28 * b.y; bow = 0.85; o.top = 0.05; dir = vec2<f32>(cos(ang), sin(ang)); }
  let s = pressed(p, o.len, lean, dir, bow, b.y); o.dir = s.dir; o.lean = s.lean; o.bow = s.bow; o.down = s.down; o.turn = 1.5 * (b.z - 0.5) * (1.0 - 0.8 * s.down);
  o.w = max(G.misc.y * wide * pow(max(t / G.misc.z, 1.0), 1.2), 1.1 * px) * there; if (o.w < 0.12 * px) { return; }
  let at = vec3<f32>(p, gz); let shade = ground_light(at, 12); let base = green(at, far);
  // tall tufts keep some light from the low grass behind them
  o.sun = shade.x * (1.0 - 0.45 * clamp(tall(p + 0.07 * normalize(L.dir.xy + 1e-4)).much - much, 0.0, 1.0)); o.sky = shade.y;
  let hue = clamp(0.5 + 0.7 * (u.d.y - 0.5) + 0.8 * g.x + 0.35 * much + 0.35 * (b.x - 0.5), 0.0, 1.0); let y = dot(base, vec3<f32>(0.25, 0.65, 0.10));
  o.col = base * mix(vec3<f32>(0.74, 0.90, 0.90), vec3<f32>(1.26, 1.10, 0.76), hue) * (0.86 + 0.28 * c.w);
  if (broad) { o.col = mix(o.col, y * vec3<f32>(0.62, 1.10, 0.46), 0.5); }
  if (stalk) { o.col = y * vec3<f32>(1.15, 1.25, 0.60); } if (dry) { o.col = y * vec3<f32>(1.45, 1.28, 0.76) * (0.55 + 0.6 * b.w); }
  put(o);
  if (stalk && t < 9.0) {                                                                                       // its seed head: small husks up both sides
    let root = vec3<f32>(p, gz); let top = vec3<f32>(o.dir * sin(o.lean), cos(o.lean)) * o.len; let low = o.lean * o.bow; let half_ = vec3<f32>(o.dir * sin(low), cos(low)) * 0.55 * o.len;
    for (var k = 0; k < 18; k++) {
      let e = 1.0 - 0.0135 * f32(k); let c0 = 2.0 * e * (1.0 - e) * half_ + e * e * top; let al = normalize(top - half_ + vec3<f32>(0.0, 0.0, 1e-5));
      let sd = across(al, 2.4 * f32(k) + ang);
      leaf(Leaf(root + c0, 0.0050 + 0.0006 * f32(min(k, 5)), normalize(al + 0.30 * sd), max(0.0017, 0.7 * px), cross(al, sd), 3.0, y * vec3<f32>(1.75, 1.55, 0.88) * (0.75 + 0.4 * b.x), o.sun, o.sky, 1.0, far, 0.0));
    }
  }
}

fn stem(p: vec2<f32>, len: f32, lean: f32, dir: vec2<f32>, w: f32, col: vec3<f32>, light: vec2<f32>, far: f32, d: f32) -> Blade {
  let s = pressed(p, len, lean, dir, 0.3, d);
  return Blade(p, len, w, s.dir, s.lean, s.bow, col, light.x, 0.0, light.y, far, len, 0.0, s.down, 0.0, 0.0);
}
fn tipof(b: Blade) -> vec3<f32> { return vec3<f32>(b.p + b.dir * sin(b.lean) * b.len, F.shadow.z - 0.004 + cos(b.lean) * b.len); }

@compute @workgroup_size(8, 8)
fn clover(@builtin(global_invocation_id) id: vec3<u32>) {
  let box = G.plot[0]; if (f32(id.x) >= box.z || f32(id.y) >= box.w) { return; }
  let q = vec2<i32>(id.xy) + vec2<i32>(box.xy); let size = ${PLANTS[0][0]}; let gz = F.shadow.z; let mid = (vec2<f32>(q) + 0.5) * size;
  if (distance(vec3<f32>(mid, gz), F.cam.xyz) > ${PLANTS[0][1].toFixed(1)} || !seen(mid, 0.12)) { return; }
  let a = dice4(q, 41u); let b = dice4(q, 42u); let p = (vec2<f32>(q) + a.xy) * size; let g = meadow(p); if (a.z > 0.92 * g.y + 0.012) { return; }
  let t = distance(vec3<f32>(p, gz), F.cam.xyz); let far = near_(t); let grown = 1.0 - smoothstep(6.0, ${PLANTS[0][1].toFixed(1)}, t); let px = t / F.intr.x;
  let at = vec3<f32>(p, gz); let light = ground_light(at, 12); let base = green(at, far); let y = dot(base, vec3<f32>(0.25, 0.65, 0.10));
  let ang = 6.2832 * a.w; let head = b.w > 0.965; let len = G.misc.x * (0.62 + 0.55 * b.x) * (1.0 + 0.5 * g.x) * select(1.0, 1.75, head);
  let s = stem(p, len, 0.10 + 0.45 * b.y, vec2<f32>(cos(ang), sin(ang)), max(0.0013, 0.8 * px), y * vec3<f32>(0.85, 1.15, 0.45), light, far, b.y); put(s);
  let top = tipof(s); let al = normalize(vec3<f32>(s.dir * sin(s.lean), cos(s.lean)) + 1e-5);
  if (head) {
    for (var k = 0; k < 16; k++) {                                                                              // a white head: small petals all round
      let h = 1.0 - (f32(k) + 0.5) / 11.0; let f = 2.39996 * f32(k) + ang; let r = sqrt(max(1.0 - h * h, 0.0)); let x = across(al, f); let d = normalize(x * r + al * h);
      leaf(Leaf(top + d * 0.0025, 0.0085, d, max(0.0042, px), normalize(al - d * dot(al, d) + 1e-4), 1.0, mix(vec3<f32>(0.60, 0.42, 0.33), vec3<f32>(0.80, 0.77, 0.72), clamp(h + 0.75, 0.0, 1.0)), light.x, light.y, 1.0, far, 0.0));
    }
    return;
  }
  let big = (0.0105 + 0.0065 * b.z) * grown; if (big < 1.2 * px) { return; }
  let up = normalize(vec3<f32>(0.35 * (dice4(q, 43u).xy - 0.5), 1.0) + 0.35 * al * s.down);
  for (var k = 0; k < 3; k++) {
    let ax = across(up, 2.0944 * f32(k) + ang); let d = normalize(ax + up * (0.10 + 0.25 * b.x) * (1.0 - s.down));
    leaf(Leaf(top, big, d, 0.92 * big, normalize(up - d * dot(up, d)), 0.0, mix(base, y * vec3<f32>(0.55, 1.08, 0.40), 0.65) * (0.85 + 0.35 * a.x), light.x, light.y, clamp(0.55 + 0.5 * b.x, 0.0, 1.0), far, b.w));
  }
}

@compute @workgroup_size(8, 8)
fn flowers(@builtin(global_invocation_id) id: vec3<u32>) {
  let box = G.plot[1]; if (f32(id.x) >= box.z || f32(id.y) >= box.w) { return; }
  let q = vec2<i32>(id.xy) + vec2<i32>(box.xy); let size = ${PLANTS[1][0]}; let gz = F.shadow.z; let mid = (vec2<f32>(q) + 0.5) * size;
  if (distance(vec3<f32>(mid, gz), F.cam.xyz) > ${PLANTS[1][1].toFixed(1)} || !seen(mid, 0.22)) { return; }
  let a = dice4(q, 61u); let b = dice4(q, 62u); let p = (vec2<f32>(q) + a.xy) * size; let g = meadow(p);
  let gold = noise(p / 1.9 + 7.0) + 0.25 * (a.w - 0.5) > 0.06; let many = g.w * (1.0 - g.z); if (a.z > select(0.24, 0.15, gold) * many + 0.010) { return; }
  let t = distance(vec3<f32>(p, gz), F.cam.xyz); let far = near_(t); let px = t / F.intr.x; let fade = 1.0 - smoothstep(12.0, ${FAR}.0, t);
  let at = vec3<f32>(p, gz); let light = ground_light(at, 12); let y = dot(green(at, far), vec3<f32>(0.25, 0.65, 0.10)); let ang = 6.2832 * a.w;
  let len = G.misc.x * select(1.25 + 0.75 * b.x, 1.9 + 1.3 * b.x, gold) * (1.0 + 0.4 * g.x) + 0.012;
  let s = stem(p, len, 0.06 + 0.32 * b.y, vec2<f32>(cos(ang), sin(ang)), max(0.0014, 0.8 * px) * fade, y * vec3<f32>(0.85, 1.12, 0.48), light, far, b.y); put(s);
  let top = tipof(s); let al = normalize(vec3<f32>(s.dir * sin(s.lean), cos(s.lean)) + 1e-5); let d = dice4(q, 63u);
  let up = normalize(vec3<f32>(0.0, 0.0, 0.75) + 0.45 * L.dir.xyz + 0.6 * vec3<f32>(d.xy - 0.5, 0.0) + 1.2 * al * s.down); let r = select(0.0122, 0.0100, gold) * (0.8 + 0.4 * d.z);
  let petal = select(vec3<f32>(0.84, 0.84, 0.82), vec3<f32>(0.88, 0.60, 0.02), gold);
  if (t > 5.0) {                                                                                                // a few pixels: one disc
    let w = 2.0 * max(r, 0.8 * px) * fade; let x = across(up, ang); if (w < 0.5 * px) { return; }
    leaf(Leaf(top - x * 0.5 * w, w, x, w, up, select(5.0, 2.0, gold), petal, light.x, light.y, 1.0, far, 0.0)); return;
  }
  let n = select(17, 5, gold);
  for (var k = 0; k < n; k++) {
    let x = across(up, 6.2832 * (f32(k) + 0.25 * (dice(vec2<i32>(q.x * 31 + k, q.y)) - 0.5)) / f32(n) + ang); let rise = select(0.04 + 0.20 * d.w, 0.35, gold);
    let e = normalize(x + up * rise + up * 0.10 * f32(k % 2)); leaf(Leaf(top + x * 0.0016, r, e, max(select(0.0036, 0.0098, gold) * r / 0.0125, 1.2 * px), normalize(up - e * dot(up, e)), select(1.0, 4.0, gold), petal, light.x, light.y, 1.0, far, 0.0));
  }
  let c = select(0.0078, 0.0052, gold) * r / 0.0125; let x = across(up, ang); leaf(Leaf(top - x * 0.5 * c + up * 0.0014, c, x, c, up, 2.0, select(vec3<f32>(0.72, 0.42, 0.02), vec3<f32>(0.62, 0.48, 0.03), gold), light.x, light.y, 1.0, far, 1.0));
}
`;
const CLAMP = /* wgsl */`
@group(0) @binding(0) var<storage, read_write> draw: array<u32>;
@compute @workgroup_size(1) fn main() { draw[1] = min(draw[1], ${MAX}u); draw[5] = min(draw[5], ${MAXL}u); }
`;
const TOSCREEN = /* wgsl */`
fn onscreen(p: vec3<f32>) -> vec4<f32> {
  let t = (F.view * vec4<f32>(p, 1.0)).xyz; let n = F.sortz.z; let f = F.sortz.w;
  return vec4<f32>((2.0 * F.intr.x * F.vp.z) * t.x + (2.0 * F.intr.z * F.vp.z - 1.0) * t.z, -(2.0 * F.intr.y * F.vp.w) * t.y - (2.0 * F.intr.w * F.vp.w - 1.0) * t.z, f / (f - n) * (t.z - n), t.z);
}
`;
const DRAW = FRAME_STRUCT + LIGHT_STRUCT + HEAD + /* wgsl */`
@group(0) @binding(0) var<uniform> F: Frame;
@group(0) @binding(2) var<storage, read> blades: array<Blade>;
@group(0) @binding(10) var<uniform> L: Light;
` + TOSCREEN + /* wgsl */`
struct V { @builtin(position) pos: vec4<f32>, @location(0) n: vec3<f32>, @location(1) at: vec2<f32>, @location(2) p: vec3<f32>, @location(3) @interpolate(flat) i: u32, @location(4) side: vec3<f32> };
@vertex
fn vs(@builtin(vertex_index) vi: u32, @builtin(instance_index) i: u32) -> V {
  let b = blades[i]; let u = f32(vi >> 1u) / ${((11 - 1) / 2).toFixed(1)}; let s = select(f32(vi & 1u) * 2.0 - 1.0, 0.0, vi == ${11 - 1}u);
  let root = vec3<f32>(b.p, F.shadow.z - 0.004); let low = b.lean * b.bow;
  let top = vec3<f32>(b.dir * sin(b.lean), cos(b.lean)) * b.len; let mid = vec3<f32>(b.dir * sin(low), cos(low)) * 0.55 * b.len;
  let c = 2.0 * u * (1.0 - u) * mid + u * u * top; let along = normalize(2.0 * (1.0 - u) * mid + 2.0 * u * (top - mid) + vec3<f32>(0.0, 0.0, 1e-5));
  let co = cos(b.turn); let si = sin(b.turn); let side = vec3<f32>(-b.dir.y * co - b.dir.x * si, b.dir.x * co - b.dir.y * si, 0.0);
  let w = 0.5 * b.w * (0.8 + 0.7 * u) * sqrt(max(1.0 - u * u * u, 0.0)); var o: V;
  o.p = root + c + side * s * w; o.pos = onscreen(o.p); o.n = cross(side, along); o.side = side; o.at = vec2<f32>(u, s); o.i = i;
  return o;
}
@fragment
fn fs(v: V) -> @location(0) vec4<f32> {
  let b = blades[v.i]; let see = normalize(F.cam.xyz - v.p); let up = vec3<f32>(0.0, 0.0, 1.0); let l = L.dir.xyz;
  var n = normalize(v.n + 0.35 * v.at.y * v.side); if (dot(n, see) < 0.0) { n = -n; }
  let m = normalize(n * (0.25 + 0.40 * b.far) + up);                                                            // mostly the lawn's own surface: soft, no glitter
  let high = clamp((v.p.z - F.shadow.z) / max(b.top, 0.01), 0.0, 1.3); let deep = mix(0.30, 1.0, smoothstep(0.0, 0.90, high + 0.35 * b.down));      // dark between the blades
  let on = max(dot(m, l), 0.0); let through = pow(max(dot(-see, l), 0.0), 2.0) * v.at.x;
  let open = around(up) + L.key.rgb * max(l.z, 0.15);                                                          // light on the open lawn, already in the photograph
  var tint = vec3<f32>(0.90 + 0.26 * v.at.x) * (1.0 - 0.10 * smoothstep(0.35, 0.0, abs(v.at.y)));               // tips lighter, a rib in the middle
  tint = mix(tint, vec3<f32>(1.95, 1.35, 0.95), 0.8 * smoothstep(1.05 - 0.45 * b.tip, 1.1, v.at.x + 0.05) * step(0.01, b.tip));                       // some tips are dry
  let lit = (around(m) * b.sky + L.key.rgb * b.sun * (on + 0.60 * through * vec3<f32>(1.1, 1.15, 0.6))) * deep / open;
  var c = b.col * tint * lit * 1.36;
  c = mix(b.col * (b.sun * L.key.w + b.sky * (1.0 - L.key.w)), c, smoothstep(0.0, 0.9, b.far));
  return vec4<f32>(shown(c), 1.0);
}
`;
// leaflets (0), petals (1, 4), hearts of flowers (2), husks (3), a whole daisy far away (5)
const DRAWLEAF = FRAME_STRUCT + LIGHT_STRUCT + HEAD + /* wgsl */`
@group(0) @binding(0) var<uniform> F: Frame;
@group(0) @binding(2) var<storage, read> leaves: array<Leaf>;
@group(0) @binding(10) var<uniform> L: Light;
` + TOSCREEN + /* wgsl */`
struct V { @builtin(position) pos: vec4<f32>, @location(0) n: vec3<f32>, @location(1) at: vec3<f32>, @location(2) p: vec3<f32>, @location(3) @interpolate(flat) i: u32 };
const STEP = array<vec4<f32>, 5>(vec4<f32>(0.0), vec4<f32>(0.25, 0.25, 0.15, 0.3), vec4<f32>(0.55, 0.6, 0.5, 0.55), vec4<f32>(0.86, 0.9, 0.85, 0.8), vec4<f32>(1.0));
const HALF = array<vec4<f32>, 5>(vec4<f32>(0.10, 0.35, 0.32, 0.3), vec4<f32>(0.62, 0.70, 0.76, 0.95), vec4<f32>(0.95, 1.0, 1.0, 1.0), vec4<f32>(1.0, 0.85, 0.76, 0.55), vec4<f32>(0.62, 0.35, 0.32, 0.0));
@vertex
fn vs(@builtin(vertex_index) vi: u32, @builtin(instance_index) i: u32) -> V {
  let b = leaves[i]; let kind = u32(b.kind); let form = array<u32, 6>(0u, 1u, 2u, 3u, 0u, 2u)[kind]; let row = vi >> 1u;
  let u = STEP[row][form]; let s = (f32(vi & 1u) * 2.0 - 1.0) * HALF[row][form]; let side = cross(b.up, b.ax);
  let round_ = kind == 2u || kind == 5u; let bend = select(select(-0.12, 0.05, kind == 0u), 0.30, kind == 4u);
  let lift = select(b.len * bend * u * u + b.w * select(0.10, 0.22, kind == 0u) * s * s, 0.30 * b.len * (1.0 - (2.0 * u - 1.0) * (2.0 * u - 1.0)) * (1.0 - s * s) * b.a, round_); var o: V;
  o.p = b.p + b.ax * b.len * u + side * 0.5 * b.w * s + b.up * lift; o.pos = onscreen(o.p); o.at = vec3<f32>(u, s, s / max(HALF[row][form], 0.01)); o.i = i;
  o.n = select(normalize(b.up - b.ax * 2.0 * bend * u - side * select(0.25, 0.55, kind == 0u) * s), normalize(b.up + b.a * 0.9 * (b.ax * (2.0 * u - 1.0) + side * s)), round_);
  return o;
}
@fragment
fn fs(v: V) -> @location(0) vec4<f32> {
  let b = leaves[v.i]; let kind = u32(b.kind); let see = normalize(F.cam.xyz - v.p); let up = vec3<f32>(0.0, 0.0, 1.0); let l = L.dir.xyz;
  var n = normalize(v.n); let back = dot(n, see) < 0.0; if (back) { n = -n; }
  let open = around(up) + L.key.rgb * max(l.z, 0.15); let deep = mix(0.45, 1.0, b.high); var col = b.col;
  let m = normalize(n * 0.75 + 0.45 * up); let through = max(dot(-n, l), 0.0) * 0.45;
  var light = (around(m) * b.sky + L.key.rgb * b.sun * (max(dot(m, l), 0.0) + through)) * deep;
  if (kind == 0u) {                                                                                             // the pale arrow on a clover leaflet
    let e = v.at.x - 0.40 + 0.28 * abs(v.at.y); col *= 1.0 + 0.55 * smoothstep(0.10, 0.02, abs(e)) * step(0.35, b.a); col *= 1.0 - 0.12 * smoothstep(0.12, 0.0, abs(v.at.y)); light *= 1.36 / open;
  } else if (kind == 3u) { light *= 1.15 / open; }
  else if (kind == 1u) { col *= 1.0 - 0.16 * smoothstep(0.45, 0.0, v.at.x) - 0.06 * smoothstep(0.3, 0.0, abs(v.at.z)); light *= 0.92; }
  else if (kind == 5u) { let r = length(vec2<f32>(2.0 * v.at.x - 1.0, v.at.y)); col = mix(vec3<f32>(0.72, 0.42, 0.02), col, smoothstep(0.22, 0.42, r)); light *= 0.92; }
  else if (kind == 4u) { col *= 0.80 + 0.25 * v.at.x; }
  return vec4<f32>(shown(col * light), 1.0);
}
`;
// Opaque hairs (strands.js) in a picture with four samples per pixel: a line about a pixel wide meets now two, now four of them and
// turns into a row of dots before the sky. A pixel at the edge of such hairs is smoothed with its neighbours;
// where all around is covered nothing changes. The hairs are marked by their alpha, HAIR instead of 1.
export const HAIR = '0.97';
export const OUTLINE = /* wgsl */`
struct Px { c: vec4<f32>, own: f32, hair: bool };
fn outline(q: vec2<i32>) -> Px {
  var c = vec4<f32>(0.0); var h = 0.0;
  for (var i = 0; i < ${SAMPLES}; i++) { let s = textureLoad(col, q, i); let on = step(0.5, s.a); c += 0.25 * vec4<f32>(s.rgb, 1.0) * on; h += on * step(s.a, 0.985); }
  let own = c.a; if (own > 0.99 && h == 0.0) { return Px(c, own, false); }
  var sum = 4.0 * c;
  for (var k = 0; k < 9; k++) {
    if (k == 4) { continue; }
    let d = vec2<i32>(k % 3 - 1, k / 3 - 1); let w = select(1.0, 2.0, d.x == 0 || d.y == 0);
    for (var i = k & 1; i < ${SAMPLES}; i += 2) { let s = textureLoad(col, q + d, i); let on = step(0.5, s.a); sum += 0.5 * w * vec4<f32>(s.rgb, 1.0) * on; h += on * step(s.a, 0.985); }
  }
  if (h == 0.0) { return Px(c, own, false); }
  return Px(select(sum / 16.0, mix(c, sum / 16.0, clamp(0.25 * (16.0 - sum.a), 0.0, 1.0)), own > 0.99), own, true);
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
// the same with opaque hairs in the picture: a pixel they cover in part does not hide the fur behind them, nor one where they are the only thing before far grass
const LAYCOAT = LAY.replace('@vertex fn vs', OUTLINE + '@vertex fn vs').replace('if (c.a < 0.1) { discard; }', 'let p = outline(q); c = p.c;\n  if (c.a < select(0.1, 0.02, p.hair)) { discard; }').replace('c.a > 0.49', 'p.own > select(0.49, 0.99, p.hair)')
  .replace('var z = 1.0;', 'var z = 1.0; var far = 0.0;').replace('z = min(z, textureLoad(deep, q, i));', 'let d = textureLoad(deep, q, i); z = min(z, d); far = max(far, d);')
  .replace('var o: O;', 'if (p.hair && far - z > 0.002) { z = far; }      // (3 cm or so)\n  var o: O;');
// the fur, hidden by the blades before it
export const SPLAT = (() => { const a = '1.0 - p.y * F.vp.w * 2.0, 0.0, 1.0);'; if (!SPLAT2.includes(a)) throw new Error('grass: splat position');
  return SPLAT2.replace(a, `1.0 - p.y * F.vp.w * 2.0, clamp(F.sortz.w / (F.sortz.w - F.sortz.z) * (1.0 - F.sortz.z / max(bitcast<f32>(recc[${RECC_WORDS}u * g + 2u]) - 0.004, 1e-3)), 0.0, 1.0), 1.0);`); })();

export class Grass {
  constructor(rnd) {
    const d = this.d = rnd.device, B = GPUBufferUsage, U = GPUTextureUsage; this.r = rnd;
    this.u = d.createBuffer({ size: 16 * NU, usage: B.UNIFORM | B.COPY_DST }); this.mem = d.createBuffer({ size: 16 * TN * TN, usage: B.STORAGE });
    this.blades = d.createBuffer({ size: 80 * MAX, usage: B.STORAGE }); this.leaves = d.createBuffer({ size: 80 * MAXL, usage: B.STORAGE }); this.draw = d.createBuffer({ size: 32, usage: B.STORAGE | B.INDIRECT | B.COPY_DST | B.COPY_SRC });
    d.queue.writeBuffer(this.draw, 0, new Uint32Array([VERTS, 0, 0, 0, LEAF, 0, 0, 0]));
    this.low = d.createTexture({ size: [TN, TN], format: 'r32float', usage: U.RENDER_ATTACHMENT | U.TEXTURE_BINDING }); this.lowZ = d.createTexture({ size: [TN, TN], format: 'depth24plus', usage: U.RENDER_ATTACHMENT });
    const mod = (code, label) => { const m = d.createShaderModule({ code, label }); m.getCompilationInfo().then((i) => { for (const x of i.messages) if (x.type === 'error') console.error(label, x.lineNum, x.message); }); return m; };
    const cp = (code, label) => d.createComputePipeline({ label, layout: 'auto', compute: { module: mod(code, label), entryPoint: 'main' } }), format = rnd.format, multisample = { count: SAMPLES };
    const deep = (w, c) => ({ format: 'depth24plus', depthWriteEnabled: w, depthCompare: c }), b = mod(BODY, 'grass: body'), g = mod(DRAW, 'grass'), l = mod(LAY, 'grass: lay'), e = mod(BELOW, 'grass: from below');
    this.pTouch = cp(TOUCH, 'grass: contact'); const grow = mod(GROW, 'grass: grow'); [this.pPlace, this.pClover, this.pFlowers] = ['grass', 'clover', 'flowers'].map((entryPoint) => d.createComputePipeline({ label: entryPoint, layout: 'auto', compute: { module: grow, entryPoint } })); this.pClamp = cp(CLAMP, 'grass: clamp');
    this.pBelow = d.createRenderPipeline({ label: 'grass: from below', layout: 'auto', vertex: { module: e, entryPoint: 'vs' }, fragment: { module: e, entryPoint: 'fs', targets: [{ format: 'r32float' }] }, primitive: { topology: 'triangle-list' }, depthStencil: deep(true, 'less') });
    this.pBody = d.createRenderPipeline({ label: 'grass: body', layout: 'auto', vertex: { module: b, entryPoint: 'vs' }, fragment: { module: d.createShaderModule({ code: '@fragment fn fs() -> @location(0) vec4<f32> { return vec4<f32>(0.0); }' }), entryPoint: 'fs', targets: [{ format, writeMask: 0 }] }, primitive: { topology: 'triangle-list' }, depthStencil: deep(true, 'less'), multisample });
    this.pDraw = d.createRenderPipeline({ label: 'grass', layout: 'auto', vertex: { module: g, entryPoint: 'vs' }, fragment: { module: g, entryPoint: 'fs', targets: [{ format }] }, primitive: { topology: 'triangle-strip' }, depthStencil: deep(true, 'less'), multisample });
    const lf = mod(DRAWLEAF, 'grass: leaves'); this.pLeaf = d.createRenderPipeline({ label: 'grass: leaves', layout: 'auto', vertex: { module: lf, entryPoint: 'vs' }, fragment: { module: lf, entryPoint: 'fs', targets: [{ format }] }, primitive: { topology: 'triangle-strip' }, depthStencil: deep(true, 'less'), multisample });
    const over = { srcFactor: 'one', dstFactor: 'one-minus-src-alpha' };
    const lay = (l) => d.createRenderPipeline({ label: 'grass: lay', layout: 'auto', vertex: { module: l, entryPoint: 'vs' }, fragment: { module: l, entryPoint: 'fs', targets: [{ format, blend: { color: over, alpha: over } }] }, primitive: { topology: 'triangle-list' }, depthStencil: deep(true, 'always') });
    this.pLay = lay(l); this.pLayCoat = lay(mod(LAYCOAT, 'grass and hairs: lay'));
    const f = mod(SPLAT, 'grass: fur');
    this.pFur = d.createRenderPipeline({ label: 'grass: fur', layout: 'auto', vertex: { module: f, entryPoint: 'vs' }, fragment: { module: f, entryPoint: 'fs', targets: [{ format, blend: { color: over, alpha: over } }] }, primitive: { topology: 'triangle-strip' }, depthStencil: deep(false, 'less-equal') });
    this.bgClamp = this.bind(this.pClamp, [[0, this.draw]]); this.bgTouch = this.bind(this.pTouch, [[1, this.u], [2, this.mem], [3, this.low]]); this.buf = new Float32Array(4 * NU);
  }
  bind(p, e) { return this.r.bind(p, e); }
  // after a change of window, clip, map or side of the picture
  groups() {
    const r = this.r, L = r.lt, E = L.envs[L.env], both = (f) => [0, 1].map((i) => f(r.bFrame[i])), body = [[1, r.clip.bJoints], [2, r.bBodyV], [3, r.bBodyJ], [4, r.bBodyF]];
    [this.bgPlace, this.bgClover, this.bgFlowers] = [this.pPlace, this.pClover, this.pFlowers].map((p) => both((f) => this.bind(p, [[0, f], [1, this.u], [2, this.blades], [3, this.draw], [4, this.mem], [5, this.leaves], [10, L.u], [13, L.map], [14, L.sampler], [16, E.picture], [17, L.round]])));
    this.bgLeaf = both((f) => this.bind(this.pLeaf, [[0, f], [2, this.leaves], [10, L.u]]));
    this.bgDraw = both((f) => this.bind(this.pDraw, [[0, f], [2, this.blades], [10, L.u]]));
    this.bgFur = both((f) => this.bind(this.pFur, [[0, f], [1, r.bRecG], [2, r.bRecC], [3, r.bSorted]]));
    this.bgBody = both((f) => this.bind(this.pBody, [[0, f], ...body, [5, r.bBodyRgb]])); this.bgBelow = both((f) => this.bind(this.pBelow, [[0, f], ...body, [5, this.u]]));
  }
  targets(W, H) {
    if (this.W === W && this.H === H) return;
    this.W = W; this.H = H; for (const t of [this.col4, this.z4, this.front]) if (t) t.destroy();
    const U = GPUTextureUsage, d = this.d, format = this.r.format;
    this.col4 = d.createTexture({ size: [W, H], format, sampleCount: SAMPLES, usage: U.RENDER_ATTACHMENT | U.TEXTURE_BINDING }); this.front = d.createTexture({ size: [W, H], format: 'depth24plus', usage: U.RENDER_ATTACHMENT });
    this.z4 = d.createTexture({ size: [W, H], format: 'depth24plus', sampleCount: SAMPLES, usage: U.RENDER_ATTACHMENT | U.TEXTURE_BINDING }); this.bgLay = this.bind(this.pLay, [[0, this.col4], [1, this.z4]]); this.bgLayCoat = this.bind(this.pLayCoat, [[0, this.col4], [1, this.z4]]);
  }
  // the ground that the picture can show: directions from the camera, as [first, last] angle, or null for all around
  sector(cam, fy) {
    const r = this.r, a0 = Math.atan2(cam.f[1], cam.f[0]), out = [];
    if (Math.hypot(cam.f[0], cam.f[1]) < 0.35) return null;
    for (const sx of [-1, 1]) for (const sy of [-1, 1]) {
      const v = [0, 1].map((k) => cam.f[k] + sx * r.W / (2 * fy) * cam.x[k] + sy * r.H / (2 * fy) * cam.y[k]), a = Math.atan2(v[1], v[0]) - a0;
      out.push(Math.atan2(Math.sin(a), Math.cos(a)));
    }
    const lo = Math.min(...out) - 0.08, hi = Math.max(...out) + 0.08;
    return hi - lo > 2.6 ? null : [a0 + lo, a0 + hi];
  }
  // tall: mean height (m); thin: 1 = all blades, 1.5 = the full density ends 1.5 times nearer
  // under: the undercoat (under.js), if the dog is drawn with it: its surface hides the grass then; coat: it is drawn here, with its opaque hairs
  encode(enc, i, view, x, w, tall, cam, thin = 1, timing = {}, hand = null, sec = 0, under = null, coat = false) {
    const r = this.r, b = this.buf.fill(0), W = r.W, H = r.H, c = r.clip, full = FULL / thin; this.targets(W, H);
    const arc = this.sector(cam, 1.5 * H), [lo, hi] = arc || [-Math.PI, Math.PI];
    // cells of that size that the picture can show up to `to` metres: first cell x, y, cells in x, y
    const box = (cell, to) => {
      const P = [[0, 0]]; for (let k = 0; k <= 32; k++) { const a = lo + (hi - lo) * k / 32; P.push([1.01 * to * Math.cos(a), 1.01 * to * Math.sin(a)]); }
      const a = [0, 1].map((k) => Math.floor((cam.pos[k] + Math.min(...P.map((p) => p[k])) - 0.2) / cell)), z = [0, 1].map((k) => Math.ceil((cam.pos[k] + Math.max(...P.map((p) => p[k])) + 0.2) / cell));
      return [...a, z[0] - a[0], z[1] - a[1]];
    }, n = [8, 8];
    for (let l = 0; l < LODS; l++) {
      const cell = CELL * 2 ** l, to = l === LODS - 1 ? FAR : full * 2 ** l, q = box(cell, to);
      b.set(q, 4 * l); b.set([cell, l ? full * 2 ** (l - 1) : 0, to, 0], 4 * (LODS + l)); n[0] = Math.max(n[0], q[2]); n[1] = Math.max(n[1], q[3]);
    }
    const plots = PLANTS.map(([cell, to]) => box(cell, to)); plots.forEach((q, k) => b.set(q, 4 * (2 * LODS + k)));
    // the contact map moves with the dog in whole cells; a jump in time, another clip or a step back starts it anew
    const mid = r.between(c.cen, 3, r.frame), at = [0, 1].map((k) => Math.round(mid[k] / CELL) - TN / 2), dt = (r.frame - this.last) / r.man.guides.fps || sec, anew = !(dt >= 0 && dt < 0.4) || this.clip !== c;
    b.set([tall, 0.0025, 0.6 * full, anew ? 0 : dt], 4 * (NU - 4)); b.set([...at, ...(anew ? at : this.at)], 4 * (NU - 3)); b.set([anew ? 1 : 0, hand ? hand[2] : 0], 4 * (NU - 2)); if (hand) b.set([hand[0], hand[1], ...(this.hand || hand).slice(0, 2)], 4 * (NU - 1)); this.hand = hand;
    this.last = r.frame; this.clip = c; this.at = at; this.d.queue.writeBuffer(this.u, 0, b); enc.clearBuffer(this.draw, 4, 4); enc.clearBuffer(this.draw, 20, 4);
    const bp = enc.beginRenderPass({ colorAttachments: [{ view: this.low.createView(), clearValue: [REST, 0, 0, 0], loadOp: 'clear', storeOp: 'store' }], depthStencilAttachment: { view: this.lowZ.createView(), depthClearValue: 1, depthLoadOp: 'clear', depthStoreOp: 'discard' } });
    bp.setPipeline(this.pBelow); bp.setBindGroup(0, this.bgBelow[i]); bp.draw(r.bodyF.length); bp.end();
    const ps = enc.beginComputePass(); ps.setPipeline(this.pTouch); ps.setBindGroup(0, this.bgTouch); ps.dispatchWorkgroups(TN / 8, TN / 8);
    ps.setPipeline(this.pPlace); ps.setBindGroup(0, this.bgPlace[i]); ps.dispatchWorkgroups(Math.ceil(n[0] / 8), Math.ceil(n[1] / 8), LODS);
    [[this.pClover, this.bgClover], [this.pFlowers, this.bgFlowers]].forEach(([p, g], k) => { ps.setPipeline(p); ps.setBindGroup(0, g[i]); ps.dispatchWorkgroups(Math.ceil(plots[k][2] / 8), Math.ceil(plots[k][3] / 8)); }); ps.setPipeline(this.pClamp); ps.setBindGroup(0, this.bgClamp); ps.dispatchWorkgroups(1); ps.end();
    const rp = enc.beginRenderPass({ colorAttachments: [{ view: this.col4.createView(), clearValue: [0, 0, 0, 0], loadOp: 'clear', storeOp: 'store' }],
      depthStencilAttachment: { view: this.z4.createView(), depthClearValue: 1, depthLoadOp: 'clear', depthStoreOp: 'store' } });
    rp.setScissorRect(x, 0, w, H); if (coat) under.coat(rp, i, true); else { rp.setPipeline(under ? under.pHide : this.pBody); rp.setBindGroup(0, (under ? under.bgHide : this.bgBody)[i]); rp.draw(r.bodyF.length); } rp.setPipeline(this.pDraw); rp.setBindGroup(0, this.bgDraw[i]); rp.drawIndirect(this.draw, 0); rp.setPipeline(this.pLeaf); rp.setBindGroup(0, this.bgLeaf[i]); rp.drawIndirect(this.draw, 16); rp.end();
    const lp = enc.beginRenderPass({ ...timing, colorAttachments: [{ view, loadOp: 'load', storeOp: 'store' }], depthStencilAttachment: { view: this.front.createView(), depthClearValue: 1, depthLoadOp: 'clear', depthStoreOp: 'store' } });
    lp.setScissorRect(x, 0, w, H); lp.setPipeline(coat ? this.pLayCoat : this.pLay); lp.setBindGroup(0, coat ? this.bgLayCoat : this.bgLay); lp.draw(3); lp.end();
  }
}
