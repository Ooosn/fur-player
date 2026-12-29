// v24 "infra" draw of the fur: InstantGS's forward ideas applied to the WebGPU player. Derived from the v23 shaders
// (shaders.js) so the strand, bend, projection and colour code stays the same; only the record, the splat extent and
// whole-strand culling change.
//  - Compact 2D record (InstantGS keeps 16 B per Gaussian): mean (2 x f32), the ellipse's major axis (2 x snorm16)
//    and its two standard deviations in pixels (2 x f16). Colour, opacity and view z go to a second buffer, with the
//    sort keys after them. Every binding stays under WebGPU's default 128 MiB (phones), and the strand pass keeps 8
//    storage buffers. The axes are stored instead of InstantGS's half-precision conic: fur Gaussians are long and
//    thin, and a conic rounded to halves loses the cancellation along the strand.
//  - Opacity-aware extent (InstantGS): a splat's quad ends where op * exp(-sigma) falls under 1/255, where v23's
//    fragment shader discards anyway, so the same pixels are drawn with fewer fragments. The fragment shader gets the
//    offset in standard deviations along the axes (exact under linear interpolation), so sigma is one dot product.
//  - Whole strands that cannot reach the screen are dropped before their bend, colour and Gaussian work (a
//    conservative bound: reach of the strand + 3 sigma of its widest Gaussian, with the projection's off-axis gain).
import { STRANDS, PICK, FRAME_STRUCT, SENTINEL } from './shaders.js?v=56';

export const RECG_WORDS = 4;                                   // u32 per Gaussian in the 2D record buffer
export const RECC_WORDS = 3;                                   // u32 per Gaussian in the colour buffer
export const keyBase = (N) => Math.ceil(RECC_WORDS * N / 64) * 64;   // first sort key in the colour buffer (256 B aligned)

function must(s, from, to) {
  if (!s.includes(from)) throw new Error(`shader patch target missing: ${from.slice(0, 80)}`);
  return s.split(from).join(to);
}

let s = STRANDS;
s = must(s, '@group(0) @binding(5) var<storage, read_write> recs: array<u32>;', '@group(0) @binding(5) var<storage, read_write> recg: array<u32>;');
s = must(s, '@group(0) @binding(6) var<storage, read_write> keys: array<u32>;', '@group(0) @binding(6) var<storage, read_write> recc: array<u32>;');
s = must(s, `fn cull(g0: u32, g1: u32) { for (var g = g0; g < g1; g++) { keys[g] = ${SENTINEL}u; } }`,
  `fn key0() -> u32 { return ((${RECC_WORDS}u * F.N + 63u) / 64u) * 64u; }
fn cull(g0: u32, g1: u32) { let k0 = key0(); for (var g = g0; g < g1; g++) { recc[k0 + g] = ${SENTINEL}u; } }`);
s = must(s, `keys[g] = ${SENTINEL}u; continue;`, `recc[k0 + g] = ${SENTINEL}u; continue;`);
s = must(s, `  let P = sk.base;
`, `  let P = sk.base;
  // the whole strand cannot reach the screen: every Gaussian centre lies within the strand's reach (sum of its chord
  // lengths, sdata 29) of the root, and a Gaussian draws at most 3 sigma (times the projection's off-axis gain) plus
  // the 0.3 px dilation and rounding (< 4 px, 16 px allowed) around it
  if (!isSel) {
    let ext = vec3<f32>(bitcast<f32>(sdata[sb + 29u]), bitcast<f32>(sdata[sb + 30u]), bitcast<f32>(sdata[sb + 31u]));
    let hx = 0.65 * F.vp.x / F.intr.x; let hy = 0.65 * F.vp.y / F.intr.y;
    let rho = ext.x + 3.0 * sqrt(1.0 + hx * hx + hy * hy) * F.splat_scale * max(0.5 * F.overlap * max(ext.y * select(1.0, MERGE, F.region.z > 0.0), F.length_floor), ext.z * max(F.region.w, 1.0));
    let tc = (F.view * vec4<f32>(P, 1.0)).xyz;
    if (tc.z + rho < F.sortz.z) { cull(g0, g0 + cnt); return; }
    if (tc.z - rho > F.sortz.z) {
      let zl = (tc.z - rho) * tc.z;
      let ex = F.intr.x * rho * (tc.z + abs(tc.x)) / zl + 16.0;
      let ey = F.intr.y * rho * (tc.z + abs(tc.y)) / zl + 16.0;
      let ccx = F.intr.x * tc.x / tc.z + F.intr.z;
      let ccy = F.intr.y * tc.y / tc.z + F.intr.w;
      if (ccx + ex <= F.region.x || ccx - ex >= F.region.y || ccy + ey <= 0.0 || ccy - ey >= F.vp.y) { cull(g0, g0 + cnt); return; }
    }
  }
`);
s = must(s, `  var pos = vec3<f32>(0.0);
  for (var i = 0u; i < cnt; i++) {`, `  var pos = vec3<f32>(0.0);
  let k0 = key0();
  for (var i = 0u; i < cnt; i++) {`);
s = must(s, `    let rb = 8u * g;
    recs[rb] = bitcast<u32>(px); recs[rb + 1u] = bitcast<u32>(py);
    recs[rb + 2u] = bitcast<u32>(c / det); recs[rb + 3u] = bitcast<u32>(-b / det); recs[rb + 4u] = bitcast<u32>(a / det);
    recs[rb + 5u] = pack2x16float(col.xy); recs[rb + 6u] = pack2x16float(vec2<f32>(col.z, op));
    recs[rb + 7u] = bitcast<u32>(t.z);
    let zr = (F.sortz.y - t.z) / (F.sortz.y - F.sortz.x);
    let bin = u32(clamp(zr, 0.0, 0.99999994) * f32(NB));
    keys[g] = bin;`, `    // axes of the (dilated) 2D covariance: major-axis direction from the better-conditioned of the two eigenvector
    // forms, minor variance as det / major (no cancellation)
    let disc = sqrt(max(mh * mh - det, 0.0));
    let l1 = mh + disc; let l2 = det / l1;
    var ax = select(vec2<f32>(b, l1 - a), vec2<f32>(l1 - c, b), a >= c);
    let n2 = dot(ax, ax);
    ax = select(vec2<f32>(1.0, 0.0), ax * inverseSqrt(n2), n2 > 0.0);
    let rb = ${RECG_WORDS}u * g;
    recg[rb] = bitcast<u32>(px); recg[rb + 1u] = bitcast<u32>(py);
    recg[rb + 2u] = pack2x16snorm(ax); recg[rb + 3u] = pack2x16float(min(sqrt(vec2<f32>(l1, l2)), vec2<f32>(6.0e4)));
    let rc = ${RECC_WORDS}u * g;
    recc[rc] = pack2x16float(col.xy); recc[rc + 1u] = pack2x16float(vec2<f32>(col.z, op)); recc[rc + 2u] = bitcast<u32>(t.z);
    let zr = (F.sortz.y - t.z) / (F.sortz.y - F.sortz.x);
    let bin = u32(clamp(zr, 0.0, 0.99999994) * f32(NB));
    recc[k0 + g] = bin;`);
// Far away a hair has more Gaussians than pixels along it. Neighbours on the same hair are drawn as one that spans them
// (their chords added, width, colour and opacity averaged), as long as it stays under region.z px on the screen; a hair
// keeps at least 3 pieces for its curve. region.z = 0: every Gaussian. region.w: width factor when hairs are left out.
// The head is what one looks at: at every quality level it keeps all its hairs, as wide as they are, in finer pieces
// (sdata 31, low byte: 255 on the head, less towards the neck; from the skeleton, see buildStrandData in renderer.js).
s = must(s, 'fn key0() -> u32', 'const MERGE = 6.0;\nfn key0() -> u32');
s = must(s, '  if (F.show_fur == 0u ||', `  let head = f32(sdata[sb + 31u] & 255u) / 255.0; let face = select(0.0, head, F.region.w > 1.0);
  if (F.show_fur == 0u ||`);
s = must(s, '>= F.lod && !isSel)', '>= mix(F.lod, 1.0, face) && !isSel)');
s = must(s, `  for (var i = 0u; i < cnt; i++) {
    let g = g0 + i;
    let w0 = gauss[3u * g]; let w1 = gauss[3u * g + 1u]; let w2 = gauss[3u * g + 2u];
    let lw = unpack2x16float(w1);
    var ch = oct_dec(w0) * lw.x;
    if (ang > 0.0) {
      let u = (f32(i) + 0.5) / f32(cnt);
      let bf = 1.5 * (1.0 - (1.0 - u) * (1.0 - u));
      ch = rodrigues(kax, ang * bf, ch);
    }
`, `  var each = 1u;
  if (F.region.z > 0.0 && !isSel) {
    let one = F.intr.x * bitcast<f32>(sdata[sb + 29u]) / (f32(cnt) * max((V * vec4<f32>(P, 1.0)).z, F.sortz.z));
    each = u32(clamp(F.region.z * (1.0 - 0.6 * head) / max(one, 1e-3), 1.0, min(MERGE, max(f32(cnt) / 3.0, 1.0))));
  }
  for (var i = 0u; i < cnt; i += each) {
    let g = g0 + i;
    let many = min(each, cnt - i);
    var ch = vec3<f32>(0.0); var wide = 0.0; var c4 = vec4<f32>(0.0);
    for (var h = 0u; h < many; h++) {
      let gh = g + h;
      if (h > 0u) { recc[k0 + gh] = ${SENTINEL}u; }
      let lwh = unpack2x16float(gauss[3u * gh + 1u]);
      var one = oct_dec(gauss[3u * gh]) * lwh.x;
      if (ang > 0.0) {
        let u = (f32(i + h) + 0.5) / f32(cnt);
        one = rodrigues(kax, ang * 1.5 * (1.0 - (1.0 - u) * (1.0 - u)), one);
      }
      ch += one; wide += lwh.y; c4 += unpack4x8unorm(gauss[3u * gh + 2u]);
    }
    c4 /= f32(many); wide *= mix(max(F.region.w, 1.0), 1.0, face) / f32(many);
`);
s = must(s, 'let wd = lw.y * F.splat_scale;', 'let wd = wide * F.splat_scale;');
s = must(s, `    var op = f32(w2 >> 24u) / 255.0;
    let base = vec3<f32>(f32(w2 & 255u), f32((w2 >> 8u) & 255u), f32((w2 >> 16u) & 255u)) / 255.0;
`, `    var op = c4.w;
    let base = mix(c4.xyz, evened(c4.xyz, sb), select(0.0, 1.0 - head, F.region.w > 1.0));      // few hairs drawn: chance tints and specks of single ones would show
`);
export const STRANDS2 = s;

export const SPLAT2 = FRAME_STRUCT + /* wgsl */`
@group(0) @binding(0) var<uniform> F: Frame;
@group(0) @binding(1) var<storage, read> recg: array<u32>;
@group(0) @binding(2) var<storage, read> recc: array<u32>;
@group(0) @binding(3) var<storage, read> sorted: array<u32>;
struct VOut { @builtin(position) pos: vec4<f32>, @location(0) q: vec2<f32>, @location(1) @interpolate(flat) s: vec2<f32>,
              @location(2) @interpolate(flat) col: vec4<f32> };
@vertex
fn vs(@builtin(vertex_index) vi: u32, @builtin(instance_index) ii: u32) -> VOut {
  var o: VOut;
  let g = sorted[ii];
  let b = ${RECG_WORDS}u * g;
  let m = vec2<f32>(bitcast<f32>(recg[b]), bitcast<f32>(recg[b + 1u]));
  let v1 = normalize(unpack2x16snorm(recg[b + 2u]));
  let v2 = vec2<f32>(-v1.y, v1.x);
  let s = unpack2x16float(recg[b + 3u]);                 // standard deviations along v1, v2 (px)
  let rg = unpack2x16float(recc[${RECC_WORDS}u * g]); let bo = unpack2x16float(recc[${RECC_WORDS}u * g + 1u]);
  let corner = vec2<f32>(f32(vi & 1u) * 2.0 - 1.0, f32((vi >> 1u) & 1u) * 2.0 - 1.0);
  var r = 3.0 * s + vec2<f32>(1.0);                      // v23 extent: 3 sigma + 1 px
  if (F.style == 0u) {                                   // where op * exp(-sigma) >= 1/255 (InstantGS)
    r = min(r, 1.002 * sqrt(max(2.0 * log(255.0 * bo.y), 0.0)) * s);
  } else if (F.style == 2u) { r = vec2<f32>(2.5); }
  let p = m + corner.x * r.x * v1 + corner.y * r.y * v2;
  o.pos = vec4<f32>(p.x * F.vp.z * 2.0 - 1.0, 1.0 - p.y * F.vp.w * 2.0, 0.0, 1.0);
  o.q = corner * r / s;                                  // offset in standard deviations along v1, v2
  o.s = s;
  o.col = vec4<f32>(rg.x, rg.y, bo.x, bo.y);
  return o;
}
@fragment
fn fs(v: VOut) -> @location(0) vec4<f32> {
  let sigma = 0.5 * dot(v.q, v.q);
  var alpha: f32;
  if (F.style == 2u) {                        // centres: small opaque discs
    let d = v.q * v.s;
    if (dot(d, d) > 2.0 * 2.0) { discard; }
    alpha = 1.0;
  } else if (F.style == 3u) {                 // ellipses: each Gaussian as a solid 2-sigma ellipse with a darker rim
    let mm = sqrt(2.0 * sigma);
    if (mm > 2.0) { discard; }
    let rim = select(1.0, 0.55, mm > 1.55);
    return vec4<f32>(v.col.rgb * rim * 0.95, 0.95);
  } else if (F.style == 1u) {                 // rings: the 2-sigma ellipse of every Gaussian
    let mm = sqrt(2.0 * sigma);
    if (abs(mm - 2.0) > 0.35) { discard; }
    alpha = 0.85;
  } else {
    alpha = min(0.999, v.col.a * exp(-sigma));
    if (alpha < 1.0 / 255.0) { discard; }
  }
  return vec4<f32>(v.col.rgb * alpha, alpha);
}
`;

let k = PICK;
k = must(k, '@group(0) @binding(1) var<storage, read> recs: array<u32>;\n@group(0) @binding(2) var<storage, read> keys: array<u32>;\n@group(0) @binding(3) var<storage, read_write> best: array<atomic<u32>>;',
  `@group(0) @binding(1) var<storage, read> recg: array<u32>;
@group(0) @binding(2) var<storage, read> recc: array<u32>;
@group(0) @binding(3) var<storage, read_write> best: array<atomic<u32>>;`);
k = must(k, `  if (i >= P.N || keys[i] == ${SENTINEL}u) { return; }`,
  `  if (i >= P.N) { return; }
  if (recc[((${RECC_WORDS}u * P.N + 63u) / 64u) * 64u + i] == ${SENTINEL}u) { return; }`);
k = must(k, `  let b = 8u * i;
  let d = vec2<f32>(P.px - bitcast<f32>(recs[b]), P.py - bitcast<f32>(recs[b + 1u]));
  let sigma = 0.5 * (bitcast<f32>(recs[b + 2u]) * d.x * d.x + bitcast<f32>(recs[b + 4u]) * d.y * d.y) + bitcast<f32>(recs[b + 3u]) * d.x * d.y;
  let op = unpack2x16float(recs[b + 6u]).y;`, `  let b = ${RECG_WORDS}u * i;
  let d = vec2<f32>(P.px - bitcast<f32>(recg[b]), P.py - bitcast<f32>(recg[b + 1u]));
  let v1 = normalize(unpack2x16snorm(recg[b + 2u]));
  let q = vec2<f32>(dot(d, v1), d.y * v1.x - d.x * v1.y) / unpack2x16float(recg[b + 3u]);
  let sigma = 0.5 * dot(q, q);
  let op = unpack2x16float(recc[${RECC_WORDS}u * i + 1u]).y;`);
k = must(k, '  let z = bitcast<f32>(recs[b + 7u]);', `  let z = bitcast<f32>(recc[${RECC_WORDS}u * i + 2u]);`);
export const PICK2 = k;
