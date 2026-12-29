// Short opaque hairs between the undercoat and the Gaussians (28 Dec, the author: the hairs left out at the lowest quality come
// back as an opaque mesh, shorter, so that they do not take over). They are ribbons that end in a point: they write depth and hide
// each other, so nothing is sorted and nothing is blended. They give the coat its thickness; the Gaussians above keep the soft tips.
//  - They are the hairs of the 600,000 that are not drawn as Gaussians (`loose`, shaders_light.js); nothing is interpolated. Far
//    away, where many of them share a pixel, fewer are drawn and each is that much wider (`near`).
//  - Their thickness is the hair's own: the width of an opaque hair that covers as much as its soft Gaussians do, piece by piece
//    from root to tip (`ink`). One thickness of my own for all of them (1.9 x the widest Gaussian) gave loose black wedges where
//    dark hairs hang over white ones.
//  - A ribbon is drawn at least MINPX wide; a thinner hair covers only part of the four samples instead (`part`).
//    The outline is smoothed when the picture is put together (OUTLINE, grass.js).
//  - They bend and swing as the same hairs would as Gaussians (sout). Their light is the same too, without a gloss of their own.
//  - The skin hides them, not the raised undercoat (`PUSH`, under.js): a hair cut off where it leaves the undercoat is a loose spike.
//  - Full-length opaque hairs without Gaussians were tried first: hard, wiry outline, and a third more flicker.
import { FRAME_STRUCT } from './shaders.js?v=56';
import * as SL from './shaders_light.js?v=105';
import { SAMPLES, HAIR } from './grass.js?v=113';

const POINTS = 5, MAX = 320000, VERTS = 2 * POINTS - 1;
const MINPX = '1.3', CUT = '0.75', CALM = '0.6';      // width at least (px); where they end (part of the length); how far a hair's colour goes to its neighbours'
const must = (s, a, b) => { if (!s.includes(a)) throw new Error('hairs: ' + a.slice(0, 80)); return s.split(a).join(b); };

const cut = SL.STRANDS_LIT.indexOf('  var pos = vec3<f32>(0.0);\n  let k0 = key0();');
let s = SL.STRANDS_LIT.slice(0, cut);
s = must(s, '@group(0) @binding(5) var<storage, read_write> recg: array<u32>;', '@group(0) @binding(5) var<storage, read_write> pts: array<vec4<f32>>;');
s = must(s, '@group(0) @binding(6) var<storage, read_write> recc: array<u32>;', '');
s = s.replace(/fn putf\(.*\n/, 'fn putf(i: u32, v: f32) { }\n').replace(/fn cull\(g0: u32, g1: u32\) \{.*\n/, 'fn cull(g0: u32, g1: u32) { }\n').replace(/fn key0\(\) -> u32 \{.*\n/, '');
// the hairs that are not drawn as Gaussians; one that becomes a Gaussian as the view turns grows thin first
s = must(s, 'if (luck >= share) { cull(g0, g0 + cnt); return; }', `let last = share + (1.0 - share) * near();
    if (nv < -0.45 || luck < share || luck >= last) { return; }`);
s = must(s, 'thick = smoothstep(0.0, 0.2, 1.0 - luck / share);', 'thick = smoothstep(0.0, 0.05, luck - share) * select(smoothstep(0.0, 0.05, last - luck), 1.0, near() >= 1.0) / near();');
s = must(s, 'select(mix(F.lod, 1.0, face), F.pick_x * (1.0 + F.pick_y + 4.0 * smoothstep(0.025, 0.070, bitcast<f32>(sdata[sb + 29u]))), F.pick_x > 0.0)', 'near() + (1.0 - near()) * min(F.pick_x * (1.0 + F.pick_y + 4.0 * smoothstep(0.025, 0.070, bitcast<f32>(sdata[sb + 29u]))), 1.0)');
s = must(s, '@compute', `fn near() -> f32 { return clamp(0.0006 * F.intr.x / max(F.sortz.y - 1.6, 0.05), 0.4, 1.0); }\n@compute`);
s = must(s, 'open = openness(P, f32(hash32(r) & 1023u) * (6.2832 / 1024.0));', 'open = openness(P, 0.0);');
s = must(s, '@compute', '@group(0) @binding(18) var trained: texture_2d<f32>;\n@compute');
const PLACE = s + /* wgsl */`
  const SEG = ${POINTS - 1}u;
  var at: array<vec3<f32>, ${POINTS}>; var way: array<vec3<f32>, ${POINTS}>; var ink: array<f32, ${POINTS}>; var own: array<vec3<f32>, ${POINTS}>;
  var pos = vec3<f32>(0.0); at[0] = P;
  for (var j = 0u; j < SEG; j++) {
    let from_ = f32(j * cnt) * ${CUT} / f32(SEG); let to_ = f32((j + 1u) * cnt) * ${CUT} / f32(SEG); var rest = vec3<f32>(0.0); var got = 0.0; var tone = vec3<f32>(0.0);
    for (var i = u32(from_); i < min(cnt, u32(ceil(to_))); i++) {
      let part = min(to_, f32(i) + 1.0) - max(from_, f32(i)); let g = g0 + i; let one = part * oct_dec(gauss[3u * g]) * unpack2x16float(gauss[3u * g + 1u]).x; let u = (f32(i) + 0.5) / f32(cnt);
      rest += one; pos += rodrigues(kax, ang * 1.5 * (1.0 - (1.0 - u) * (1.0 - u)), one);
      let c = unpack4x8unorm(gauss[3u * g + 2u]); tone += part * c.xyz;
      let a = 1.0 - 0.386 * c.w; got += part * unpack2x16float(gauss[3u * g + 1u]).y * (1.0 - (1.0 - c.w) * a * a);
    }
    at[j + 1u] = rmul(M, pos) + P; way[j] = rest; ink[j] = 2.5 * got / (to_ - from_);
    own[j] = min(tone / (to_ - from_) * (1.0 + sbyte(sdata[sb + 26u], 3u) / 127.0), vec3<f32>(1.0));      // its trained colour here (with the hair's mean gain over the photographs)
  }
  let deep = normalize(at[1] - F.cam.xyz) * 0.35 * bitcast<f32>(sdata[sb + 29u]);
  if (sunk(at[1] - deep) && sunk(at[2] - deep) && sunk(at[SEG] - deep)) { return; }
  let n = atomicAdd(&scratch[1], 1u);
  if (n >= ${MAX}u) { return; }
  let wide = max(max(max(1.5 * ink[0] - 0.5 * ink[1], ink[1]), max(ink[2], ink[3])), 1e-6);
  pts[n] = vec4<f32>(wide, thick, bitcast<f32>((hash32(r ^ 0x51ed270bu) >> 8u) | 0x3f800000u), 0.0);
  way[SEG] = way[SEG - 1u];
  {      // Gaussians let several hairs through at once, an opaque hair shows alone: its colour as a whole goes most of the way to the coat's around it, else the coat is salt and pepper
    let hd = textureLoad(hairs, vec2<u32>(r & 1023u, r >> 10u), 0).x; let size = vec2<f32>(textureDimensions(trained));
    let coat_ = textureLoad(trained, min(vec2<u32>(vec2<f32>(f32(hd & 0xffffu), f32(hd >> 16u)) / 65535.0 * size), vec2<u32>(size) - 1u), 0).rgb;
    let go = ${CALM} * (coat_ - 0.25 * (evened(own[0], sb) + evened(own[1], sb) + evened(own[2], sb) + evened(own[3], sb))); for (var j = 0u; j < SEG; j++) { own[j] = evened(clamp(own[j] + go, vec3<f32>(0.0), vec3<f32>(1.0)), sb); }
  }
  own[SEG] = own[SEG - 1u];
  for (var j = 0u; j <= SEG; j++) {
    var col = 0.5 * (own[j] + own[max(j, 1u) - 1u]); let u = ${CUT} * f32(j) / f32(SEG); let m = at[j];
    if (lit) {
      let vw = normalize(F.cam.xyz - m); let bend = ang * 1.5 * (1.0 - (1.0 - u) * (1.0 - u));
      let along = select(way[j] + way[max(j, 1u) - 1u], way[0], j == 0u);
      let inner = exp(-1.3 * (1.0 - max(clamp(dot(rtmul(M, m - P), nrest) / tall, 0.0, 1.0), max(0.75 * u, 0.5))));
      let lp = (L.view * vec4<f32>(m, 1.0)).xyz;
      let lm = textureLoad(lightmap, clamp(vec2<i32>(lp.xy * ${SL.LMAP}.0), vec2<i32>(0), vec2<i32>(${SL.LMAP - 1})), 0);
      var light_ = tufts(trained_(col), sb); if (!ours) { light_ = mix(dyed(u, light_), light_, lid); }
      col = shown(furlight(light_, nw, rmul(M, rodrigues(kax, bend, along / max(length(along), 1e-9))), vw, inner, open, 0.0, reach(lm, lp.z), 0.0));
    }
    pts[${MAX}u + ${POINTS}u * n + j] = vec4<f32>(m, bitcast<f32>(pack4x8unorm(vec4<f32>(col, select(0.5 * (ink[max(j, 1u) - 1u] + ink[min(j, SEG - 1u)]), 1.5 * ink[0] - 0.5 * ink[1], j == 0u) / wide))));
  }
}
`;
const RIBBON = FRAME_STRUCT + /* wgsl */`
@group(0) @binding(0) var<uniform> F: Frame;
@group(0) @binding(1) var<storage, read> pts: array<vec4<f32>>;
struct VOut { @builtin(position) pos: vec4<f32>, @location(0) col: vec3<f32>, @location(1) part: f32, @location(2) @interpolate(flat) luck: f32 };
fn cam(p: vec3<f32>) -> vec3<f32> { return (F.view * vec4<f32>(p, 1.0)).xyz; }
fn px(t: vec3<f32>) -> vec2<f32> { return F.intr.xy * t.xy / max(t.z, F.sortz.z); }
@vertex
fn vs(@builtin(vertex_index) vi: u32, @builtin(instance_index) n: u32) -> VOut {
  let j = vi / 2u; let b = ${MAX}u + ${POINTS}u * n; let here = pts[b + j]; let hair = pts[n]; let t = cam(here.xyz);
  let d = px(cam(pts[b + min(j + 1u, ${POINTS - 1}u)].xyz)) - px(cam(pts[b + max(j, 1u) - 1u].xyz)); let l = length(d);
  let side = select(vec2<f32>(1.0, 0.0), vec2<f32>(-d.y, d.x) / max(l, 1e-6), l > 1e-6);
  let c = unpack4x8unorm(bitcast<u32>(here.w)); let real = hair.x * c.w * hair.y * F.intr.x / max(t.z, F.sortz.z); let w = max(real, ${MINPX});
  let q = F.intr.xy * t.xy + 0.5 * w * (f32(vi & 1u) * 2.0 - 1.0) * side * t.z; let near = F.sortz.z; let far = F.sortz.w;
  var o: VOut; o.col = c.xyz; o.part = real / w; o.luck = bitcast<f32>(hair.z) - 1.0;
  o.pos = vec4<f32>(2.0 * F.vp.z * q.x + (2.0 * F.intr.z * F.vp.z - 1.0) * t.z, -2.0 * F.vp.w * q.y - (2.0 * F.intr.w * F.vp.w - 1.0) * t.z, far / (far - near) * (t.z - near), t.z);
  return o;
}
struct FOut { @location(0) col: vec4<f32>, @builtin(sample_mask) mask: u32 };
@fragment
fn fs(v: VOut) -> FOut {
  let turn = u32(v.luck * 4096.0) & 3u; let h = fract(v.luck * 1024.0); var mask = 0u;
  for (var k = 0u; k < 4u; k++) { if (v.part * 4.0 > f32(k) + h) { mask |= 1u << ((k * 3u + turn) & 3u); } }
  return FOut(vec4<f32>(v.col, ${HAIR}), mask);
}
`;
export class Hairs {
  constructor(r) {
    this.r = r; const dev = r.device, B = GPUBufferUsage;
    const mod = (code, label) => { const m = dev.createShaderModule({ code, label }); m.getCompilationInfo().then((info) => { for (const x of info.messages) if (x.type === 'error') console.error(label, x.lineNum, x.message); }); return m; };
    this.pPlace = dev.createComputePipeline({ label: 'opaque hairs: place', layout: 'auto', compute: { module: mod(PLACE, 'opaque hairs: place'), entryPoint: 'main' } });
    const m = mod(RIBBON, 'opaque hairs');
    this.pDraw = dev.createRenderPipeline({ label: 'opaque hairs', layout: 'auto', vertex: { module: m, entryPoint: 'vs' }, fragment: { module: m, entryPoint: 'fs', targets: [{ format: r.format }] },
      primitive: { topology: 'triangle-strip', cullMode: 'none' }, depthStencil: { format: 'depth24plus', depthWriteEnabled: true, depthCompare: 'less' }, multisample: { count: SAMPLES } });
    this.pts = [0, 1].map(() => dev.createBuffer({ size: 16 * MAX * (POINTS + 1), usage: B.STORAGE }));
    this.args = [0, 1].map(() => dev.createBuffer({ size: 16, usage: B.STORAGE | B.INDIRECT | B.COPY_DST | B.COPY_SRC }));
    this.zero = dev.createBuffer({ size: 16, usage: B.COPY_SRC | B.COPY_DST }); dev.queue.writeBuffer(this.zero, 0, new Uint32Array([VERTS, 0, 0, 0]));
  }
  groups(trained) {
    const r = this.r, L = r.lt, E = L.envs[L.env], two = (f) => [0, 1].map(f);
    this.bgPlace = two((i) => r.bind(this.pPlace, [[0, r.bFrame[i]], [1, r.clip.bJoints], [2, r.bStrand], [3, r.bGauss], [4, r.bGst], [5, this.pts[i]], [7, this.args[i]], [8, r.texZ], [9, r.bSOut],
      [10, L.u], [11, L.hairs], [12, L.skins[L.skin]], [13, L.map], [16, E.gloss], [17, L.round], [18, trained], [19, L.coat], [20, L.seen]]));
    this.bgDraw = two((i) => r.bind(this.pDraw, [[0, r.bFrame[i]], [1, this.pts[i]]]));
  }
  place(enc, i) {
    enc.copyBufferToBuffer(this.zero, 0, this.args[i], 0, 16);
    const ps = enc.beginComputePass(); ps.setPipeline(this.pPlace); ps.setBindGroup(0, this.bgPlace[i]); ps.dispatchWorkgroups(Math.ceil(this.r.R / 64)); ps.end();
  }
  draw(rp, i) { rp.setPipeline(this.pDraw); rp.setBindGroup(0, this.bgDraw[i]); rp.drawIndirect(this.args[i], 0); }
}
