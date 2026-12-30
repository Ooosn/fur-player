// The moving undercoat: 150,000 short hairs between the long ones (data/short.bin, tools/short_fur.py). Each is the mean of three
// neighbouring hairs' lower part, taken from their present, bent state, so it swings, is stroked and is blown with them: it has no
// dynamics of its own. Drawn once per picture as a tapering triangle, after the body and before the Gaussians, which cover it.
// The three hairs are among those drawn at every quality level: nothing more is simulated for them.
// Not at the two lowest levels: these have an undercoat of their own (under.js, strands.js).
import { GSTATE, STRANDS, STRAND_STRIDE } from './shaders.js?v=56';
import * as SL from './shaders_light.js?v=105';

const LONG = '0.4', WIDE = '0.45', THIN = '0.65';      // length and width against the hairs around them; the least half width drawn (px): a thinner one is drawn fainter
const cut = (s, a, b) => { const i = s.indexOf(a), j = s.indexOf(b, i); if (i < 0 || j < 0) throw new Error('short: ' + a); return s.slice(i, j); };
const HEAD = cut(STRANDS, '', '@group(0) @binding(5)');      // helpers, Frame, joints, sdata, gauss, gst
const PLACE = HEAD + /* wgsl */`
@group(0) @binding(5) var<storage, read> data: array<vec4<f32>>;
@group(0) @binding(6) var<storage, read_write> pts: array<vec4<f32>>;
@group(0) @binding(8) var bodyz: texture_2d<f32>;
@group(0) @binding(9) var<storage, read> sout: array<vec4<f32>>;
@group(0) @binding(10) var<uniform> L: Light;
@group(0) @binding(11) var hairs: texture_2d<u32>;
@group(0) @binding(12) var skin: texture_2d<f32>;
@group(0) @binding(13) var lightmap: texture_2d<f32>;
@group(0) @binding(16) var gloss: texture_2d<f32>;
@group(0) @binding(17) var round_: sampler;
@group(0) @binding(19) var coat: texture_2d<f32>;
` + cut(STRANDS, 'fn jrot(', 'const NB: u32') + cut(STRANDS, 'fn oct_dec(', 'fn sh_gain(') + SL.LIGHT_STRUCT + SL.OPENNESS + SL.FURLIGHT + cut(SL.STRANDS_LIT, 'var<private> run:', 'fn cull(g0') + /* wgsl */`
// the lower part of hair r from its root to there, bent as it is now (in its root's rest frame)
fn lower(r: u32) -> vec3<f32> {
  let sb = r * ${STRAND_STRIDE}u; let g0 = sdata[sb]; let cnt = sdata[sb + 1u] & 255u; var fr = vec3<f32>(0.0);
  if (F.bend == 1u && F.smode == 1u) { fr = sout[r].xyz; } else if (F.bend == 1u) {
    var sum = 0.0;
    for (var i = 0u; i < 16u; i++) {
      let w = f32(byte(sdata[sb + 19u + i / 4u], i % 4u)); if (w == 0.0) { continue; }
      let o = ${GSTATE.phiw}u * F.K + 3u * ((sdata[sb + 11u + i / 2u] >> (16u * (i % 2u))) & 0xffffu);
      fr += w * vec3<f32>(gst[o], gst[o + 1u], gst[o + 2u]); sum += w;
    }
    fr /= max(sum, 1e-9);
  }
  let ang = length(fr); let kax = fr / max(ang, 1e-12); let last = ${LONG} * f32(cnt); var d = vec3<f32>(0.0);
  for (var j = 0u; j < min(cnt, u32(ceil(last))); j++) {
    let u = (f32(j) + 0.5) / f32(cnt);
    d += rodrigues(kax, ang * 1.5 * (1.0 - (1.0 - u) * (1.0 - u)), oct_dec(gauss[3u * (g0 + j)]) * unpack2x16float(gauss[3u * (g0 + j) + 1u]).x) * min(last - f32(j), 1.0);
  }
  return d;
}
@compute @workgroup_size(64)
fn main(@builtin(global_invocation_id) gid: vec3<u32>) {
  let n = gid.x; if (3u * n >= arrayLength(&data)) { return; }
  let a = data[3u * n]; let b = data[3u * n + 1u]; let w = data[3u * n + 2u]; let r = u32(b.x); let sb = r * ${STRAND_STRIDE}u;
  let sk = skin8(F.slot, sdata[sb + 5u], sdata[sb + 6u], sdata[sb + 7u], sdata[sb + 8u], sdata[sb + 9u], sdata[sb + 10u], a.xyz); let M = polar3(sk.M); let P = sk.base;
  let hd = textureLoad(hairs, vec2<u32>(r & 1023u, r >> 10u), 0); let nrest = oct_un(hd.y); let nw = normalize(rmul(M, nrest)); let vw = normalize(F.cam.xyz - P);
  if (dot(nw, vw) < -0.5) { pts[2u * n] = vec4<f32>(0.0); return; }      // the far side of the animal
  let rest = w.x * lower(r) + w.y * lower(u32(b.y)) + w.z * lower(u32(b.z)); let tip = rmul(M, rest);
  var col = unpack4x8unorm(u32(b.w)).xyz;
  let ours = F.colour_mode == ${SL.OWN}u;
  if (ours || F.colour_mode == ${SL.LIT}u) {
    let m = P + 0.5 * tip; let u = 0.5 * ${LONG}; var albedo = trained_(col);
    if (!ours) {
      let size = vec2<f32>(textureDimensions(skin));
      run_from(r, lin3(textureLoad(skin, min(vec2<u32>(vec2<f32>(f32(hd.x & 0xffffu), f32(hd.x >> 16u)) / 65535.0 * size), vec2<u32>(size) - 1u), 0).rgb)); albedo = dyed(u, albedo);
    }
    air = air_at(hd.w, M);
    let inner = exp(-1.3 * (1.0 - max(clamp(0.5 * dot(rest, nrest) / unpack2x16float(hd.z & 0xffffu).x, 0.0, 1.0), 0.75 * u)));
    let lp = (L.view * vec4<f32>(m, 1.0)).xyz; let lm = textureLoad(lightmap, clamp(vec2<i32>(lp.xy * ${SL.LMAP}.0), vec2<i32>(0), vec2<i32>(${SL.LMAP - 1})), 0);
    col = shown(furlight(albedo, nw, tip / max(length(tip), 1e-9), vw, inner, openness(P, f32(hash32(n) & 1023u) * (6.2832 / 1024.0)), 0.0, reach(lm, lp.z), 0.0));
  }
  pts[2u * n] = vec4<f32>(P, a.w * ${WIDE}); pts[2u * n + 1u] = vec4<f32>(P + tip, bitcast<f32>(pack4x8unorm(vec4<f32>(col, 0.0))));
}
`;
// For a trained undercoat, keep the exported rest vector, thickness and length jitter.
// Blend the current bends of its three parents at the mean of the lower arc.
const trainedPlace = () => {
  const start = PLACE.indexOf('  let ang = length(fr);'), end = PLACE.indexOf('@compute', start);
  return (PLACE.slice(0, start) + '  return fr;\n}\n' + PLACE.slice(end))
    .replaceAll('3u * n', '4u * n')
    .replace('let rest = w.x * lower', 'let bend = w.x * lower')
    .replace('let tip = rmul(M, rest);', `
  let strand = data[4u * n + 3u];
  let u0 = clamp(strand.w, 0.0, 1.0);
  let ang = length(bend);
  let rest = rodrigues(bend / max(ang, 1e-12), ang * 1.5 * u0 * (1.0 - u0 / 3.0), strand.xyz);
  let tip = rmul(M, rest);`)
    .replace('a.w * ' + WIDE, 'a.w');
};
const DRAW = cut(STRANDS, 'struct Frame', '@group(0)') + /* wgsl */`
@group(0) @binding(0) var<uniform> F: Frame;
@group(0) @binding(1) var<storage, read> pts: array<vec4<f32>>;
@group(0) @binding(8) var bodyz: texture_2d<f32>;
struct VOut { @builtin(position) pos: vec4<f32>, @location(0) @interpolate(flat) col: vec4<f32> };
@vertex
fn vs(@builtin(vertex_index) vi: u32, @builtin(instance_index) n: u32) -> VOut {
  let a = pts[2u * n]; let b = pts[2u * n + 1u]; let p = (F.view * vec4<f32>(a.xyz, 1.0)).xyz; let q = (F.view * vec4<f32>(b.xyz, 1.0)).xyz; var o: VOut;
  if (a.w <= 0.0 || min(p.z, q.z) < F.sortz.z) { o.pos = vec4<f32>(-3.0, -3.0, 1.0, 1.0); return o; }
  let from_ = F.intr.xy * p.xy / p.z + F.intr.zw; let to_ = F.intr.xy * q.xy / q.z + F.intr.zw; let e = to_ - from_; let real = a.w * F.intr.x / p.z; let w = max(real, ${THIN});
  let at = select(from_ + select(-w, w, vi == 0u) * vec2<f32>(-e.y, e.x) / max(length(e), 1e-6), to_, vi == 2u); let z = select(p.z, q.z, vi == 2u); let near = F.sortz.z; let far = F.sortz.w;
  o.pos = vec4<f32>((2.0 * at.x * F.vp.z - 1.0) * z, (1.0 - 2.0 * at.y * F.vp.w) * z, far / (far - near) * (z - near), z);
  o.col = vec4<f32>(unpack4x8unorm(bitcast<u32>(b.w)).xyz, 1.0) * (real / w);
  return o;
}
@fragment
fn fs(v: VOut) -> @location(0) vec4<f32> {
  if (1.0 / v.pos.w > textureLoad(bodyz, vec2<i32>(v.pos.xy), 0).x + 0.001) { discard; }      // behind the body (with grass the depth of this pass holds the grass alone)
  return v.col;
}
`;
export class Short {
  constructor(r, file) {
    this.r = r; const dev = r.device, B = GPUBufferUsage, over = { srcFactor: 'one', dstFactor: 'one-minus-src-alpha', operation: 'add' }; const trained = r.man.files.short.shape[1] === 16; this.count = file.byteLength / (trained ? 64 : 48); this.data = r.mk(new Float32Array(file));
    const mod = (code, label) => { const m = dev.createShaderModule({ code, label }); m.getCompilationInfo().then((info) => { for (const x of info.messages) if (x.type === 'error') console.error(label, x.lineNum, x.message); }); return m; };
    this.pPlace = dev.createComputePipeline({ label: 'short hairs: place', layout: 'auto', compute: { module: mod(trained ? trainedPlace() : PLACE, 'short hairs: place'), entryPoint: 'main' } });
    const m = mod(DRAW, 'short hairs');
    this.pDraw = dev.createRenderPipeline({ label: 'short hairs', layout: 'auto', vertex: { module: m, entryPoint: 'vs' }, fragment: { module: m, entryPoint: 'fs', targets: [{ format: r.format, blend: { color: over, alpha: over } }] },
      primitive: { topology: 'triangle-list', cullMode: 'none' }, depthStencil: { format: 'depth24plus', depthWriteEnabled: false, depthCompare: 'less-equal' } });
    this.pts = [0, 1].map(() => dev.createBuffer({ size: 32 * this.count, usage: B.STORAGE }));
  }
  groups() {
    const r = this.r, L = r.lt, two = (f) => [0, 1].map(f);
    this.bgPlace = two((i) => r.bind(this.pPlace, [[0, r.bFrame[i]], [1, r.clip.bJoints], [2, r.bStrand], ...(r.man.files.short.shape[1] === 16 ? [] : [[3, r.bGauss]]), [4, r.bGst], [5, this.data], [6, this.pts[i]], [8, r.texZ], [9, r.bSOut],
      [10, L.u], [11, L.hairs], [12, L.skins[L.skin]], [13, L.map], [16, L.envs[L.env].gloss], [17, L.round], [19, L.coat], [20, L.seen]]));
    this.bgDraw = two((i) => r.bind(this.pDraw, [[0, r.bFrame[i]], [1, this.pts[i]], [8, r.texZ]]));
  }
  place(enc, i) { const ps = enc.beginComputePass(); ps.setPipeline(this.pPlace); ps.setBindGroup(0, this.bgPlace[i]); ps.dispatchWorkgroups(Math.ceil(this.count / 64)); ps.end(); }
  draw(rp, i) { rp.setPipeline(this.pDraw); rp.setBindGroup(0, this.bgDraw[i]); rp.draw(3, this.count); }
}
