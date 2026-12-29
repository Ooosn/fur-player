// Medium, Low and Lowest: an undercoat and loose Gaussian hairs over it, about 100,000 Gaussians at Lowest (28 Dec, the author: 10w without thick hairs), more above (QUALITY, app.js).
// The undercoat is the body's surface raised to about half the coat's height. tools/underfur.py laid all 600,000 hairs on its
// texture: direction, height, colour and chance of the hair that is on top at each place. It is lit by the hairs' own formula
// (shaders_light.js, FURLIGHT) and sways with the kernels as the hairs do. The hairs kept over it stand where the coat is long
// and at the outline (STRANDS_LIT, STRANDS_OUTER); what lies below the undercoat is not drawn.
import { BODY, GSTATE } from './shaders.js?v=56';
import { RECC_WORDS, SPLAT2 } from './shaders_infra.js?v=56';
import * as SL from './shaders_light.js?v=101';
import { SAMPLES, OUTLINE, SPLAT as SPLAT_GRASS } from './grass.js?v=109';
import { Hairs } from './strands.js?v=52';

const head = BODY.slice(0, BODY.indexOf('fn skinned')).replace('@group(0) @binding(5) var<storage, read> brgb: array<u32>;', /* wgsl */`@group(0) @binding(5) var<storage, read> corner: array<u32>;
@group(0) @binding(6) var<storage, read> bn: array<u32>;
@group(0) @binding(7) var<storage, read> un: array<u32>;
@group(0) @binding(8) var<storage, read> gst: array<f32>;`);
const vertex = (tools) => head + tools + /* wgsl */`
fn rodrigues(k: vec3<f32>, ang: f32, v: vec3<f32>) -> vec3<f32> {
  let s = sin(ang); let c = cos(ang);
  return v * c + cross(k, v) * s + k * (dot(k, v) * (1.0 - c));
}
struct VOut { @builtin(position) @invariant pos: vec4<f32>, @location(0) z: f32, @location(1) uv: vec2<f32>, @location(2) n: vec3<f32>, @location(3) p: vec3<f32>,
              @location(4) rest: vec3<f32>, @location(5) m0: vec3<f32>, @location(6) m1: vec3<f32>, @location(7) m2: vec3<f32> };
@vertex
fn vs(@builtin(vertex_index) vi: u32) -> VOut {
  let v = bf[vi]; let b = 8u * v; let j = 6u * v;
  let q0 = vec3<f32>(bv[3u * v], bv[3u * v + 1u], bv[3u * v + 2u]); let n0 = oct_un(bn[v]);
  let hu = unpack2x16float(un[b]); let hair = vec3<f32>(bitcast<f32>(un[b + 1u]), bitcast<f32>(un[b + 2u]), bitcast<f32>(un[b + 3u]));
  // how far the kernels turn the coat here (the same turn as a hair's, strongest at its tip)
  var phi = vec3<f32>(0.0);
  if (F.bend == 1u) {
    for (var i = 0u; i < 4u; i++) {
      let o = ${GSTATE.phiw}u * F.K + 3u * ((un[b + 4u + i / 2u] >> (16u * (i % 2u))) & 0xffffu);
      phi += f32(byte(un[b + 6u], i)) / 255.0 * vec3<f32>(gst[o], gst[o + 1u], gst[o + 2u]);
    }
  }
  let ang = length(phi); let ax = phi / max(ang, 1e-12); let u = hu.y;
  let q = q0 + n0 * hu.x + rodrigues(ax, ang * 1.5 * (u - u * u / 3.0), hair) - hair;
  var p = vec3<f32>(0.0); var M = mat3x3<f32>(vec3<f32>(0.0), vec3<f32>(0.0), vec3<f32>(0.0));
  let ws = array<u32, 4>(bj[j + 2u], bj[j + 3u], bj[j + 4u], bj[j + 5u]);
  for (var i = 0u; i < 8u; i++) {
    let id = select(byte(bj[j + 1u], i - 4u), byte(bj[j], i), i < 4u); let w = unorm16(ws[i / 2u], i % 2u);
    if (w > 0.0) { let A = jrot(F.slot, id); p += w * (rmul(A, q) + jtr(F.slot, id)); M[0] += w * A[0]; M[1] += w * A[1]; M[2] += w * A[2]; }
  }
  let t = (F.view * vec4<f32>(p, 1.0)).xyz; let n = F.sortz.z; let f = F.sortz.w; let back = -ang * 1.5 * (1.0 - (1.0 - u) * (1.0 - u));
  var o: VOut;
  o.pos = vec4<f32>((2.0 * F.intr.x * F.vp.z) * t.x + (2.0 * F.intr.z * F.vp.z - 1.0) * t.z, -(2.0 * F.intr.y * F.vp.w) * t.y - (2.0 * F.intr.w * F.vp.w - 1.0) * t.z,
                    f / (f - n) * (t.z - n * t.z / (t.z + PUSH * hu.x)), t.z);
  o.z = t.z; o.p = p; o.n = rmul(M, n0); o.rest = q0;
  o.uv = vec2<f32>(f32(corner[vi] & 0xffffu), f32(corner[vi] >> 16u)) / 65535.0;
  o.m0 = rodrigues(ax, back, M[0]); o.m1 = rodrigues(ax, back, M[1]); o.m2 = rodrigues(ax, back, M[2]);      // rows of (body's turn x the coat's turn)
  return o;
}
@group(0) @binding(18) var fine: sampler;
`;
const EYES = /* wgsl */`
fn eyes_on(c0: vec3<f32>, own: vec3<f32>, v: VOut, n: vec3<f32>, shade: vec3<f32>) -> vec3<f32> {
  var c = c0;
  for (var i = 0u; i < 2u; i++) {                                                        // the eyes: a photograph on the mesh
    let d = L.eye[4u * i]; let away = length(v.rest - d.xyz) / d.w;
    if (away < 1.4) {
      let x = vec4<f32>(v.rest, 1.0); let at = vec2<f32>(dot(L.eye[4u * i + 1u], x), dot(L.eye[4u * i + 2u], x)) / dot(L.eye[4u * i + 3u], x);
      c = mix(c, lin3(textureSampleLevel(eyes, smooth_, at, 0.0).rgb) * (0.35 + 0.65 * shade)
          + 0.03 * textureSampleLevel(gloss, round_, mapuv(reflect(normalize(v.p - F.cam.xyz), n)), 0.0).rgb, clamp((1.4 - away) / 0.3, 0.0, 1.0));
    }
  }
  return c;
}
`;
const PLAIN = vertex(SL.OCT) + /* wgsl */`
@group(0) @binding(12) var colour: texture_2d<f32>;
@fragment
fn fs(v: VOut) -> @location(0) vec4<f32> { let c = textureSample(colour, fine, v.uv).rgb; return vec4<f32>(c, 1.0); }
`;
const FIRST = vertex(SL.OCT) + /* wgsl */`
struct FOut { @location(0) col: vec4<f32>, @location(1) z: vec4<f32> };
@fragment
fn fs(v: VOut) -> FOut { return FOut(vec4<f32>(0.0), vec4<f32>(v.z, 0.0, 0.0, 0.0)); }
`;
const HIDE = vertex(SL.OCT) + '@fragment\nfn fs(v: VOut) -> @location(0) vec4<f32> { return vec4<f32>(0.0); }\n';
const LIT = [['@location(7) m2: vec3<f32> };', '@location(7) m2: vec3<f32>, @location(8) air: vec3<f32> };'], ['  o.m0 = rodrigues(', '  o.air = air_at(v, M);\n  o.m0 = rodrigues(']]
  .reduce((t, [a, b]) => { if (!t.includes(a)) throw new Error('undercoat: ' + a); return t.replace(a, b); }, vertex(SL.LIGHT_STRUCT)) + /* wgsl */`
@group(0) @binding(9) var bodyz: texture_2d<f32>;
@group(0) @binding(10) var<uniform> L: Light;
@group(0) @binding(11) var hairmap: texture_2d<f32>;
@group(0) @binding(12) var colour: texture_2d<f32>;
@group(0) @binding(13) var lightmap: texture_2d<f32>;
@group(0) @binding(14) var smooth_: sampler;
@group(0) @binding(15) var eyes: texture_2d<f32>;
@group(0) @binding(16) var gloss: texture_2d<f32>;
@group(0) @binding(17) var round_: sampler;
` + SL.OPENNESS + SL.FURLIGHT + EYES + /* wgsl */`
@fragment
fn fs(v: VOut) -> @location(0) vec4<f32> {
  let h = textureSample(hairmap, fine, v.uv); let c = textureSample(colour, fine, v.uv);
  let n = normalize(v.n); let d = h.xyz * 2.0 - 1.0; let dirw = normalize(vec3<f32>(dot(v.m0, d), dot(v.m1, d), dot(v.m2, d)) + 1e-5 * n);
  // the direct light along the hairs that lie here, as the loose hairs take it piece by piece: a shadow's edge is soft on fur
  var light = 0.0;
  for (var i = -2; i <= 2; i++) { let q = (L.view * vec4<f32>(v.p + 0.006 * n + 0.012 * f32(i) * dirw, 1.0)).xyz; light += 0.2 * reach(textureSampleLevel(lightmap, smooth_, q.xy, 0.0), q.z); }
  let open = openness(v.p, 0.0); let inner = exp(-1.3 * (1.0 - h.a));
  let vw = normalize(F.cam.xyz - v.p);
  // seen from the side one looks into the coat, not on its lit tips
  let into = 0.65 + 0.35 * smoothstep(0.0, 0.5, dot(n, vw));
  air = v.air;
  let lit = into * furlight(lin3(c.rgb), n, dirw, vw, inner, open, (c.a * 255.0 - 144.0) / 60.0, light, 0.0);
  let on = v.air + sunon() * max((dot(n, L.dir.xyz) + 0.35) / 1.35, 0.0) * light;
  return vec4<f32>(shown(eyes_on(lit, c.rgb, v, n, (on + fill(on, L.sh[3].w)) * L.sh[3].w)), 1.0);
}
`;
// without the texture: the trained colours; its eyes are in them
const EYE = 'textureSampleLevel(eyes, smooth_, at, 0.0).rgb'; if (!LIT.includes(EYE)) throw new Error('undercoat: the eyes');
const LIT_OWN = [[`lin3(${EYE})`, 'trained_(own)'], [/ let at = vec2<f32>\(dot\(L\.eye.*/, ''], ['furlight(lin3(c.rgb)', 'furlight(trained_(c.rgb)'], ['let lit = into *', 'let lit ='], ['* L.sh[3].w)), 1.0)', '* L.sh[2].w)), 1.0)']]
  .reduce((t, [a, b]) => { const u = t.replace(a, b); if (u === t) throw new Error('undercoat: ' + a); return u; }, LIT);
// the hairs' splats sink softly into the undercoat
const sinking = (t) => {
  for (const [a, b] of [['struct VOut {', '@group(0) @binding(4) var bodyz: texture_2d<f32>;\n// the farthest around: on the undercoat\'s outline the hairs behind it still fill the pixel\nfn under(p: vec2<i32>) -> f32 { return max(textureLoad(bodyz, p + vec2<i32>(0, -1), 0).x, max(textureLoad(bodyz, p + vec2<i32>(-1, 1), 0).x, textureLoad(bodyz, p + vec2<i32>(1, 1), 0).x)); }\nstruct VOut { @location(3) @interpolate(flat) z: f32,'], ['  o.s = s;\n', `  o.s = s; o.z = bitcast<f32>(recc[${RECC_WORDS}u * g + 2u]);\n`],
    ['alpha = min(0.999, v.col.a * exp(-sigma));', 'alpha = min(0.999, v.col.a * exp(-sigma)) * clamp(1.0 - (v.z - under(vec2<i32>(v.pos.xy))) / F.abs_tol, 0.0, 1.0);']]) {
    if (!t.includes(a)) throw new Error('undercoat: ' + a); t = t.replace(a, b);
  }
  return t;
};
const HALVE = /* wgsl */`
@group(0) @binding(0) var from_: texture_2d<f32>;
@group(0) @binding(1) var s: sampler;
@vertex
fn vs(@builtin(vertex_index) i: u32) -> @builtin(position) vec4<f32> { return vec4<f32>(f32(i & 1u) * 4.0 - 1.0, f32(i >> 1u) * 4.0 - 1.0, 0.0, 1.0); }
@fragment
fn fs(@builtin(position) at: vec4<f32>) -> @location(0) vec4<f32> { return textureSampleLevel(from_, s, at.xy * 2.0 / vec2<f32>(textureDimensions(from_)), 0.0); }
`;
// four samples per pixel, laid over the picture: a smooth outline
const LAY = /* wgsl */`
@group(0) @binding(0) var col: texture_multisampled_2d<f32>;
` + OUTLINE + /* wgsl */`
@vertex
fn vs(@builtin(vertex_index) i: u32) -> @builtin(position) vec4<f32> { return vec4<f32>(f32(i & 1u) * 4.0 - 1.0, f32(i >> 1u) * 4.0 - 1.0, 0.0, 1.0); }
@fragment
fn fs(@builtin(position) at: vec4<f32>) -> @location(0) vec4<f32> {
  let c = outline(vec2<i32>(at.xy)).c;
  if (c.a == 0.0) { discard; }
  return c;
}
`;
const LEVELS = 5;

export class Under {
  // files: { hair, trained, <texture>: ImageBitmap, shape: bytes }
  constructor(r, files) {
    this.r = r; const dev = r.device, L = r.lt, T = GPUTextureUsage;
    const mod = (code, label) => {
      const m = dev.createShaderModule({ code, label });
      m.getCompilationInfo().then((info) => { for (const msg of info.messages) if (msg.type === 'error') console.error(label, msg.lineNum, msg.message); }); return m;
    };
    const format = r.format, many = { multisample: { count: SAMPLES } }, over = { srcFactor: 'one', dstFactor: 'one-minus-src-alpha' }, blend = { color: over, alpha: over };
    const pipe = (code, label, targets, depth, more = {}) => { const m = mod(code, label); return dev.createRenderPipeline({ label, layout: 'auto', vertex: { module: m, entryPoint: 'vs' },
      fragment: { module: m, entryPoint: 'fs', targets }, primitive: { topology: 'triangle-list', cullMode: 'none' }, ...(depth ? { depthStencil: depth } : {}), ...more }); };
    const depth = { format: 'depth24plus', depthWriteEnabled: true, depthCompare: 'less-equal' };
    this.pFirst = pipe('const PUSH = 0.0;\n' + FIRST, 'undercoat: depth', [{ format, writeMask: 0 }, { format: 'r32float' }], depth);
    this.pHide = pipe('const PUSH = 0.0;\n' + HIDE, 'undercoat hides the grass', [{ format, writeMask: 0 }], depth, many);
    // drawn, its depth is the skin's: the short hairs show down to the skin (one cut off where it leaves the raised surface is a loose spike)
    const low = (code) => 'const PUSH = 1.0;\n' + code;
    this.pPlain = pipe(low(PLAIN), 'undercoat: trained colours', [{ format }], depth, many);
    this.pLit = pipe(low(LIT), 'undercoat, lit', [{ format }], depth, many);
    this.pOwn = pipe(low(LIT_OWN), 'undercoat, lit, trained colours', [{ format }], depth, many);
    this.pLay = pipe(LAY, 'undercoat: lay', [{ format, blend }]);
    this.pStr = dev.createComputePipeline({ label: 'loose hairs', layout: 'auto', compute: { module: mod(SL.STRANDS_OUTER, 'loose hairs'), entryPoint: 'main' } });
    const splat = (code, label, compare) => { const m = mod(sinking(code), label); return dev.createRenderPipeline({ label, layout: 'auto', vertex: { module: m, entryPoint: 'vs' },
      fragment: { module: m, entryPoint: 'fs', targets: [{ format, blend }] }, primitive: { topology: 'triangle-strip' }, depthStencil: { format: 'depth24plus', depthWriteEnabled: false, depthCompare: compare } }); };
    this.pFur = splat(SPLAT2, 'loose hairs: splat', 'always'); this.pFurGrass = splat(SPLAT_GRASS, 'loose hairs: splat, grass', 'less-equal');
    const half = pipe(HALVE, 'half', [{ format: 'rgba8unorm' }]), enc = dev.createCommandEncoder();
    const picture = (bmp) => {
      const size = [bmp.width, bmp.height], t = dev.createTexture({ size, format: 'rgba8unorm', mipLevelCount: LEVELS, usage: T.TEXTURE_BINDING | T.COPY_DST | T.RENDER_ATTACHMENT });
      dev.queue.copyExternalImageToTexture({ source: bmp }, { texture: t }, size);
      for (let k = 1; k < LEVELS; k++) {
        const view = (l) => t.createView({ baseMipLevel: l, mipLevelCount: 1 }), rp = enc.beginRenderPass({ colorAttachments: [{ view: view(k), loadOp: 'clear', storeOp: 'store' }] });
        rp.setPipeline(half); rp.setBindGroup(0, dev.createBindGroup({ layout: half.getBindGroupLayout(0), entries: [{ binding: 0, resource: view(k - 1) }, { binding: 1, resource: L.sampler }] })); rp.draw(3); rp.end();
      }
      return t;
    };
    this.tex = Object.fromEntries(Object.entries(files).filter(([k]) => k !== 'shape').map(([k, b]) => [k, picture(b)]));
    dev.queue.submit([enc.finish()]);
    this.shape = r.mk(new Uint32Array(files.shape));
    this.fine = dev.createSampler({ magFilter: 'linear', minFilter: 'linear', mipmapFilter: 'linear', maxAnisotropy: 8 });
    this.hairs = new Hairs(r); this.groups();
  }
  // the groups that change with the clip, the window, the texture or the environment
  groups() {
    const r = this.r, L = r.lt; if (!r.clip || !r.texZ) return;
    const J = r.clip.bJoints, E = L.envs[L.env], shape = [[1, J], [2, r.bBodyV], [3, r.bBodyJ], [4, r.bBodyF], [5, L.corner], [6, L.bn], [7, this.shape], [8, r.bGst]];
    const two = (f) => [0, 1].map(f); this.hairs.groups(this.tex.trained);
    this.bgFirst = two((i) => r.bind(this.pFirst, [[0, r.bFrame[i]], ...shape]));
    this.bgHide = two((i) => r.bind(this.pHide, [[0, r.bFrame[i]], ...shape]));
    this.bgPlain = two((i) => r.bind(this.pPlain, [[0, r.bFrame[i]], ...shape, [12, this.tex.trained], [18, this.fine]]));
    this.bgLit = two((i) => r.bind(this.pLit, [[0, r.bFrame[i]], ...shape, [9, r.texZ], [10, L.u], [11, this.tex.hair], [12, this.tex[L.skin]], [13, L.map], [14, L.sampler], [15, L.eyes], [16, E.gloss], [17, L.round], [18, this.fine], [20, L.seen]]));
    this.bgOwn = two((i) => r.bind(this.pOwn, [[0, r.bFrame[i]], ...shape, [9, r.texZ], [10, L.u], [11, this.tex.hair], [12, this.tex.trained], [13, L.map], [14, L.sampler], [16, E.gloss], [17, L.round], [18, this.fine], [20, L.seen]]));
    const splats = (p) => two((i) => r.bind(p, [[0, r.bFrame[i]], [1, r.bRecG], [2, r.bRecC], [3, r.bSorted], [4, r.texZ]]));
    this.bgFur = splats(this.pFur); this.bgFurGrass = splats(this.pFurGrass);
    this.bgStr = two((i) => r.bind(this.pStr, [[0, r.bFrame[i]], [1, J], [2, r.bStrand], [3, r.bGauss], [4, r.bGst], [5, r.bRecG], [6, r.bRecC], [7, r.bScratch], [8, r.texZ], [9, r.bSOut], [11, L.hairs]]));
  }
  // in the backdrop's pass: the depth
  first(rp, i) { rp.setPipeline(this.pFirst); rp.setBindGroup(0, this.bgFirst[i]); rp.draw(this.r.bodyF.length); }
  // the grass has pictures with four samples per pixel already; it clears them after this
  targets(W, H) {
    if (this.W === W && this.H === H) return; this.W = W; this.H = H; for (const t of [this.col4, this.z4]) if (t) t.destroy();
    const make = (format) => this.r.device.createTexture({ size: [W, H], format, sampleCount: SAMPLES, usage: GPUTextureUsage.RENDER_ATTACHMENT | GPUTextureUsage.TEXTURE_BINDING }); this.col4 = make(this.r.format); this.z4 = make('depth24plus');
  }
  // the surface with opaque hairs on it (strands.js), in a pass with four samples per pixel; the hairs first: they hide most of the surface
  coat(rp, i, lit) { this.hairs.draw(rp, i); this.surface(rp, i, lit); }
  surface(rp, i, lit) { rp.setPipeline(!lit ? this.pPlain : this.own ? this.pOwn : this.pLit); rp.setBindGroup(0, (!lit ? this.bgPlain : this.own ? this.bgOwn : this.bgLit)[i]); rp.draw(this.r.bodyF.length); }
  // after it: the colours; the light needs the whole depth (the dark between the legs)
  draw(enc, i, view, sx, sw, lit, hairs) {
    const r = this.r, T = r.grass || this; T.targets(r.W, r.H);
    if (this.laid !== T.col4) { this.laid = T.col4; this.bgLay = r.bind(this.pLay, [[0, T.col4]]); }
    const rp = enc.beginRenderPass({ colorAttachments: [{ view: T.col4.createView(), clearValue: [0, 0, 0, 0], loadOp: 'clear', storeOp: 'store' }],
      depthStencilAttachment: { view: T.z4.createView(), depthClearValue: 1, depthLoadOp: 'clear', depthStoreOp: 'discard' } });
    rp.setScissorRect(sx, 0, sw, r.H); if (hairs) this.coat(rp, i, lit); else this.surface(rp, i, lit); rp.end();
    const lp = enc.beginRenderPass({ colorAttachments: [{ view, loadOp: 'load', storeOp: 'store' }] });
    lp.setScissorRect(sx, 0, sw, r.H); lp.setPipeline(this.pLay); lp.setBindGroup(0, this.bgLay); lp.draw(3); lp.end();
  }
}
