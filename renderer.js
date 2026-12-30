// Everything on the GPU: buffers, pipelines, the guide dynamics, and one frame of drawing (one or two screen
// regions, each with its own view: fur render, Gaussians or kernels). No DOM here.
import * as S from './shaders.js?v=56';
// SH0 learns the visible eye and nose texture in the skin atlas. Sample it on
// the animated mesh, at the regular body depth, before the coat is drawn.
function faceBody(source, lit) {
  const code = source.replace('struct VOut {', `
@group(0) @binding(7) var<storage, read> faceCorner: array<u32>;
@group(0) @binding(8) var faceTex: texture_2d<f32>;
@group(0) @binding(9) var faceSampler: sampler;
struct VOut { @location(6) faceUV: vec2<f32>,`)
    .replace('var o: VOut;', 'var o: VOut; o.faceUV = unpack2x16unorm(faceCorner[vi]);');
  const at = 'let feature = textureSampleLevel(faceTex, faceSampler, v.faceUV, 0.0); ';
  if (lit) return code.replace('let c = trained_(v.own) * shade;', at +
    'let c = mix(trained_(v.own) * shade, trained_(feature.rgb) * (0.35 + 0.65 * shade), feature.a);');
  return code.replace('o.col = vec4<f32>(v.col, 1.0);', at +
    'o.col = vec4<f32>(mix(v.col, feature.rgb, select(0.0, feature.a, F.under == 1u)), 1.0);');
}
const faceEntries = (lt) => lt?.learnedFace ? [[7, lt.corner], [8, lt.learnedFace], [9, lt.sampler]] : [];

import * as S2 from './shaders_infra.js?v=56';
import * as SL from './shaders_light.js?v=105';
import { Grass } from './grass.js?v=113';
import { Under } from './under.js?v=74';
import { Short } from './short.js?v=18';
import { rebuild } from './dyn.js?v=24';
import { SKIN_DEFAULT } from './skin.js?v=24';
import { prepareClip } from './clip.js?v=2';
import { buildFree } from './free.js?v=25';

export const HOLD = 45;                  // rest frames after a clip, the fur settles (motion_run.py --extra-rest-frames 45)
const DSTRIDE = 256;                     // dynamic uniform stride
const FRAME_BYTES = 336;
const DEPTH_WIN = 15;                    // body-depth window read back under the pointer (pixels, odd)

const HEAD = [13, 14];

function buildStrandData(man, f) {
  const R = man.counts.roots;
  const goff = new Uint32Array(f.strand_goff);
  const q = new Uint32Array(f.strand_q);
  const jn = new Uint32Array(f.strand_joints);
  const gd = new Uint32Array(f.strand_guides);
  const sh = new Uint32Array(f.strand_sh);
  const fr = new Uint32Array(f.strand_frame);
  const d = new Uint32Array(R * S.STRAND_STRIDE), tint = f.tint && new Uint32Array(f.tint);
  for (let r = 0; r < R; r++) {
    const b = r * S.STRAND_STRIDE;
    d[b] = goff[r]; d[b + 1] = goff[r + 1] - goff[r] | (tint ? tint[r] << 8 : 0);
    d[b + 2] = q[3 * r]; d[b + 3] = q[3 * r + 1]; d[b + 4] = q[3 * r + 2];
    for (let k = 0; k < 6; k++) d[b + 5 + k] = jn[6 * r + k];
    for (let k = 0; k < 12; k++) d[b + 11 + k] = gd[12 * r + k];
    for (let k = 0; k < 4; k++) d[b + 23 + k] = sh[4 * r + k];
    d[b + 27] = fr[2 * r]; d[b + 28] = fr[2 * r + 1];
  }
  const gw = new Uint32Array(f.gauss), df = new Float32Array(d.buffer);
  const h16 = new Float32Array(65536); for (let h = 0; h < 65536; h++) h16[h] = f16(h);
  for (let r = 0; r < R; r++) {
    let reach = 0, lmax = 0, wmax = 0;
    for (let g = goff[r]; g < goff[r + 1]; g++) {
      const w = gw[3 * g + 1], l = Math.abs(h16[w & 0xffff]), wd = Math.abs(h16[w >>> 16]);
      reach += l; if (l > lmax) lmax = l; if (wd > wmax) wmax = wd;
    }
    const b = r * S.STRAND_STRIDE;
    df[b + 29] = reach; df[b + 30] = lmax; df[b + 31] = wmax;
  }
  // the head: hairs that follow its two joints (the skeleton's, the same 39 for every animal), 0..255, less towards the neck
  const face = new Uint8Array(R);
  for (let r = 0; r < R; r++) {
    let s = 0; for (let i = 0; i < 8; i++) if (HEAD.includes((jn[6 * r + (i >> 2)] >>> (8 * (i & 3))) & 255)) s += (jn[6 * r + 2 + (i >> 1)] >>> (16 * (i & 1))) & 0xffff;
    const t = Math.min(1, Math.max(0, (s / 65535 - 0.3) / 0.6)); face[r] = Math.round(255 * t * t * (3 - 2 * t));
  }
  // in the low byte of the widest width (rounded up): every shader has it at hand; so is the lightness around the hair (tint.bin) in that of the longest piece
  for (let r = 0; r < R; r++) { const b = r * S.STRAND_STRIDE + 31; d[b] = ((d[b] & ~255) + 256 + face[r]) >>> 0; d[b - 1] = ((d[b - 1] & ~255) + 256 + ((tint && tint[r] >>> 24) || 128)) >>> 0; }
  return { d, goff };
}

const f16 = (h) => { const s = (h & 0x8000) ? -1 : 1, e = (h >> 10) & 31, m = h & 1023; return e === 0 ? s * m * 2 ** -24 : s * (1 + m / 1024) * 2 ** (e - 15); };

export class FurRenderer {
  static async create(adapter, man, files, canvas) {
    const lim = adapter.limits;
    const R = man.counts.roots, N = man.counts.gaussians;
    // ?infra=1 (default): the v24 draw; 0: the v23 draw; ab: both (switch with fur.rnd.infra) for A/B checks.
    // ?limits=default: ask for WebGPU's default limits only (what every phone has), to check the v24 draw fits them.
    // ?timing (or ?infra=ab): GPU timestamps per pass (fur.bench) and frame capture (fur.rnd.grab); off by default.
    const q = new URLSearchParams(location.search);
    const mode = q.get('infra') ?? '1';
    const debug = mode === 'ab' || q.has('timing');
    const paths = mode === 'ab' ? ['v23', 'v24'] : mode === '0' ? ['v23'] : ['v24'];
    const defaults = q.get('limits') === 'default';
    const rec = paths.includes('v23') ? N * 32 : Math.max(N * 4 * S2.RECG_WORDS, (S2.keyBase(N) + N) * 4);
    const need = Math.max(rec, R * S.STRAND_STRIDE * 4, files.gauss.byteLength);
    if (defaults && need > 128 * 1024 * 1024) { const e = new Error('buffer limit'); e.code = 'tooBig'; e.need = Math.round(need / 1e6); e.have = 134; throw e; }
    if (lim.maxStorageBufferBindingSize < need || lim.maxBufferSize < need) {
      const e = new Error('buffer limit'); e.code = 'tooBig'; e.need = Math.round(need / 1e6); e.have = Math.round(lim.maxStorageBufferBindingSize / 1e6); throw e;
    }
    const feats = adapter.features.has('float32-filterable') ? ['float32-filterable'] : [];
    if (debug && adapter.features.has('timestamp-query')) feats.push('timestamp-query');
    const device = await adapter.requestDevice({ requiredFeatures: feats, requiredLimits: defaults ? {} : {
      maxStorageBufferBindingSize: lim.maxStorageBufferBindingSize, maxBufferSize: lim.maxBufferSize,
      maxStorageBuffersPerShaderStage: Math.min(lim.maxStorageBuffersPerShaderStage, 10),
      maxComputeWorkgroupsPerDimension: lim.maxComputeWorkgroupsPerDimension } });
    const r = new FurRenderer();
    r.paths = paths; r.infra = paths.includes('v24'); r.defaults = defaults; r.debug = debug; r.exact = q.get('blend') !== '8';
    await r.init(device, man, files, canvas);
    return r;
  }

  async init(device, man, files, canvas) {
    this.device = device; this.man = man; this.files = files;
    const R = this.R = man.counts.roots, N = this.N = man.counts.gaussians, K = this.K = man.guides.count;
    this.ctx = canvas.getContext('webgpu');
    // the hairs' thin layers add up in 16-bit floats; rounded to 8 bits after every layer, grey fur sticks at one flat grey
    this.shown = navigator.gpu.getPreferredCanvasFormat(); this.format = this.exact ? 'rgba16float' : this.shown;
    this.canvas = canvas; this.W = canvas.width; this.H = canvas.height; this.takeCanvas();
    const BU = GPUBufferUsage;
    this.BU = BU;
    const mk = (data, usage = BU.STORAGE) => {
      const b = device.createBuffer({ size: Math.max(16, Math.ceil(data.byteLength / 4) * 4), usage: usage | BU.COPY_DST, mappedAtCreation: true });
      new Uint8Array(b.getMappedRange()).set(new Uint8Array(data.buffer, data.byteOffset, data.byteLength)); b.unmap(); return b;
    };
    const empty = (size, usage = BU.STORAGE) => device.createBuffer({ size: Math.max(16, size), usage: usage | BU.COPY_DST | BU.COPY_SRC });
    this.mk = mk; this.empty = empty;
    // static data
    const { d: strandData, goff } = buildStrandData(man, files);
    this.strandData = strandData; this.goff = goff; this.shortFile = files.short;
    this.gauss = new Uint32Array(files.gauss);
    // colours for the fur no training view saw (tools/fill): applied by default, switchable
    this.repair = null;
    if (files.repair_gauss && files.repair_sh) {
      const pg = new Uint32Array(files.repair_gauss), ps = new Uint32Array(files.repair_sh);
      const n = pg.length / 2, m = ps.length / 5;
      const gi = new Uint32Array(n), gNew = new Uint32Array(n), gOld = new Uint32Array(n);
      for (let k = 0; k < n; k++) { gi[k] = pg[2 * k]; gNew[k] = pg[2 * k + 1]; gOld[k] = this.gauss[3 * gi[k] + 2]; }
      const si = new Uint32Array(m), sNew = new Uint32Array(4 * m), sOld = new Uint32Array(4 * m);
      for (let k = 0; k < m; k++) {
        si[k] = ps[5 * k];
        for (let c = 0; c < 4; c++) { sNew[4 * k + c] = ps[5 * k + 1 + c]; sOld[4 * k + c] = strandData[si[k] * S.STRAND_STRIDE + 23 + c]; }
      }
      this.repair = { gi, gNew, gOld, si, sNew, sOld, on: false, skin: files.repair_body && new Uint32Array(files.repair_body), skin0: new Uint32Array(files.body_rgb) };
      this.applyRepair(true, false);
    }
    this.bStrand = mk(strandData);
    this.bGauss = mk(this.gauss);
    this.gstatic = new Float32Array(files.guide_static);
    this.bGstatic = mk(this.gstatic);
    this.bGjoints = mk(new Uint32Array(files.guide_joints));
    this.nb = { row: new Uint32Array(files.guide_nb_row), ids: new Uint32Array(files.guide_nb_ids), w: new Float32Array(files.guide_nb_w) };
    this.bNbRow = mk(this.nb.row); this.bNbIds = mk(this.nb.ids); this.bNbW = mk(this.nb.w);
    this.bSdfT = mk(new Uint32Array(files.sdf_table));
    this.bSdfB = mk(new Uint32Array(files.sdf_bricks));
    const sdfU = new ArrayBuffer(64); {
      const i = new Int32Array(sdfU), f = new Float32Array(sdfU), s = man.sdf;
      i[0] = s.dims[0]; i[1] = s.dims[1]; i[2] = s.dims[2]; i[3] = s.bricks[0]; i[4] = s.bricks[1]; i[5] = s.bricks[2];
      f[6] = s.step; f[7] = s.band; f[8] = s.lo[0]; f[9] = s.lo[1]; f[10] = s.lo[2]; f[11] = s.ext[0]; f[12] = s.ext[1]; f[13] = s.ext[2];
    }
    this.bSdfU = mk(new Uint8Array(sdfU), BU.UNIFORM);
    this.bodyV = new Float32Array(files.body_v);
    this.bodyF = new Uint32Array(files.body_f);
    this.bBodyV = mk(this.bodyV); this.bBodyJ = mk(new Uint32Array(files.body_joints));
    this.bBodyF = mk(this.bodyF); this.bBodyRgb = mk(this.repair?.skin || new Uint32Array(files.body_rgb));
    let zmin = Infinity; for (let i = 2; i < this.bodyV.length; i += 3) zmin = Math.min(zmin, this.bodyV[i]);
    this.groundZ = zmin;
    const g = { K, hlen: new Float32Array(K), ca0: new Float32Array(K), sa0: new Float32Array(K) };
    for (let k = 0; k < K; k++) { g.hlen[k] = this.gstatic[k * 28 + 25]; g.ca0[k] = this.gstatic[k * 28 + 26]; g.sa0[k] = this.gstatic[k * 28 + 27]; }
    this.g = g;
    this.rig = man.rig_joints;
    // dynamic buffers
    this.bGst = empty(S.GSTATE.total * K * 4);
    this.bCoef = empty(K * 10 * 4);
    const v23 = this.paths.includes('v23'), v24 = this.paths.includes('v24');
    if (v23) { this.bRecs = empty(N * 32); this.bKeys = empty(N * 4); }
    // v24: 2D records (16 B per Gaussian); colour, opacity and z (12 B) followed by the sort keys (from keyBase)
    if (v24) { this.bRecG = empty(N * 4 * S2.RECG_WORDS); this.bRecC = empty((S2.keyBase(N) + N) * 4); }
    this.bSorted = empty(N * 4);
    this.bScratch = empty((S.NBINS + 64) * 4);
    // GPU time per part of a frame (side 0): body pass, strand pass, sort, splat pass (timestamp-query, if offered)
    if (device.features.has('timestamp-query')) {
      this.ts = { qs: device.createQuerySet({ type: 'timestamp', count: 12 }), busy: false,
        res: device.createBuffer({ size: 96, usage: BU.QUERY_RESOLVE | BU.COPY_SRC }),
        rb: device.createBuffer({ size: 96, usage: BU.MAP_READ | BU.COPY_DST }) };
    }
    this.passMs = null;
    this.bBlocks = empty(256 * 4);
    this.bIndirect = empty(8 * 4, BU.STORAGE | BU.INDIRECT);
    this.bFrame = [empty(FRAME_BYTES, BU.UNIFORM), empty(FRAME_BYTES, BU.UNIFORM)];
    this.bRV = empty(16, BU.UNIFORM);
    this.bCount = mk(new Uint32Array([N, 0, 0, 0]), BU.UNIFORM);
    this.bPickU = [mk(new Float32Array(4), BU.UNIFORM), mk(new Float32Array(4), BU.UNIFORM)];
    this.bPickBest = empty(16);
    this.rbPick = device.createBuffer({ size: 16, usage: BU.MAP_READ | BU.COPY_DST });
    this.rbSel = device.createBuffer({ size: 32, usage: BU.MAP_READ | BU.COPY_DST });
    this.rbStats = device.createBuffer({ size: 32, usage: BU.MAP_READ | BU.COPY_DST });
    this.statsBusy = false; this.drawn = 0;
    // interaction (stroke / dryer): one uniform for the guide drive, and a read-back of the body depth under the pointer
    this.bTouch = empty(64, BU.UNIFORM);
    this.touchBuf = new ArrayBuffer(64);
    this.rbDepth = device.createBuffer({ size: 256 * DEPTH_WIN, usage: BU.MAP_READ | BU.COPY_DST });
    this.depthBusy = false; this.onDepth = null;
    this.initStrandDyn();
    this.makePipelines();
    this.frameBuf = new ArrayBuffer(FRAME_BYTES);
    this.clip = null; this.W = 0; this.H = 0;
    this.frame = 0; this.simFrame = 0; this.pendingReset = true; this.goal = null;
    this.gpuMs = 0; this.gpuBusy = false; this.pickBusy = false; this.selBusy = false;
    this.onPick = null; this.onSel = null;
    device.lost.then((info) => { if (this.onLost) this.onLost(info); });
  }

  // the page's canvas shows this animal (again)
  takeCanvas() {
    this.ctx.configure({ device: this.device, format: this.shown, alphaMode: 'opaque', usage: GPUTextureUsage.RENDER_ATTACHMENT | (this.debug ? GPUTextureUsage.COPY_SRC : 0) });
    if (this.canvas.width !== this.W || this.canvas.height !== this.H) { this.canvas.width = this.W; this.canvas.height = this.H; }
  }

  // switch the colour repair on or off (CPU arrays, then one upload of the two buffers)
  applyRepair(on, upload = true) {
    const rp = this.repair;
    if (!rp || rp.on === on) return;
    const g = on ? rp.gNew : rp.gOld, s = on ? rp.sNew : rp.sOld;
    for (let k = 0; k < rp.gi.length; k++) this.gauss[3 * rp.gi[k] + 2] = g[k];
    for (let k = 0; k < rp.si.length; k++) for (let c = 0; c < 4; c++) this.strandData[rp.si[k] * S.STRAND_STRIDE + 23 + c] = s[4 * k + c];
    rp.on = on;
    if (upload) {
      this.device.queue.writeBuffer(this.bGauss, 0, this.gauss);
      this.device.queue.writeBuffer(this.bStrand, 0, this.strandData);
      if (rp.skin) this.device.queue.writeBuffer(this.bBodyRgb, 0, on ? rp.skin : rp.skin0);
    }
  }

  makePipelines() {
    const device = this.device, format = this.format;
    const mod = (code, label) => {
      const m = device.createShaderModule({ code, label });
      m.getCompilationInfo().then((info) => { for (const msg of info.messages) if (msg.type === 'error') console.error(label, msg.lineNum, msg.message); });
      return m;
    };
    const cp = (code, label, layout = 'auto', entry = 'main') => device.createComputePipeline({ label, layout, compute: { module: mod(code, label), entryPoint: entry } });
    const BL = (entries) => device.createBindGroupLayout({ entries: entries.map(([binding, type, dyn]) => ({
      binding, visibility: GPUShaderStage.COMPUTE, buffer: { type, hasDynamicOffset: !!dyn } })) });
    this.layDrive = BL([[0, 'uniform', 1], [1, 'read-only-storage'], [2, 'read-only-storage'], [3, 'read-only-storage'], [4, 'read-only-storage'], [5, 'storage'],
      [6, 'uniform']]);
    this.layProj = BL([[0, 'uniform', 1], [1, 'read-only-storage'], [2, 'read-only-storage'], [3, 'read-only-storage'], [4, 'read-only-storage'],
      [5, 'read-only-storage'], [6, 'storage'], [7, 'read-only-storage'], [8, 'read-only-storage'], [9, 'uniform']]);
    const PL = (l) => device.createPipelineLayout({ bindGroupLayouts: [l] });
    this.pDrive = cp(S.DRIVE, 'drive', PL(this.layDrive));
    this.pProj = cp(S.PROJECT, 'project', PL(this.layProj));
    this.pRest = cp(S.REST_DISTANCE, 'rest', PL(this.layProj));
    this.pRot = cp(S.ROTVEC, 'rotvec');
    if (this.paths.includes('v23')) this.pStr = cp(S.STRANDS, 'strands');
    const scanMod = mod(S.SCAN, 'scan');
    this.layScan = device.createBindGroupLayout({ entries: [0, 1, 2].map((b) => ({ binding: b, visibility: GPUShaderStage.COMPUTE, buffer: { type: 'storage' } })) });
    this.pScan = ['reduce', 'top', 'down'].map((e) => device.createComputePipeline({ layout: PL(this.layScan), compute: { module: scanMod, entryPoint: e } }));
    const v23 = this.paths.includes('v23'), v24 = this.paths.includes('v24');
    this.pScat = cp(S.SCATTER, 'scatter');
    if (v23) this.pPick = cp(S.PICK, 'pick');
    if (v24) { this.pStr2 = cp(S2.STRANDS2, 'strands2'); this.pPick2 = cp(S2.PICK2, 'pick2'); }
    const depth = (write, compare) => ({ format: 'depth24plus', depthWriteEnabled: write, depthCompare: compare });
    const premul = { color: { srcFactor: 'one', dstFactor: 'one-minus-src-alpha', operation: 'add' },
      alpha: { srcFactor: 'one', dstFactor: 'one-minus-src-alpha', operation: 'add' } };
    const bodyMod = mod(this.man.animal === 'shiba' ? faceBody(S.BODY, false) : S.BODY, 'body'), backMod = mod(S.BACKDROP, 'backdrop'), splatMod = mod(S.SPLAT, 'splat'), linesMod = mod(S.LINES, 'lines');
    const rp = (label, module, vs, fs, targets, topology, ds) => device.createRenderPipeline({ label, layout: 'auto',
      vertex: { module, entryPoint: vs }, fragment: { module, entryPoint: fs, targets }, primitive: { topology, cullMode: 'none' }, depthStencil: ds });
    this.pBg = rp('bg', backMod, 'vs_bg', 'fs_bg', [{ format }, { format: 'r32float' }], 'triangle-list', depth(false, 'always'));
    this.pShadow = rp('shadow', backMod, 'vs_shadow', 'fs_shadow', [{ format, blend: premul }, { format: 'r32float', writeMask: 0 }], 'triangle-list', depth(false, 'always'));
    this.pBody = rp('body', bodyMod, 'vs', 'fs', [{ format }, { format: 'r32float' }], 'triangle-list', depth(true, 'less-equal'));
    if (v23) this.pSplat = rp('splat', splatMod, 'vs', 'fs', [{ format, blend: premul }], 'triangle-strip', depth(false, 'always'));
    if (v24) this.pSplat2 = rp('splat2', mod(S2.SPLAT2, 'splat2'), 'vs', 'fs', [{ format, blend: premul }], 'triangle-strip', depth(false, 'always'));
    this.pLines = rp('lines', linesMod, 'vs', 'fs', [{ format }], 'line-list', depth(false, 'less-equal'));
    // bind groups that never change
    const bg = (pipe, entries, layout) => device.createBindGroup({ layout: layout || pipe.getBindGroupLayout(0),
      entries: entries.map(([binding, res]) => ({ binding, resource: res.createView ? res.createView() : { buffer: res } })) });
    this.bg = bg;
    this.bgScan = bg(null, [[0, this.bScratch], [1, this.bBlocks], [2, this.bIndirect]], this.layScan);
    if (v23) {
      this.bgScat = bg(this.pScat, [[0, this.bCount], [1, this.bKeys], [2, this.bScratch], [3, this.bSorted]]);
      this.bgPick = [0, 1].map((p) => bg(this.pPick, [[0, this.bPickU[p]], [1, this.bRecs], [2, this.bKeys], [3, this.bPickBest]]));
      this.bgSplat = [0, 1].map((i) => bg(this.pSplat, [[0, this.bFrame[i]], [1, this.bRecs], [2, this.bSorted]]));
    }
    if (v24) {
      this.bgScat2 = device.createBindGroup({ layout: this.pScat.getBindGroupLayout(0), entries: [
        { binding: 0, resource: { buffer: this.bCount } },
        { binding: 1, resource: { buffer: this.bRecC, offset: S2.keyBase(this.N) * 4, size: this.N * 4 } },
        { binding: 2, resource: { buffer: this.bScratch } }, { binding: 3, resource: { buffer: this.bSorted } }] });
      this.bgPick2 = [0, 1].map((p) => bg(this.pPick2, [[0, this.bPickU[p]], [1, this.bRecG], [2, this.bRecC], [3, this.bPickBest]]));
      this.bgSplat2 = [0, 1].map((i) => bg(this.pSplat2, [[0, this.bFrame[i]], [1, this.bRecG], [2, this.bRecC], [3, this.bSorted]]));
    }
    this.bgBg = [0, 1].map((i) => bg(this.pBg, [[0, this.bFrame[i]]]));
    this.bgShadow = [0, 1].map((i) => bg(this.pShadow, [[0, this.bFrame[i]]]));
  }

  // ------------------------------------------------------------------------------------------- texture and light
  // f: { info (light.json), hairs, body_uv, body_n (bytes), textures: { name: ImageBitmap }, eyes: ImageBitmap,
  //      env (float16 [maps, 32, 64, 4]), pictures: { map id: ImageBitmap } }
  initLight(f) {
    if (!this.pStr2) return;
    const dev = this.device, TU = GPUTextureUsage, LM = SL.LMAP;
    const tex = (size, format, usage) => dev.createTexture({ size, format, usage });
    const picture = (bmp) => {
      const t = tex([bmp.width, bmp.height], 'rgba8unorm', TU.TEXTURE_BINDING | TU.COPY_DST | TU.RENDER_ATTACHMENT);
      dev.queue.copyExternalImageToTexture({ source: bmp }, { texture: t }, [bmp.width, bmp.height]); return t;
    };
    const rows = Math.ceil(this.R / 1024), h = new Uint32Array(1024 * rows * 4); h.set(new Uint32Array(f.hairs));
    const hairs = tex([1024, rows], 'rgba32uint', TU.TEXTURE_BINDING | TU.COPY_DST);
    dev.queue.writeTexture({ texture: hairs }, h, { bytesPerRow: 1024 * 16 }, [1024, rows]);
    // four colours along every hair, side by side
    const C4 = SL.COAT, coat = tex([1024 * C4, rows], 'rgba8unorm', TU.TEXTURE_BINDING | TU.COPY_DST);
    if (f.coat) {
      const from = new Uint8Array(f.coat), q = new Uint8Array(1024 * C4 * rows * 4);
      for (let i = 0, n = from.length / 3; i < n; i++) { q[4 * i] = from[3 * i]; q[4 * i + 1] = from[3 * i + 1]; q[4 * i + 2] = from[3 * i + 2]; q[4 * i + 3] = 255; }
      dev.queue.writeTexture({ texture: coat }, q, { bytesPerRow: 1024 * C4 * 4 }, [1024 * C4, rows]);
    }
    // how the light at each body vertex depends on the direction it comes from (tools/bounce.py), two texels a vertex
    const nv = f.bounce.byteLength / 8, sr = Math.ceil(nv / 256), sq = new Int8Array(2048 * sr), seen = tex([512, sr], 'rgba8snorm', TU.TEXTURE_BINDING | TU.COPY_DST);
    sq.set(new Int8Array(f.bounce)); dev.queue.writeTexture({ texture: seen }, sq, { bytesPerRow: 2048 }, [512, sr]);
    const both = TU.TEXTURE_BINDING | TU.STORAGE_BINDING;
    this.lt = { learnedFace: f.learnedFace ? picture(f.learnedFace) : null, seen, hairs, coat, own: !!f.coat, eyesTrained: f.info.eyes_trained, first: f.info.textures[0], skins: Object.fromEntries(Object.entries(f.textures).map(([k, b]) => [k, picture(b)])), eyes: picture(f.eyes),
      corner: this.mk(new Uint32Array(f.body_uv)), bn: this.mk(new Uint32Array(f.body_n)), grid: this.empty(LM * LM * 8),
      z: tex([LM, LM], 'r32float', TU.TEXTURE_BINDING | TU.RENDER_ATTACHMENT), depth: tex([LM, LM], 'depth24plus', TU.RENDER_ATTACHMENT),
      half: tex([LM, LM], 'rgba16float', both), map: tex([LM, LM], 'rgba16float', both),
      u: this.empty(SL.LIGHT_BYTES, this.BU.UNIFORM), buf: new ArrayBuffer(SL.LIGHT_BYTES),
      sampler: dev.createSampler({ magFilter: 'linear', minFilter: 'linear' }), round: dev.createSampler({ magFilter: 'linear', minFilter: 'linear', addressModeU: 'repeat' }),
      skin: f.info.textures[0], dir: [0, 0, 1], turn: 0, gloss: 1, level: {}, lift: 1, least: 0.45, floor: 0.65, face: 0.27, hard: 0.6, glint: 0.6, deep: 0.6, lay: 0.6, tufts: 1.5 };
    this.lt.envs = Object.fromEntries(f.info.envs.map((e, i) => {
      const g = tex([64, 32], 'rgba16float', TU.TEXTURE_BINDING | TU.COPY_DST);
      dev.queue.writeTexture({ texture: g }, f.env, { offset: i * 16384, bytesPerRow: 512 }, [64, 32]);
      return [e.id, { ...e, gloss: g, picture: picture(f.pictures[e.id]) }];
    }));
    this.lt.env = f.info.envs[0].id;
    const e = new Float32Array(this.lt.buf);
    f.info.eyes.forEach((y, i) => { e.set(y.disc, 68 + 16 * i); y.rows.forEach((r, k) => e.set(r, 72 + 16 * i + 4 * k)); });
    const mod = (code, label) => {
      const m = dev.createShaderModule({ code, label });
      m.getCompilationInfo().then((info) => { for (const msg of info.messages) if (msg.type === 'error') console.error(label, msg.lineNum, msg.message); }); return m;
    };
    const cp = (code, label) => dev.createComputePipeline({ label, layout: 'auto', compute: { module: mod(code, label), entryPoint: 'main' } });
    const rp = (code, label, targets, write, compare) => { const m = mod(code, label); return dev.createRenderPipeline({ label, layout: 'auto', vertex: { module: m, entryPoint: 'vs' },
      fragment: { module: m, entryPoint: 'fs', targets }, primitive: { topology: 'triangle-list', cullMode: 'none' },
      depthStencil: { format: 'depth24plus', depthWriteEnabled: write, depthCompare: compare } }); };
    const L = this.lt, format = this.format;
    L.pStr = cp(SL.STRANDS_LIT, 'strands lit'); L.pCast = cp(SL.CAST, 'light: hairs'); L.pGather = cp(SL.GATHER, 'light: gather'); L.pGather2 = cp(SL.GATHER2, 'light: gather 2');
    L.pDepth = rp(SL.BODY_DEPTH, 'light: body', [{ format: 'r32float' }], true, 'less');
    L.pBody = rp(SL.BODY_LIT, 'body lit', [{ format }, { format: 'r32float' }], true, 'less-equal');
    L.pBodyOwn = rp(L.learnedFace ? faceBody(SL.BODY_OWN, true) : SL.BODY_OWN, 'body lit, trained colours', [{ format }, { format: 'r32float' }], true, 'less-equal');
    L.pSky = rp(SL.SKY, 'environment', [{ format }, { format: 'r32float', writeMask: 0 }], false, 'always');
    L.bgGather = this.bg(L.pGather, [[0, L.u], [1, L.grid], [2, L.z], [3, L.half]]);
    L.bgGather2 = this.bg(L.pGather2, [[0, L.half], [1, L.map]]);
    if (this.paths.includes('v24')) this.grass = new Grass(this);
    this.makeLightBG();
  }
  // bind group of buffers, textures and samplers
  bind(pipe, entries) {
    return this.device.createBindGroup({ layout: pipe.getBindGroupLayout(0), entries: entries.map(([binding, r]) => ({ binding,
      resource: r instanceof GPUSampler ? r : r instanceof GPUTexture ? r.createView() : { buffer: r } })) });
  }
  // the groups that change with the clip, the window or the chosen texture
  makeLightBG() {
    const L = this.lt; if (!L || !this.clip || !this.texZ) return;
    const J = this.clip.bJoints, skin = L.skins[L.skin], E = L.envs[L.env];
    L.bgSky = [0, 1].map((i) => this.bind(L.pSky, [[0, this.bFrame[i]], [10, L.u], [13, L.map], [14, L.sampler], [16, E.picture], [17, L.round]]));
    L.bgDepth = this.bind(L.pDepth, [[0, this.bFrame[0]], [1, J], [2, this.bBodyV], [3, this.bBodyJ], [4, this.bBodyF], [10, L.u]]);
    L.bgCast = this.bind(L.pCast, [[0, this.bFrame[0]], [1, J], [2, this.bStrand], [3, this.bGauss], [4, this.bGst], [5, L.grid], [8, L.z], [9, this.bSOut], [10, L.u], [11, L.hairs]]);
    L.bgStr = [0, 1].map((i) => this.bind(L.pStr, [[0, this.bFrame[i]], [1, J], [2, this.bStrand], [3, this.bGauss], [4, this.bGst], [5, this.bRecG], [6, this.bRecC], [7, this.bScratch],
      [8, this.texZ], [9, this.bSOut], [10, L.u], [11, L.hairs], [12, skin], [13, L.map], [16, E.gloss], [17, L.round], [19, L.coat], [20, L.seen]]));
    L.bgBody = [0, 1].map((i) => this.bind(L.pBody, [[0, this.bFrame[i]], [1, J], [2, this.bBodyV], [3, this.bBodyJ], [4, this.bBodyF], [5, L.corner], [6, L.bn], [10, L.u], [12, skin],
      [13, L.map], [14, L.sampler], [15, L.eyes], [16, E.gloss], [17, L.round], [20, L.seen]]));
    L.bgBodyOwn = [0, 1].map((i) => this.bind(L.pBodyOwn, [[0, this.bFrame[i]], [1, J], [2, this.bBodyV], [3, this.bBodyJ], [4, this.bBodyF], [5, this.bBodyRgb], ...faceEntries(L), [6, L.bn], [10, L.u], [13, L.map], [14, L.sampler], [20, L.seen]]));
    if (this.grass) this.grass.groups();
    if (this.under) this.under.groups();
    if (this.short) this.short.groups();
  }
  // the undercoat (under.js), when its files have come
  initShort() { if (this.lt && this.shortFile) { this.short = new Short(this, this.shortFile); this.shortFile = null; } }
  initUnder(files) { if (this.lt) this.under = new Under(this, files); }
  setSkin(name) { if (this.lt && this.lt.skins[name]) { this.lt.skin = name; this.makeLightBG(); } }
  // the environment map and its turn about the vertical (radians)
  setEnv(id, turn) {
    const L = this.lt; if (!L || !L.envs[id]) return;
    if (L.env !== id) { L.env = id; this.makeLightBG(); }
    const e = L.envs[id], a = turn - 2 * Math.PI * e.u, h = e.el * Math.PI / 180;
    L.turn = turn; L.dir = [Math.cos(h) * Math.cos(a), Math.cos(h) * Math.sin(a), Math.sin(h)];
  }
  // the light's camera follows the animal, in whole texels (no crawling shadow edges)
  writeLight(centre) {
    const L = this.lt, f = new Float32Array(L.buf), half = 0.85, d = L.dir, up = [0, 0, 1];
    const cross = (a, b) => [a[1] * b[2] - a[2] * b[1], a[2] * b[0] - a[0] * b[2], a[0] * b[1] - a[1] * b[0]];
    const unit = (a) => { const n = Math.hypot(...a) || 1; return a.map((v) => v / n); }, dot = (a, b) => a[0] * b[0] + a[1] * b[1] + a[2] * b[2];
    const z = d.map((v) => -v), x = unit(cross(z, Math.abs(d[2]) > 0.999 ? [0, 1, 0] : up)), y = cross(z, x), step = 2 * half / SL.LMAP;
    const row = (a, k, at) => { for (let i = 0; i < 3; i++) f[4 * i + k] = a[i]; f[12 + k] = at; };
    row(x.map((v) => v / (2 * half)), 0, 0.5 - Math.round(dot(x, centre) / step) * step / (2 * half));
    row(y.map((v) => v / (2 * half)), 1, 0.5 - Math.round(dot(y, centre) / step) * step / (2 * half));
    row(z, 2, -dot(z, centre)); row([0, 0, 0], 3, 1);
    const E = L.envs[L.env], round = L.turn / (2 * Math.PI);
    f.set([...d, half], 16); f.set([L.gloss, E.soft, centre[2], 0.0108], 20); f.set([...E.key, E.share], 24);
    f.set([Math.cos(L.turn), Math.sin(L.turn), round - Math.floor(round), E.grain], 28);
    E.sh.forEach((c, i) => f.set(c, 32 + 4 * i)); f[35] = E.blade || 0; f[39] = L.own ? (L.skin === L.first ? 1 : 2) : 0;
    // On the animal only L.hard of the sun casts shadows; the rest is spread over about 40 degrees and joins the map's light (air_, shaders_light.js):
    // a hard sun on a soft coat gives bright and dark patches.
    const lum = (c) => 0.2126 * c[0] + 0.7152 * c[1] + 0.0722 * c[2], c = Math.cos(L.turn), s = Math.sin(L.turn), at = (x, y, z) => [0.282095, 0.488603 * y, 0.488603 * z, 0.488603 * x,
      1.092548 * x * y, 1.092548 * y * z, 0.315392 * (3 * z * z - 1), 1.092548 * x * z, 0.546274 * (x * x - y * y)];
    const wide = at(c * d[0] + s * d[1], c * d[1] - s * d[0], d[2]).map((v, i) => v * Math.PI * (i ? i < 4 ? 2 / 3 * Math.exp(-0.244) : 0.25 * Math.exp(-0.731) : 1));
    const air = E.sh.map((v, i) => v.map((x, k) => x + (1 - L.hard) * E.key[k] * wide[i]));
    // its mean strength on the animal: the map's own is taken out, the wanted one (config.js; White = 1) put in (0.2: the sun's hard part, half of it in shadow)
    const all = [0, 1, 2].map((k) => 0.282095 * air[0][k] + 0.2 * L.hard * E.key[k]), mean = lum(all);
    f[43] = (L.level[L.env] ?? 1) * L.lift / mean;
    // the darkest side (of all that face the horizon) gets at least L.least of the mean: as much of the light as that takes is spread evenly
    let low = mean;
    for (let k = 0; k < 24; k++) { const Y = at(Math.cos(k * Math.PI / 12), Math.sin(k * Math.PI / 12), 0); low = Math.min(low, lum([0, 1, 2].map((i) => Y.reduce((t, v, q) => t + v * air[q][i], 0)))); }
    const even = Math.max(0, (L.least - low / mean) / (1 - low / mean));
    air.forEach((v, i) => f.set(v.map((x, k) => x * (1 - even) + (i ? 0 : even * all[k] / 0.282095)), 100 + 4 * i));
    f[63] = L.hard * (1 - even); f[67] = L.floor; f[103] = L.face; f[55] = L.glint; f[111] = L.eyesTrained ? 1 : 0;
    // light and dark within the coat (furlight, tufts), by as much as the light comes from one side: how deep a hair lies, how it lies to the sun, its tuft
    const led = 0.5 * lum(E.key) / (0.5 * lum(E.key) + 0.282095 * lum(E.sh[0])); f[51] = L.deep * led; f[59] = L.lay * led; f[107] = L.tufts * led;
    this.device.queue.writeBuffer(L.u, 0, L.buf);
  }
  encodeLight(enc, timing) {
    const L = this.lt, n = Math.ceil(SL.LMAP / 8);
    enc.clearBuffer(L.grid);
    const rp = enc.beginRenderPass({ ...(timing ? { timestampWrites: { querySet: this.ts.qs, beginningOfPassWriteIndex: 8 } } : {}),
      colorAttachments: [{ view: L.z.createView(), clearValue: { r: 1e30, g: 0, b: 0, a: 0 }, loadOp: 'clear', storeOp: 'store' }],
      depthStencilAttachment: { view: L.depth.createView(), depthClearValue: 1, depthLoadOp: 'clear', depthStoreOp: 'discard' } });
    rp.setPipeline(L.pDepth); rp.setBindGroup(0, L.bgDepth); rp.draw(this.bodyF.length); rp.end();
    const ps = enc.beginComputePass(timing ? { timestampWrites: { querySet: this.ts.qs, endOfPassWriteIndex: 9 } } : {});
    ps.setPipeline(L.pCast); ps.setBindGroup(0, L.bgCast); ps.dispatchWorkgroups(Math.ceil(this.R / 256));
    ps.setPipeline(L.pGather); ps.setBindGroup(0, L.bgGather); ps.dispatchWorkgroups(n, n);
    ps.setPipeline(L.pGather2); ps.setBindGroup(0, L.bgGather2); ps.dispatchWorkgroups(n, n);
    ps.end();
  }

  // ------------------------------------------------------------------------------------------- dynamics parameters
  setDynParams(p, flags) {
    const rb = rebuild(p, this.g, this.nb, this.man.guides.fps, this.man.guides.substeps);
    this.device.queue.writeBuffer(this.bCoef, 0, rb.coef);
    this.dyn = { ...rb, p, flags: { ...flags } };
    this.satDeg = p.sat_deg ?? this.man.sim.sat_deg;
    if (this.clip) this.writeDynUniforms();
    return rb.info;
  }
  writeDynUniforms() {
    const c = this.clip, d = this.dyn, p = d.p, K = this.K, man = this.man;
    const n = c.F * c.S + 2;                // + init at frame 0 (reset) + init at a given frame (kernels restarted)
    const ab = new ArrayBuffer(n * DSTRIDE);
    const u = new Uint32Array(ab), f = new Float32Array(ab);
    for (let e = 0; e < n; e++) {
      const b = e * DSTRIDE / 4, init = e >= c.F * c.S;
      u[b] = K; u[b + 1] = 39; u[b + 2] = init ? 1 : 0; u[b + 3] = init ? c.S - 1 : e;
      f[b + 4] = 1 / d.h; f[b + 5] = 1 / 9.81; f[b + 6] = p.inertia_gain; f[b + 7] = p.inertia_limit_g;
      f[b + 8] = p.gravity_gain; f[b + 9] = man.guides.gravity[0]; f[b + 10] = man.guides.gravity[1]; f[b + 11] = man.guides.gravity[2];
      f[b + 12] = d.coh; f[b + 13] = p.velocity_correction; f[b + 14] = d.cone_c; f[b + 15] = d.cone_s;
      u[b + 16] = p.cohesion > 0 ? 1 : 0; u[b + 17] = d.flags.collide ? 1 : 0; u[b + 18] = d.flags.floor ? 1 : 0; f[b + 19] = p.margin;
      f[b + 20] = 0.8 * (p.wind || 0); f[b + 21] = 0.6 * (p.wind || 0); f[b + 22] = init ? 0 : e * d.h; f[b + 23] = this.groundZ + 0.003;
    }
    this.device.queue.writeBuffer(c.bDyn, 0, ab);
  }

  // ------------------------------------------------------------------------------------------- clips
  loadClip(name) {
    const info = this.man.clips.find((c) => c.name === name);
    return this.installClip(name, info.frames, info.substeps, new Float32Array(this.files[`motion_${name}`]), HOLD);
  }
  // Free motion (free.js): the clips chained in random order into one long clip, no rest frames after it.
  // spec: { seconds, fade, clips: [{ clip, w }] }; fresh = false reuses the last sequence (e.g. after a skin change)
  loadFree(spec, fresh = true) {
    if (fresh || !this.freeSeq) this.freeSeq = buildFree(this.freeClips(spec), this.rig, this.man.guides.fps, spec.seconds, spec.fade);
    const s = this.freeSeq;
    return this.installClip('free', s.F, s.S, s.rec, 0);
  }
  freeClips(spec) {
    return spec.clips.map((c) => {
      const info = this.man.clips.find((x) => x.name === c.clip);
      return { name: c.clip, rec: new Float32Array(this.files[`motion_${c.clip}`]), F: info.frames, S: info.substeps, w: c.w, rest: info.rest_from_frame };
    });
  }
  // a new free motion computed beside the page (half a second of work), which goes on moving meanwhile; true when it has
  // been put in place, false when another clip was chosen before that
  async loadFreeSoon(spec) {
    const ask = this.asked = {};
    if (!this.freeWork) {
      this.freeWork = new Worker(new URL('./clipwork.js?v=2', import.meta.url), { type: 'module' });
      this.freeWork.postMessage({ clips: this.freeClips(spec), rig: this.rig, fps: this.man.guides.fps, spec });
    }
    const w = this.freeWork, id = this.askId = (this.askId || 0) + 1;
    const r = await new Promise((ok, no) => {
      w.addEventListener('message', function got({ data }) { if (data.id === id) { w.removeEventListener('message', got); ok(data); } });
      w.addEventListener('error', no, { once: true }); w.postMessage({ id, skin: this.skin || SKIN_DEFAULT });
    });
    if (this.asked !== ask) return false;
    this.freeSeq = r.seq; this.installClip('free', r.seq.F, r.seq.S, r.seq.rec, 0, r.ready); return true;
  }
  installClip(name, F, Sx, rec, hold, ready) {
    const info = { name, frames: F, substeps: Sx }, J = 39, rig = this.rig;
    const { jm, cen, head, track, skinStats } = ready || prepareClip(rec, F, Sx, rig, this.man.guides.fps, this.skin || SKIN_DEFAULT);
    this.asked = null;
    if (this.clip) { this.clip.bJoints.destroy(); this.clip.bDyn.destroy(); }
    const bJoints = this.empty(jm.byteLength + J * 48);                  // one spare pose at the end: the picture's (poseAt)
    this.device.queue.writeBuffer(bJoints, 0, jm);
    const bDyn = this.empty((F * Sx + 2) * DSTRIDE, this.BU.UNIFORM);
    const c = this.clip = { name, info, F, S: Sx, hold, jm, bJoints, bDyn, cen, head, track, skinStats };
    const restCen = [0, 0, 0];
    for (const q of rig) { restCen[0] += q[0] / rig.length; restCen[1] += q[1] / rig.length; restCen[2] += q[2] / rig.length; }
    c.restCen = restCen;
    c.restCore = [0, 1, 2].map((d) => 0.5 * (rig[5][d] + rig[8][d]));
    const device = this.device, bg = this.bg;
    c.bgDrive = device.createBindGroup({ layout: this.layDrive, entries: [
      { binding: 0, resource: { buffer: bDyn, size: 96 } }, { binding: 1, resource: { buffer: bJoints } },
      { binding: 2, resource: { buffer: this.bGjoints } }, { binding: 3, resource: { buffer: this.bGstatic } },
      { binding: 4, resource: { buffer: this.bCoef } }, { binding: 5, resource: { buffer: this.bGst } },
      { binding: 6, resource: { buffer: this.bTouch } }] });
    c.bgProj = device.createBindGroup({ layout: this.layProj, entries: [
      { binding: 0, resource: { buffer: bDyn, size: 96 } }, { binding: 1, resource: { buffer: this.bNbRow } },
      { binding: 2, resource: { buffer: this.bNbIds } }, { binding: 3, resource: { buffer: this.bNbW } },
      { binding: 4, resource: { buffer: this.bGstatic } }, { binding: 5, resource: { buffer: this.bCoef } },
      { binding: 6, resource: { buffer: this.bGst } }, { binding: 7, resource: { buffer: this.bSdfT } },
      { binding: 8, resource: { buffer: this.bSdfB } }, { binding: 9, resource: { buffer: this.bSdfU } }] });
    c.bgRot = bg(this.pRot, [[0, this.bRV], [3, this.bGstatic], [4, this.bGst]]);
    c.bgBody = [0, 1].map((i) => this.bind(this.pBody, [[0, this.bFrame[i]], [1, bJoints], [2, this.bBodyV], [3, this.bBodyJ], [4, this.bBodyF], [5, this.bBodyRgb], ...faceEntries(this.lt)]));
    c.bgLines = [0, 1].map((i) => bg(this.pLines, [[0, this.bFrame[i]], [1, bJoints], [2, this.bGjoints], [3, this.bGstatic], [4, this.bGst]]));
    this.makeStrandBG();
    this.makeStrandDynBG();
    if (this.dyn) this.writeDynUniforms();
    this.reset();
    this.kernelsLive = true;
    return { frames: F + hold };
  }
  get total() { return this.clip ? this.clip.F + this.clip.hold : 1; }
  reset() { this.frame = 0; this.simFrame = 0; this.pendingReset = true; this.goal = null; }
  seek(f) { this.goal = Math.max(0, Math.min(this.total - 1, f)); if (this.goal < this.simFrame) this.pendingReset = true; }
  // camera follow offset and shadow of a frame
  followOffset(fr) {
    const c = this.clip, t = this.between(c.track, 3, fr);
    return [t[0] - c.restCore[0], t[1] - c.restCore[1], (t[2] - c.restCore[2]) * 0.5];
  }
  // a per-frame track at a time between two frames
  between(a, dim, fr) {
    const x = Math.min(fr, this.clip.F - 1), i = Math.floor(x), j = Math.min(i + 1, this.clip.F - 1), w = x - i;
    return Array.from({ length: dim }, (_, d) => (1 - w) * a[dim * i + d] + w * a[dim * j + d]);
  }
  // the body at the moment of the picture, which falls between two substeps: every joint moved and turned in proportion,
  // written to the spare slot of the joints; returns the slot to draw
  poseAt(f) {
    const c = this.clip, J = this.rig.length, x = Math.min(f * c.S + c.S - 1, c.F * c.S - 1), i = Math.floor(x + 1e-3), w = x - i;
    if (w < 1e-3) return i;
    const P = this.pose ||= new Float32Array(J * 12), jm = c.jm, X = new Float64Array(9);
    for (let j = 0; j < J; j++) {
      const a = (i * J + j) * 12, b = a + J * 12, q = this.rig[j], o = j * 12;
      for (let r = 0; r < 3; r++) for (let k = 0; k < 3; k++) X[3 * r + k] = (1 - w) * jm[a + 4 * r + k] + w * jm[b + 4 * r + k];
      const at = [0, 1, 2].map((r) => X[3 * r] * q[0] + X[3 * r + 1] * q[1] + X[3 * r + 2] * q[2] + (1 - w) * jm[a + 4 * r + 3] + w * jm[b + 4 * r + 3]);
      // the mean of two rotations is a little small: one Newton step back to a rotation (X + X^-T) / 2
      const C = [X[4] * X[8] - X[5] * X[7], X[5] * X[6] - X[3] * X[8], X[3] * X[7] - X[4] * X[6],
        X[2] * X[7] - X[1] * X[8], X[0] * X[8] - X[2] * X[6], X[1] * X[6] - X[0] * X[7],
        X[1] * X[5] - X[2] * X[4], X[2] * X[3] - X[0] * X[5], X[0] * X[4] - X[1] * X[3]];
      const det = X[0] * C[0] + X[1] * C[1] + X[2] * C[2];
      for (let r = 0; r < 3; r++) {
        let t = at[r];
        for (let k = 0; k < 3; k++) { const v = 0.5 * (X[3 * r + k] + C[3 * r + k] / det); P[o + 4 * r + k] = v; t -= v * q[k]; }
        P[o + 4 * r + 3] = t;
      }
    }
    this.device.queue.writeBuffer(c.bJoints, c.F * c.S * J * 48, P);
    return c.F * c.S;
  }
  // frames count at 30 per second; the dynamics move in substeps of 1 / S frame; the joints' slot at frame f
  slotAt(f) { const c = this.clip; return Math.min(Math.round(f * c.S) + c.S - 1, c.F * c.S - 1); }

  // ------------------------------------------------------------------------------------------- targets
  makeStrandBG() {
    if (!this.texZ || !this.clip) return;
    if (this.pStr) this.bgStr = [0, 1].map((i) => this.bg(this.pStr, [[0, this.bFrame[i]], [1, this.clip.bJoints], [2, this.bStrand], [3, this.bGauss],
      [4, this.bGst], [5, this.bRecs], [6, this.bKeys], [7, this.bScratch], [8, this.texZ], [9, this.bSOut]]));
    if (this.pStr2) this.bgStr2 = [0, 1].map((i) => this.bg(this.pStr2, [[0, this.bFrame[i]], [1, this.clip.bJoints], [2, this.bStrand], [3, this.bGauss],
      [4, this.bGst], [5, this.bRecG], [6, this.bRecC], [7, this.bScratch], [8, this.texZ], [9, this.bSOut]]));
    this.makeLightBG();
  }
  resize(W, H) {
    if (W === this.W && H === this.H) return;
    this.W = W; this.H = H; this.canvas.width = W; this.canvas.height = H;
    if (this.texZ) { this.texZ.destroy(); this.texDepth.destroy(); }
    if (this.exact) this.makePicture(W, H);
    this.texZ = this.device.createTexture({ size: [W, H], format: 'r32float',
      usage: GPUTextureUsage.RENDER_ATTACHMENT | GPUTextureUsage.TEXTURE_BINDING | GPUTextureUsage.COPY_SRC });
    this.texDepth = this.device.createTexture({ size: [W, H], format: 'depth24plus', usage: GPUTextureUsage.RENDER_ATTACHMENT });
    this.makeStrandBG();
  }

  // the picture in 16-bit floats, and the pass that brings it on the screen
  makePicture(W, H) {
    const dev = this.device;
    if (!this.pShow) {
      const m = dev.createShaderModule({ label: 'show', code: `@group(0) @binding(0) var from_: texture_2d<f32>;
@vertex fn vs(@builtin(vertex_index) i: u32) -> @builtin(position) vec4<f32> { return vec4<f32>(f32(i & 1u) * 4.0 - 1.0, f32(i >> 1u) * 4.0 - 1.0, 0.0, 1.0); }
@fragment fn fs(@builtin(position) p: vec4<f32>) -> @location(0) vec4<f32> { return vec4<f32>(textureLoad(from_, vec2<i32>(p.xy), 0).rgb, 1.0); }` });
      this.pShow = dev.createRenderPipeline({ label: 'show', layout: 'auto', vertex: { module: m, entryPoint: 'vs' }, fragment: { module: m, entryPoint: 'fs', targets: [{ format: this.shown }] } });
    }
    if (this.texPic) this.texPic.destroy();
    this.texPic = dev.createTexture({ size: [W, H], format: this.format, usage: GPUTextureUsage.RENDER_ATTACHMENT | GPUTextureUsage.TEXTURE_BINDING });
    this.viewPic = this.texPic.createView(); this.bgShow = this.bind(this.pShow, [[0, this.texPic]]);
  }

  // ------------------------------------------------------------------------------------------- one frame
  encodeReset(enc) {
    const K = this.K, c = this.clip;
    enc.clearBuffer(this.bGst, 0, S.GSTATE.tip * K * 4);
    enc.clearBuffer(this.bSState); enc.clearBuffer(this.bSOut); this.soutValid = false;     // strands at rest too
    const ps = enc.beginComputePass();
    ps.setPipeline(this.pRest); ps.setBindGroup(0, c.bgProj, [0]); ps.dispatchWorkgroups(Math.ceil(K / 64));
    ps.setPipeline(this.pDrive); ps.setBindGroup(0, c.bgDrive, [(c.F * c.S) * DSTRIDE]); ps.dispatchWorkgroups(Math.ceil(K / 64));
    ps.end();
  }
  encodeKernelRestart(enc, f) {
    const c = this.clip, K = this.K, e = c.F * c.S + 1;
    this.device.queue.writeBuffer(c.bDyn, e * DSTRIDE + 12, new Uint32Array([this.slotAt(f)]));
    enc.clearBuffer(this.bGst, 0, S.GSTATE.tip * K * 4);
    const ps = enc.beginComputePass();
    ps.setPipeline(this.pRest); ps.setBindGroup(0, c.bgProj, [0]); ps.dispatchWorkgroups(Math.ceil(K / 64));
    ps.setPipeline(this.pDrive); ps.setBindGroup(0, c.bgDrive, [e * DSTRIDE]); ps.dispatchWorkgroups(Math.ceil(K / 64));
    ps.end();
  }
  // the n substeps that end at frame f
  encodeStep(enc, f, n = this.clip.S) {
    const c = this.clip, K = this.K;
    const ps = enc.beginComputePass();
    for (let s = n - 1; s >= 0; s--) {
      const off = this.slotAt(f - s / c.S) * DSTRIDE;
      ps.setPipeline(this.pDrive); ps.setBindGroup(0, c.bgDrive, [off]); ps.dispatchWorkgroups(Math.ceil(K / 64));
      ps.setPipeline(this.pProj); ps.setBindGroup(0, c.bgProj, [off]); ps.dispatchWorkgroups(Math.ceil(K / 64));
    }
    ps.end();
  }
  // n substeps of dynamics with the body held still in the pose of frame f:
  // the fur keeps moving under the hand or the dryer while the motion is paused
  encodeHold(enc, f, n) {
    const c = this.clip, K = this.K, off = this.slotAt(f) * DSTRIDE;
    const ps = enc.beginComputePass();
    for (let s = 0; s < n; s++) {
      ps.setPipeline(this.pDrive); ps.setBindGroup(0, c.bgDrive, [off]); ps.dispatchWorkgroups(Math.ceil(K / 64));
      ps.setPipeline(this.pProj); ps.setBindGroup(0, c.bgProj, [off]); ps.dispatchWorkgroups(Math.ceil(K / 64));
    }
    ps.end();
  }
  // t: { mode: 0 none | 1 stroke | 2 dryer, active, p: [x, y, z], radius, dir: [x, y, z], dirW, strength, press, time, decay }
  setTouch(t) {
    const u = new Uint32Array(this.touchBuf), f = new Float32Array(this.touchBuf);
    u[0] = t.mode || 0; u[1] = t.active ? 1 : 0; f[2] = t.gshare ?? 1; u[3] = 0;
    const p = t.p || [0, 0, 0], d = t.dir || [0, 0, 1];
    f[4] = p[0]; f[5] = p[1]; f[6] = p[2]; f[7] = t.radius || 0.05;
    f[8] = d[0]; f[9] = d[1]; f[10] = d[2]; f[11] = t.dirW || 0;
    f[12] = t.strength || 0; f[13] = t.press || 0; f[14] = t.time || 0; f[15] = t.decay ?? 0.97;
    this.device.queue.writeBuffer(this.bTouch, 0, this.touchBuf);
  }
  // advance the simulation to the substep at or just after `target` (at most `budget` frames now); returns the frame shown
  advance(enc, target, dynOn, budget = 40, kernels = true) {
    if (this.goal !== null) target = this.goal;
    if (this.pendingReset) { this.encodeReset(enc); this.simFrame = 0; this.pendingReset = false; this.kernelsLive = true; }
    if (dynOn && kernels) {
      const S = this.clip.S, sub = (f) => Math.ceil(f * S - 1e-3), at = sub(this.simFrame);
      this.simFrame = at / S;
      if (!this.kernelsLive) { this.encodeKernelRestart(enc, this.simFrame); this.kernelsLive = true; }
      const n = Math.min(sub(target) - at, budget * S);
      if (n > 0) { this.simFrame = (at + n) / S; this.encodeStep(enc, this.simFrame, n); }
      this.frame = Math.min(target, this.simFrame);
    } else {
      // no kernel dynamics (fur dynamics off, or Strands only): the frame moves on; kernels restart when needed again
      if (dynOn) this.simFrame = Math.min(target, this.simFrame + budget); else this.simFrame = target;
      if (dynOn) this.kernelsLive = false;
      this.frame = this.simFrame;
    }
    if (this.goal !== null && this.simFrame >= this.goal) this.goal = null;
    return this.frame;
  }

  // o: { cam: {m, pos}, fy, dynOn, shOn, under, selected, solo, highlight, density, sides: [{x0, x1, view, colour, style, size, lod}], pick }
  render(o) {
    const device = this.device, c = this.clip, W = this.W, H = this.H, K = this.K, R = this.R, N = this.N;
    const enc = device.createCommandEncoder();
    const before = this.pendingReset ? 0 : this.frame;
    // Strands only does not use the kernels: they are not simulated unless the Kernels view shows them
    const kernels = !(this.smode === 2 && this.sdReady && this.bgSDyn) || o.sides.some((s) => s.kernels);
    this.advance(enc, o.target, o.dynOn, 40, kernels);
    let held = 0;
    if (o.dynOn && o.hold > 0 && !this.pendingReset) { if (kernels) this.encodeHold(enc, this.simFrame, o.hold); held = o.hold; }
    const passed = Math.max(0, this.frame - before) * c.S + held;            // time since the last picture, in substeps
    if (o.camFn) o.cam = o.camFn(this.frame);       // the camera of the frame actually drawn (it was one frame behind)
    this.lastCam = o.cam; this.lastDrawnFrame = this.frame;
    const slot = this.poseAt(this.frame);
    device.queue.writeBuffer(this.bRV, 0, new Uint32Array([K, slot, 0, 0]));
    device.queue.writeBuffer(this.bRV, 8, new Float32Array([this.satDeg * Math.PI / 180, Math.max(0, 1 - (this.simFrame - this.frame) * c.S)]));
    if (o.dynOn && kernels) {
      const ps = enc.beginComputePass();
      ps.setPipeline(this.pRot); ps.setBindGroup(0, c.bgRot); ps.dispatchWorkgroups(Math.ceil(K / 64));
      ps.end();
    }
    this.dens = o.sides.reduce((m, s) => (s.fur ? Math.max(m, s.lod) : m), 0);
    const smOn = o.dynOn && this.encodeStrandDyn(enc, passed, slot);   // per-strand dynamics (after the kernel rotations)
    // shadow of this frame
    const cen = this.between(c.cen, 3, this.frame), head = this.between(c.head, 2, this.frame);
    const lift = cen[2] - c.restCen[2];
    const strength = 0.42 * Math.max(0.25, Math.min(1, 1 - lift / 0.5));
    const tex = this.ctx.getCurrentTexture(), screen = tex.createView(), view = this.exact ? this.viewPic : screen;
    const fy = o.fy, zc = o.dist;
    let pickSide = -1, statsCopied = false;
    if (o.pick && !this.pickBusy) pickSide = o.sides.findIndex((s) => o.pick[0] >= s.x0 && o.pick[0] < s.x1);
    const v24 = this.infra && !!this.pStr2;
    const pStr = v24 ? this.pStr2 : this.pStr, bgStr = v24 ? this.bgStr2 : this.bgStr;
    const pScat = this.pScat, bgScat = v24 ? this.bgScat2 : this.bgScat;
    const pPick = v24 ? this.pPick2 : this.pPick, bgPick = v24 ? this.bgPick2 : this.bgPick;
    const pSplat = v24 ? this.pSplat2 : this.pSplat, bgSplat = v24 ? this.bgSplat2 : this.bgSplat;
    const timed = this.ts && !this.ts.busy;
    const tsw = (i, a) => (timed && i === 0 ? { timestampWrites: { querySet: this.ts.qs, beginningOfPassWriteIndex: a, endOfPassWriteIndex: a + 1 } } : {});
    const isLit = (sd) => v24 && !!this.lt && sd.fur && (sd.colour === SL.LIT || sd.colour === SL.OWN);
    const lit = o.sides.some(isLit);
    if (lit) this.writeLight(cen);
    let mapped = false;
    o.sides.forEach((sd, i) => {
      const litSide = isLit(sd), under = sd.under && sd.fur && sd.body === 1 && v24 ? this.under : null, coat = !!(under && sd.hairs), short = sd.short && sd.fur && sd.body === 1 && !under && !o.solo && v24 ? this.short : null;      // coat: opaque hairs (strands.js) under the Gaussians
      const fu = new Uint32Array(this.frameBuf), ff = new Float32Array(this.frameBuf);
      ff.set(o.cam.m, 0);
      ff[16] = o.cam.pos[0]; ff[17] = o.cam.pos[1]; ff[18] = o.cam.pos[2]; ff[19] = 0;
      ff[20] = fy; ff[21] = fy; ff[22] = W / 2; ff[23] = H / 2;
      ff[24] = W; ff[25] = H; ff[26] = 1 / W; ff[27] = 1 / H;
      ff[28] = Math.max(0.02, zc - 1.6); ff[29] = zc + 1.6; ff[30] = 0.01; ff[31] = 100;
      fu[32] = R; fu[33] = N; fu[34] = K; fu[35] = slot;
      fu[36] = o.dynOn ? 1 : 0; fu[37] = o.shOn ? 1 : 0; fu[38] = sd.body; fu[39] = sd.colour;
      fu[40] = sd.style; fu[41] = o.selected; fu[42] = o.solo && o.selected !== 0xffffffff ? 1 : 0; ff[43] = sd.lod;
      ff[44] = sd.size; ff[45] = this.man.config.overlap; ff[46] = this.man.config.length_floor; ff[47] = this.man.sh_scale;
      ff[48] = under ? 0.004 : this.man.config.depth_abs_tolerance; ff[49] = under ? 0 : this.man.config.depth_rel_tolerance; ff[50] = under ? sd.under[0] : 0; ff[51] = under ? sd.under[1] : 0;
      ff[52] = o.bgTop[0]; ff[53] = o.bgTop[1]; ff[54] = o.bgTop[2]; ff[55] = 1;
      fu[56] = o.highlight ? 1 : 0; fu[57] = sd.fur ? 1 : 0; fu[58] = o.bodyRgb ?? 0x8c8a8e; fu[59] = smOn ? 1 : 0;
      ff[60] = sd.x0; ff[61] = sd.x1; ff[62] = sd.merge || 0; ff[63] = sd.wide || 1;
      ff[64] = cen[0]; ff[65] = cen[1]; ff[66] = this.groundZ; ff[67] = 0.42;
      ff[68] = strength; ff[69] = head[0]; ff[70] = head[1]; ff[71] = 0;
      ff.set([...o.bgTop, 1], 72); ff.set([...o.bgBot, o.vignette ?? 1], 76);      // bg_bot.w = vignette
      { const v = this.man.seen_views; ff.set(v && this.repair?.on ? [v.low, v.high, v.per_m, 0] : [-9, 9, 0, 0], 80); }
      device.queue.writeBuffer(this.bFrame[i], 0, this.frameBuf);
      const sx = Math.max(0, Math.floor(sd.x0)), sw = Math.max(1, Math.min(W, Math.ceil(sd.x1)) - sx);
      const first = i === 0;
      const tall = litSide && this.grass && this.infra ? this.lt.envs[this.lt.env].blade || 0 : 0;      // height of the grass (m)
      if (lit && !mapped) { this.encodeLight(enc, timed); mapped = true; }      // (reads the first side's frame: slot, bend, solo)
      // backdrop, shadow, body
      {
        const rp = enc.beginRenderPass({ ...(tall && timed && i === 0 ? { timestampWrites: { querySet: this.ts.qs, beginningOfPassWriteIndex: 0 } } : tsw(i, 0)),
          colorAttachments: [{ view, clearValue: { r: 1, g: 1, b: 1, a: 1 }, loadOp: first ? 'clear' : 'load', storeOp: 'store' },
            { view: this.texZ.createView(), clearValue: { r: 1e30, g: 0, b: 0, a: 0 }, loadOp: first ? 'clear' : 'load', storeOp: 'store' }],
          depthStencilAttachment: { view: this.texDepth.createView(), depthClearValue: 1, depthLoadOp: first ? 'clear' : 'load', depthStoreOp: 'store' } });
        rp.setScissorRect(sx, 0, sw, H);
        if (litSide) { rp.setPipeline(this.lt.pSky); rp.setBindGroup(0, this.lt.bgSky[i]); rp.draw(3); }
        else {
          rp.setPipeline(this.pBg); rp.setBindGroup(0, this.bgBg[i]); rp.draw(3);
          rp.setPipeline(this.pShadow); rp.setBindGroup(0, this.bgShadow[i]); rp.draw(6);
        }
        const skinned = litSide && sd.body === 1, own = sd.colour === SL.OWN, Lt = this.lt; if (under) under.own = own;
        if (under) under.first(rp, i); else { rp.setPipeline(!skinned ? this.pBody : own ? Lt.pBodyOwn : Lt.pBody); rp.setBindGroup(0, (!skinned ? c.bgBody : own ? Lt.bgBodyOwn : Lt.bgBody)[i]); rp.draw(this.bodyF.length); }
        rp.end();
        if (coat) under.hairs.place(enc, i);
        if (short) short.place(enc, i);
        if (under && !(coat && tall)) under.draw(enc, i, view, sx, sw, litSide, coat);
        if (tall) this.grass.encode(enc, i, view, sx, sw, tall, o.cam, o.thin || 1, timed && i === 0 ? { timestampWrites: { querySet: this.ts.qs, endOfPassWriteIndex: 1 } } : {}, o.hand, o.sec || 0, under, coat);
      }
      if (sd.fur) {
        enc.clearBuffer(this.bScratch, 0, S.NBINS * 4);
        const pa = enc.beginComputePass(tsw(i, 2));
        pa.setPipeline(litSide ? this.lt.pStr : under ? under.pStr : pStr); pa.setBindGroup(0, litSide ? this.lt.bgStr[i] : under ? under.bgStr[i] : bgStr[i]); pa.dispatchWorkgroups(Math.ceil(R / 64));
        pa.end();
        const ps = enc.beginComputePass(tsw(i, 4));
        ps.setBindGroup(0, this.bgScan);
        ps.setPipeline(this.pScan[0]); ps.dispatchWorkgroups(256);
        ps.setPipeline(this.pScan[1]); ps.dispatchWorkgroups(1);
        ps.setPipeline(this.pScan[2]); ps.dispatchWorkgroups(256);
        ps.setPipeline(pScat); ps.setBindGroup(0, bgScat); ps.dispatchWorkgroups(Math.ceil(N / 256));
        if (pickSide === i) {
          device.queue.writeBuffer(this.bPickBest, 0, new Uint32Array([0, 0xffffffff, 0, 0]));
          for (const p of [0, 1]) {
            const ab = new ArrayBuffer(16); new Uint32Array(ab)[0] = N; new Float32Array(ab).set([o.pick[0], o.pick[1]], 1); new Uint32Array(ab)[3] = p;
            device.queue.writeBuffer(this.bPickU[p], 0, ab);
          }
          for (const p of [0, 1]) { ps.setPipeline(pPick); ps.setBindGroup(0, bgPick[p]); ps.dispatchWorkgroups(Math.ceil(N / 256)); }
        }
        ps.end();
        if (!statsCopied && !this.statsBusy) { enc.copyBufferToBuffer(this.bIndirect, 0, this.rbStats, 0, 32); statsCopied = true; }
      }
      {
        const rp = enc.beginRenderPass({ ...tsw(i, 6), colorAttachments: [{ view, loadOp: 'load', storeOp: 'store' }],
          depthStencilAttachment: { view: (tall ? this.grass.front : this.texDepth).createView(), depthLoadOp: 'load', depthStoreOp: 'store' } });
        rp.setScissorRect(sx, 0, sw, H);
        if (short) short.draw(rp, i);
        if (under) { rp.setPipeline(tall ? under.pFurGrass : under.pFur); rp.setBindGroup(0, (tall ? under.bgFurGrass : under.bgFur)[i]); rp.drawIndirect(this.bIndirect, 0); }
        else if (sd.fur && tall) { rp.setPipeline(this.grass.pFur); rp.setBindGroup(0, this.grass.bgFur[i]); rp.drawIndirect(this.bIndirect, 0); }
        else if (sd.fur) { rp.setPipeline(pSplat); rp.setBindGroup(0, bgSplat[i]); rp.drawIndirect(this.bIndirect, 0); }
        if (sd.kernels) { rp.setPipeline(this.pLines); rp.setBindGroup(0, c.bgLines[i]); rp.draw(2 * K); }
        rp.end();
      }
    });
    if (this.exact) {
      const rp = enc.beginRenderPass({ ...(timed ? { timestampWrites: { querySet: this.ts.qs, beginningOfPassWriteIndex: 10, endOfPassWriteIndex: 11 } } : {}),
        colorAttachments: [{ view: screen, clearValue: [0, 0, 0, 1], loadOp: 'clear', storeOp: 'store' }] });
      rp.setPipeline(this.pShow); rp.setBindGroup(0, this.bgShow); rp.draw(3); rp.end();
    }
    const doPick = pickSide >= 0 && o.sides[pickSide].fur;
    if (doPick) enc.copyBufferToBuffer(this.bPickBest, 0, this.rbPick, 0, 16);
    const doSel = o.selected !== 0xffffffff && !this.selBusy;
    if (doSel) enc.copyBufferToBuffer(this.bScratch, (S.NBINS + 8) * 4, this.rbSel, 0, 32);
    // body depth around the pointer (canvas pixels), for the hand and the dryer
    this.lastFy = o.fy;
    const depthReq = o.depthAt ? this.depthCopy(enc, o.depthAt, o.cam, o.fy) : null;
    const stamp = timed && o.sides[0].fur;
    if (stamp) { enc.resolveQuerySet(this.ts.qs, 0, 12, this.ts.res, 0); enc.copyBufferToBuffer(this.ts.res, 0, this.ts.rb, 0, 96); }
    let grab = null;      // pixels of this frame, copied in its own command buffer (fur.rnd.grab())
    if (this.grabReq) {
      const row = Math.ceil(W * 4 / 256) * 256;
      grab = { buf: device.createBuffer({ size: row * H, usage: GPUBufferUsage.MAP_READ | GPUBufferUsage.COPY_DST }), row, res: this.grabReq };
      this.grabReq = null;
      enc.copyTextureToBuffer({ texture: tex }, { buffer: grab.buf, bytesPerRow: row }, [W, H]);
    }
    device.queue.submit([enc.finish()]);
    if (stamp) {
      this.ts.busy = true; this.ts.seq = (this.ts.seq || 0) + 1;
      this.ts.last = this.ts.rb.mapAsync(GPUMapMode.READ).then(() => {
        const t = new BigInt64Array(this.ts.rb.getMappedRange().slice(0)); this.ts.rb.unmap(); this.ts.busy = false;
        const ms = (a) => Number(t[a + 1] - t[a]) / 1e6;
        this.passMs = { body: ms(0), strands: ms(2), sort: ms(4), splat: ms(6), light: lit ? ms(8) : 0, total: Number(t[this.exact ? 11 : 7] - (lit ? t[8] : t[0])) / 1e6, path: v24 ? 'v24' : 'v23' };
        return this.passMs;
      });
    }
    if (grab) {
      grab.buf.mapAsync(GPUMapMode.READ).then(() => {
        const src = new Uint8Array(grab.buf.getMappedRange()), px = new Uint8Array(W * H * 4);
        for (let y = 0; y < H; y++) px.set(src.subarray(y * grab.row, y * grab.row + W * 4), y * W * 4);
        grab.buf.unmap(); grab.buf.destroy();
        grab.res({ W, H, px, bgra: this.shown === 'bgra8unorm', path: v24 ? 'v24' : 'v23' });
      });
    }
    if (depthReq) this.depthRead(depthReq);
    if (!this.gpuBusy) {
      this.gpuBusy = true; const t0 = performance.now();
      device.queue.onSubmittedWorkDone().then(() => { const dt = performance.now() - t0; this.gpuMs = this.gpuMs ? 0.8 * this.gpuMs + 0.2 * dt : dt; this.gpuBusy = false; });
    }
    if (statsCopied) {
      this.statsBusy = true;
      this.rbStats.mapAsync(GPUMapMode.READ).then(() => { this.drawn = new Uint32Array(this.rbStats.getMappedRange())[1]; this.rbStats.unmap(); this.statsBusy = false; });
    }
    if (doPick) {
      this.pickBusy = true;
      this.rbPick.mapAsync(GPUMapMode.READ).then(() => {
        const gid = new Uint32Array(this.rbPick.getMappedRange())[1]; this.rbPick.unmap(); this.pickBusy = false;
        if (this.onPick) this.onPick(gid !== 0xffffffff && gid < N ? this.describe(gid) : null);
      });
    } else if (o.pick && pickSide >= 0 && this.onPick) this.onPick(null);
    if (doSel) {
      this.selBusy = true;
      this.rbSel.mapAsync(GPUMapMode.READ).then(() => {
        const a = new Float32Array(this.rbSel.getMappedRange());
        const s = { bendDeg: Math.hypot(a[3], a[4], a[5]) * 180 / Math.PI, gain: a[6] };
        this.rbSel.unmap(); this.selBusy = false;
        if (this.onSel) this.onSel(s);
      });
    }
    return this.frame;
  }

  // ------------------------------------------------------------------------------------------- per-strand dynamics
  // v20: mode 0 = kernels only (as before), 1 = kernels + per-strand touch and decorrelation, 2 = strands only
  // (shaders.js SDYN). Pipelines compile asynchronously; if they fail, the page stays in mode 0 (onStrandDyn(error)).
  initStrandDyn() {
    const R = this.R, BU = this.BU;
    this.bSChord = this.empty(R * 16);
    this.bSState = this.empty(R * 80);
    this.bSOut = this.empty(R * 16);
    this.bSD = this.empty(144, BU.UNIFORM);
    this.sdBuf = new ArrayBuffer(144);
    // velocity grid of mode 2 over the rest roots (the strands' skinning points), cubic cells
    const fq = new Float32Array(this.strandData.buffer, this.strandData.byteOffset, this.strandData.length);
    const lo = [Infinity, Infinity, Infinity], hi = [-Infinity, -Infinity, -Infinity];
    for (let r = 0; r < R; r++) for (let d = 0; d < 3; d++) {
      const v = fq[r * S.STRAND_STRIDE + 2 + d];
      if (v < lo[d]) lo[d] = v;
      if (v > hi[d]) hi[d] = v;
    }
    const G = 64, cell = Math.max(hi[0] - lo[0], hi[1] - lo[1], hi[2] - lo[2]) / (G - 2);
    const glo = lo.map((v) => v - cell), dims = [0, 1, 2].map((d) => Math.min(G + 2, Math.ceil((hi[d] - glo[d]) / cell) + 2));
    this.sgrid = { lo: glo, cell, dims };
    this.bGrid = this.empty(dims[0] * dims[1] * dims[2] * 16);
    this.smode = 0; this.sparams = { variation: 1, coh: 25 };
    this.sdReady = false; this.soutValid = false; this.sdError = null; this.clearStrand = false; this.onStrandDyn = null;
    this.makeStrandDyn();
  }
  async makeStrandDyn() {
    const dev = this.device;
    const mk = (code, label) => dev.createComputePipelineAsync({ label, layout: 'auto',
      compute: { module: dev.createShaderModule({ code, label }), entryPoint: 'main' } });
    try {
      const [pc, pg, pd] = await Promise.all([mk(S.SCHORD, 'schord'), mk(S.SGRID, 'sgrid'), mk(S.SDYN, 'sdyn')]);
      this.pSChord = pc; this.pSGrid = pg; this.pSDyn = pd;
      this.writeSD(1 / 30, 0);
      const enc = dev.createCommandEncoder();
      const ps = enc.beginComputePass();
      ps.setPipeline(pc); ps.setBindGroup(0, this.bg(pc, [[0, this.bSD], [1, this.bStrand], [2, this.bGauss], [3, this.bSChord]]));
      ps.dispatchWorkgroups(Math.ceil(this.R / 64));
      ps.end();
      dev.queue.submit([enc.finish()]);
      this.bgSGrid = this.bg(pg, [[0, this.bSD], [1, this.bStrand], [2, this.bSState], [3, this.bGrid]]);
      this.sdReady = true;
      this.makeStrandDynBG();
      if (this.onStrandDyn) this.onStrandDyn(null);
    } catch (e) {
      this.sdError = String((e && e.message) || e);
      console.error('per-strand dynamics unavailable:', e);
      if (this.onStrandDyn) this.onStrandDyn(this.sdError);
    }
  }
  makeStrandDynBG() {
    if (!this.sdReady || !this.clip) return;
    this.bgSDyn = this.bg(this.pSDyn, [[0, this.bSD], [1, this.clip.bJoints], [2, this.bStrand], [3, this.bGst], [4, this.bGstatic],
      [5, this.bSChord], [6, this.bSState], [7, this.bSOut], [8, this.bGrid], [9, this.bTouch]]);
  }
  // mode: 0 | 1 | 2; sp: { variation (0-2), coh (1/s, mode 2) }
  setStrandMode(mode, sp) {
    if (sp) this.sparams = { ...this.sparams, ...sp };
    if (mode !== undefined && mode !== this.smode) { this.smode = mode; this.clearStrand = true; }
  }
  writeSD(dt, slot) {
    const u = new Uint32Array(this.sdBuf), f = new Float32Array(this.sdBuf);
    const p = this.dyn ? this.dyn.p : {}, v = this.sparams.variation, g = this.man.guides.gravity, G = this.sgrid;
    const deg = Math.PI / 180;
    u[0] = this.R; u[1] = this.K; u[2] = slot; u[3] = this.smode;
    f[4] = dt; f[5] = 1 / dt; f[6] = 0.15 * v; f[7] = 0.04 * v;             // gain jitter, longest lag (s)
    f[8] = p.f_ref ?? 3; f[9] = p.h_ref ?? 0.05; f[10] = p.len_exp ?? 1.5; f[11] = p.f_min ?? 1.5;
    f[12] = p.f_max ?? 30; f[13] = p.zeta ?? 0.35; f[14] = p.drag ?? 0; f[15] = 0.2 * v;   // frequency/damping jitter
    f[16] = p.inertia_gain ?? 1; f[17] = p.inertia_limit_g ?? 2; f[18] = p.gravity_gain ?? 1; f[19] = this.sparams.coh;
    f[20] = g[0]; f[21] = g[1]; f[22] = g[2]; f[23] = (this.satDeg ?? 30) * deg;
    f[24] = (p.floor_give_deg ?? 0) * deg; f[25] = p.velocity_correction ?? 1; f[26] = Math.min(0.9, 0.45 * v); f[27] = 0.6 * v;
    f[28] = G.lo[0]; f[29] = G.lo[1]; f[30] = G.lo[2]; f[31] = G.cell;
    u[32] = G.dims[0]; u[33] = G.dims[1]; u[34] = G.dims[2]; u[35] = this.man.animal === 'shiba' ? 0xffffffff : Math.min(0xffffffff, Math.ceil((this.dens ?? 1) * 0x100000000));
    this.device.queue.writeBuffer(this.bSD, 0, this.sdBuf);
  }
  // one step of the strands over the time since the last picture (n substeps, not a whole number); returns whether the strands read their rotation
  encodeStrandDyn(enc, n, slot) {
    if (!this.smode || !this.sdReady || !this.bgSDyn) return false;
    if (this.clearStrand) { enc.clearBuffer(this.bSState); enc.clearBuffer(this.bSOut); this.soutValid = false; this.clearStrand = false; }
    if (n < 1e-3 && this.soutValid && !(this.dens > this.sdDens)) return true;      // (more strands drawn than before: they need theirs)
    this.sdDens = this.dens;
    const dt = n >= 1e-3 ? Math.min(n / (this.man.guides.fps * this.clip.S), 0.5) : 1 / 240;
    this.writeSD(dt, slot);
    if (this.smode === 2) {
      enc.clearBuffer(this.bGrid);
      const pg = enc.beginComputePass();
      pg.setPipeline(this.pSGrid); pg.setBindGroup(0, this.bgSGrid); pg.dispatchWorkgroups(Math.ceil(this.R / 64));
      pg.end();
    }
    const ps = enc.beginComputePass();
    ps.setPipeline(this.pSDyn); ps.setBindGroup(0, this.bgSDyn); ps.dispatchWorkgroups(Math.ceil(this.R / 64));
    ps.end();
    this.soutValid = true;
    return true;
  }

  // ------------------------------------------------------------------------------------------- body depth read-back
  // copy the body depth around canvas pixel `at` into the read-back buffer (null while a read is in flight)
  depthCopy(enc, at, cam, fy) {
    if (this.depthBusy || !this.texZ || !cam) return null;
    const W = this.W, H = this.H, h = (DEPTH_WIN - 1) / 2;
    const x0 = Math.max(0, Math.min(W - DEPTH_WIN, Math.round(at[0]) - h));
    const y0 = Math.max(0, Math.min(H - DEPTH_WIN, Math.round(at[1]) - h));
    enc.copyTextureToBuffer({ texture: this.texZ, origin: { x: x0, y: y0 } }, { buffer: this.rbDepth, bytesPerRow: 256, rowsPerImage: DEPTH_WIN },
      { width: DEPTH_WIN, height: DEPTH_WIN });
    this.depthBusy = true;
    return { x0, y0, px: at[0], py: at[1], cam, fy, W, H, frame: this.frame };
  }
  depthRead(req) {
    this.rbDepth.mapAsync(GPUMapMode.READ).then(() => {
      const a = new Float32Array(this.rbDepth.getMappedRange().slice(0));
      this.rbDepth.unmap(); this.depthBusy = false;
      // the body pixel nearest to the pointer inside the window (its depth is camera z)
      let best = null, bd = Infinity;
      for (let j = 0; j < DEPTH_WIN; j++) for (let i = 0; i < DEPTH_WIN; i++) {
        const z = a[j * 64 + i];
        if (!(z < 1e20) || z <= 0) continue;
        const dx = req.x0 + i - req.px, dy = req.y0 + j - req.py, d = dx * dx + dy * dy;
        if (d < bd) { bd = d; best = { z, u: req.x0 + i + 0.5, v: req.y0 + j + 0.5 }; }
      }
      if (this.onDepth) this.onDepth(best ? { ...best, ...this.unproject(req, best.u, best.v, best.z), gap: Math.sqrt(bd) } : null, req);
    }).catch(() => { this.depthBusy = false; });
  }
  // the body point under the pointer in the frame already on screen, without drawing a new frame (hover, press)
  readDepth(at) {
    if (this.depthBusy || !this.lastCam) return false;
    const enc = this.device.createCommandEncoder();
    const req = this.depthCopy(enc, at, this.lastCam, this.lastFy);
    this.device.queue.submit([enc.finish()]);
    if (req) this.depthRead(req);
    return !!req;
  }
  // world point of canvas pixel (u, v) at camera depth z, for the camera of a drawn frame (OpenCV, cx = W/2, cy = H/2)
  unproject(req, u, v, z) {
    const cam = req.cam, X = (u - req.W / 2) / req.fy * z, Y = (v - req.H / 2) / req.fy * z;
    const world = [0, 1, 2].map((i) => cam.pos[i] + X * cam.x[i] + Y * cam.y[i] + z * cam.f[i]);
    return { world, ray: cam.f };
  }
  // pixels of the next drawn frame (A/B checks): resolves with { W, H, px (RGBA or BGRA bytes), bgra, path }
  grab() {
    if (!this.debug) return Promise.reject(new Error('open the page with ?infra=ab or ?timing'));
    return new Promise((res) => { this.grabReq = res; });
  }

  // strand and Gaussian behind a Gaussian index (CPU tables)
  describe(gid) {
    const goff = this.goff; let lo = 0, hi = this.R;
    while (hi - lo > 1) { const m = (lo + hi) >> 1; if (goff[m] <= gid) lo = m; else hi = m; }
    const r = lo, n = goff[r + 1] - goff[r];
    let L = 0; for (let i = goff[r]; i < goff[r + 1]; i++) L += f16(this.gauss[3 * i + 1] & 0xffff);
    const w1 = this.gauss[3 * gid + 1], w2 = this.gauss[3 * gid + 2];
    const gw = this.strandData.subarray(r * S.STRAND_STRIDE + 19, r * S.STRAND_STRIDE + 23);
    let k = 0; for (let i = 0; i < 16; i++) if ((gw[i >> 2] >>> (8 * (i & 3))) & 255) k++;
    return { gid, strand: r, i: gid - goff[r] + 1, n, len: L * 1e3, gl: f16(w1 & 0xffff) * 1e3, w: f16(w1 >>> 16) * 1e3, op: (w2 >>> 24) / 255, k };
  }

  // debugging: guide tips after simulating to frame f (compare with the H100 runs)
  async tipsAt(f, dynOn = true) {
    const enc = this.device.createCommandEncoder();
    this.encodeReset(enc);
    for (let i = 1; i <= f; i++) this.encodeStep(enc, i);
    const rb = this.device.createBuffer({ size: this.K * 12, usage: GPUBufferUsage.MAP_READ | GPUBufferUsage.COPY_DST });
    enc.copyBufferToBuffer(this.bGst, S.GSTATE.tip * this.K * 4, rb, 0, this.K * 12);
    this.device.queue.submit([enc.finish()]);
    await rb.mapAsync(GPUMapMode.READ);
    const out = new Float32Array(rb.getMappedRange()).slice(); rb.unmap(); rb.destroy();
    this.simFrame = f; this.frame = f; this.pendingReset = false; this.goal = null;
    return out;
  }
}
