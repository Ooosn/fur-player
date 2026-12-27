// The body's texture and light on the fur (28 Dec): the mesh gives the hairs their colour and their light, as it already
// gives them their motion. Derived from the v24 strand pass (shaders_infra.js) and the v23 body pass (shaders.js), whose
// skinning, bending and projection stay as they are.
//  - Colour: every hair takes the texture's colour at its root (hairs.bin: place in the texture, skin normal, coat height).
//  - Light map: the body and a quarter of the hairs seen from the light, 1024 x 1024, as (how much fur, its mean depth,
//    body or not, body depth). Light dies with the depth below the first fur it meets.
//  - Per Gaussian: a coat normal between the skin's normal and the hair's own, two hair highlights, darker towards the skin.
//  - Per hair: ambient occlusion from the body's depth on screen (between the legs, under the chin and the belly).
//  - All light comes from an environment map (tools/envs.py): its brightest patch is kept apart so that it casts the shadow,
//    the rest is nine spherical-harmonic coefficients; the hairs also mirror a blurred copy of the map.
//  - The map is the backdrop; its ground takes the shadow of the light map.
import { BODY, FRAME_STRUCT, STRAND_STRIDE, STRANDS } from './shaders.js?v=47';
import { STRANDS2 } from './shaders_infra.js?v=47';

export const LMAP = 1024;                // light map, texels per side
export const LIT = 9;                    // colour mode of the texture and the light
const SHARE = 4;                         // one hair in so many casts the shadow
export const LIGHT_BYTES = 400;

function must(s, from, to) {
  if (!s.includes(from)) throw new Error(`shader patch target missing: ${from.slice(0, 80)}`);
  return s.split(from).join(to);
}

const LIGHT_STRUCT = /* wgsl */`
struct Light {
  view: mat4x4<f32>,            // world -> light map: x, y in 0..1, z metres along the light from the animal's middle
  dir: vec4<f32>,               // towards the light; w: half the side of the map (m)
  look: vec4<f32>,              // gloss of the coat, width of the shadow's edge per metre, -, how fast light dies in the coat (m)
  key: vec4<f32>,               // the map's brightest patch: its light; w: its share of the light on the ground
  turn: vec4<f32>,              // cos and sin of the map's turn, the turn in rounds; w: strength of the ground's grain
  sh: array<vec4<f32>, 9>,      // the light of the rest of the map (spherical harmonics, irradiance / pi); w of the first: height of the grass (m), 0 = none
  eye: array<vec4<f32>, 8>,     // for each eye: its disc (centre at rest, radius) and the photograph's camera (3 rows)
};
fn lin3(c: vec3<f32>) -> vec3<f32> { return select(pow((c + 0.055) / 1.055, vec3<f32>(2.4)), c / 12.92, c <= vec3<f32>(0.04045)); }
fn srgb3(c: vec3<f32>) -> vec3<f32> { return select(1.055 * pow(max(c, vec3<f32>(1e-6)), vec3<f32>(1.0 / 2.4)) - 0.055, c * 12.92, c <= vec3<f32>(0.0031308)); }
fn oct_un(u: u32) -> vec3<f32> {
  var a = f32(u & 0xffffu) / 65535.0 * 2.0 - 1.0;
  var b = f32(u >> 16u) / 65535.0 * 2.0 - 1.0;
  let z = 1.0 - abs(a) - abs(b);
  let t = max(-z, 0.0);
  a += select(t, -t, a >= 0.0);
  b += select(t, -t, b >= 0.0);
  return normalize(vec3<f32>(a, b, z));
}
// light left at depth z (m along the light), s = a texel of the light map
fn reach(s: vec4<f32>, z: f32) -> f32 {
  let fur = exp(-max(z - s.y / max(s.x, 1e-3) - 0.003, 0.0) / L.look.w);
  let body = exp(-max(z - s.w / max(s.z, 1e-3) - 0.012, 0.0) / 0.012);
  return mix(1.0, fur, s.x) * mix(1.0, body, s.z);
}
// a direction in the environment map's own frame, and its place in the picture
fn inmap(d: vec3<f32>) -> vec3<f32> { return vec3<f32>(L.turn.x * d.x + L.turn.y * d.y, L.turn.x * d.y - L.turn.y * d.x, d.z); }
fn mapuv(d: vec3<f32>) -> vec2<f32> { return vec2<f32>(fract(L.turn.z - atan2(d.y, d.x) / 6.2831853 + 1.0), acos(clamp(d.z, -1.0, 1.0)) / 3.14159265); }
// light of the whole map (without its brightest patch) on a surface that faces n
fn around(w: vec3<f32>) -> vec3<f32> {
  let n = inmap(w);
  let c = L.sh[0].xyz * 0.282095 + 0.488603 * (L.sh[1].xyz * n.y + L.sh[2].xyz * n.z + L.sh[3].xyz * n.x)
    + 1.092548 * (L.sh[4].xyz * n.x * n.y + L.sh[5].xyz * n.y * n.z + L.sh[7].xyz * n.x * n.z)
    + L.sh[6].xyz * 0.315392 * (3.0 * n.z * n.z - 1.0) + L.sh[8].xyz * 0.546274 * (n.x * n.x - n.y * n.y);
  return max(c, vec3<f32>(0.0));
}
// what the screen shows of a linear colour: a soft shoulder above .45 (tools/envs.py uses the same for the picture)
fn shown(c: vec3<f32>) -> vec3<f32> { return srgb3(select(0.45 + 0.55 * (1.0 - exp(-(c - 0.45) / 0.55)), max(c, vec3<f32>(0.0)), c < vec3<f32>(0.45))); }
`;

// ------------------------------------------------------------------------------------------------ the strand pass, lit
let s = STRANDS2;
s = must(s, 'fn cull(g0: u32', LIGHT_STRUCT + /* wgsl */`
@group(0) @binding(10) var<uniform> L: Light;
@group(0) @binding(11) var hairs: texture_2d<u32>;
@group(0) @binding(12) var skin: texture_2d<f32>;
@group(0) @binding(13) var lightmap: texture_2d<f32>;
@group(0) @binding(16) var gloss: texture_2d<f32>;
@group(0) @binding(17) var round_: sampler;
// how open the root stands: nearer parts of the body around it on the screen take ambient light away
fn openness(p: vec3<f32>, r: u32) -> f32 {
  let t = (F.view * vec4<f32>(p, 1.0)).xyz;
  if (t.z < F.sortz.z) { return 1.0; }
  let at = vec2<f32>(F.intr.x * t.x / t.z + F.intr.z, F.intr.y * t.y / t.z + F.intr.w);
  let size = vec2<i32>(textureDimensions(bodyz));
  const RAD = 0.055;
  let px = RAD * F.intr.x / t.z;
  let turn = f32(hash32(r) & 1023u) * (6.2832 / 1024.0);
  var shut = 0.0;
  for (var i = 0; i < 12; i++) {
    let k = f32(i);
    let a = k * 2.39996 + turn;
    let q = vec2<i32>(at + sqrt((k + 0.5) / 12.0) * px * vec2<f32>(cos(a), sin(a)));
    if (q.x < 0 || q.y < 0 || q.x >= size.x || q.y >= size.y) { continue; }
    let rise = (t.z - textureLoad(bodyz, q, 0).x) / RAD;
    let over = max(rise - 1.0, 0.0);
    shut += clamp(rise - 0.12, 0.0, 1.0) / (1.0 + 3.0 * over * over);
  }
  return 1.0 - 0.6 * shut / 12.0;
}
fn cull(g0: u32`);
s = must(s, 'if (F.sh_on == 1u) {', `if (F.sh_on == 1u && F.colour_mode != ${LIT}u) {`);
s = must(s, `  var pos = vec3<f32>(0.0);
  let k0 = key0();`, /* wgsl */`  // this hair's colour, skin normal, coat height and openness
  let lit = F.colour_mode == ${LIT}u;
  var albedo = vec3<f32>(0.0); var nrest = vec3<f32>(0.0); var nw = vec3<f32>(0.0);
  var tall = 1.0; var chance = 0.0; var open = 1.0;
  if (lit) {
    let hd = textureLoad(hairs, vec2<u32>(r & 1023u, r >> 10u), 0);
    if ((hd.z >> 31u) == 1u && !isSel) { cull(g0, g0 + cnt); return; }          // rooted on an eye: not drawn
    let size = vec2<f32>(textureDimensions(skin));
    let at = min(vec2<u32>(vec2<f32>(f32(hd.x & 0xffffu), f32(hd.x >> 16u)) / 65535.0 * size), vec2<u32>(size) - 1u);
    albedo = lin3(textureLoad(skin, at, 0).rgb);
    nrest = oct_un(hd.y); nw = normalize(rmul(M, nrest));
    tall = unpack2x16float(hd.z & 0xffffu).x;
    chance = (f32((hd.z >> 16u) & 0x7fffu) - 64.0) / 31.0;
    open = openness(P, r);
  }
  var pos = vec3<f32>(0.0);
  let k0 = key0();`);
s = must(s, '      default: {}\n    }\n    if (F.highlight', /* wgsl */`      case ${LIT}u: {
        let vw = normalize(F.cam.xyz - m);
        var across = nw - dot(nw, dirw) * dirw;                      // the hair's side that looks away from the skin
        let al = length(across);
        across = select(nw, across / max(al, 1e-4), al > 0.05);
        let hn = normalize(mix(nw, across, 0.65));
        let height = clamp(dot(mid, nrest) / tall, 0.0, 1.0);
        let along = (f32(i) + 0.5) / f32(cnt);
        let inner = exp(-1.3 * (1.0 - max(height, 0.75 * along)));
        let lp = (L.view * vec4<f32>(m, 1.0)).xyz;
        let lm = textureLoad(lightmap, clamp(vec2<i32>(lp.xy * ${LMAP}.0), vec2<i32>(0), vec2<i32>(${LMAP - 1})), 0);
        let light = reach(lm, lp.z);
        let nl = dot(hn, L.dir.xyz);
        let sun = max((nl + 0.35) / 1.35, 0.0) * light * (0.5 + 0.5 * inner);
        var c = albedo * (around(hn) * inner * open + L.key.rgb * sun * mix(1.0, open, 0.35));
        // two highlights along the hair: a white one on its surface, a coloured one from inside it
        let hv = normalize(vw + L.dir.xyz);
        let sparkle = exp(0.9 * chance - 0.4) * clamp(nl * 3.0, 0.0, 1.0) * light;
        let a1 = dot(normalize(dirw - 0.10 * hn), hv) / 0.10;
        let a2 = dot(normalize(dirw + 0.10 * hn), hv) / 0.25;
        let grey = (albedo.r + albedo.g + albedo.b) / 3.0;
        // the map mirrored along the hair (the way it reflects towards the eye, on the side away from the skin)
        let tv = dot(dirw, vw);
        let mirror = textureSampleLevel(gloss, round_, mapuv(normalize(sqrt(max(1.0 - tv * tv, 0.0)) * across - tv * dirw)), 0.0).rgb;
        let rim = pow(1.0 - abs(dot(hn, vw)), 3.0);
        c += L.look.x * mirror * open * inner * (0.012 + 0.05 * rim + 0.10 * albedo) * exp(0.5 * chance - 0.12);
        c += L.key.rgb * sparkle * (0.045 * exp(-0.5 * a1 * a1) * (0.1 + grey) + 0.62 * exp(-0.5 * a2 * a2) * albedo);
        col = shown(c * exp(0.05 * chance));
      }
      default: {}
    }
    if (F.highlight`);
export const STRANDS_LIT = s;

// ------------------------------------------------------------------------------------------------ the light map
// one hair in SHARE thrown on the light's map: how much of it, and how deep
const head = STRANDS.slice(0, STRANDS.indexOf('  // view-dependent gain'));
let c = head;
c = must(c, '@group(0) @binding(5) var<storage, read_write> recs: array<u32>;\n@group(0) @binding(6) var<storage, read_write> keys: array<u32>;\n@group(0) @binding(7) var<storage, read_write> scratch: array<atomic<u32>>;\n',
  '@group(0) @binding(5) var<storage, read_write> grid: array<atomic<u32>>;\n@group(0) @binding(10) var<uniform> L: Light;\n@group(0) @binding(11) var hairs: texture_2d<u32>;\n');
c = must(c, 'fn putf(i: u32, v: f32) { atomicStore(&scratch[i], bitcast<u32>(v)); }', LIGHT_STRUCT);
c = must(c, `fn cull(g0: u32, g1: u32) { for (var g = g0; g < g1; g++) { keys[g] = ${0xffffffff}u; } }`, '');
c = must(c, 'let r = gid3.x + gid3.y * nwg.x * 64u;', `let r = (gid3.x + gid3.y * nwg.x * 64u) * ${SHARE}u + (gid3.x & ${SHARE - 1}u);`);
c = must(c, 'cull(g0, g0 + cnt); return;', 'return;');
export const CAST = c + /* wgsl */`
  if ((textureLoad(hairs, vec2<u32>(r & 1023u, r >> 10u), 0).z >> 31u) == 1u) { return; }
  var pos = vec3<f32>(0.0);
  let texel = 2.0 * L.dir.w / ${LMAP}.0;
  for (var i = 0u; i < cnt; i++) {
    let g = g0 + i;
    let lw = unpack2x16float(gauss[3u * g + 1u]);
    var ch = oct_dec(gauss[3u * g]) * lw.x;
    if (ang > 0.0) {
      let u = (f32(i) + 0.5) / f32(cnt);
      ch = rodrigues(kax, ang * 1.5 * (1.0 - (1.0 - u) * (1.0 - u)), ch);
    }
    let a = rmul(M, pos) + P; pos += ch; let b = rmul(M, pos) + P;
    let op = f32(gauss[3u * g + 2u] >> 24u) / 255.0;
    let q = (L.view * vec4<f32>(0.5 * (a + b), 1.0)).xyz;
    let cell = vec2<i32>(q.xy * ${LMAP}.0);
    if (cell.x < 0 || cell.y < 0 || cell.x >= ${LMAP} || cell.y >= ${LMAP}) { continue; }
    if (q.z > textureLoad(bodyz, cell, 0).x + 0.004) { continue; }              // behind the body
    let d = b - a;
    let seen = length(d - dot(d, L.dir.xyz) * L.dir.xyz) + 2.0 * lw.y;          // its length across the light
    let w = u32(clamp(op * seen * 2.5 * lw.y * max(F.region.w, 1.0) * ${SHARE}.0 / (texel * texel), 0.0, 8.0) * 128.0);
    let at = 2u * u32(cell.y * ${LMAP} + cell.x);
    atomicAdd(&grid[at], w);
    atomicAdd(&grid[at + 1u], u32(clamp(q.z / (4.0 * L.dir.w) + 0.5, 0.0, 1.0) * 1023.0 * f32(w) + 0.5) );
  }
}
`;

// grid + body depth -> (cover, cover * depth, body, body * depth), then blurred along x and y
const BLUR = /* wgsl */`
const TAP = array<f32, 5>(0.227, 0.194, 0.121, 0.054, 0.016);
`;
export const GATHER = FRAME_STRUCT + LIGHT_STRUCT + BLUR + /* wgsl */`
@group(0) @binding(0) var<uniform> L: Light;
@group(0) @binding(1) var<storage, read> grid: array<u32>;
@group(0) @binding(2) var bodyz: texture_2d<f32>;
@group(0) @binding(3) var out: texture_storage_2d<rgba16float, write>;
fn cell(q: vec2<i32>) -> vec4<f32> {
  let p = clamp(q, vec2<i32>(0), vec2<i32>(${LMAP - 1}));
  let i = 2u * u32(p.y * ${LMAP} + p.x);
  let w = f32(grid[i]);
  let cover = 1.0 - exp(-w / 128.0);
  let depth = select(0.0, (f32(grid[i + 1u]) / max(w, 1.0) / 1023.0 - 0.5) * 4.0 * L.dir.w, w > 0.0);
  let z = textureLoad(bodyz, p, 0).x;
  let solid = select(0.0, 1.0, z < 1.0e3);
  return vec4<f32>(cover, cover * depth, solid, solid * min(z, 1.0e3));
}
@compute @workgroup_size(8, 8)
fn main(@builtin(global_invocation_id) id: vec3<u32>) {
  let p = vec2<i32>(id.xy);
  var s = cell(p) * TAP[0];
  for (var i = 1; i < 5; i++) { s += (cell(p + vec2<i32>(i, 0)) + cell(p - vec2<i32>(i, 0))) * TAP[i]; }
  textureStore(out, p, s);
}
`;
export const GATHER2 = BLUR + /* wgsl */`
@group(0) @binding(0) var from_: texture_2d<f32>;
@group(0) @binding(1) var out: texture_storage_2d<rgba16float, write>;
fn cell(q: vec2<i32>) -> vec4<f32> { return textureLoad(from_, clamp(q, vec2<i32>(0), vec2<i32>(${LMAP - 1})), 0); }
@compute @workgroup_size(8, 8)
fn main(@builtin(global_invocation_id) id: vec3<u32>) {
  let p = vec2<i32>(id.xy);
  var s = cell(p) * TAP[0];
  for (var i = 1; i < 5; i++) { s += (cell(p + vec2<i32>(0, i)) + cell(p - vec2<i32>(0, i))) * TAP[i]; }
  textureStore(out, p, s);
}
`;

// ------------------------------------------------------------------------------------------------ the body: seen by the light, textured
const bodyHead = BODY.slice(0, BODY.indexOf('struct VOut'));
export const BODY_DEPTH = must(bodyHead, '@group(0) @binding(5) var<storage, read> brgb: array<u32>;', '@group(0) @binding(10) var<uniform> L: Light;') + LIGHT_STRUCT + /* wgsl */`
struct VOut { @builtin(position) pos: vec4<f32>, @location(0) z: f32 };
@vertex
fn vs(@builtin(vertex_index) vi: u32) -> VOut {
  let q = (L.view * vec4<f32>(skinned(bf[vi]), 1.0)).xyz;
  var o: VOut;
  o.pos = vec4<f32>(q.x * 2.0 - 1.0, 1.0 - 2.0 * q.y, clamp(q.z / (4.0 * L.dir.w) + 0.5, 0.0, 1.0), 1.0);
  o.z = q.z;
  return o;
}
@fragment
fn fs(v: VOut) -> @location(0) vec4<f32> { return vec4<f32>(v.z, 0.0, 0.0, 0.0); }
`;

let b = must(bodyHead, '@group(0) @binding(5) var<storage, read> brgb: array<u32>;', /* wgsl */`@group(0) @binding(5) var<storage, read> corner: array<u32>;
@group(0) @binding(6) var<storage, read> bn: array<u32>;
@group(0) @binding(10) var<uniform> L: Light;
@group(0) @binding(12) var skin: texture_2d<f32>;
@group(0) @binding(13) var lightmap: texture_2d<f32>;
@group(0) @binding(14) var smooth_: sampler;
@group(0) @binding(15) var eyes: texture_2d<f32>;
@group(0) @binding(16) var gloss: texture_2d<f32>;
@group(0) @binding(17) var round_: sampler;`);
export const BODY_LIT = b + LIGHT_STRUCT + /* wgsl */`
fn turned(v: u32) -> vec3<f32> {
  let q = oct_un(bn[v]);
  let b = 6u * v;
  var n = vec3<f32>(0.0);
  let ws = array<u32, 4>(bj[b + 2u], bj[b + 3u], bj[b + 4u], bj[b + 5u]);
  for (var i = 0u; i < 8u; i++) {
    let id = select(byte(bj[b + 1u], i - 4u), byte(bj[b], i), i < 4u);
    let w = unorm16(ws[i / 2u], i % 2u);
    if (w > 0.0) { n += w * rmul(jrot(F.slot, id), q); }
  }
  return normalize(n);
}
struct VOut { @builtin(position) pos: vec4<f32>, @location(0) z: f32, @location(1) uv: vec2<f32>, @location(2) n: vec3<f32>,
              @location(3) p: vec3<f32>, @location(4) rest: vec3<f32> };
@vertex
fn vs(@builtin(vertex_index) vi: u32) -> VOut {
  let v = bf[vi];
  let p = skinned(v);
  let t = (F.view * vec4<f32>(p, 1.0)).xyz;
  var o: VOut;
  let n = F.sortz.z; let f = F.sortz.w;
  o.pos = vec4<f32>((2.0 * F.intr.x * F.vp.z) * t.x + (2.0 * F.intr.z * F.vp.z - 1.0) * t.z,
                    -(2.0 * F.intr.y * F.vp.w) * t.y - (2.0 * F.intr.w * F.vp.w - 1.0) * t.z,
                    f / (f - n) * (t.z - n), t.z);
  o.z = t.z; o.n = turned(v); o.p = p;
  o.uv = vec2<f32>(f32(corner[vi] & 0xffffu), f32(corner[vi] >> 16u)) / 65535.0;
  o.rest = vec3<f32>(bv[3u * v], bv[3u * v + 1u], bv[3u * v + 2u]);
  return o;
}
struct FOut { @location(0) col: vec4<f32>, @location(1) z: vec4<f32> };
@fragment
fn fs(v: VOut) -> FOut {
  let n = normalize(v.n);
  let q = (L.view * vec4<f32>(v.p, 1.0)).xyz;
  let light = reach(textureSampleLevel(lightmap, smooth_, q.xy, 0.0), q.z);
  let sun = max((dot(n, L.dir.xyz) + 0.35) / 1.35, 0.0) * light;
  let shade = around(n) + L.key.rgb * sun;
  var c = lin3(textureSampleLevel(skin, smooth_, v.uv, 0.0).rgb) * shade * 0.6;           // skin between the hairs
  for (var i = 0u; i < 2u; i++) {                                                        // the eyes: a photograph on the mesh
    let d = L.eye[4u * i];
    let away = length(v.rest - d.xyz) / d.w;
    if (away < 1.4) {
      let x = vec4<f32>(v.rest, 1.0);
      let at = vec2<f32>(dot(L.eye[4u * i + 1u], x), dot(L.eye[4u * i + 2u], x)) / dot(L.eye[4u * i + 3u], x);
      c = mix(c, lin3(textureSampleLevel(eyes, smooth_, at, 0.0).rgb) * (0.35 + 0.65 * shade)
          + 0.03 * textureSampleLevel(gloss, round_, mapuv(reflect(normalize(v.p - F.cam.xyz), n)), 0.0).rgb, clamp((1.4 - away) / 0.3, 0.0, 1.0));
    }
  }
  var o: FOut;
  o.col = vec4<f32>(shown(c), 1.0);
  o.z = vec4<f32>(v.z, 0.0, 0.0, 0.0);
  return o;
}
`;

// ------------------------------------------------------------------------------------------------ the environment behind the animal
// The map itself as the backdrop. Below the horizon it is the ground: its colour from the map, a fine grain fixed to the
// world (the feet stand on it, it moves under a walking dog), the animal's shadow and the dark under its belly.
export const SKY = FRAME_STRUCT + LIGHT_STRUCT + /* wgsl */`
@group(0) @binding(0) var<uniform> F: Frame;
@group(0) @binding(10) var<uniform> L: Light;
@group(0) @binding(13) var lightmap: texture_2d<f32>;
@group(0) @binding(14) var smooth_: sampler;
@group(0) @binding(16) var picture: texture_2d<f32>;
@group(0) @binding(17) var round_: sampler;
@vertex
fn vs(@builtin(vertex_index) i: u32) -> @builtin(position) vec4<f32> { return vec4<f32>(f32(i & 1u) * 4.0 - 1.0, f32(i >> 1u) * 4.0 - 1.0, 0.0, 1.0); }
// cubic B-spline through four bilinear taps (the picture is enlarged about ten times)
fn cubic(uv: vec2<f32>) -> vec3<f32> {
  let size = vec2<f32>(textureDimensions(picture));
  let p = uv * size - 0.5; let f = fract(p); let b = floor(p);
  let g = 1.0 - f;
  let w0 = g * g * g / 6.0; let w1 = (4.0 - 3.0 * f * f * (2.0 - f)) / 6.0; let w3 = f * f * f / 6.0; let w2 = 1.0 - w0 - w1 - w3;
  let s0 = w0 + w1; let s1 = w2 + w3;
  let a = (b - 0.5 + w1 / s0) / size; let c = (b + 1.5 + w3 / s1) / size;
  return s0.y * (s0.x * textureSampleLevel(picture, round_, a, 0.0).rgb + s1.x * textureSampleLevel(picture, round_, vec2<f32>(c.x, a.y), 0.0).rgb)
       + s1.y * (s0.x * textureSampleLevel(picture, round_, vec2<f32>(a.x, c.y), 0.0).rgb + s1.x * textureSampleLevel(picture, round_, c, 0.0).rgb);
}
fn dice(q: vec2<i32>) -> f32 {
  var h = u32(q.x) * 374761393u + u32(q.y) * 668265263u; h = (h ^ (h >> 13u)) * 1274126177u;
  return f32((h ^ (h >> 16u)) & 0xffffu) / 65535.0;
}
fn noise(p: vec2<f32>) -> f32 {
  let i = vec2<i32>(floor(p)); let f = fract(p); let u = f * f * (3.0 - 2.0 * f);
  return mix(mix(dice(i), dice(i + vec2<i32>(1, 0)), u.x), mix(dice(i + vec2<i32>(0, 1)), dice(i + vec2<i32>(1, 1)), u.x), u.y) - 0.5;
}
// Grass around the feet: blades stand in the cells of a grid fixed to the world, the sight ray walks through the cells from
// the tips down to the soil. tall: height (m), cell: spacing (m), px: metres under one pixel. Returns the light on what it
// meets (mean about 1) and, in w, how yellow the blade is. The tips are level with the ground the dog stands on.
fn blades(p: vec2<f32>, e: vec2<f32>, slope: f32, tall: f32, cell: f32, px: f32) -> vec2<f32> {
  var at = vec2<i32>(floor(p / cell));
  let inv = 1.0 / max(abs(e), vec2<f32>(1e-4));
  let go = select(vec2<i32>(-1), vec2<i32>(1), e >= vec2<f32>(0.0));
  var next = (select(p / cell - vec2<f32>(at), vec2<f32>(at) + 1.0 - p / cell, e >= vec2<f32>(0.0))) * inv * cell;
  var open = 1.0; var sum = 0.0; var hue = 0.0;
  for (var i = 0; i < 26; i++) {
    let h = vec4<f32>(dice(at), dice(at + vec2<i32>(311, 97)), dice(at + vec2<i32>(-173, 541)), dice(at + vec2<i32>(733, -89)));
    let c = (vec2<f32>(at) + 0.25 + 0.5 * h.xy) * cell - p;
    let along = max(dot(c, e), 0.0);
    let depth = along * slope;                                         // below the tips, where the ray passes this blade
    let tip = tall * 0.5 * h.z * h.z;
    if (depth > tall) { break; }
    if (depth > tip) {
      let low = min((depth - tip) / (tall - tip), 1.0);                // 0 at the tip, 1 at the root
      let bend = (1.0 - low) * (1.0 - low) * (h.w - 0.5) * 0.8 * cell;
      let side = abs(c.x * e.y - c.y * e.x + bend);
      let half = 0.24 * cell * min(1.0, 0.25 + 2.2 * low);
      let a = clamp((half - side) / px + 0.5, 0.0, 1.0) * min(1.0, 2.0 * half / px);
      let deep = depth / tall;
      sum += open * a * (1.32 - 1.05 * deep) * (0.78 + 0.44 * h.w); hue += open * a * (h.x - 0.5);
      open *= 1.0 - a;
      if (open < 0.03) { break; }
    }
    if (next.x < next.y) { at.x += go.x; next.x += inv.x * cell; } else { at.y += go.y; next.y += inv.y * cell; }
  }
  return vec2<f32>(sum + open * 0.30, hue);
}
struct FOut { @location(0) col: vec4<f32>, @location(1) z: vec4<f32> };
@fragment
fn fs(@builtin(position) at: vec4<f32>) -> FOut {
  let r = vec3<f32>((at.x - F.intr.z) / F.intr.x, (at.y - F.intr.w) / F.intr.y, 1.0);
  let d = normalize(vec3<f32>(dot(F.view[0].xyz, r), dot(F.view[1].xyz, r), dot(F.view[2].xyz, r)));
  var c = lin3(cubic(mapuv(d)));
  let t = (F.shadow.z - F.cam.z) / min(d.z, -1e-4);
  if (d.z < -1e-3 && t > 0.0 && t < 60.0) {
    let p = F.cam.xyz + t * d;
    let wide = t / (F.intr.x * sqrt(-d.z));                           // metres of ground under one pixel (between its two sides)
    var g = 0.0; var size = 0.5;
    for (var i = 0; i < 5; i++) {
      g += noise(p.xy / size + 17.3 * f32(i)) * clamp(size / (3.0 * wide) - 0.5, 0.0, 1.0);
      size *= 0.36;
    }
    c *= exp(L.turn.w * g * smoothstep(0.015, 0.09, -d.z));
    let tall = L.sh[0].w;
    if (tall > 0.0) {                                                  // farther away it is the photograph's own grass
      let show = smoothstep(0.05, 0.13, -d.z);
      if (show > 0.0) {
        // blades grow wider with distance, by doubling: about as wide on the picture everywhere
        let px = t / F.intr.x; let lod = max(log2(px / 0.0011), 0.0); let k = floor(lod);
        let flat = max(length(d.xy), 1e-3); let e = d.xy / flat; let slope = -d.z / flat;
        let cell = 0.0085 * exp2(k);
        var b = blades(p.xy, e, slope, tall, cell, px);
        let more = smoothstep(0.6, 1.0, lod - k);
        if (more > 0.0) { b = mix(b, blades(p.xy, e, slope, tall, 2.0 * cell, px), more); }
        c *= mix(vec3<f32>(1.0), 1.12 * b.x * (1.0 + b.y * vec3<f32>(0.55, 0.12, -0.2)), show);
      }
    }
    let q = (L.view * vec4<f32>(p, 1.0)).xyz;
    let edge = min(min(q.x, 1.0 - q.x), min(q.y, 1.0 - q.y));
    var a = 0.0;
    if (edge > 0.0) {
      // the edge is as wide as what casts it is far away: first the mean distance of what stands before the light
      let per = L.look.y / (2.0 * L.dir.w);
      var gap = 0.0; var hit = 1e-4;
      for (var i = 0; i < 12; i++) {
        let k = f32(i);
        let s = textureSampleLevel(lightmap, smooth_, q.xy + sqrt((k + 0.5) / 12.0) * min(0.5 * per, 0.10) * vec2<f32>(cos(k * 2.39996), sin(k * 2.39996)), 0.0);
        gap += max(q.z * s.x - s.y, 0.0) + max(q.z * s.z - s.w, 0.0); hit += s.x + s.z;
      }
      let rad = clamp(per * gap / hit, 0.004, 0.10);
      for (var i = 0; i < 32; i++) {
        let k = f32(i);
        let s = textureSampleLevel(lightmap, smooth_, q.xy + sqrt((k + 0.5) / 32.0) * rad * vec2<f32>(cos(k * 2.39996), sin(k * 2.39996)), 0.0);
        a += (1.0 - (1.0 - s.x) * (1.0 - s.z)) / 32.0;
      }
    }
    c *= 1.0 - L.key.w * a * smoothstep(0.0, 0.06, edge);
    let fw = vec2<f32>(F.shadow2.y, F.shadow2.z);
    let e = p.xy - F.shadow.xy;
    // the trunk (an ellipsoid of 0.44 x 0.17 m half axes) hides part of the sky from the ground
    let high = max(L.look.z - F.shadow.z, 0.2);
    let b = vec3<f32>(dot(e, fw) / 0.44, dot(e, vec2<f32>(-fw.y, fw.x)) / 0.17, high / 0.17);
    let near = vec3<f32>(b.x / max(1.0, abs(b.x)) * max(abs(b.x) - 0.55, 0.0) * 2.6, b.y, b.z);
    c *= 1.0 - (1.0 - L.key.w) * 0.85 * clamp(1.9 * near.z / pow(dot(near, near), 1.5) * near.z, 0.0, 0.8);
  }
  var o: FOut;
  o.col = vec4<f32>(srgb3(c) + (dice(vec2<i32>(at.xy)) - 0.5) / 255.0, 1.0);
  o.z = vec4<f32>(1.0e30, 0.0, 0.0, 0.0);
  return o;
}
`;
