// What the renderer needs of a motion clip, computed once when the clip is chosen: the joint transforms and the tracks of
// camera and shadow. Without the GPU, so that a worker can do it too (clipwork.js).
import { looseSkin } from './skin.js?v=24';

// rec: per frame, substep and joint a quaternion x y z w and a translation x y z, 0; sk: loose skin (skin.js)
export function prepareClip(rec, F, Sx, rig, fps, sk) {
  const J = 39;
  const jm = new Float32Array(F * Sx * J * 12);
  for (let i = 0; i < F * Sx * J; i++) {
    const b = i * 8, x = rec[b], y = rec[b + 1], z = rec[b + 2], w = rec[b + 3], o = i * 12;
    jm[o] = 1 - 2 * (y * y + z * z); jm[o + 1] = 2 * (x * y - z * w); jm[o + 2] = 2 * (x * z + y * w); jm[o + 3] = rec[b + 4];
    jm[o + 4] = 2 * (x * y + z * w); jm[o + 5] = 1 - 2 * (x * x + z * z); jm[o + 6] = 2 * (y * z - x * w); jm[o + 7] = rec[b + 5];
    jm[o + 8] = 2 * (x * z - y * w); jm[o + 9] = 2 * (y * z + x * w); jm[o + 10] = 1 - 2 * (x * x + y * y); jm[o + 11] = rec[b + 6];
  }
  // per frame: centre of all joints and heading (pelvis -> chest) for the shadow; middle of pelvis and chest for the
  // camera (the centre of all joints swings with the legs, head and tail at the stride rate: the camera shook)
  const cen = new Float32Array(F * 3), head = new Float32Array(F * 2), core = new Float32Array(F * 3);
  for (let fr = 0; fr < F; fr++) {
    const base = ((fr * Sx + Sx - 1) * J) * 12;
    let cx = 0, cy = 0, cz = 0; const P = [];
    for (let j = 0; j < J; j++) {
      const o = base + j * 12, q = rig[j];
      const px = jm[o] * q[0] + jm[o + 1] * q[1] + jm[o + 2] * q[2] + jm[o + 3];
      const py = jm[o + 4] * q[0] + jm[o + 5] * q[1] + jm[o + 6] * q[2] + jm[o + 7];
      const pz = jm[o + 8] * q[0] + jm[o + 9] * q[1] + jm[o + 10] * q[2] + jm[o + 11];
      cx += px; cy += py; cz += pz; P.push([px, py, pz]);
    }
    cen[3 * fr] = cx / J; cen[3 * fr + 1] = cy / J; cen[3 * fr + 2] = cz / J;
    for (let d = 0; d < 3; d++) core[3 * fr + d] = 0.5 * (P[5][d] + P[8][d]);
    const hx = P[8][0] - P[5][0], hy = P[8][1] - P[5][1], hn = Math.hypot(hx, hy) || 1;
    head[2 * fr] = hx / hn; head[2 * fr + 1] = hy / hn;
  }
  const smooth = (a, dim, sig) => {               // Gaussian smoothing along the frames
    const out = new Float32Array(a.length), rad = Math.ceil(3 * sig), W = Array.from({ length: 2 * rad + 1 }, (_, i) => Math.exp(-0.5 * (i - rad) * (i - rad) / (sig * sig)));
    for (let fr = 0; fr < F; fr++) for (let d = 0; d < dim; d++) {
      let s = 0, ws = 0;
      for (let k = -rad; k <= rad; k++) { const t = Math.min(F - 1, Math.max(0, fr + k)); const w = W[k + rad]; s += w * a[t * dim + d]; ws += w; }
      out[fr * dim + d] = s / ws;
    }
    return out;
  };
  // loose skin of the trunk (skin.js) after the camera and shadow tracks, which keep following the bones
  const skinStats = sk.on && sk.amount > 0 ? looseSkin(jm, F, Sx, rig, fps, sk) : null;
  const trackXY = smooth(core, 3, 12), trackZ = smooth(core, 3, 24);       // 0.4 s horizontally, 0.8 s vertically
  const track = new Float32Array(F * 3);
  for (let fr = 0; fr < F; fr++) { track[3 * fr] = trackXY[3 * fr]; track[3 * fr + 1] = trackXY[3 * fr + 1]; track[3 * fr + 2] = trackZ[3 * fr + 2]; }
  return { jm, cen: smooth(cen, 3, 5), head: smooth(head, 2, 5), track, skinStats };
}
