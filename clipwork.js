// The free motion, put together and prepared off the page's thread. First message: the clips; every further one: a new motion.
import { buildFree } from './free.js?v=24';
import { prepareClip } from './clip.js?v=1';
let set = null;
onmessage = ({ data }) => {
  if (data.clips) { set = data; return; }
  const { clips, rig, fps, spec } = set, seq = buildFree(clips, rig, fps, spec.seconds, spec.fade);
  const ready = prepareClip(seq.rec, seq.F, seq.S, rig, fps, data.skin);
  postMessage({ id: data.id, seq, ready }, [seq.rec.buffer, ready.jm.buffer]);
};
