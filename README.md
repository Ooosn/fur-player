# Fur player

Real-time player for two reconstructed coats, a dog and a cat: 600,000 fur strands each, drawn as 7 to 8 million
strand-aligned 3D Gaussians, with live fur dynamics, motion-captured motions and a stroking tool. The fur shows either
the colours its Gaussians were trained with, or the texture of the body mesh; both can be lit by an environment map
that can be exchanged and turned. It runs in the browser with WebGPU (Chrome or Edge
113 or later, Safari 26 or later; a desktop GPU is recommended). The page loads about 256 MB of data for the
dog, and about 247 MB more when the cat is chosen.

To run it locally, serve this folder, for example `python -m http.server 8000`, and open http://localhost:8000/.

Controls: drag to orbit, right-drag to pan, wheel to zoom, double-click to reset the view, [H] to stroke the fur,
[Space] to play or pause, [1]-[6] for the motions. Settings are behind the sliders button at the bottom right.

Licences: the code is Apache-2.0; the environment maps are from Poly Haven (CC0); the Gaussian projection is ported from gsplat (Apache-2.0); the dog motion capture
is by Zhang, Starke, Komura and Saito (2018, AI4Animation), CC BY-NC 4.0, for non-commercial use only.
