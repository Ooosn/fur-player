# Fur player

Real-time WebGPU player for a Border Collie, a cat and a black Shiba Inu. Each pet has about 600,000 outer hairs with live dynamics, motion-captured actions and a stroking tool. The Shiba also has 600,000 short undercoat hairs that follow the outer coat. Choose the trained Gaussian colours or a body texture, then switch and rotate the environment light.

A desktop GPU is recommended. The player loads the Collie by default and fetches other pets when selected. [Open the Shiba directly](https://ooosn.github.io/fur-player/?pet=shiba&motion=trot).

To run it locally, serve this folder, for example `python -m http.server 8000`, and open http://localhost:8000/.

Controls: drag to orbit, right-drag to pan, wheel to zoom, double-click to reset the view, [H] to stroke the fur,
[Space] to play or pause, [1]-[6] for the motions. Settings are behind the sliders button at the bottom right.

Licences: the code is Apache-2.0; the environment maps are from Poly Haven (CC0); the Gaussian projection is ported from gsplat (Apache-2.0); the dog motion capture
is by Zhang, Starke, Komura and Saito (2018, AI4Animation), CC BY-NC 4.0, for non-commercial use only.
