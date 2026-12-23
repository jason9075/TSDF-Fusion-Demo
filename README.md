# TSDF Fusion Demo

An interactive browser demo for learning how TSDF fusion, frame/global volumes, and Marching Cubes mesh extraction work.

This project visualizes a simplified KinectFusion-style pipeline:

1. Acquire depth from a virtual camera
2. Generate a frame TSDF
3. Fuse the frame TSDF into a global TSDF
4. Extract a mesh with Marching Cubes

The demo is implemented as a zero-build web app with `Three.js`, `lil-gui`, and a `Web Worker` for TSDF computation.

## Links

- Repository: https://github.com/jason9075/TSDF-Fusion-Demo
- Live Demo: https://jason9075.github.io/TSDF-Fusion-Demo/

## Features

- Step-by-step TSDF reconstruction pipeline
- Separate frame voxels and global voxels
- Auto Play with pause, next-step, stop, and fast-forward controls
- Bilingual (EN / 中文) step card with the formula and live statistics of the current step
- 2D panel with the depth map and a TSDF slice next to the 3D view
- Voxel tooltip that shows the fusion formula with its real numbers
- Mesh error measured against the known ideal surface
- Adjustable TSDF and Marching Cubes parameters
- Synthetic Gaussian splat scene generation

## Project Structure

```text
.
├── index.html        # App entry point
├── style.css         # Shared styling
├── src/
│   ├── main.js            # Three.js scene, UI, playback flow
│   ├── content.js         # Bilingual step card, panel and tooltip text
│   ├── worker.js          # TSDF pipeline in a Web Worker
│   ├── scene.js           # Cameras, depth rendering, ground-truth surface
│   ├── tsdf.js            # Projective TSDF integration and fusion
│   ├── marching-cubes.js  # Mesh extraction from observed cells
│   └── constants.js       # Settings shared by both threads
├── tests/            # Node tests for the numerical pipeline
├── flake.nix         # Nix dev shell
└── Justfile          # Dev shortcuts
```

## Local Development

If you use Nix:

```bash
nix develop
just dev
```

Then open:

```text
http://localhost:8080
```

Without Nix, you can use a simple static server:

```bash
python3 -m http.server 8080
```

## Tests

The numerical modules run under Node 22 or newer without any dependencies:

```bash
node --test 'tests/*.test.js'
```

## Notes

- There is no bundler or build step.
- ES modules are loaded directly in the browser.
- Heavy TSDF work runs in `src/worker.js`.

## License

MIT. See [LICENSE](LICENSE).
