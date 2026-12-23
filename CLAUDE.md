# CLAUDE.md

This file provides guidance to Claude Code (claude.ai/code) when working with code in this repository.

## Development Commands

```bash
# Enter Nix dev shell
nix develop

# Start dev server with auto-reload (port 8080)
just dev

# Test the numerical pipeline (Node 22+)
node --test 'tests/*.test.js'
```

`just dev` uses `entr` to watch `*.html`, `*.js`, `*.css` and restarts `python3 -m http.server 8080` on changes.

No build step — all source files are loaded directly in the browser via ES module import maps.

## Architecture

This is a browser-only, zero-build educational visualization of **TSDF (Truncated Signed Distance Function) fusion** and mesh extraction.

### Thread Model

- **Main thread** (`src/main.js`): Three.js scene, lil-gui controls, OrbitControls, UI state, auto-play orchestration
- **Web Worker** (`src/worker.js`): All CPU-bound TSDF computation — never block the main thread with fusion logic

Communication is via `postMessage`. Every request is `{ id, type, data }` and gets exactly one reply `{ id, data }`; `request()` in `main.js` wraps this in a Promise.

| Request | Purpose |
|---------|---------|
| `init` | New gaussian scene and grid size, empty global volume |
| `acquire_depth` | Render the depth map of camera `cameraIndex` with fresh depth noise |
| `generate_tsdf` | Build the frame TSDF from the current depth map |
| `fuse_tsdf` | Fuse the frame TSDF into the global TSDF |
| `extract_mesh` | Run Marching Cubes on the global TSDF and measure the error to the true surface |

### Observation Pipeline

**8 cameras** stand on a ring and look at the origin (see `src/constants.js`). Each observation:
1. Renders a 48×48 depth map of the gaussian scene. Splats are flat disks, composited front to back; the pixel takes the median depth.
2. Builds a frame TSDF with the projective distance `D(pixel) - |p - o|`, truncated to `[-mu, mu]`. Voxels more than `mu` behind the surface stay unobserved.
3. Fuses the frame into the global TSDF, then extracts the mesh.

The gaussian scene stays fixed during playback; only the depth noise changes per observation. `runPipeline()` drives both Auto Play and Next Step. `playback.run` changes on every reset, which stops older async loops.

### Core Data Structures

- **`TSDFVolume`** (`src/tsdf.js`): 1D `Float32Array`s `distances` (world units) and `weights`, indexed as `ix + iy*size + iz*size²`. `weights === 0` means unobserved; the distance is then meaningless. Samples sit at voxel centers.
- **Gaussians**: flat `Float32Array` with `GAUSSIAN_STRIDE` floats each. `createGaussianCloud()` fills it from the same values it draws.
- **`extractMesh`** (`src/marching-cubes.js`): skips cells with an unobserved corner. Do not replace it with three.js' `MarchingCubes` addon, which cannot do this and also shifts the mesh by half a voxel.

### Module Loading

No bundler. Dependencies loaded via import map in `index.html`:
- Three.js 0.160.0 (CDN)
- lil-gui 0.19.1 (CDN)
- KaTeX 0.16.9 (CDN, for math rendering in knowledge modal)

Import maps do not apply inside workers, so `worker.js` and its modules may only use relative imports.

### UI/UX Notes

- **Language**: EN/ZH applies to the whole page. Static text uses `.lang-en` / `.lang-zh` elements, dynamic text lives in `src/content.js`. Always write both.
- **Step card**: explains what is on screen now, with formula and live statistics. Keep it in sync with the pipeline when the algorithm changes.
- **2D panel**: depth map in step 1, horizontal TSDF slice afterwards. The slice height also cuts the 3D voxels.
- **Voxel tooltip**: shows the last fusion of that voxel with real numbers.
- **Nord color theme**: `style.css` uses the Nord palette throughout. TSDF colors: red = in front, white = surface, blue = behind.
- **Indentation**: 4 spaces (JS, CSS, HTML) — matches AGENTS.md and existing source files.
