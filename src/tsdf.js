/**
 * TSDF (Truncated Signed Distance Function) volume.
 *
 * Distances are stored in world units and truncated to [-mu, mu]. Positive values are in
 * front of the surface (camera side), negative values are behind it. weight === 0 means
 * "never observed"; the distance of such a voxel carries no information.
 */
import { EXTENT } from './constants.js';
import { getCameraAxes, projectToPixel, NO_DEPTH } from './scene.js';

export class TSDFVolume {
    /**
     * @param {Object} options
     * @param {number} options.size - Grid resolution (N x N x N)
     * @param {number} options.mu - Truncation distance in world units
     */
    constructor({ size, mu }) {
        this.size = size;
        this.mu = mu;
        this.voxelSize = (EXTENT * 2) / size;
        this.numVoxels = size ** 3;
        this.distances = new Float32Array(this.numVoxels).fill(mu);
        this.weights = new Float32Array(this.numVoxels);
    }

    /** World coordinate of the center of voxel index i along one axis. */
    center(i) {
        return (i + 0.5) * this.voxelSize - EXTENT;
    }

    /**
     * Build a single-frame TSDF from one depth map with the projective distance:
     *   sdf(p) = D(pixel(p)) - |p - o|
     * Voxels more than mu behind the measured surface are occluded and stay unobserved.
     * Voxels in front of it are observed free space and are truncated to +mu.
     */
    integrateDepth(camIdx, depthMap) {
        const axes = getCameraAxes(camIdx);
        const [ox, oy, oz] = axes.pos;
        this.distances.fill(this.mu);
        this.weights.fill(0);

        for (let iz = 0, idx = 0; iz < this.size; iz++) {
            const z = this.center(iz);
            for (let iy = 0; iy < this.size; iy++) {
                const y = this.center(iy);
                for (let ix = 0; ix < this.size; ix++, idx++) {
                    const x = this.center(ix);
                    const pixel = projectToPixel(axes, x, y, z);
                    if (pixel < 0 || depthMap[pixel] === NO_DEPTH) continue;

                    const sdf = depthMap[pixel] - Math.hypot(x - ox, y - oy, z - oz);
                    if (sdf < -this.mu) continue;
                    this.distances[idx] = Math.min(this.mu, sdf);
                    this.weights[idx] = 1;
                }
            }
        }
    }

    /**
     * Fuse a frame into this volume with a running weighted average (Curless & Levoy 1996).
     * With W = 0 the formula reduces to copying the frame, so the first frame needs no special case.
     */
    fuseVolume(frame, observationWeight, maxWeight) {
        for (let i = 0; i < this.numVoxels; i++) {
            const w = frame.weights[i] * observationWeight;
            if (w <= 0) continue;
            const W = this.weights[i];
            this.distances[i] = (W * this.distances[i] + w * frame.distances[i]) / (W + w);
            this.weights[i] = Math.min(maxWeight, W + w);
        }
    }
}
