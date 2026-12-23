import { TSDFVolume } from './tsdf.js';
import { extractMesh } from './marching-cubes.js';
import { renderDepth, backProject, trueDistance, NO_DEPTH } from './scene.js';

let sceneType = 'sphere';
let gaussians = null;
let size = 64;
let cameraIndex = 0;
let depthMap = null;
let frameVolume = null;
let globalVolume = null;

/** One handler per request type. The return value is posted back under the same request id. */
const handlers = {
    /** Start over with a new scene and an empty global volume. */
    init(data) {
        sceneType = data.type;
        gaussians = data.gaussians;
        size = data.size;
        depthMap = null;
        frameVolume = null;
        globalVolume = null;
        return {};
    },

    acquire_depth(data) {
        cameraIndex = data.cameraIndex;
        depthMap = renderDepth(cameraIndex, gaussians, data.depthNoise);
        return {
            depthMap,
            points: backProject(cameraIndex, depthMap),
            validPixels: depthMap.reduce((n, d) => n + (d !== NO_DEPTH), 0),
        };
    },

    generate_tsdf(data) {
        frameVolume = new TSDFVolume({ size, mu: data.mu });
        frameVolume.integrateDepth(cameraIndex, depthMap);
        return describeVolume(frameVolume, data.mu);
    },

    fuse_tsdf(data) {
        globalVolume ??= new TSDFVolume({ size, mu: data.mu });
        globalVolume.fuseVolume(frameVolume, data.observationWeight, data.maxTSDFWeight);
        return describeVolume(globalVolume, data.mu);
    },

    extract_mesh(data) {
        const { positions, normals } = extractMesh(globalVolume, data.weightThreshold);
        // The demo knows the ideal surface, so it can measure how far the mesh is from it
        const errors = new Float32Array(positions.length / 3);
        let sum = 0;
        for (let i = 0; i < errors.length; i++) {
            errors[i] = trueDistance(sceneType, positions[i * 3], positions[i * 3 + 1], positions[i * 3 + 2]);
            sum += Math.abs(errors[i]);
        }
        return {
            positions,
            normals,
            errors,
            triangles: errors.length / 3,
            meanError: errors.length > 0 ? sum / errors.length : null,
        };
    },
};

self.onmessage = (e) => {
    const { id, type, data } = e.data;
    self.postMessage({ id, data: handlers[type](data) });
};

/** Volume contents plus the voxels worth drawing: those inside the truncation band. */
function describeVolume(volume, mu) {
    const centers = [];
    let freeSpace = 0;
    let maxWeight = 0;
    for (let iz = 0, idx = 0; iz < volume.size; iz++) {
        for (let iy = 0; iy < volume.size; iy++) {
            for (let ix = 0; ix < volume.size; ix++, idx++) {
                if (volume.weights[idx] === 0) continue;
                maxWeight = Math.max(maxWeight, volume.weights[idx]);
                if (volume.distances[idx] >= mu * 0.999) {
                    freeSpace++;
                    continue;
                }
                centers.push(volume.center(ix), volume.center(iy), volume.center(iz));
            }
        }
    }
    return {
        distances: volume.distances,
        weights: volume.weights,
        voxelCenters: new Float32Array(centers),
        bandVoxels: centers.length / 3,
        freeSpace,
        unobserved: volume.numVoxels - freeSpace - centers.length / 3,
        maxWeight,
    };
}
