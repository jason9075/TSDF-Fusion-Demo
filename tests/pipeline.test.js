import test from 'node:test';
import assert from 'node:assert/strict';
import { DEPTH_RES, CAM_COUNT, EXTENT, GAUSSIAN_STRIDE } from '../src/constants.js';
import { trueDistance, renderDepth, backProject, getCameraAxes, getPixelRay, projectToPixel, NO_DEPTH } from '../src/scene.js';
import { TSDFVolume } from '../src/tsdf.js';
import { extractMesh } from '../src/marching-cubes.js';

/** Small seeded generator (mulberry32), so failures are reproducible. */
function seeded(seed) {
    let a = seed;
    return () => {
        a = (a + 0x6D2B79F5) | 0;
        let t = Math.imul(a ^ (a >>> 15), 1 | a);
        t = (t + Math.imul(t ^ (t >>> 7), 61 | t)) ^ t;
        return ((t ^ (t >>> 14)) >>> 0) / 4294967296;
    };
}

/** Artifact-free gaussians on the ideal surface, sized like the ones main.js creates. */
function makeGaussians(type, count, random) {
    const out = [];
    for (let i = 0; i < count; i++) {
        const phi = random() * Math.PI * 2;
        let n;
        let p;
        if (type === 'sphere') {
            const theta = Math.acos(2 * random() - 1);
            n = [Math.sin(theta) * Math.cos(phi), Math.cos(theta), Math.sin(theta) * Math.sin(phi)];
            p = n;
        } else {
            let theta;
            do theta = random() * Math.PI * 2;
            while (random() * 1.4 > 1 + 0.4 * Math.cos(theta));
            n = [Math.cos(theta) * Math.cos(phi), Math.sin(theta), Math.cos(theta) * Math.sin(phi)];
            p = [n[0] * 0.4 + Math.cos(phi), n[1] * 0.4, n[2] * 0.4 + Math.sin(phi)];
        }
        const ref = Math.abs(n[1]) < 0.9 ? [0, 1, 0] : [1, 0, 0];
        const dot = ref[0] * n[0] + ref[1] * n[1] + ref[2] * n[2];
        const t = ref.map((v, k) => v - dot * n[k]);
        const len = Math.hypot(...t);
        out.push(...p, ...n, ...t.map(v => v / len), 0.05 + random() * 0.10, 0.03 + random() * 0.08);
    }
    assert.equal(out.length, count * GAUSSIAN_STRIDE);
    return new Float32Array(out);
}

function reconstruct(type, { observations = CAM_COUNT, noise = 0, count = 500, size = 64, muVoxels = 4, seed = 1 } = {}) {
    const random = seeded(seed);
    const gaussians = makeGaussians(type, count, random);
    const mu = muVoxels * (2 * EXTENT / size);
    const frame = new TSDFVolume({ size, mu });
    const global = new TSDFVolume({ size, mu });
    for (let i = 0; i < observations; i++) {
        const cam = i % CAM_COUNT;
        frame.integrateDepth(cam, renderDepth(cam, gaussians, noise, random));
        global.fuseVolume(frame, 1, 64);
    }
    return { global, mesh: extractMesh(global, 1) };
}

function meshError(type, { positions }) {
    let sum = 0;
    let max = 0;
    for (let i = 0; i < positions.length; i += 3) {
        const e = Math.abs(trueDistance(type, positions[i], positions[i + 1], positions[i + 2]));
        sum += e;
        max = Math.max(max, e);
    }
    return { mean: sum / (positions.length / 3), max };
}

/** A volume filled with the exact distance, observed everywhere. */
function idealVolume(type, size = 48) {
    const volume = new TSDFVolume({ size, mu: 0.4 });
    for (let z = 0, i = 0; z < size; z++) {
        for (let y = 0; y < size; y++) {
            for (let x = 0; x < size; x++, i++) {
                const d = trueDistance(type, volume.center(x), volume.center(y), volume.center(z));
                volume.distances[i] = Math.max(-0.4, Math.min(0.4, d));
                volume.weights[i] = 1;
            }
        }
    }
    return volume;
}

test('a pixel ray projects back to its own pixel', () => {
    for (let cam = 0; cam < CAM_COUNT; cam++) {
        const axes = getCameraAxes(cam);
        for (const [px, py] of [[0, 0], [10, 37], [47, 47], [24, 23]]) {
            const p = getPixelRay(axes, px, py).map((v, k) => axes.pos[k] + 2 * v);
            assert.equal(projectToPixel(axes, ...p), py * DEPTH_RES + px);
        }
    }
});

test('Marching Cubes on an exact sphere is centered, closed and faces outward', () => {
    const { positions: p, normals: n } = extractMesh(idealVolume('sphere'), 1);
    const centroid = [0, 0, 0];
    const edges = new Map();
    const key = i => `${p[i].toFixed(4)},${p[i + 1].toFixed(4)},${p[i + 2].toFixed(4)}`;
    let volume = 0;
    for (let i = 0; i < p.length; i += 9) {
        const [a, b, c] = [0, 3, 6].map(o => [p[i + o], p[i + o + 1], p[i + o + 2]]);
        volume += (a[0] * (b[1] * c[2] - b[2] * c[1]) + a[1] * (b[2] * c[0] - b[0] * c[2]) + a[2] * (b[0] * c[1] - b[1] * c[0])) / 6;
        const ks = [key(i), key(i + 3), key(i + 6)];
        if (new Set(ks).size < 3) continue;
        for (let e = 0; e < 3; e++) {
            const edge = [ks[e], ks[(e + 1) % 3]].sort().join('|');
            edges.set(edge, (edges.get(edge) ?? 0) + 1);
        }
    }
    for (let i = 0; i < p.length; i += 3) {
        for (let k = 0; k < 3; k++) centroid[k] += p[i + k] / (p.length / 3);
        assert.ok(p[i] * n[i] + p[i + 1] * n[i + 1] + p[i + 2] * n[i + 2] > 0.95);
    }
    centroid.forEach(v => assert.ok(Math.abs(v) < 1e-3, `centroid ${centroid}`));
    assert.ok(Math.abs(volume - 4 * Math.PI / 3) < 0.05, `signed volume ${volume}`);
    assert.ok([...edges.values()].every(v => v % 2 === 0), 'mesh has open edges');
});

test('unobserved voxels never create a surface', () => {
    const volume = idealVolume('sphere');
    // Forget everything deeper than 0.2 inside the sphere, as an occluded interior would be
    for (let i = 0; i < volume.numVoxels; i++) {
        if (volume.distances[i] < -0.2) { volume.weights[i] = 0; volume.distances[i] = volume.mu; }
    }
    assert.ok(meshError('sphere', extractMesh(volume, 1)).max < 0.02);
});

test('frame TSDF: sign, truncation, occlusion and missing depth', () => {
    const measured = 2.0;
    const frame = new TSDFVolume({ size: 64, mu: 0.25 });
    const { pos, fwd } = getCameraAxes(0);
    const at = (r) => {
        const [x, y, z] = pos.map((v, k) => v + r * fwd[k]).map(v => Math.floor((v + EXTENT) / frame.voxelSize));
        return x + y * frame.size + z * frame.size ** 2;
    };

    const depthMap = new Float32Array(DEPTH_RES ** 2).fill(measured);
    frame.integrateDepth(0, depthMap);
    assert.equal(frame.distances[at(measured - 0.6)], frame.mu); // free space
    assert.equal(frame.weights[at(measured - 0.6)], 1);
    assert.ok(Math.abs(frame.distances[at(measured - 0.12)] - 0.12) < frame.voxelSize);
    assert.ok(Math.abs(frame.distances[at(measured + 0.12)] + 0.12) < frame.voxelSize);
    assert.equal(frame.weights[at(measured + 0.6)], 0); // occluded

    frame.integrateDepth(0, depthMap.fill(NO_DEPTH));
    assert.ok(frame.weights.every(w => w === 0));
});

test('fusion is the weighted average and the weight is capped', () => {
    const frame = new TSDFVolume({ size: 2, mu: 1 });
    const global = new TSDFVolume({ size: 2, mu: 1 });
    frame.weights.fill(1);
    [0.2, 0.4, 0.9].forEach(d => { frame.distances.fill(d); global.fuseVolume(frame, 1, 2); });
    assert.ok(Math.abs(global.distances[0] - (2 * 0.3 + 0.9) / 3) < 1e-6);
    assert.equal(global.weights[0], 2);
});

for (const type of ['sphere', 'torus']) {
    test(`${type}: noise-free reconstruction lies on the true surface`, () => {
        const { mesh } = reconstruct(type);
        const { mean } = meshError(type, mesh);
        assert.ok(mesh.positions.length > 0);
        assert.ok(mean < 0.03, `mean error ${mean}`);
    });
}

test('more observations average out depth noise', () => {
    // Compare with the noise-free field of the same gaussians. This isolates the noise from
    // the geometric error of the splats, which no number of observations can remove.
    const noiseRms = observations => {
        const clean = reconstruct('sphere', { observations }).global;
        const noisy = reconstruct('sphere', { observations, noise: 0.05 }).global;
        let sum = 0;
        let n = 0;
        for (let i = 0; i < clean.numVoxels; i++) {
            if (clean.weights[i] === 0 || noisy.weights[i] === 0) continue;
            if (Math.abs(clean.distances[i]) > clean.mu / 4) continue;
            sum += (clean.distances[i] - noisy.distances[i]) ** 2;
            n++;
        }
        return Math.sqrt(sum / n);
    };
    const one = noiseRms(CAM_COUNT);
    const many = noiseRms(CAM_COUNT * 4);
    assert.ok(many < one * 0.65, `${one} -> ${many}`); // ideal: 1 / sqrt(4)
});

test('back-projected points match the valid depth pixels', () => {
    const random = seeded(3);
    const depth = renderDepth(2, makeGaussians('sphere', 500, random));
    const valid = depth.filter(d => d !== NO_DEPTH).length;
    assert.equal(backProject(2, depth).length, valid * 3);
});
