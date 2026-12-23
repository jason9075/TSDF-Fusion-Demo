/**
 * Virtual cameras, depth rendering and the analytic ground truth.
 * Pure functions without DOM or worker globals, so they also run under Node.
 */
import {
    DEPTH_RES, CAM_COUNT, CAM_RADIUS, CAM_HEIGHT, CAM_FOV_DEG, GAUSSIAN_STRIDE,
} from './constants.js';

const TAN_HALF_FOV = Math.tan((CAM_FOV_DEG * Math.PI / 180) / 2);

/** Peak opacity of one gaussian. */
const GAUSSIAN_OPACITY = 0.95;
/** Gaussians are cut off at 3 sigma, as in the 3DGS rasterizer. */
const CUTOFF_SQ = 9;

/** Marks a pixel whose ray hit nothing. */
export const NO_DEPTH = -1;

/** Exact signed distance to the ideal surface (positive outside). */
export function trueDistance(type, x, y, z) {
    if (type === 'sphere') return Math.hypot(x, y, z) - 1.0;
    return Math.hypot(Math.hypot(x, z) - 1.0, y) - 0.4;
}

/** Position and orthonormal axes of one camera on the ring. */
export function getCameraAxes(camIdx) {
    const angle = (camIdx / CAM_COUNT) * Math.PI * 2;
    const pos = [CAM_RADIUS * Math.cos(angle), CAM_HEIGHT, CAM_RADIUS * Math.sin(angle)];
    const len = Math.hypot(...pos);
    const fwd = pos.map(v => -v / len);
    const rLen = Math.hypot(fwd[2], fwd[0]);
    const right = [-fwd[2] / rLen, 0, fwd[0] / rLen];
    const up = [
        right[1] * fwd[2] - right[2] * fwd[1],
        right[2] * fwd[0] - right[0] * fwd[2],
        right[0] * fwd[1] - right[1] * fwd[0],
    ];
    return { pos, fwd, right, up };
}

/** Unit direction of the ray through the center of pixel (px, py). */
export function getPixelRay({ fwd, right, up }, px, py) {
    const u = ((px + 0.5) / DEPTH_RES * 2 - 1) * TAN_HALF_FOV;
    const v = (1 - (py + 0.5) / DEPTH_RES * 2) * TAN_HALF_FOV;
    const x = fwd[0] + u * right[0] + v * up[0];
    const y = fwd[1] + u * right[1] + v * up[1];
    const z = fwd[2] + u * right[2] + v * up[2];
    const len = Math.hypot(x, y, z);
    return [x / len, y / len, z / len];
}

/** Index of the pixel that sees a world point, or -1 if it is outside the image. */
export function projectToPixel({ pos, fwd, right, up }, x, y, z) {
    const rx = x - pos[0];
    const ry = y - pos[1];
    const rz = z - pos[2];
    const camZ = rx * fwd[0] + ry * fwd[1] + rz * fwd[2];
    if (camZ <= 0) return -1;
    const ndcX = (rx * right[0] + ry * right[1] + rz * right[2]) / (camZ * TAN_HALF_FOV);
    const ndcY = (rx * up[0] + ry * up[1] + rz * up[2]) / (camZ * TAN_HALF_FOV);
    const px = Math.floor((ndcX + 1) * 0.5 * DEPTH_RES);
    const py = Math.floor((1 - ndcY) * 0.5 * DEPTH_RES);
    if (px < 0 || px >= DEPTH_RES || py < 0 || py >= DEPTH_RES) return -1;
    return py * DEPTH_RES + px;
}

/**
 * Render a depth map of the gaussian scene. Depth is the distance along the ray.
 *
 * Each gaussian is flattened to a disk in its tangent plane. Along a ray the disks are
 * composited front to back, and the pixel takes the median depth: the first disk at which
 * the accumulated opacity reaches 0.5. Pixels that never reach 0.5 stay NO_DEPTH.
 * Disks facing away from the camera are skipped, because the surface is closed and opaque.
 *
 * @param {number} noiseStd - Standard deviation of the depth noise added along the ray
 */
export function renderDepth(camIdx, gaussians, noiseStd = 0, random = Math.random) {
    const axes = getCameraAxes(camIdx);
    const [ox, oy, oz] = axes.pos;
    const depthMap = new Float32Array(DEPTH_RES * DEPTH_RES).fill(NO_DEPTH);
    const count = gaussians.length / GAUSSIAN_STRIDE;

    for (let py = 0; py < DEPTH_RES; py++) {
        for (let px = 0; px < DEPTH_RES; px++) {
            const [dx, dy, dz] = getPixelRay(axes, px, py);
            const hits = [];

            for (let i = 0; i < count; i++) {
                const o = i * GAUSSIAN_STRIDE;
                const nx = gaussians[o + 3];
                const ny = gaussians[o + 4];
                const nz = gaussians[o + 5];
                const facing = nx * dx + ny * dy + nz * dz;
                if (facing > -1e-4) continue;

                const cx = gaussians[o] - ox;
                const cy = gaussians[o + 1] - oy;
                const cz = gaussians[o + 2] - oz;
                const t = (cx * nx + cy * ny + cz * nz) / facing;
                if (t <= 0) continue;

                // Hit position relative to the center, in units of sigma
                const hx = t * dx - cx;
                const hy = t * dy - cy;
                const hz = t * dz - cz;
                const tx = gaussians[o + 6];
                const ty = gaussians[o + 7];
                const tz = gaussians[o + 8];
                const a = (hx * tx + hy * ty + hz * tz) / gaussians[o + 9];
                const b = (hx * (ny * tz - nz * ty) + hy * (nz * tx - nx * tz) + hz * (nx * ty - ny * tx))
                    / gaussians[o + 10];
                const m2 = a * a + b * b;
                if (m2 < CUTOFF_SQ) hits.push([t, GAUSSIAN_OPACITY * Math.exp(-0.5 * m2)]);
            }

            hits.sort((p, q) => p[0] - q[0]);
            let transmittance = 1;
            for (const [t, alpha] of hits) {
                transmittance *= 1 - alpha;
                if (transmittance <= 0.5) {
                    depthMap[py * DEPTH_RES + px] = t + noiseStd * gaussianRandom(random);
                    break;
                }
            }
        }
    }
    return depthMap;
}

/** Lift every valid depth pixel back to a 3D point: p = o + D(u) * r(u). Returns [x, y, z, ...]. */
export function backProject(camIdx, depthMap) {
    const axes = getCameraAxes(camIdx);
    const points = [];
    for (let py = 0; py < DEPTH_RES; py++) {
        for (let px = 0; px < DEPTH_RES; px++) {
            const depth = depthMap[py * DEPTH_RES + px];
            if (depth === NO_DEPTH) continue;
            const ray = getPixelRay(axes, px, py);
            points.push(
                axes.pos[0] + depth * ray[0],
                axes.pos[1] + depth * ray[1],
                axes.pos[2] + depth * ray[2],
            );
        }
    }
    return new Float32Array(points);
}

/** Standard normal sample (Box-Muller). */
function gaussianRandom(random) {
    let u = 0;
    while (u === 0) u = random();
    return Math.sqrt(-2.0 * Math.log(u)) * Math.cos(2.0 * Math.PI * random());
}
