/** Settings shared by the main thread and the worker. Change them here only. */

/** Depth map resolution (pixels per side). */
export const DEPTH_RES = 48;

/** Half side length of the reconstructed cube: the volume covers [-EXTENT, EXTENT]^3. */
export const EXTENT = 2.0;

/** Virtual camera ring. Every camera looks at the origin. */
export const CAM_COUNT = 8;
export const CAM_RADIUS = 2.5;
export const CAM_HEIGHT = 1.6;
export const CAM_FOV_DEG = 45;

/**
 * Floats per gaussian sent to the worker:
 * center (3), normal (3), tangent (3), sigma along the tangent, sigma along the bitangent.
 */
export const GAUSSIAN_STRIDE = 11;
