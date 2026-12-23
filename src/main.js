import * as THREE from 'three';
import { OrbitControls } from 'three/addons/controls/OrbitControls.js';
import GUI from 'lil-gui';
import { DEPTH_RES, EXTENT, CAM_COUNT, GAUSSIAN_STRIDE } from './constants.js';
import { getCameraAxes, NO_DEPTH } from './scene.js';
import { STEP_CARDS, PANEL_TEXT, TOOLTIP_TEXT } from './content.js';

/**
 * TSDF Demo - Step-by-Step Educational Version
 */

const params = {
    resolution: 64,
    muVoxels: 4,
    observationWeight: 1.0,
    maxTSDFWeight: 8,
    mcWeightThreshold: 1,
    depthNoise: 0.025,
    gaussianCount: 800,
    gsplatNoise: 0.5,
    showGaussians: true,
    showPoints: true,
    showFrameVoxels: true,
    showGlobalVoxels: true,
    showMesh: true,
    showCamera: true,
    showGrids: true,
    colorByError: false,
    sliceHeight: 0,
    cutVoxels: true,
    cameraZoom: 5,
    observationCount: 8,
    observationProgressText: '',
    fastForward: false,
    type: 'sphere',
    voxelSizeDisplay: '',

    showKnowledge: () => toggleModal(true),
    togglePlay: () => togglePlay(),
    stop: () => resetDemo(),
    nextStep: () => requestNextStep(),
};

const COLOR_CAMERA = 0x88c0d0;
const COLOR_CAMERA_ACTIVE = 0xebcb8b;
const COLOR_MESH = 0x88c0d0;
const STEP_HOLD_MS = 5000;
const REVEAL_MS = 900;
const SCAN_RAY_COUNT = 24;

let scene, camera, renderer, controls;
let gaussianCloud, pointCloud, frameVoxelCloud, globalVoxelCloud, mesh, wireframe;
let gridHelper, sliceOutline, voxelTooltip;
let cameraIcons = [];
let scanLines = [];
const slicePlane = new THREE.Plane(new THREE.Vector3(0, -1, 0), 0);

let worker;
let nextRequestId = 0;
const pendingRequests = new Map(); // request id → resolve

/** Latest worker results. previousGlobal lets the tooltip show how the last fusion changed a voxel. */
const results = { depth: null, frame: null, global: null, previousGlobal: null, mesh: null, fusedWith: null };

/** `run` changes whenever playback starts or is reset, which invalidates older async loops. */
const playback = { run: 0, playing: false, paused: false, advance: false };
const card = { step: 0, isFirstFrame: false };

const reveals = new Map(); // points object → animation start time
const raycaster = new THREE.Raycaster();
const pointer = { ndc: new THREE.Vector2(), x: 0, y: 0, active: false };

const gui = { steps: [], visibility: {} };
let currentLang = localStorage.getItem('lang') ?? (navigator.language.startsWith('zh') ? 'zh' : 'en');

init();

function init() {
    scene = new THREE.Scene();
    scene.background = new THREE.Color(0x242933);
    camera = new THREE.PerspectiveCamera(60, window.innerWidth / window.innerHeight, 0.1, 1000);
    // Between two cameras of the ring, with the first camera (+X) to the front left
    camera.position.set(0.92, 0.75, -0.38).setLength(params.cameraZoom);

    renderer = new THREE.WebGLRenderer({ antialias: true });
    renderer.setSize(window.innerWidth, window.innerHeight);
    renderer.setPixelRatio(window.devicePixelRatio);
    renderer.localClippingEnabled = true;
    document.getElementById('canvas-container').appendChild(renderer.domElement);

    controls = new OrbitControls(camera, renderer.domElement);
    controls.enableDamping = true;

    // Lighting (Nord-themed)
    scene.add(new THREE.AmbientLight(0x8892a6, 1.6));
    const dirLight = new THREE.DirectionalLight(0xeceff4, 1.8);
    dirLight.position.set(-1, 1.5, 0.5);
    camera.add(dirLight); // moves with the viewer, so the visible side is always lit
    scene.add(camera);

    rebuildGrid();
    rebuildGaussians();

    for (let i = 0; i < CAM_COUNT; i++) {
        const icon = createCamIcon(new THREE.Vector3(...getCameraAxes(i).pos));
        scene.add(icon);
        cameraIcons.push(icon);
    }

    pointCloud = createPoints({ color: 0xbf616a, size: 0.03 });
    frameVoxelCloud = createPoints({ vertexColors: true, opacity: 0.85 });
    globalVoxelCloud = createPoints({ vertexColors: true, opacity: 0.85 });

    const meshGeometry = new THREE.BufferGeometry();
    mesh = new THREE.Mesh(meshGeometry, new THREE.MeshPhongMaterial({
        color: COLOR_MESH,
        specular: 0x2e3440,
        shininess: 2,
        side: THREE.DoubleSide,
        polygonOffset: true,
        polygonOffsetFactor: 1,
        polygonOffsetUnits: 1,
    }));
    wireframe = new THREE.Mesh(meshGeometry, new THREE.MeshBasicMaterial({
        color: 0x4c566a, wireframe: true, transparent: true, opacity: 0.25,
    }));
    scene.add(mesh, wireframe);

    // Outline of the horizontal plane that the 2D slice panel shows
    const e = EXTENT;
    sliceOutline = new THREE.LineLoop(
        new THREE.BufferGeometry().setAttribute('position', new THREE.BufferAttribute(new Float32Array([
            -e, 0, -e, e, 0, -e, e, 0, e, -e, 0, e,
        ]), 3)),
        new THREE.LineBasicMaterial({ color: 0xb48ead }),
    );
    scene.add(sliceOutline);

    voxelTooltip = document.createElement('div');
    voxelTooltip.className = 'voxel-tooltip hidden';
    document.body.appendChild(voxelTooltip);

    setupGUI();
    initWorker();
    renderModalMath();
    applyLanguage(currentLang);
    applySliceSettings();
    resetDemo();

    document.getElementById('close-modal').addEventListener('click', () => toggleModal(false));
    document.querySelectorAll('.lang-toggle').forEach(el => el.addEventListener('click', toggleLanguage));
    document.getElementById('modal-overlay').addEventListener('click', (ev) => {
        if (ev.target.id === 'modal-overlay') toggleModal(false);
    });
    window.addEventListener('keydown', (ev) => { if (ev.key === 'Escape') toggleModal(false); });
    window.addEventListener('resize', onWindowResize);
    renderer.domElement.addEventListener('pointermove', onPointerMove);
    renderer.domElement.addEventListener('pointerleave', () => { pointer.active = false; });
    animate();
}

// ---------------------------------------------------------------------------
// Scene objects
// ---------------------------------------------------------------------------

function createPoints(materialOptions) {
    const points = new THREE.Points(
        new THREE.BufferGeometry(),
        new THREE.PointsMaterial({ transparent: true, ...materialOptions }),
    );
    setPoints(points, new Float32Array(0));
    points.visible = false;
    scene.add(points);
    return points;
}

function setPoints(points, positions, colors = null) {
    points.geometry.dispose();
    points.geometry = new THREE.BufferGeometry();
    points.geometry.setAttribute('position', new THREE.BufferAttribute(positions, 3));
    if (colors) points.geometry.setAttribute('color', new THREE.BufferAttribute(colors, 3));
}

/** Show the points of a cloud progressively instead of all at once. */
function reveal(points) {
    points.geometry.setDrawRange(0, 0);
    reveals.set(points, performance.now());
}

/** One grid cell equals one voxel column. */
function rebuildGrid() {
    if (gridHelper) {
        scene.remove(gridHelper);
        gridHelper.dispose();
    }
    gridHelper = new THREE.GridHelper(EXTENT * 2, params.resolution, 0x4c566a, 0x3b4252);
    gridHelper.visible = params.showGrids;
    scene.add(gridHelper);
}

function rebuildGaussians() {
    if (gaussianCloud) {
        scene.remove(gaussianCloud);
        gaussianCloud.geometry.dispose();
        gaussianCloud.material.dispose();
        gaussianCloud.dispose();
    }
    gaussianCloud = createGaussianCloud(params.type, params.gaussianCount, params.gsplatNoise);
    scene.add(gaussianCloud);
}

/**
 * Sample gaussians on the ideal surface and add 3DGS-style artifacts.
 * The drawn ellipsoids have semi-axes of 1 sigma. `mesh.workerData` holds the same
 * gaussians for the depth renderer, so what you see is what the cameras scan.
 */
function createGaussianCloud(type, count, noise) {
    const cloud = new THREE.InstancedMesh(
        new THREE.SphereGeometry(1, 12, 8),
        new THREE.MeshBasicMaterial({
            transparent: true,
            opacity: 0.45,
            depthWrite: false,
        }),
        count,
    );
    cloud.workerData = new Float32Array(count * GAUSSIAN_STRIDE);

    const dummy = new THREE.Object3D();
    const color = new THREE.Color();
    const yAxis = new THREE.Vector3(0, 1, 0);
    const normal = new THREE.Vector3();
    const tangent = new THREE.Vector3();
    const jitter = scale => (Math.random() - 0.5) * scale * noise;

    for (let i = 0; i < count; i++) {
        const phi = Math.random() * Math.PI * 2;
        let x, y, z;
        if (type === 'sphere') {
            const theta = Math.acos(2 * Math.random() - 1);
            normal.set(Math.sin(theta) * Math.cos(phi), Math.cos(theta), Math.sin(theta) * Math.sin(phi));
            ({ x, y, z } = normal);
        } else {
            const R = 1.0;
            const r = 0.4;
            // The outer side of a torus has more area, so accept theta in proportion to it
            let theta;
            do theta = Math.random() * Math.PI * 2;
            while (Math.random() * (R + r) > R + r * Math.cos(theta));
            normal.set(Math.cos(theta) * Math.cos(phi), Math.sin(theta), Math.cos(theta) * Math.sin(phi));
            x = R * Math.cos(phi) + r * normal.x;
            y = r * normal.y;
            z = R * Math.sin(phi) + r * normal.z;
        }

        const baseHue = Math.atan2(normal.z, normal.x) / (Math.PI * 2) + 0.5 + normal.y * 0.15;
        const roll = Math.random();
        let sx, sy, sz, hue, sat, lig;

        if (roll < 0.08 * noise) {
            // Floater: drifts away from the surface
            const drift = (0.2 + Math.random() * 0.6) * noise;
            x += normal.x * drift + jitter(0.25);
            y += normal.y * drift + jitter(0.25);
            z += normal.z * drift + jitter(0.25);
            sx = sz = 0.025 + Math.random() * 0.05;
            sy = 0.025 + Math.random() * 0.05;
            hue = Math.random();
            sat = 0.25; lig = 0.20 + Math.random() * 0.12;
        } else if (roll < (0.08 + 0.10) * noise) {
            // Needle: long and thin
            x += jitter(0.04); y += jitter(0.04); z += jitter(0.04);
            sx = 0.18 + Math.random() * 0.18;
            sy = 0.006 + Math.random() * 0.006;
            sz = 0.008 + Math.random() * 0.01;
            hue = baseHue;
            sat = 0.55; lig = 0.35 + Math.random() * 0.2;
        } else if (roll < (0.08 + 0.10 + 0.07) * noise) {
            // Oversized blob
            x += jitter(0.05); y += jitter(0.05); z += jitter(0.05);
            sx = 0.14 + Math.random() * 0.14;
            sy = 0.05 + Math.random() * 0.05;
            sz = 0.14 + Math.random() * 0.14;
            hue = baseHue + 0.04;
            sat = 0.35; lig = 0.25 + Math.random() * 0.12;
        } else {
            x += jitter(0.06); y += jitter(0.06); z += jitter(0.06);
            sx = 0.05 + Math.random() * 0.10;
            sy = 0.012 + Math.random() * 0.022;
            sz = 0.03 + Math.random() * 0.08;
            hue = baseHue;
            sat = 0.65 + Math.random() * 0.25;
            lig = 0.55 + Math.random() * 0.20;
        }

        dummy.position.set(x, y, z);
        dummy.scale.set(sx, sy, sz);
        dummy.quaternion.setFromUnitVectors(yAxis, normal);
        dummy.rotateOnWorldAxis(normal, Math.random() * Math.PI * 2);
        dummy.updateMatrix();
        cloud.setMatrixAt(i, dummy.matrix);
        cloud.setColorAt(i, color.setHSL(hue, sat, lig));

        tangent.set(1, 0, 0).applyQuaternion(dummy.quaternion);
        cloud.workerData.set([x, y, z, ...normal.toArray(), ...tangent.toArray(), sx, sz], i * GAUSSIAN_STRIDE);
    }
    return cloud;
}

/**
 * COLMAP-style camera icon: a simple pyramid (apex + image plane rectangle).
 * Apex at the given position, pyramid opens toward the scene origin.
 * @param {THREE.Vector3} position
 */
function createCamIcon(position) {
    const w = 0.12;
    const h = 0.12;
    const d = 0.22;
    const corners = [[-w, h, -d], [w, h, -d], [w, -h, -d], [-w, -h, -d]];
    const verts = corners.flatMap((c, i) => [0, 0, 0, ...c, ...c, ...corners[(i + 1) % 4]]);

    const outline = new THREE.LineSegments(
        new THREE.BufferGeometry().setAttribute('position', new THREE.BufferAttribute(new Float32Array(verts), 3)),
        new THREE.LineBasicMaterial({ color: COLOR_CAMERA }),
    );

    // The image plane shows the depth map while this camera is active
    const canvas = document.createElement('canvas');
    canvas.width = canvas.height = DEPTH_RES;
    const texture = new THREE.CanvasTexture(canvas);
    texture.magFilter = THREE.NearestFilter;
    texture.colorSpace = THREE.SRGBColorSpace;
    const imgPlane = new THREE.Mesh(
        new THREE.PlaneGeometry(w * 2, h * 2),
        new THREE.MeshBasicMaterial({ map: texture, side: THREE.DoubleSide }),
    );
    imgPlane.position.set(0, 0, -d);

    const group = new THREE.Group();
    group.add(outline, imgPlane);
    group.outline = outline;
    group.depthTexture = texture;
    group.position.copy(position);

    // Copy quaternion from a PerspectiveCamera so -Z faces the origin
    const cam = new THREE.PerspectiveCamera();
    cam.position.copy(position);
    cam.lookAt(0, 0, 0);
    group.quaternion.copy(cam.quaternion);
    drawDepthMap(canvas, null);
    return group;
}

/** Highlight one camera and put its depth map on the image plane. Index -1 clears all. */
function setActiveCamera(index, depthMap = null) {
    cameraIcons.forEach((icon, i) => {
        icon.outline.material.color.setHex(i === index ? COLOR_CAMERA_ACTIVE : COLOR_CAMERA);
        drawDepthMap(icon.depthTexture.image, i === index ? depthMap : null);
        icon.depthTexture.needsUpdate = true;
    });
}

/** Draw a depth map in gray: bright = near, dark blue = no depth. */
function drawDepthMap(canvas, depthMap) {
    const ctx = canvas.getContext('2d');
    const img = ctx.createImageData(DEPTH_RES, DEPTH_RES);
    const valid = depthMap ? depthMap.filter(d => d !== NO_DEPTH) : [];
    const min = valid.reduce((a, b) => Math.min(a, b), Infinity);
    const max = valid.reduce((a, b) => Math.max(a, b), -Infinity);
    for (let i = 0; i < DEPTH_RES * DEPTH_RES; i++) {
        const d = depthMap ? depthMap[i] : NO_DEPTH;
        const v = 255 - 205 * (d - min) / (max - min || 1);
        img.data.set(d === NO_DEPTH ? [26, 32, 48, 255] : [v, v, v, 255], i * 4);
    }
    ctx.putImageData(img, 0, 0);
}

function clearScanRays() {
    scanLines.forEach(({ line }) => {
        scene.remove(line);
        line.geometry.dispose();
        line.material.dispose();
    });
    scanLines = [];
}

/** Animated rays from the camera to an even selection of the points it really measured. */
function createScanRays(cameraIndex, points) {
    clearScanRays();
    const start = cameraIcons[cameraIndex].position;
    const count = points.length / 3;
    const step = Math.max(1, Math.floor(count / SCAN_RAY_COUNT));
    for (let i = Math.floor(step / 2); i < count; i += step) {
        const line = new THREE.Line(
            new THREE.BufferGeometry().setFromPoints([start, start]),
            new THREE.LineBasicMaterial({ color: 0xa3be8c, transparent: true, opacity: 0.6 }),
        );
        line.visible = params.showCamera;
        scene.add(line);
        scanLines.push({ line, start, end: new THREE.Vector3().fromArray(points, i * 3), progress: 0 });
    }
}

// ---------------------------------------------------------------------------
// TSDF colors, slice panel
// ---------------------------------------------------------------------------

/** Truncation distance in world units. */
function getMu() {
    return params.muVoxels * getVoxelSize();
}

function getVoxelSize() {
    return (EXTENT * 2) / params.resolution;
}

/** Diverging colormap for t in [-1, 1]: Nord10 blue (behind) → white (surface) → Nord11 red (front). */
function divergingColor(t) {
    const s = Math.min(1, Math.abs(t));
    const end = t < 0 ? [0.369, 0.506, 0.675] : [0.749, 0.380, 0.416];
    return end.map(c => 1 - s * (1 - c));
}

/** Per-vertex colors in the renderer's linear color space. */
function colorAttribute(values, scale) {
    const colors = new Float32Array(values.length * 3);
    const color = new THREE.Color();
    for (let i = 0; i < values.length; i++) {
        color.setRGB(...divergingColor(values[i] / scale), THREE.SRGBColorSpace).toArray(colors, i * 3);
    }
    return colors;
}

function showVoxels(cloud, volume) {
    const count = volume.voxelCenters.length / 3;
    const values = new Float32Array(count);
    for (let i = 0; i < count; i++) {
        values[i] = volume.distances[getVoxelIndex(...volume.voxelCenters.subarray(i * 3, i * 3 + 3))];
    }
    setPoints(cloud, volume.voxelCenters, colorAttribute(values, getMu()));
    cloud.material.size = getVoxelSize() * 0.8;
}

/** Redraw the 2D panel: the depth map in step 1, a horizontal TSDF slice afterwards. */
function drawPanel() {
    const panel = document.getElementById('side-panel');
    const isDepth = card.step === 1;
    const volume = card.step === 2 ? results.frame : results.global;
    panel.classList.toggle('hidden', card.step === 0 || (isDepth ? !results.depth : !volume));
    if (panel.classList.contains('hidden')) return;

    const text = isDepth ? PANEL_TEXT.depth : PANEL_TEXT[card.step === 2 ? 'frame' : 'global'];
    document.getElementById('panel-title').textContent = isDepth
        ? text.title[currentLang]
        : `${text.title[currentLang]} · y = ${params.sliceHeight.toFixed(2)}`;
    document.getElementById('panel-depth-legend').textContent = PANEL_TEXT.depth.legend[currentLang];
    document.getElementById('panel-depth-legend').classList.toggle('hidden', !isDepth);
    document.getElementById('panel-tsdf-legend').classList.toggle('hidden', isDepth);

    const canvas = document.getElementById('panel-canvas');
    if (isDepth) {
        canvas.width = canvas.height = DEPTH_RES;
        drawDepthMap(canvas, results.depth.depthMap);
    } else {
        drawSlice(canvas, volume);
    }
}

/** Horizontal slice seen from above: +X to the right, +Z down. */
function drawSlice(canvas, volume) {
    const size = params.resolution;
    const cell = Math.ceil(480 / size);
    canvas.width = canvas.height = size * cell;
    const ctx = canvas.getContext('2d');
    const mu = getMu();
    const iy = Math.max(0, Math.min(size - 1, Math.floor((params.sliceHeight + EXTENT) / getVoxelSize())));

    for (let iz = 0; iz < size; iz++) {
        for (let ix = 0; ix < size; ix++) {
            const idx = ix + iy * size + iz * size * size;
            ctx.fillStyle = volume.weights[idx] === 0
                ? '#4c566a'
                : `rgb(${divergingColor(volume.distances[idx] / mu).map(c => Math.round(c * 255)).join(',')})`;
            ctx.fillRect(ix * cell, iz * cell, cell, cell);
        }
    }

    // The ideal surface cut at the height of this voxel layer
    const y = (iy + 0.5) * getVoxelSize() - EXTENT;
    const half = Math.sqrt(Math.max(0, (params.type === 'sphere' ? 1 : 0.16) - y * y));
    const radii = half === 0 ? [] : params.type === 'sphere' ? [half] : [1 - half, 1 + half];
    ctx.strokeStyle = '#2e3440';
    ctx.lineWidth = 2;
    ctx.setLineDash([7, 5]);
    for (const r of radii) {
        ctx.beginPath();
        ctx.arc(canvas.width / 2, canvas.width / 2, r / EXTENT * canvas.width / 2, 0, Math.PI * 2);
        ctx.stroke();
    }

    // Arrow at the border: where the active camera looks from
    const { pos } = getCameraAxes(results.depth.cameraIndex);
    const angle = Math.atan2(pos[2], pos[0]);
    ctx.setLineDash([]);
    ctx.save();
    ctx.translate(canvas.width / 2, canvas.width / 2);
    ctx.rotate(angle);
    ctx.fillStyle = '#ebcb8b';
    ctx.beginPath();
    const edge = canvas.width / 2 - 4;
    ctx.moveTo(edge - 26, 0);
    ctx.lineTo(edge, -13);
    ctx.lineTo(edge, 13);
    ctx.fill();
    ctx.restore();
}

function applySliceSettings() {
    // Keep the voxels at or below the slice, so the cut exposes the layers inside the band
    slicePlane.constant = params.sliceHeight + getVoxelSize() * 0.5;
    const planes = params.cutVoxels ? [slicePlane] : [];
    for (const cloud of [frameVoxelCloud, globalVoxelCloud]) {
        cloud.material.clippingPlanes = planes;
        cloud.material.needsUpdate = true;
    }
    sliceOutline.position.y = params.sliceHeight;
    drawPanel();
}

function applyMeshColors() {
    const errors = results.mesh?.errors;
    const useErrors = params.colorByError && errors;
    if (useErrors) {
        mesh.geometry.setAttribute('color', new THREE.BufferAttribute(colorAttribute(errors, getVoxelSize()), 3));
    }
    mesh.material.vertexColors = Boolean(useErrors);
    mesh.material.color.setHex(useErrors ? 0xffffff : COLOR_MESH);
    mesh.material.needsUpdate = true;
}

// ---------------------------------------------------------------------------
// GUI
// ---------------------------------------------------------------------------

function setupGUI() {
    const root = new GUI();

    root.add(params, 'showKnowledge').name('💡 Knowledge Base');
    gui.play = root.add(params, 'togglePlay');
    root.add(params, 'nextStep').name('⏭ Next Step');
    root.add(params, 'stop').name('■ Reset');
    root.add(params, 'fastForward').name('Fast Forward');
    root.add(params, 'observationCount', 1, 800, 1).name('Observation Count').onChange(() => updateProgressText(0));
    root.add(params, 'cameraZoom', 0.8, 6, 0.1).name('🔍 Zoom').onChange(v => {
        const offset = camera.position.clone().sub(controls.target).setLength(v);
        camera.position.copy(controls.target).add(offset);
    });

    const steps = root.addFolder('Steps');
    gui.progress = steps.add(params, 'observationProgressText').name('Observation').disable();
    gui.steps = ['1. Acquire Depth', '2. Generate TSDF', '3. TSDF Fuse', '4. Marching Cubes'].map((name) => {
        const ctrl = steps.add({ noop: () => {} }, 'noop').name(name).disable();
        ctrl.domElement.classList.add('step-controller');
        return ctrl;
    });

    // Changing the scene or the grid invalidates everything fused so far, so these start over
    const sceneFolder = root.addFolder('Scene (Step 1)');
    const rebuildScene = () => { rebuildGaussians(); resetDemo(); };
    sceneFolder.add(params, 'type', ['sphere', 'torus']).name('Surface Type').onChange(rebuildScene);
    sceneFolder.add(params, 'gaussianCount', 100, 1000, 50).name('Gaussian Count').onFinishChange(rebuildScene);
    sceneFolder.add(params, 'gsplatNoise', 0, 1, 0.05).name('Splat Noise').onFinishChange(rebuildScene);
    sceneFolder.add(params, 'depthNoise', 0, 0.1, 0.005).name('Depth Noise σ');

    const tsdfFolder = root.addFolder('TSDF Volume (Steps 2–4)');
    tsdfFolder.add(params, 'resolution', 32, 96, 16).name('Grid Resolution').onFinishChange(() => {
        rebuildGrid();
        updateVoxelSizeText();
        applySliceSettings();
        resetDemo();
    });
    gui.voxelSize = tsdfFolder.add(params, 'voxelSizeDisplay').name('↳ Voxel Size').disable();
    tsdfFolder.add(params, 'muVoxels', 1, 10, 0.5).name('Truncation μ (voxels)').onFinishChange(() => resetDemo());
    tsdfFolder.add(params, 'observationWeight', 0.1, 2.0, 0.1).name('Observation Weight');
    tsdfFolder.add(params, 'maxTSDFWeight', 1, 64, 1).name('Max TSDF Weight');
    tsdfFolder.add(params, 'mcWeightThreshold', 1, 8, 1).name('MC Weight Threshold').onFinishChange(refreshMesh);

    const view = root.addFolder('Visibility');
    view.add(params, 'sliceHeight', -1.5, 1.5, 0.05).name('Slice Height y').onChange(applySliceSettings);
    view.add(params, 'cutVoxels').name('Cut Voxels at Slice').onChange(applySliceSettings);
    view.add(params, 'colorByError').name('Color Mesh by Error').onChange(applyMeshColors);
    for (const [key, name] of [
        ['showGrids', 'Show Grids'],
        ['showGaussians', 'Show Gaussians'],
        ['showCamera', 'Show Camera'],
        ['showPoints', 'Show Points'],
        ['showFrameVoxels', 'Show Frame Voxels'],
        ['showGlobalVoxels', 'Show Global Voxels'],
        ['showMesh', 'Show Mesh'],
    ]) {
        gui.visibility[key] = view.add(params, key).name(name).onChange(applyVisibility);
    }
    view.close();
    updateVoxelSizeText();
}

function updateVoxelSizeText() {
    params.voxelSizeDisplay = getVoxelSize().toFixed(4);
    gui.voxelSize.updateDisplay();
}

function applyVisibility() {
    gridHelper.visible = params.showGrids;
    gaussianCloud.visible = params.showGaussians;
    pointCloud.visible = params.showPoints;
    frameVoxelCloud.visible = params.showFrameVoxels;
    globalVoxelCloud.visible = params.showGlobalVoxels;
    mesh.visible = wireframe.visible = params.showMesh;
    cameraIcons.forEach(icon => { icon.visible = params.showCamera; });
    scanLines.forEach(({ line }) => { line.visible = params.showCamera; });
}

/** Show exactly the listed layers; the user can still toggle each one afterwards. */
function showLayers(...layers) {
    for (const key of ['showGaussians', 'showCamera', 'showPoints', 'showFrameVoxels', 'showGlobalVoxels', 'showMesh']) {
        params[key] = layers.includes(key);
        gui.visibility[key].updateDisplay();
    }
    applyVisibility();
}

function setStepProgress(step, progress) {
    gui.steps.forEach((ctrl, i) => {
        const active = i + 1 === step;
        ctrl.domElement.classList.toggle('active-step', active);
        ctrl.domElement.classList.toggle('next-step', i === step % gui.steps.length && !active);
        ctrl.domElement.style.setProperty('--step-progress', `${active ? progress * 100 : 0}%`);
    });
}

function updateProgressText(current) {
    if (current === 0 && playback.playing) return;
    params.observationProgressText = `${current} / ${params.observationCount}`;
    gui.progress.updateDisplay();
}

function updatePlayButton() {
    gui.play.name(!playback.playing ? '▶ Auto Play' : playback.paused ? '▶ Resume' : '⏸ Pause');
}

// ---------------------------------------------------------------------------
// Step card, language, modal
// ---------------------------------------------------------------------------

function showCard(step, { isFirstFrame = false } = {}) {
    card.step = step;
    card.isFirstFrame = isFirstFrame;
    renderCard();
    drawPanel();
}

function renderCard() {
    const content = STEP_CARDS[card.step];
    const data = [null, results.depth, results.frame, results.global, results.mesh][card.step];
    let text = content.text;
    if (card.step === 3 && card.isFirstFrame) text = content.first;
    if (card.step === 4 && data.triangles === 0) text = content.empty;

    document.getElementById('card-title').textContent = content.title[currentLang];
    document.getElementById('card-text').textContent = text[currentLang];

    const formula = document.getElementById('card-formula');
    formula.classList.toggle('hidden', !content.tex);
    if (window.katex) window.katex.render(content.tex, formula, { displayMode: true, throwOnError: false });
    else formula.textContent = content.tex;

    document.getElementById('card-stats').replaceChildren(
        ...(data ? content.stats(data, { voxelSize: getVoxelSize() }) : []).flatMap(([label, value]) => {
            const dt = document.createElement('dt');
            const dd = document.createElement('dd');
            dt.textContent = label[currentLang];
            dd.textContent = value;
            return [dt, dd];
        }),
    );
}

function applyLanguage(lang) {
    currentLang = lang;
    localStorage.setItem('lang', lang);
    document.documentElement.lang = lang === 'zh' ? 'zh-Hant' : 'en';
    document.querySelectorAll('.lang-en').forEach(el => el.classList.toggle('hidden', lang !== 'en'));
    document.querySelectorAll('.lang-zh').forEach(el => el.classList.toggle('hidden', lang !== 'zh'));
    for (const key of ['behind', 'front', 'unknown', 'truth']) {
        document.getElementById(`legend-${key}`).textContent = PANEL_TEXT.legend[key][lang];
    }
    renderCard();
    drawPanel();
}

function toggleLanguage() {
    applyLanguage(currentLang === 'en' ? 'zh' : 'en');
}

function toggleModal(show) {
    document.getElementById('modal-overlay').classList.toggle('hidden', !show);
}

/** Typeset both languages once. Hidden text is rendered too, so toggling needs no second pass. */
function renderModalMath() {
    window.renderMathInElement?.(document.getElementById('modal-body'), {
        delimiters: [
            { left: '$$', right: '$$', display: true },
            { left: '$', right: '$', display: false },
        ],
        throwOnError: false,
    });
}

// ---------------------------------------------------------------------------
// Voxel tooltip
// ---------------------------------------------------------------------------

function onPointerMove(event) {
    const rect = renderer.domElement.getBoundingClientRect();
    pointer.x = event.clientX;
    pointer.y = event.clientY;
    pointer.ndc.set(
        ((event.clientX - rect.left) / rect.width) * 2 - 1,
        -((event.clientY - rect.top) / rect.height) * 2 + 1,
    );
    pointer.active = true;
}

function getVoxelIndex(x, y, z) {
    const size = params.resolution;
    const [ix, iy, iz] = [x, y, z].map(v => Math.floor((v + EXTENT) / getVoxelSize()));
    return ix + iy * size + iz * size * size;
}

function updateVoxelHover() {
    let best = null;
    if (pointer.active) {
        raycaster.setFromCamera(pointer.ndc, camera);
        raycaster.params.Points.threshold = getVoxelSize() * 0.4;
        for (const [kind, cloud] of [['frame', frameVoxelCloud], ['global', globalVoxelCloud]]) {
            if (!cloud.visible) continue;
            const hit = raycaster.intersectObject(cloud, false)
                .find(h => !params.cutVoxels || cloud.geometry.attributes.position.getY(h.index) <= slicePlane.constant);
            if (hit && (!best || hit.distance < best.hit.distance)) best = { kind, cloud, hit };
        }
    }
    voxelTooltip.classList.toggle('hidden', !best);
    if (!best) return;

    const pos = best.cloud.geometry.attributes.position;
    const idx = getVoxelIndex(pos.getX(best.hit.index), pos.getY(best.hit.index), pos.getZ(best.hit.index));
    voxelTooltip.innerHTML = describeVoxel(best.kind, idx).join('<br>');
    // Stay inside the window
    const { offsetWidth: w, offsetHeight: h } = voxelTooltip;
    voxelTooltip.style.left = `${Math.min(pointer.x + 14, window.innerWidth - w - 8)}px`;
    voxelTooltip.style.top = `${Math.min(pointer.y + 14, window.innerHeight - h - 8)}px`;
}

function describeVoxel(kind, idx) {
    const t = key => TOOLTIP_TEXT[key][currentLang];
    const volume = results[kind];
    const D = volume.distances[idx];
    const W = volume.weights[idx];
    const lines = [`<strong>${t(kind)}</strong>`];

    if (kind === 'frame') {
        lines.push(`d = ${D.toFixed(4)} (${(D / getVoxelSize()).toFixed(2)} voxel)`, `d / μ = ${(D / getMu()).toFixed(2)}`);
        return lines;
    }

    const w = results.frame.weights[idx] * results.fusedWith.observationWeight;
    const d = results.frame.distances[idx];
    const D0 = results.previousGlobal?.distances[idx] ?? 0;
    const W0 = results.previousGlobal?.weights[idx] ?? 0;
    if (w === 0) {
        lines.push(`D = ${D.toFixed(4)}, W = ${W.toFixed(1)}`, t('unchanged'));
    } else {
        const capped = W0 + w > results.fusedWith.maxTSDFWeight;
        lines.push(
            `D = (${W0.toFixed(1)} × ${W0 > 0 ? D0.toFixed(3) : 0} + ${w.toFixed(1)} × ${d.toFixed(3)}) / ${(W0 + w).toFixed(1)} = <strong>${D.toFixed(4)}</strong>`,
            `W = ${W0.toFixed(1)} + ${w.toFixed(1)} → <strong>${W.toFixed(1)}</strong>${capped ? ` (${t('capped')})` : ''}`,
        );
    }
    lines.push(`${t('usable')}: ${t(hasCompleteCell(idx, volume.weights) ? 'yes' : 'no')}`);
    return lines;
}

/** True if at least one of the 8 cells around a voxel has all corners at the weight threshold. */
function hasCompleteCell(idx, weights) {
    const size = params.resolution;
    const x = idx % size;
    const y = Math.floor(idx / size) % size;
    const z = Math.floor(idx / (size * size));
    const passes = (cx, cy, cz) => {
        for (let c = 0; c < 8; c++) {
            const [vx, vy, vz] = [cx + (c & 1), cy + ((c >> 1) & 1), cz + (c >> 2)];
            if (Math.min(vx, vy, vz) < 0 || Math.max(vx, vy, vz) >= size) return false;
            if (weights[vx + vy * size + vz * size * size] < params.mcWeightThreshold) return false;
        }
        return true;
    };
    for (let c = 0; c < 8; c++) {
        if (passes(x - (c & 1), y - ((c >> 1) & 1), z - (c >> 2))) return true;
    }
    return false;
}

// ---------------------------------------------------------------------------
// Worker and pipeline
// ---------------------------------------------------------------------------

function initWorker() {
    worker = new Worker(new URL('./worker.js', import.meta.url), { type: 'module' });
    worker.onmessage = ({ data: { id, data } }) => {
        pendingRequests.get(id)(data);
        pendingRequests.delete(id);
    };
}

/** Send a request to the worker; resolves with its reply. */
function request(type, data) {
    const id = nextRequestId++;
    return new Promise((resolve) => {
        pendingRequests.set(id, resolve);
        worker.postMessage({ id, type, data });
    });
}

/** Stop playback and forget everything that was fused. The gaussian scene stays. */
function resetDemo() {
    playback.run++;
    playback.playing = false;
    playback.paused = false;
    playback.advance = false;
    for (const key of Object.keys(results)) results[key] = null;
    reveals.clear();
    clearScanRays();
    setActiveCamera(-1);
    for (const cloud of [pointCloud, frameVoxelCloud, globalVoxelCloud]) setPoints(cloud, new Float32Array(0));
    setMesh({ positions: new Float32Array(0), normals: new Float32Array(0) });
    showLayers('showGaussians', 'showCamera');
    setStepProgress(0, 0);
    updateProgressText(0);
    updatePlayButton();
    showCard(0);
}

function togglePlay() {
    if (!playback.playing) {
        runPipeline();
        return;
    }
    playback.paused = !playback.paused;
    updatePlayButton();
}

/** Finish the current step at once, then pause after the next one. */
function requestNextStep() {
    if (!playback.playing) runPipeline();
    else playback.advance = true;
    playback.paused = true;
    updatePlayButton();
}

/** Keep the current step on screen until its time is up or Next Step is pressed. */
async function holdStep(step, run) {
    let elapsed = 0;
    let last = performance.now();
    while (playback.run === run) {
        const now = performance.now();
        if (!playback.paused) elapsed += now - last;
        last = now;
        if (playback.advance) {
            playback.advance = false;
            break;
        }
        const progress = params.fastForward ? 1 : Math.min(1, elapsed / STEP_HOLD_MS);
        setStepProgress(step, playback.paused ? 1 : progress);
        if (progress >= 1 && !playback.paused) break;
        await new Promise((r) => { setTimeout(r, 50); });
    }
}

/** Run the whole loop: depth → frame TSDF → global TSDF → mesh, once per observation. */
async function runPipeline() {
    resetDemo();
    const run = playback.run;
    playback.playing = true;
    updatePlayButton();
    const isCurrent = () => playback.run === run;

    await request('init', { type: params.type, size: params.resolution, gaussians: gaussianCloud.workerData });

    for (let i = 0; isCurrent() && i < params.observationCount; i++) {
        updateProgressText(i + 1);
        for (const [index, runStep] of [acquireDepth, generateTSDF, fuseTSDF, extractMesh].entries()) {
            setStepProgress(index + 1, 0);
            await runStep(i, isCurrent);
            if (!isCurrent()) return;
            await holdStep(index + 1, run);
            if (!isCurrent()) return;
        }
    }
    if (!isCurrent()) return;
    playback.playing = false;
    playback.paused = false;
    updatePlayButton();
}

async function acquireDepth(observation, isCurrent) {
    const cameraIndex = observation % CAM_COUNT;
    const depth = await request('acquire_depth', { cameraIndex, depthNoise: params.depthNoise });
    if (!isCurrent()) return;
    results.depth = { cameraIndex, ...depth };
    setPoints(pointCloud, depth.points);
    reveal(pointCloud);
    setActiveCamera(cameraIndex, depth.depthMap);
    createScanRays(cameraIndex, depth.points);
    showLayers('showGaussians', 'showCamera', 'showPoints');
    showCard(1);
}

async function generateTSDF(observation, isCurrent) {
    const frame = await request('generate_tsdf', { mu: getMu() });
    if (!isCurrent()) return;
    results.frame = frame;
    clearScanRays();
    showVoxels(frameVoxelCloud, frame);
    reveal(frameVoxelCloud);
    showLayers('showCamera', 'showFrameVoxels');
    showCard(2);
}

async function fuseTSDF(observation, isCurrent) {
    const settings = { observationWeight: params.observationWeight, maxTSDFWeight: params.maxTSDFWeight };
    const global = await request('fuse_tsdf', { mu: getMu(), ...settings });
    if (!isCurrent()) return;
    results.previousGlobal = results.global;
    results.global = global;
    results.fusedWith = settings;
    showVoxels(globalVoxelCloud, global);
    showLayers('showCamera', 'showGlobalVoxels');
    showCard(3, { isFirstFrame: observation === 0 });
}

async function extractMesh(observation, isCurrent) {
    const data = await request('extract_mesh', { weightThreshold: params.mcWeightThreshold });
    if (!isCurrent()) return;
    results.mesh = data;
    setMesh(data);
    showLayers('showMesh', 'showCamera');
    showCard(4);
}

/** Extract again after a threshold change while a mesh is on screen. */
function refreshMesh() {
    if (card.step !== 4) return;
    const { run } = playback;
    extractMesh(0, () => playback.run === run && card.step === 4);
}

function setMesh({ positions, normals }) {
    mesh.geometry.dispose();
    const geometry = new THREE.BufferGeometry();
    geometry.setAttribute('position', new THREE.BufferAttribute(positions, 3));
    geometry.setAttribute('normal', new THREE.BufferAttribute(normals, 3));
    mesh.geometry = wireframe.geometry = geometry;
    applyMeshColors();
}

// ---------------------------------------------------------------------------
// Render loop
// ---------------------------------------------------------------------------

function onWindowResize() {
    camera.aspect = window.innerWidth / window.innerHeight;
    camera.updateProjectionMatrix();
    renderer.setSize(window.innerWidth, window.innerHeight);
}

function animate() {
    requestAnimationFrame(animate);
    controls.update();
    updateVoxelHover();

    for (const ray of scanLines) {
        if (ray.progress >= 1) continue;
        ray.progress = Math.min(1, ray.progress + 0.05);
        const tip = ray.start.clone().lerp(ray.end, ray.progress);
        const pos = ray.line.geometry.attributes.position;
        pos.setXYZ(1, tip.x, tip.y, tip.z);
        pos.needsUpdate = true;
    }

    for (const [points, startTime] of reveals) {
        const t = Math.min(1, (performance.now() - startTime) / REVEAL_MS);
        points.geometry.setDrawRange(0, Math.floor(points.geometry.attributes.position.count * (1 - (1 - t) ** 3)));
        if (t >= 1) reveals.delete(points);
    }

    renderer.render(scene, camera);
}
