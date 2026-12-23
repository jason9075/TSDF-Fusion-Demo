/** Bilingual text of the step card. Each entry explains what is on screen right now. */

const pct = (part, total) => `${(100 * part / total).toFixed(0)}%`;
const int = n => n.toLocaleString('en-US');

export const STEP_CARDS = [
    {
        title: { en: 'Ready', zh: '準備開始' },
        text: {
            en: 'The colored blobs are a synthetic Gaussian splat scene. Eight cameras will look at it one after another, and a TSDF volume will turn their depth maps into a mesh. Press Auto Play, or Next Step to go at your own pace.',
            zh: '畫面中的彩色橢球是一個合成的高斯潑濺場景。8 台相機會輪流觀測它，再由 TSDF 體積把深度圖融合成網格。按 Auto Play 自動播放，或按 Next Step 照自己的步調一步一步看。',
        },
        tex: '',
        stats: () => [],
    },
    {
        title: { en: 'Step 1 · Acquire Depth', zh: '步驟 1 · 取得深度圖' },
        text: {
            en: 'The yellow camera shoots one ray per pixel and records the distance to the first surface it meets. Each valid pixel u becomes one red 3D point. The camera sees only the side facing it.',
            zh: '黃色相機對每個像素射出一條光線，記錄它碰到第一個表面的距離。每個有效像素 u 都能還原成一個紅色的 3D 點。相機只看得到面向自己的那一側。',
        },
        tex: '\\mathbf{x} = \\mathbf{o} + D(\\mathbf{u})\\,\\mathbf{r}(\\mathbf{u})',
        stats: d => [
            [{ en: 'Pixels with depth', zh: '有深度的像素' }, `${int(d.validPixels)} / ${int(d.depthMap.length)}`],
        ],
    },
    {
        title: { en: 'Step 2 · Generate Frame TSDF', zh: '步驟 2 · 建立單幀 TSDF' },
        text: {
            en: 'Every voxel p is projected into the depth map and compared with the depth measured there. Red is in front of the surface, blue is behind it, and white is the surface itself. Anything deeper than μ behind the surface is hidden from this camera and stays unknown.',
            zh: '把每個體素 p 投影到深度圖，和該像素量到的深度比較。紅色在表面前方，藍色在表面後方，白色就是表面。比表面深超過 μ 的地方被擋住了，這台相機無從得知，所以保持未知。',
        },
        tex: 'd(\\mathbf{p}) = \\min\\!\\big(\\mu,\\; D(\\pi(\\mathbf{p})) - \\lVert \\mathbf{p}-\\mathbf{o} \\rVert\\big)',
        stats: volumeStats,
    },
    {
        title: { en: 'Step 3 · Fuse into Global TSDF', zh: '步驟 3 · 融合進全域 TSDF' },
        text: {
            en: 'The frame is merged into the global volume voxel by voxel with a weighted average. Random depth errors cancel out, and each camera fills in regions the others could not see. Hover a voxel to see the formula with its real numbers.',
            zh: '逐個體素做加權平均，把這一幀併入全域體積。隨機的深度誤差會互相抵消，每台相機也補上其他相機看不到的區域。把滑鼠移到體素上，可以看到代入實際數字的公式。',
        },
        first: {
            en: 'This is the first frame, so W = 0 everywhere and the formula simply copies the frame into the global volume. Averaging starts with the next camera.',
            zh: '這是第一幀，所有體素的 W 都是 0，所以公式的結果就是直接複製這一幀。從下一台相機開始才會真正做平均。',
        },
        tex: '\\begin{gathered} D \\leftarrow \\frac{W D + w\\,d}{W + w} \\\\[4pt] W \\leftarrow \\min(W + w,\\, W_{\\max}) \\end{gathered}',
        stats: d => [
            ...volumeStats(d),
            [{ en: 'Highest weight W', zh: '最高權重 W' }, d.maxWeight.toFixed(1)],
        ],
    },
    {
        title: { en: 'Step 4 · Marching Cubes', zh: '步驟 4 · Marching Cubes' },
        text: {
            en: 'The surface is where D changes sign. Marching Cubes visits each cell of 8 neighboring voxels, finds the sign changes along its edges, and connects them with triangles. Cells with an unknown corner are skipped, so unseen regions stay open as holes.',
            zh: '表面就在 D 變號的地方。Marching Cubes 逐一檢查由 8 個相鄰體素組成的格子，在邊上找出變號的位置，再用三角形連起來。只要有一個角落未知就跳過，所以沒被看到的區域會留下破洞。',
        },
        empty: {
            en: 'No triangles: no cell has all 8 corners at or above MC Weight Threshold. Lower the threshold, or let more observations accumulate. The threshold can never be met if it is higher than Max TSDF Weight.',
            zh: '沒有產生三角形：沒有任何格子的 8 個角落都達到 MC Weight Threshold。請降低門檻，或累積更多觀測。若門檻高於 Max TSDF Weight，就永遠不可能達到。',
        },
        tex: '\\mathbf{v} = \\mathbf{p}_a + \\frac{D_a}{D_a - D_b}\\,(\\mathbf{p}_b - \\mathbf{p}_a)',
        stats: (d, { voxelSize }) => [
            [{ en: 'Triangles', zh: '三角形數' }, int(d.triangles)],
            ...(d.meanError === null ? [] : [[
                { en: 'Mean error to true surface', zh: '與真實表面的平均誤差' },
                `${d.meanError.toFixed(4)} (${(d.meanError / voxelSize).toFixed(2)} voxel)`,
            ]]),
        ],
    },
];

function volumeStats(d) {
    const total = d.weights.length;
    return [
        [{ en: 'Near the surface (|d| < μ)', zh: '表面附近（|d| < μ）' }, int(d.bandVoxels)],
        [{ en: 'Free space (d = μ)', zh: '空曠區域（d = μ）' }, pct(d.freeSpace, total)],
        [{ en: 'Unknown', zh: '未知' }, pct(d.unobserved, total)],
    ];
}

/** Captions of the 2D panel next to the card. */
export const PANEL_TEXT = {
    depth: {
        title: { en: 'Depth map', zh: '深度圖' },
        legend: { en: 'Bright = near · Dark blue = no depth', zh: '越亮越近 · 深藍色 = 沒有深度' },
    },
    frame: { title: { en: 'Slice of the frame TSDF', zh: '單幀 TSDF 切面' } },
    global: { title: { en: 'Slice of the global TSDF', zh: '全域 TSDF 切面' } },
    legend: { behind: { en: 'behind', zh: '後方' }, front: { en: 'front', zh: '前方' }, unknown: { en: 'unknown', zh: '未知' }, truth: { en: 'true surface', zh: '真實表面' } },
};

export const TOOLTIP_TEXT = {
    frame: { en: 'Frame voxel', zh: '單幀體素' },
    global: { en: 'Global voxel', zh: '全域體素' },
    unchanged: { en: 'Not seen in this frame, so unchanged', zh: '這一幀沒看到，數值不變' },
    capped: { en: 'capped at W_max', zh: '已達 W_max 上限' },
    usable: { en: 'Used by Marching Cubes', zh: '可供 Marching Cubes 使用' },
    yes: { en: 'yes', zh: '是' },
    no: { en: 'no', zh: '否' },
};
