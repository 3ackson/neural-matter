import {
  MAX_PARTICLES,
  MAX_BONDS,
  WORKGROUP_SIZE,
  WORLD_MAX,
  CELL_DIM,
  GRID_OFFSET,
  GRID_SIZE,
  E_SCALE,
  PARTICLE_BYTES,
  STATS_BYTES,
  STRUCT_BIOMASS,
  BOND_ENERGY,
  CLEAR_GRID_WGSL,
  BUILD_GRID_WGSL,
  STEP_WGSL,
  FINALIZE_BUDS_WGSL,
  FIELD_STEP_WGSL,
  RENDER_BG_WGSL,
  RENDER_FADE_WGSL,
  RENDER_COMPOSITE_WGSL,
  RENDER_GLOW_WGSL,
  RENDER_BONDS_WGSL,
  RENDER_BODY_CELLS_WGSL,
  RENDER_BODY_BONDS_WGSL,
  RENDER_BODY_COMPOSITE_WGSL,
  RENDER_PARTICLES_WGSL,
} from './shaders.js?v=12f';

export class NeuralMatterSim {
  constructor(canvas) {
    this.canvas = canvas;
    this.config = {
      mutationScale: 0.01,
      sunAbundance: 0.085,
      dayNight: 0,
      spawnRate: 0,
      initialCount: 12000,
    };
    this.stepsPerFrame = 1;
    this.paused = true;
    this.frame = 0;
    this.simTime = 0;
    this.elapsedSec = 0;
    this._lastTickMs = performance.now();

    this.center = [WORLD_MAX * 0.5, WORLD_MAX * 0.5];
    this.zoom = 2.6;
    this.colorMode = 0;
    this.showField = 1;
    this.showBonds = 1;
    this.showTrails = 1;
    this.pointSize = 0.0019;
    this._trailDirty = true;
    this._lastCam = [0.5, 0.5, 1.0, 0];

    this.brush = { x: 0.5, y: 0.5, radius: 0.035, mode: 0 };
    this._ping = 0;
    this._epoch = 0;
    this._readingStats = false;
    this._statsPromise = null;
    this._readingOrgs = false;
    this.stats = { alive: 0, births: 0, deaths: 0, bonds: 0 };
    this.orgStats = { count: 0, largest: 0, oldestAge: 0, oldestSize: 0, oldestPos: null, recordAge: 0, mostAdvanced: 0, topOldest: [], topLargest: [], topAdvanced: [] };
    this.onError = null;

    // Pre-allocated Union-Find & lineage tracking arrays (zero per-analysis allocations)
    this._ufParent = new Int32Array(MAX_PARTICLES);
    this._ufSeen = new Uint32Array(MAX_PARTICLES);
    this._ufStamp = 0;
    this._prevOrgOfParticle = new Int32Array(MAX_PARTICLES); // 0 = none
    this._orgBirthMs = new Map(); // orgId -> birth timestamp (simSec)
    this._orgLastPos = new Map(); // orgId -> [x, y] to prevent recycled-slot ghost IDs
    this._orgSmoothC = new Map(); // orgId -> EMA-smoothed complexity (kills 1-frame percolation flashes)
    this._nextOrgId = 1;

    this.worldSize = WORLD_MAX; // 2.0 x 2.0 vast open ocean (no circular rim, no toroidal wrap)
    this.dishRadius = 0.5;
    this.activeN = MAX_PARTICLES;
    this.activeGrid = GRID_SIZE;
    this.activeCdim = CELL_DIM;

    this.isolateMode = 'advanced'; // 'oldest' | 'largest' | 'advanced'
    this.isolateCutoff = 0.0;      // 0.0 = all visible, 1.0 = only #1 visible
    this.isolateSpeciesId = 0;     // > 0 = highlight all organisms of this species
    this.isolateMembers = null;    // optional array of particle indices (e.g. puzzle winner)
    this._allOrgs = [];
    this.speciesStats = { count: 0, shannon: 0, list: [] };
    this._prevSpecies = [];
    this._nextSpeciesId = 1;
    this._highlightCpu = new Uint32Array(MAX_PARTICLES);

    this.tileMode = 0; // 0 = full board, 1 = 4x4 parallel mini-worlds
    this.fluidDamp = 0.045; // 2D Hele-Shaw substrate friction (0.0 for free-space momentum tests)

    // Paintable 256x256 physical landscape: [wall (0..1), light (0..4), scent (-1..1), goalZone (0..1)]
    this.envData = new Float32Array(GRID_SIZE * GRID_SIZE * 4);
    for (let i = 0; i < GRID_SIZE * GRID_SIZE; i++) {
      this.envData[i * 4 + 1] = 1.0; // default ambient sunlight = 1.0
    }
    this.tileMut = new Float32Array(16).fill(0.01);
    this.tileSun = new Float32Array(16).fill(0.085);
    this.tileStats = Array.from({ length: 16 }, () => ({ orgs: 0, bondedCells: 0, largest: 0, peakC: 0, meanTop5C: 0, meanTop5RawC: 0, peakRawC: 0, avgDiff: 0, speciesCount: 0, shannon: 0 }));

    // Pre-allocated uniform staging arrays (zero per-frame GC allocations)
    this._pBuf = new ArrayBuffer(192);
    this._pf = new Float32Array(this._pBuf);
    this._pu = new Uint32Array(this._pBuf);
    this._fBuf = new ArrayBuffer(128);
    this._ff = new Float32Array(this._fBuf);
    this._fu = new Uint32Array(this._fBuf);
    this._vBuf = new ArrayBuffer(64);
    this._vf = new Float32Array(this._vBuf);
    this._vu = new Uint32Array(this._vBuf);

    // Optional GPU-native drifting Sunbeam (Chase the Sun mode)
    this.sunSpot = { active: false, cx: 1.0, cy: 1.0, orbitR: 0.32, radius: 0.15, speed: 0.06, angle: 0, _lastSimTime: 0, x: 1.32, y: 1.0 };
  }

  async init() {
    if (!navigator.gpu) {
      throw new Error('WebGPU is not supported in this browser. Try Chrome, Edge, or Safari 18+.');
    }
    const adapter =
      (await navigator.gpu.requestAdapter({ powerPreference: 'high-performance' })) ||
      (await navigator.gpu.requestAdapter());
    if (!adapter) {
      throw new Error('Could not obtain a WebGPU adapter. If Chrome disabled WebGPU after a GPU reset, restart the browser (chrome://restart).');
    }
    this.device = await adapter.requestDevice();
    this.device.addEventListener('uncapturederror', (e) => {
      console.error('WebGPU error:', e.error);
      if (this.onError) this.onError(e.error.message || String(e.error));
    });
    this.device.lost.then((info) => {
      console.error('WebGPU device lost:', info);
      if (this.onError) this.onError(`WebGPU device lost (${info.reason || 'unknown'}): ${info.message || 'Reload the page.'}`);
    });

    this.context = this.canvas.getContext('webgpu');
    this.format = navigator.gpu.getPreferredCanvasFormat();
    this.resize();

    this._createBuffers();
    await this._createPipelines();
    this._createBindGroups();
    this.reset();
  }

  resize() {
    // Full Retina sharpness up to 2x DPR
    const dpr = Math.min(window.devicePixelRatio || 1, 2.0);
    const w = Math.max(1, Math.floor(this.canvas.clientWidth * dpr));
    const h = Math.max(1, Math.floor(this.canvas.clientHeight * dpr));
    if (this.canvas.width !== w || this.canvas.height !== h) {
      this.canvas.width = w;
      this.canvas.height = h;
    }
    this.context.configure({
      device: this.device,
      format: this.format,
      alphaMode: 'opaque',
    });
    if (this.device) {
      this._ensureTrailTexture();
    }
    const minZ = this.getMinZoom();
    if (this.zoom < minZ) this.zoom = minZ;
  }

  _ensureTrailTexture() {
    const w = this.canvas.width;
    const h = this.canvas.height;
    if (this.trailTex && this.trailTex.width === w && this.trailTex.height === h) {
      return;
    }
    if (this.trailTex) {
      this.trailTex.destroy();
    }
    if (this.bodyTex) {
      this.bodyTex.destroy();
    }
    this.trailTex = this.device.createTexture({
      size: [w, h],
      format: this.format,
      usage: GPUTextureUsage.RENDER_ATTACHMENT | GPUTextureUsage.TEXTURE_BINDING,
    });
    this.trailView = this.trailTex.createView();
    this.bodyTex = this.device.createTexture({
      size: [w, h],
      format: this.format,
      usage: GPUTextureUsage.RENDER_ATTACHMENT | GPUTextureUsage.TEXTURE_BINDING,
    });
    this.bodyView = this.bodyTex.createView();
    this._trailDirty = true;
    if (this.compositePipeline && this.trailSampler) {
      this.compositeBG = this.device.createBindGroup({
        layout: this.compositePipeline.getBindGroupLayout(0),
        entries: [
          { binding: 0, resource: this.trailView },
          { binding: 1, resource: this.trailSampler },
        ],
      });
    }
    if (this.bodyCompositePipeline && this.trailSampler) {
      this.bodyCompositeBG = this.device.createBindGroup({
        layout: this.bodyCompositePipeline.getBindGroupLayout(0),
        entries: [
          { binding: 0, resource: this.bodyView },
          { binding: 1, resource: this.trailSampler },
        ],
      });
    }
  }

  async _compileModule(label, code) {
    const mod = this.device.createShaderModule({ label, code });
    const info = await mod.getCompilationInfo();
    const errs = info.messages.filter((m) => m.type === 'error');
    if (errs.length > 0) {
      throw new Error(errs.map((m) => `${label}:${m.lineNum}:${m.linePos} ${m.message}`).join('\n'));
    }
    return mod;
  }

  _createBuffers() {
    const d = this.device;
    const S = GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_DST;

    const pBytes = MAX_PARTICLES * PARTICLE_BYTES;
    this.particleBufs = [
      d.createBuffer({ size: pBytes, usage: S | GPUBufferUsage.COPY_SRC }),
      d.createBuffer({ size: pBytes, usage: S | GPUBufferUsage.COPY_SRC }),
    ];
    this.particleReadBuf = d.createBuffer({
      size: pBytes,
      usage: GPUBufferUsage.COPY_DST | GPUBufferUsage.MAP_READ,
    });

    // Packed [cellHead (GRID_OFFSET) | nextParticle (MAX_PARTICLES)]
    this.gridBuf = d.createBuffer({ size: (GRID_OFFSET + MAX_PARTICLES) * 4, usage: S });
    this.budClaimBuf = d.createBuffer({ size: MAX_PARTICLES * 4, usage: S });
    this.bondReqBuf = d.createBuffer({ size: MAX_PARTICLES * 4, usage: S });
    this.highlightBuf = d.createBuffer({ size: MAX_PARTICLES * 4, usage: S });
    // Bond struct: 48 bytes (posA, posB, color, strength, idxA, idxB, pad, pad)
    this.bondsBuf = d.createBuffer({ size: MAX_BONDS * 48, usage: S | GPUBufferUsage.COPY_SRC });
    this.bondsReadBuf = d.createBuffer({
      size: MAX_BONDS * 48,
      usage: GPUBufferUsage.COPY_DST | GPUBufferUsage.MAP_READ,
    });

    // Interleaved [E, C, Vx, Vy] per cell (4 x i32 per cell = 1 MB)
    const fBytes = GRID_SIZE * GRID_SIZE * 4 * 4;
    this.fieldBuf = d.createBuffer({ size: fBytes, usage: S | GPUBufferUsage.COPY_SRC });
    this.fieldSnapBuf = d.createBuffer({ size: fBytes, usage: S });
    // Paintable landscape [wall, light, scent, zone] per cell (4 x f32 per cell = 1 MB)
    this.envBuf = d.createBuffer({ size: fBytes, usage: S });
    d.queue.writeBuffer(this.envBuf, 0, this.envData);

    this.statsBuf = d.createBuffer({ size: STATS_BYTES, usage: S | GPUBufferUsage.COPY_SRC });
    this.statsReadBuf = d.createBuffer({ size: STATS_BYTES, usage: GPUBufferUsage.COPY_DST | GPUBufferUsage.MAP_READ });
    this.orgStatsReadBuf = d.createBuffer({ size: STATS_BYTES, usage: GPUBufferUsage.COPY_DST | GPUBufferUsage.MAP_READ });

    this.paramsBuf = d.createBuffer({ size: 192, usage: GPUBufferUsage.UNIFORM | GPUBufferUsage.COPY_DST });
    this.fieldParamsBuf = d.createBuffer({ size: 128, usage: GPUBufferUsage.UNIFORM | GPUBufferUsage.COPY_DST });
    this.viewBuf = d.createBuffer({ size: 64, usage: GPUBufferUsage.UNIFORM | GPUBufferUsage.COPY_DST });
  }

  async _createPipelines() {
    const d = this.device;
    const clearMod = await this._compileModule('clearGrid', CLEAR_GRID_WGSL);
    const buildMod = await this._compileModule('buildGrid', BUILD_GRID_WGSL);
    const stepMod = await this._compileModule('step', STEP_WGSL);
    const finMod = await this._compileModule('finalizeBuds', FINALIZE_BUDS_WGSL);
    const fieldMod = await this._compileModule('fieldStep', FIELD_STEP_WGSL);
    const bgMod = await this._compileModule('renderBg', RENDER_BG_WGSL);
    const fadeMod = await this._compileModule('renderFade', RENDER_FADE_WGSL);
    const compMod = await this._compileModule('renderComposite', RENDER_COMPOSITE_WGSL);
    const glowMod = await this._compileModule('renderGlow', RENDER_GLOW_WGSL);
    const bondMod = await this._compileModule('renderBonds', RENDER_BONDS_WGSL);
    const bodyCellsMod = await this._compileModule('renderBodyCells', RENDER_BODY_CELLS_WGSL);
    const bodyBondsMod = await this._compileModule('renderBodyBonds', RENDER_BODY_BONDS_WGSL);
    const bodyCompMod = await this._compileModule('renderBodyComp', RENDER_BODY_COMPOSITE_WGSL);
    const ptMod = await this._compileModule('renderParticles', RENDER_PARTICLES_WGSL);

    this.clearPipeline = d.createComputePipeline({
      layout: 'auto',
      compute: { module: clearMod, entryPoint: 'main' },
    });
    this.buildPipeline = d.createComputePipeline({
      layout: 'auto',
      compute: { module: buildMod, entryPoint: 'main' },
    });
    this.stepPipeline = d.createComputePipeline({
      layout: 'auto',
      compute: { module: stepMod, entryPoint: 'main' },
    });
    this.finalizePipeline = d.createComputePipeline({
      layout: 'auto',
      compute: { module: finMod, entryPoint: 'main' },
    });
    this.fieldPipeline = d.createComputePipeline({
      layout: 'auto',
      compute: { module: fieldMod, entryPoint: 'main' },
    });

    this.bgPipeline = d.createRenderPipeline({
      layout: 'auto',
      vertex: { module: bgMod, entryPoint: 'vs' },
      fragment: {
        module: bgMod,
        entryPoint: 'fs',
        targets: [{ format: this.format }],
      },
      primitive: { topology: 'triangle-list' },
    });

    const fadeBlend = {
      color: { srcFactor: 'zero', dstFactor: 'one-minus-src-alpha', operation: 'add' },
      alpha: { srcFactor: 'zero', dstFactor: 'one-minus-src-alpha', operation: 'add' },
    };
    const addBlend = {
      color: { srcFactor: 'one', dstFactor: 'one', operation: 'add' },
      alpha: { srcFactor: 'one', dstFactor: 'one', operation: 'add' },
    };
    const premulBlend = {
      color: { srcFactor: 'one', dstFactor: 'one-minus-src-alpha', operation: 'add' },
      alpha: { srcFactor: 'one', dstFactor: 'one-minus-src-alpha', operation: 'add' },
    };

    this.fadePipeline = d.createRenderPipeline({
      layout: 'auto',
      vertex: { module: fadeMod, entryPoint: 'vs' },
      fragment: {
        module: fadeMod,
        entryPoint: 'fs',
        targets: [{ format: this.format, blend: fadeBlend }],
      },
      primitive: { topology: 'triangle-list' },
    });

    this.glowPipeline = d.createRenderPipeline({
      layout: 'auto',
      vertex: { module: glowMod, entryPoint: 'vs' },
      fragment: {
        module: glowMod,
        entryPoint: 'fs',
        targets: [{ format: this.format, blend: addBlend }],
      },
      primitive: { topology: 'triangle-list' },
    });

    this.bondPipeline = d.createRenderPipeline({
      layout: 'auto',
      vertex: { module: bondMod, entryPoint: 'vs' },
      fragment: {
        module: bondMod,
        entryPoint: 'fs',
        targets: [{ format: this.format, blend: addBlend }],
      },
      primitive: { topology: 'triangle-list' },
    });

    this.bodyCellsPipeline = d.createRenderPipeline({
      layout: 'auto',
      vertex: { module: bodyCellsMod, entryPoint: 'vs' },
      fragment: {
        module: bodyCellsMod,
        entryPoint: 'fs',
        targets: [{ format: this.format, blend: addBlend }],
      },
      primitive: { topology: 'triangle-list' },
    });

    this.bodyBondsPipeline = d.createRenderPipeline({
      layout: 'auto',
      vertex: { module: bodyBondsMod, entryPoint: 'vs' },
      fragment: {
        module: bodyBondsMod,
        entryPoint: 'fs',
        targets: [{ format: this.format, blend: addBlend }],
      },
      primitive: { topology: 'triangle-list' },
    });

    this.bodyCompositePipeline = d.createRenderPipeline({
      layout: 'auto',
      vertex: { module: bodyCompMod, entryPoint: 'vs' },
      fragment: {
        module: bodyCompMod,
        entryPoint: 'fs',
        targets: [{ format: this.format, blend: premulBlend }],
      },
      primitive: { topology: 'triangle-list' },
    });

    this.ptPipeline = d.createRenderPipeline({
      layout: 'auto',
      vertex: { module: ptMod, entryPoint: 'vs' },
      fragment: {
        module: ptMod,
        entryPoint: 'fs',
        targets: [{ format: this.format, blend: premulBlend }],
      },
      primitive: { topology: 'triangle-list' },
    });

    this.compositePipeline = d.createRenderPipeline({
      layout: 'auto',
      vertex: { module: compMod, entryPoint: 'vs' },
      fragment: {
        module: compMod,
        entryPoint: 'fs',
        targets: [{ format: this.format, blend: premulBlend }],
      },
      primitive: { topology: 'triangle-list' },
    });

    this.trailSampler = d.createSampler({ magFilter: 'linear', minFilter: 'linear' });
  }

  _createBindGroups() {
    const d = this.device;

    this.clearBG = d.createBindGroup({
      layout: this.clearPipeline.getBindGroupLayout(0),
      entries: [
        { binding: 0, resource: { buffer: this.gridBuf } },
        { binding: 1, resource: { buffer: this.budClaimBuf } },
        { binding: 2, resource: { buffer: this.statsBuf } },
        { binding: 3, resource: { buffer: this.bondReqBuf } },
      ],
    });

    this.buildBGs = [0, 1].map((ping) =>
      d.createBindGroup({
        layout: this.buildPipeline.getBindGroupLayout(0),
        entries: [
          { binding: 0, resource: { buffer: this.particleBufs[ping] } },
          { binding: 1, resource: { buffer: this.gridBuf } },
        ],
      })
    );

    this.stepBGs = [0, 1].map((ping) =>
      d.createBindGroup({
        layout: this.stepPipeline.getBindGroupLayout(0),
        entries: [
          { binding: 0, resource: { buffer: this.paramsBuf } },
          { binding: 1, resource: { buffer: this.particleBufs[ping] } },
          { binding: 2, resource: { buffer: this.particleBufs[1 - ping] } },
          { binding: 3, resource: { buffer: this.fieldBuf } },
          { binding: 4, resource: { buffer: this.gridBuf } },
          { binding: 5, resource: { buffer: this.statsBuf } },
          { binding: 6, resource: { buffer: this.envBuf } },
          { binding: 7, resource: { buffer: this.bondsBuf } },
          { binding: 8, resource: { buffer: this.bondReqBuf } },
        ],
      })
    );

    this.finalizeBGs = [0, 1].map((ping) =>
      d.createBindGroup({
        layout: this.finalizePipeline.getBindGroupLayout(0),
        entries: [
          { binding: 0, resource: { buffer: this.particleBufs[1 - ping] } },
          { binding: 1, resource: { buffer: this.budClaimBuf } },
          { binding: 2, resource: { buffer: this.bondReqBuf } },
        ],
      })
    );

    this.fieldBG = d.createBindGroup({
      layout: this.fieldPipeline.getBindGroupLayout(0),
      entries: [
        { binding: 0, resource: { buffer: this.fieldParamsBuf } },
        { binding: 1, resource: { buffer: this.fieldSnapBuf } },
        { binding: 2, resource: { buffer: this.fieldBuf } },
        { binding: 3, resource: { buffer: this.envBuf } },
      ],
    });

    this.bgBG = d.createBindGroup({
      layout: this.bgPipeline.getBindGroupLayout(0),
      entries: [
        { binding: 0, resource: { buffer: this.viewBuf } },
        { binding: 1, resource: { buffer: this.fieldBuf } },
        { binding: 2, resource: { buffer: this.envBuf } },
      ],
    });

    this.bondBG = d.createBindGroup({
      layout: this.bondPipeline.getBindGroupLayout(0),
      entries: [
        { binding: 0, resource: { buffer: this.viewBuf } },
        { binding: 1, resource: { buffer: this.bondsBuf } },
        { binding: 2, resource: { buffer: this.statsBuf } },
        { binding: 3, resource: { buffer: this.highlightBuf } },
      ],
    });

    this.bodyBondsBG = d.createBindGroup({
      layout: this.bodyBondsPipeline.getBindGroupLayout(0),
      entries: [
        { binding: 0, resource: { buffer: this.viewBuf } },
        { binding: 1, resource: { buffer: this.bondsBuf } },
        { binding: 2, resource: { buffer: this.statsBuf } },
        { binding: 3, resource: { buffer: this.highlightBuf } },
      ],
    });

    this.bodyCellsBGs = [0, 1].map((ping) =>
      d.createBindGroup({
        layout: this.bodyCellsPipeline.getBindGroupLayout(0),
        entries: [
          { binding: 0, resource: { buffer: this.viewBuf } },
          { binding: 1, resource: { buffer: this.particleBufs[ping] } },
          { binding: 2, resource: { buffer: this.highlightBuf } },
        ],
      })
    );

    this.glowBGs = [0, 1].map((ping) =>
      d.createBindGroup({
        layout: this.glowPipeline.getBindGroupLayout(0),
        entries: [
          { binding: 0, resource: { buffer: this.viewBuf } },
          { binding: 1, resource: { buffer: this.particleBufs[ping] } },
          { binding: 2, resource: { buffer: this.highlightBuf } },
        ],
      })
    );

    this.ptBGs = [0, 1].map((ping) =>
      d.createBindGroup({
        layout: this.ptPipeline.getBindGroupLayout(0),
        entries: [
          { binding: 0, resource: { buffer: this.viewBuf } },
          { binding: 1, resource: { buffer: this.particleBufs[ping] } },
          { binding: 2, resource: { buffer: this.highlightBuf } },
        ],
      })
    );

    this._ensureTrailTexture();
    this.compositeBG = d.createBindGroup({
      layout: this.compositePipeline.getBindGroupLayout(0),
      entries: [
        { binding: 0, resource: this.trailView },
        { binding: 1, resource: this.trailSampler },
      ],
    });
    this.bodyCompositeBG = d.createBindGroup({
      layout: this.bodyCompositePipeline.getBindGroupLayout(0),
      entries: [
        { binding: 0, resource: this.bodyView },
        { binding: 1, resource: this.trailSampler },
      ],
    });
  }

  getMinZoom() {
    return 0.22 / this.worldSize;
  }

  getFitZoom() {
    return 2.6;
  }

  setWorldSize(ws) {
    this._epoch++;
    const clamped = Math.max(0.5, Math.min(WORLD_MAX, ws));
    const frac = clamped / WORLD_MAX;
    this.worldSize = clamped;
    this.activeN = Math.round(MAX_PARTICLES * frac * frac);
    this.activeGrid = Math.max(64, Math.round(GRID_SIZE * frac));
    this.activeCdim = Math.max(48, Math.round(CELL_DIM * frac));
    this.center = [clamped * 0.5, clamped * 0.5];
    this.zoom = this.getFitZoom();
    this._trailDirty = true;
  }

  // Live non-destructive dish resize:
  // - Expanding keeps all living cells & painted terrain centered untouched, adding raw matter in the outer ring.
  // - Shrinking pulls outer cells radially inward as if the circular glass walls are closing in (crowding them!).
  async resizeWorldLive(ws) {
    const newWs = Math.max(0.25, Math.min(1.0, Math.round(ws * 4) / 4));
    const oldWs = this.worldSize;
    if (Math.abs(newWs - oldWs) < 1e-4 || !this.device || this._readingSnap) return;
    this._readingSnap = true;
    let oldPBuf, oldFBuf;
    const oldN = this.activeN;
    const oldGrid = this.activeGrid;
    const newN = Math.round(MAX_PARTICLES * newWs * newWs);
    const newGrid = Math.round(GRID_SIZE * newWs);
    const newCdim = Math.round(CELL_DIM * newWs);
    try {
      const oldPBytes = oldN * PARTICLE_BYTES;
      const fBytes = GRID_SIZE * GRID_SIZE * 16;
      if (!this._snapPReadBuf || this._snapPReadBuf.size < oldPBytes) {
        if (this._snapPReadBuf) this._snapPReadBuf.destroy();
        this._snapPReadBuf = this.device.createBuffer({ size: oldPBytes, usage: GPUBufferUsage.COPY_DST | GPUBufferUsage.MAP_READ });
      }
      if (!this._snapFReadBuf) {
        this._snapFReadBuf = this.device.createBuffer({ size: fBytes, usage: GPUBufferUsage.COPY_DST | GPUBufferUsage.MAP_READ });
      }
      const enc = this.device.createCommandEncoder();
      enc.copyBufferToBuffer(this.particleBufs[this._ping], 0, this._snapPReadBuf, 0, oldPBytes);
      enc.copyBufferToBuffer(this.fieldBuf, 0, this._snapFReadBuf, 0, fBytes);
      this.device.queue.submit([enc.finish()]);
      await Promise.all([
        this._snapPReadBuf.mapAsync(GPUMapMode.READ, 0, oldPBytes),
        this._snapFReadBuf.mapAsync(GPUMapMode.READ, 0, fBytes),
      ]);
      oldPBuf = this._snapPReadBuf.getMappedRange(0, oldPBytes).slice(0);
      oldFBuf = this._snapFReadBuf.getMappedRange(0, fBytes).slice(0);
      this._safeUnmap(this._snapPReadBuf);
      this._safeUnmap(this._snapFReadBuf);
    } catch {
      this._safeUnmap(this._snapPReadBuf);
      this._safeUnmap(this._snapFReadBuf);
      return;
    } finally {
      this._readingSnap = false;
    }

    const oldPf = new Float32Array(oldPBuf);
    const oldPi = new Int32Array(oldPBuf);
    const oldPu = new Uint32Array(oldPBuf);
    const oldFi = new Int32Array(oldFBuf);

    const stride = PARTICLE_BYTES / 4; // 168
    const newPBuf = new ArrayBuffer(MAX_PARTICLES * PARTICLE_BYTES);
    const newPf = new Float32Array(newPBuf);
    const newPi = new Int32Array(newPBuf);
    const newPu = new Uint32Array(newPBuf);

    const shift = (newWs - oldWs) * 0.5;
    const newC = newWs * 0.5;
    const oldDishR = 0.470 * oldWs;
    const newDishR = 0.468 * newWs;

    if (newN >= oldN) {
      // Expanding: copy all existing particles verbatim shifted to new center (zero disruption!)
      newPu.set(oldPu.subarray(0, oldN * stride));
      for (let i = 0; i < oldN; i++) {
        const o = i * stride;
        newPf[o + 0] += shift;
        newPf[o + 1] += shift;
      }
      // Populate newly unlocked slots with inert raw matter in the outer annulus
      const rMin2 = oldDishR * oldDishR;
      const rMax2 = newDishR * newDishR;
      for (let i = oldN; i < newN; i++) {
        const o = i * stride;
        const ang = Math.random() * Math.PI * 2;
        const r = Math.sqrt(rMin2 + Math.random() * Math.max(0.0001, rMax2 - rMin2));
        newPf[o + 0] = newC + Math.cos(ang) * r;
        newPf[o + 1] = newC + Math.sin(ang) * r;
        newPi[o + 188] = -1; newPi[o + 189] = -1; newPi[o + 190] = -1; newPi[o + 191] = -1;
        newPf[o + 192] = 0;
        newPu[o + 193] = 0;
        newPf[o + 194] = 0.012;
        newPf[o + 195] = 0.16;
        newPf[o + 196] = 0;
        newPf[o + 197] = 1.0;
        newPf[o + 199] = 2.0; // clean zero weights
      }
    } else {
      // Shrinking: prioritize keeping all living/bonded cells inside [0..newN-1] and pull outer cells radially inward!
      const living = [];
      const inert = [];
      for (let i = 0; i < oldN; i++) {
        const o = i * stride;
        const isLive = oldPf[o + 192] > 0.05 || oldPi[o + 188] >= 0 || oldPi[o + 189] >= 0 || oldPi[o + 190] >= 0 || oldPi[o + 191] >= 0;
        if (isLive) living.push(i);
        else inert.push(i);
      }
      const oldToNew = new Int32Array(oldN).fill(-1);
      const kept = [];
      for (let k = 0; k < living.length && kept.length < newN; k++) {
        oldToNew[living[k]] = kept.length;
        kept.push(living[k]);
      }
      for (let k = 0; k < inert.length && kept.length < newN; k++) {
        oldToNew[inert[k]] = kept.length;
        kept.push(inert[k]);
      }

      for (let ni = 0; ni < kept.length; ni++) {
        const oi = kept[ni];
        const srcO = oi * stride;
        const dstO = ni * stride;
        newPu.set(oldPu.subarray(srcO, srcO + stride), dstO);
        let nx = newPf[dstO + 0] + shift;
        let ny = newPf[dstO + 1] + shift;
        const dx = nx - newC;
        const dy = ny - newC;
        const dist = Math.hypot(dx, dy);
        if (dist > newDishR && dist > 1e-6) {
          // Walls closing in: pull outer cells smoothly inside the new smaller rim
          const pullR = newDishR * (0.92 + Math.random() * 0.07);
          nx = newC + (dx / dist) * pullR;
          ny = newC + (dy / dist) * pullR;
        }
        newPf[dstO + 0] = nx;
        newPf[dstO + 1] = ny;
        for (let b = 0; b < 4; b++) {
          const oldB = oldPi[srcO + 188 + b];
          newPi[dstO + 188 + b] = (oldB >= 0 && oldB < oldN) ? oldToNew[oldB] : -1;
        }
      }
    }

    // Shift paintable landscape (envData) and fluid/energy field to stay centered
    const gShift = Math.round((newGrid - oldGrid) / 2);
    const newEnv = new Float32Array(GRID_SIZE * GRID_SIZE * 4);
    for (let i = 0; i < GRID_SIZE * GRID_SIZE; i++) newEnv[i * 4 + 1] = 1.0;

    const newField = new Int32Array(GRID_SIZE * GRID_SIZE * 4);
    const ambE = Math.round(this.config.sunAbundance * E_SCALE);
    const dishR2 = 0.475 * 0.475;
    for (let y = 0; y < newGrid; y++) {
      const uy = (y + 0.5) / newGrid - 0.5;
      for (let x = 0; x < newGrid; x++) {
        const ux = (x + 0.5) / newGrid - 0.5;
        if (ux * ux + uy * uy >= dishR2) continue;
        const ox = x - gShift;
        const oy = y - gShift;
        const dstB = (y * GRID_SIZE + x) * 4;
        if (ox >= 0 && ox < oldGrid && oy >= 0 && oy < oldGrid) {
          const srcB = (oy * GRID_SIZE + ox) * 4;
          newEnv[dstB + 0] = this.envData[srcB + 0];
          newEnv[dstB + 1] = this.envData[srcB + 1];
          newEnv[dstB + 2] = this.envData[srcB + 2];
          newEnv[dstB + 3] = this.envData[srcB + 3];
          newField[dstB + 0] = oldFi[srcB + 0];
          newField[dstB + 1] = oldFi[srcB + 1];
          newField[dstB + 2] = oldFi[srcB + 2];
          newField[dstB + 3] = oldFi[srcB + 3];
        } else {
          newField[dstB + 0] = ambE;
        }
      }
    }

    this._epoch++;
    this.worldSize = newWs;
    this.activeN = newN;
    this.activeGrid = newGrid;
    this.activeCdim = newCdim;
    this.envData = newEnv;
    this.center = [newC, newC];
    this.zoom = this.getFitZoom();
    this._ping = 0;
    this._trailDirty = true;

    const q = this.device.queue;
    q.writeBuffer(this.particleBufs[0], 0, newPBuf);
    q.writeBuffer(this.particleBufs[1], 0, newPBuf);
    q.writeBuffer(this.fieldBuf, 0, newField);
    q.writeBuffer(this.fieldSnapBuf, 0, newField);
    q.writeBuffer(this.envBuf, 0, this.envData);
    this._writeParams();
    this._writeView();
  }

  reset(seedGenomes = null, seedJitter = 0.03, rngSeed = null) {
    this._epoch++;
    this.frame = 0;
    this.simTime = 0;
    this.sunSpot.angle = 0;
    this.sunSpot._lastSimTime = 0;
    this.elapsedSec = 0;
    this._lastTickMs = performance.now();
    this._ping = 0;
    this._prevOrgOfParticle.fill(0);
    this._orgBirthMs.clear();
    this._orgLastPos.clear();
    this._orgSmoothC.clear();
    this._allOrgs = [];
    this._trailDirty = true;
    this._nextOrgId = 1;
    this.isolateSpeciesId = 0;
    this.isolateMembers = null;
    this._prevSpecies = [];
    this._nextSpeciesId = 1;
    this.speciesStats = { count: 0, shannon: 0, list: [] };
    this.orgStats = { count: 0, largest: 0, oldestAge: 0, oldestSize: 0, oldestPos: null, recordAge: 0, mostAdvanced: 0, topOldest: [], topLargest: [], topAdvanced: [] };
    this.tileStats = Array.from({ length: 16 }, () => ({ orgs: 0, bondedCells: 0, largest: 0, peakC: 0, meanTop5C: 0, meanTop5RawC: 0, peakRawC: 0, avgDiff: 0, speciesCount: 0, shannon: 0 }));

    // Optional deterministic Mulberry32 PRNG for reproducible replays & debugging.
    // In tileMode === 1, each tile gets its own independent stream derived from rngSeed
    // so replaying any single tile in tileMode === 0 with its tileRngSeed is bit-exact.
    const makeRng = (seedVal) => {
      let s = (Number(seedVal) >>> 0) || 0x9e3779b9;
      return () => {
        s = (s + 0x6d2b79f5) >>> 0;
        let t = Math.imul(s ^ (s >>> 15), 1 | s);
        t = (t + Math.imul(t ^ (t >>> 7), 61 | t)) ^ t;
        return ((t ^ (t >>> 14)) >>> 0) / 4294967296;
      };
    };
    const hasRngSeed = rngSeed !== null && rngSeed !== undefined && Number.isFinite(Number(rngSeed));
    const tileRands = (this.tileMode === 1 && hasRngSeed)
      ? Array.from({ length: 16 }, (_, t) => makeRng((Number(rngSeed) ^ Math.imul(t + 1, 0x9e3779b9)) >>> 0))
      : null;
    const baseRand = hasRngSeed ? makeRng(rngSeed) : Math.random;
    let rand = baseRand;

    const ws = this.tileMode === 1 ? 1.0 : this.worldSize;
    const activeN = this.tileMode === 1 ? MAX_PARTICLES : this.activeN;
    const scaledInit = Math.round(this.config.initialCount * ws * ws);
    const count = Math.min(scaledInit, activeN - 64);
    const pBuf = new ArrayBuffer(MAX_PARTICLES * PARTICLE_BYTES);
    const pf = new Float32Array(pBuf);
    const pu = new Uint32Array(pBuf);
    const pi = new Int32Array(pBuf);

    const randVec8 = () => {
      const v = new Array(8);
      let s = 0;
      for (let k = 0; k < 8; k++) {
        v[k] = rand() * 2 - 1;
        s += v[k] * v[k];
      }
      const inv = 1.15 / (Math.sqrt(s) || 1);
      for (let k = 0; k < 8; k++) v[k] *= inv;
      return v;
    };

    const aGrid = this.tileMode === 1 ? GRID_SIZE : this.activeGrid;
    const isWallAt = (wx, wy) => {
      const gx = ((Math.floor((wx / ws) * aGrid) % aGrid) + aGrid) % aGrid;
      const gy = ((Math.floor((wy / ws) * aGrid) % aGrid) + aGrid) % aGrid;
      return this.envData[(gy * GRID_SIZE + gx) * 4] > 0.5;
    };

    // Initialize active atoms within [0, ws]^2 (preserving exact physical density across all world sizes!)
    const perTilePools = (seedGenomes && !Array.isArray(seedGenomes) && Array.isArray(seedGenomes.perTile))
      ? seedGenomes.perTile : null;
    const perTileJitter = (seedGenomes && !Array.isArray(seedGenomes) && Array.isArray(seedGenomes.perTileJitter))
      ? seedGenomes.perTileJitter : null;
    const globalPool = Array.isArray(seedGenomes) && seedGenomes.length > 0 ? seedGenomes : null;
    const perTileTotal = MAX_PARTICLES / 16;
    const perTileLiving = Math.floor(count / 16);
    const stride = PARTICLE_BYTES / 4; // 168
    for (let i = 0; i < activeN; i++) {
      const o = i * stride;
      let isLiving;
      let tid = 0;
      if (this.tileMode === 1) {
        tid = Math.floor(i / perTileTotal);
        if (tileRands) rand = tileRands[tid];
        const localIdx = i % perTileTotal;
        const tx = tid & 3;
        const ty = tid >> 2;
        isLiving = localIdx < perTileLiving;
        let wx = (tx + rand()) * 0.25;
        let wy = (ty + rand()) * 0.25;
        for (let tries = 0; tries < 16 && isWallAt(wx, wy); tries++) {
          wx = (tx + rand()) * 0.25;
          wy = (ty + rand()) * 0.25;
        }
        pf[o + 0] = wx;
        pf[o + 1] = wy;
      } else {
        isLiving = i < count;
        const pad = 0.015;
        const randInOcean = () => [pad + rand() * (ws - 2 * pad), pad + rand() * (ws - 2 * pad)];
        let [wx, wy] = randInOcean();
        for (let tries = 0; tries < 16 && isWallAt(wx, wy); tries++) {
          [wx, wy] = randInOcean();
        }
        pf[o + 0] = wx;
        pf[o + 1] = wy;
      }
      pf[o + 2] = 0;
      pf[o + 3] = 0;
      pi[o + 188] = -1;
      pi[o + 189] = -1;
      pi[o + 190] = -1;
      pi[o + 191] = -1;
      if (isLiving) {
        const pool = perTilePools ? (perTilePools[tid] && perTilePools[tid].length > 0 ? perTilePools[tid] : null) : globalPool;
        const jit = perTileJitter ? (perTileJitter[tid] ?? seedJitter) : seedJitter;
        if (pool) {
          // Serial-passage / per-island cloning: seed from 148-float v11b 8D neural genomes + jitter
          const g = pool[Math.floor(rand() * pool.length)];
          const clampW = (v, lim = 1.6) => Math.max(-lim, Math.min(lim, v));
          for (let m = 0; m < 8; m++) pf[o + 4 + m] = (rand() * 2 - 1) * 0.25;
          for (let m = 0; m < 64; m++) {
            pf[o + 12 + m] = clampW((g[m] ?? 0) + (rand() * 2 - 1) * jit);
            pf[o + 76 + m] = clampW((g[64 + m] ?? 0) + (rand() * 2 - 1) * jit);
          }
          for (let m = 0; m < 8; m++) pf[o + 140 + m] = clampW((g[128 + m] ?? 0) + (rand() * 2 - 1) * jit);
          for (let m = 0; m < 40; m++) pf[o + 148 + m] = clampW((g[136 + m] ?? 0) + (rand() * 2 - 1) * jit, 2.5);
          pf[o + 192] = 0.55 + rand() * 0.65;
          pu[o + 193] = 1;
          const baseMut = (g.length >= 177 && Number.isFinite(g[176])) ? g[176] : 0.04;
          pf[o + 194] = Math.max(0.002, Math.min(0.35, baseMut * Math.exp((rand() * 2 - 1) * 0.25)));
          const basePMut = (g.length >= 178 && Number.isFinite(g[177])) ? g[177] : 0.16;
          pf[o + 195] = Math.max(0.04, Math.min(0.50, basePMut * Math.exp((rand() * 2 - 1) * 0.20)));
          pf[o + 196] = clampW((g.length >= 179 && Number.isFinite(g[178]) ? g[178] : 0.0) + (rand() * 2 - 1) * jit, 2.0);
          pf[o + 197] = Math.max(0.2, Math.min(2.0, (g.length >= 180 && Number.isFinite(g[179]) ? g[179] : 1.0) + (rand() * 2 - 1) * jit));
          pf[o + 198] = 0; pf[o + 199] = 0;
        } else {
          // Uniform random 8D neural weights (8x8 W_rec, 8x8 W_msg, 8D bias, 8D W_env, mutRate, pMut, emitGain, catRate)
          for (let m = 0; m < 8; m++) pf[o + 4 + m] = (rand() * 2 - 1) * 0.25;
          for (let m = 0; m < 64; m++) {
            pf[o + 12 + m] = (rand() * 2 - 1) * 0.55;
            pf[o + 76 + m] = (rand() * 2 - 1) * 0.55;
          }
          for (let m = 0; m < 8; m++) pf[o + 140 + m] = (rand() * 2 - 1) * 0.45;
          for (let m = 0; m < 32; m++) pf[o + 148 + m] = (rand() * 2 - 1) * 0.85;
          for (let m = 0; m < 8; m++) pf[o + 180 + m] = (rand() * 2 - 1) * 1.0;
          pf[o + 192] = 0.55 + rand() * 0.65;
          pu[o + 193] = 1;
          pf[o + 194] = 0.004 * Math.pow(62.5, rand()); // evolvable mutRate
          pf[o + 195] = 0.06 + rand() * 0.28;           // evolvable pMut
          pf[o + 196] = (rand() * 2 - 1) * 1.0;         // emitGain
          pf[o + 197] = 0.5 + rand() * 1.0;             // catRate
          pf[o + 198] = 0; pf[o + 199] = 0;
        }
      } else {
        // Low-energy raw matter substrate (same unified atom type, zeroed weights & E=0)
        pf[o + 192] = 0;
        pu[o + 193] = 0;
        pf[o + 194] = 0.04;
        pf[o + 195] = 0.16;
        pf[o + 196] = 0;
        pf[o + 197] = 1.0;
        pf[o + 198] = 0; pf[o + 199] = 0;
      }
    }

    const fData = new Int32Array(GRID_SIZE * GRID_SIZE * 4);
    for (let y = 0; y < GRID_SIZE; y++) {
      const ty = y >> 6;
      for (let x = 0; x < GRID_SIZE; x++) {
        const tx = x >> 6;
        const tid = (ty << 2) | tx;
        const sunVal = this.tileMode === 1 ? this.tileSun[tid] : this.config.sunAbundance;
        const base = (y * GRID_SIZE + x) * 4;
        fData[base] = Math.round(sunVal * E_SCALE);
        fData[base + 1] = 0;
        fData[base + 2] = 0;
        fData[base + 3] = 0;
      }
    }

    const statsInit = new Uint32Array(8);
    statsInit[0] = count;
    statsInit[3] = activeN - count;
    this.stats = { alive: count, births: 0, deaths: 0, inert: activeN - count, bonds: 0 };

    const q = this.device.queue;
    q.writeBuffer(this.particleBufs[0], 0, pBuf);
    q.writeBuffer(this.particleBufs[1], 0, pBuf);
    q.writeBuffer(this.fieldBuf, 0, fData);
    q.writeBuffer(this.fieldSnapBuf, 0, fData);
    q.writeBuffer(this.statsBuf, 0, statsInit);
    this.syncHighlight();
  }

  clearEnv() {
    for (let i = 0; i < GRID_SIZE * GRID_SIZE; i++) {
      const b = i * 4;
      this.envData[b + 0] = 0.0; // wall
      this.envData[b + 1] = 1.0; // ambient light
      this.envData[b + 2] = 0.0; // scent
      this.envData[b + 3] = 0.0; // goal zone
    }
    if (this.device && this.envBuf) {
      this.device.queue.writeBuffer(this.envBuf, 0, this.envData);
    }
    this._trailDirty = true;
  }

  // Paint physical landscape onto the 256x256 GPU environment map:
  // tool: 'wall' | 'lamp' | 'shadow' | 'scentPos' | 'scentNeg' | 'goal' | 'erase'
  paintEnv(wx, wy, radius, tool, strength = 0.65) {
    const ws = this.tileMode === 1 ? 1.0 : this.worldSize;
    const aGrid = this.tileMode === 1 ? GRID_SIZE : this.activeGrid;
    const cx = (wx / ws) * aGrid;
    const cy = (wy / ws) * aGrid;
    const rCells = Math.max(1.2, (radius / ws) * aGrid);
    const rCeil = Math.ceil(rCells);
    const r2Max = rCells * rCells;

    for (let dy = -rCeil; dy <= rCeil; dy++) {
      const gy = Math.floor(cy) + dy;
      if (gy < 0 || gy >= aGrid) continue;
      for (let dx = -rCeil; dx <= rCeil; dx++) {
        const d2 = dx * dx + dy * dy;
        if (d2 > r2Max) continue;
        const gx = Math.floor(cx) + dx;
        if (gx < 0 || gx >= aGrid) continue;
        const t = 1.0 - Math.sqrt(d2) / rCells;
        const falloff = t * t * (3.0 - 2.0 * t); // smoothstep
        const b = (gy * GRID_SIZE + gx) * 4;
        if (tool === 'wall') {
          this.envData[b + 0] = Math.min(1.0, this.envData[b + 0] + falloff * strength * 1.6);
        } else if (tool === 'lamp') {
          this.envData[b + 0] = Math.max(0.0, this.envData[b + 0] - falloff * 0.8);
          this.envData[b + 1] = Math.min(3.8, this.envData[b + 1] + falloff * strength * 1.4);
        } else if (tool === 'shadow') {
          this.envData[b + 1] = Math.max(0.0, this.envData[b + 1] - falloff * strength * 0.9);
        } else if (tool === 'scentPos') {
          this.envData[b + 2] = Math.min(1.0, this.envData[b + 2] + falloff * strength * 0.9);
        } else if (tool === 'scentNeg') {
          this.envData[b + 2] = Math.max(-1.0, this.envData[b + 2] - falloff * strength * 0.9);
        } else if (tool === 'uv') {
          this.envData[b + 3] = Math.min(1.0, this.envData[b + 3] + falloff * strength * 1.2);
        } else if (tool === 'erase') {
          const k = Math.min(1.0, falloff * strength * 1.4);
          this.envData[b + 0] *= (1.0 - k);
          this.envData[b + 1] += (1.0 - this.envData[b + 1]) * k;
          this.envData[b + 2] *= (1.0 - k);
          this.envData[b + 3] *= (1.0 - k);
        }
      }
    }
    if (this.device && this.envBuf) {
      this.device.queue.writeBuffer(this.envBuf, 0, this.envData);
    }
  }

  _writeParams() {
    const c = this.config;
    this._pf[0] = 0.025;
    this._pf[1] = c.mutationScale;
    this._pf[2] = c.sunAbundance;
    this._pf[3] = 0.010;
    this._pf[4] = 1.45;
    this._pu[5] = c.spawnRate >>> 0;
    this._pu[6] = this.frame >>> 0;
    this._pf[7] = this.simTime;
    const ws = this.tileMode === 1 ? 1.0 : this.worldSize;
    const aN = this.tileMode === 1 ? MAX_PARTICLES : this.activeN;
    const aCdim = this.tileMode === 1 ? CELL_DIM : this.activeCdim;
    const aGrid = this.tileMode === 1 ? GRID_SIZE : this.activeGrid;

    this._pu[8] = this.tileMode >>> 0;
    this._pf[9] = ws;
    this._pu[10] = aN >>> 0;
    this._pu[11] = aCdim >>> 0;
    for (let t = 0; t < 16; t++) {
      this._pf[12 + t] = this.tileMut[t];
      this._pf[28 + t] = this.tileSun[t];
    }
    this._pu[44] = aGrid >>> 0;
    this._pf[45] = this.dishRadius;
    this._pu[46] = 0;
    this._pu[47] = 0;

    this._ff[0] = 0.14;
    this._ff[1] = 0.020;
    this._ff[2] = c.sunAbundance;
    this._fu[3] = c.dayNight >>> 0;
    this._ff[4] = this.brush.x;
    this._ff[5] = this.brush.y;
    this._ff[6] = this.brush.radius;
    this._ff[7] = this.brush.mode;
    this._ff[8] = this.simTime;
    this._fu[9] = this.tileMode >>> 0;
    this._fu[10] = aGrid >>> 0;
    this._ff[11] = ws;
    for (let t = 0; t < 16; t++) {
      this._ff[12 + t] = this.tileSun[t];
    }
    if (this.sunSpot.active) {
      const dtSim = Math.max(0, this.simTime - (this.sunSpot._lastSimTime || 0));
      this.sunSpot._lastSimTime = this.simTime;
      this.sunSpot.angle = (this.sunSpot.angle || 0) + dtSim * this.sunSpot.speed;
      this.sunSpot.x = this.sunSpot.cx + Math.cos(this.sunSpot.angle) * this.sunSpot.orbitR;
      this.sunSpot.y = this.sunSpot.cy + Math.sin(this.sunSpot.angle) * this.sunSpot.orbitR;
      this._ff[28] = this.sunSpot.x;
      this._ff[29] = this.fluidDamp;
      this._ff[30] = this.sunSpot.y;
      this._ff[31] = this.sunSpot.radius;
    } else {
      this._ff[28] = 0;
      this._ff[29] = this.fluidDamp;
      this._ff[30] = 0;
      this._ff[31] = 0;
    }

    const q = this.device.queue;
    q.writeBuffer(this.paramsBuf, 0, this._pBuf);
    q.writeBuffer(this.fieldParamsBuf, 0, this._fBuf);
  }

  _writeView() {
    const aspect = this.canvas.width / Math.max(1, this.canvas.height);
    this._vf[0] = this.center[0];
    this._vf[1] = this.center[1];
    this._vf[2] = this.zoom;
    this._vf[3] = aspect;
    this._vu[4] = this.colorMode >>> 0;
    this._vf[5] = this.pointSize;
    this._vu[6] = this.showField >>> 0;
    // Pass sweeping terminator phase (-1.0 when Day/Night off, -2.0 when 4x4 microplate tileMode active)
    this._vf[7] = this.tileMode ? -2.0 : (this.config.dayNight ? this.simTime * 0.14 : -1.0);
    this._vf[8] = this.tileMode ? 1.0 : this.worldSize;
    this._vu[9] = (this.isolateCutoff > 0.001 || this.isolateSpeciesId > 0 || (this.isolateMembers && this.isolateMembers.length > 0)) ? 1 : 0;
    this._vu[10] = (this.tileMode === 1 ? GRID_SIZE : this.activeGrid) >>> 0;
    this._vf[11] = this.dishRadius;
    this._vf[12] = this.sunSpot.active ? this.sunSpot.x : 0;
    this._vf[13] = this.sunSpot.active ? this.sunSpot.y : 0;
    this._vf[14] = this.sunSpot.active ? this.sunSpot.radius : 0;
    this._vf[15] = 0;
    this.device.queue.writeBuffer(this.viewBuf, 0, this._vBuf);
  }

  // Compute-only headless burst (for Turbo mode: skips all render passes for maximum evolution throughput)
  stepOnly(steps) {
    const nowMs = performance.now();
    const dtWall = Math.min((nowMs - this._lastTickMs) / 1000, 0.25);
    this._lastTickMs = nowMs;
    if (steps <= 0) return;
    this.frame++;
    this.simTime += 0.025 * steps;
    this.elapsedSec += dtWall;
    this._writeParams();

    const aN = this.tileMode === 1 ? MAX_PARTICLES : this.activeN;
    const aGrid = this.tileMode === 1 ? GRID_SIZE : this.activeGrid;
    const pWG = Math.ceil(aN / WORKGROUP_SIZE);
    const fWG = aGrid / 16;

    const enc = this.device.createCommandEncoder();
    for (let s = 0; s < steps; s++) {
      const p1 = enc.beginComputePass();
      p1.setPipeline(this.clearPipeline);
      p1.setBindGroup(0, this.clearBG);
      p1.dispatchWorkgroups(Math.ceil(Math.max(aN, GRID_OFFSET) / 256));

      p1.setPipeline(this.buildPipeline);
      p1.setBindGroup(0, this.buildBGs[this._ping]);
      p1.dispatchWorkgroups(pWG);

      p1.setPipeline(this.stepPipeline);
      p1.setBindGroup(0, this.stepBGs[this._ping]);
      p1.dispatchWorkgroups(pWG);

      p1.setPipeline(this.finalizePipeline);
      p1.setBindGroup(0, this.finalizeBGs[this._ping]);
      p1.dispatchWorkgroups(pWG);
      p1.end();

      enc.copyBufferToBuffer(this.fieldBuf, 0, this.fieldSnapBuf, 0, GRID_SIZE * GRID_SIZE * 4 * 4);
      const p2 = enc.beginComputePass();
      p2.setPipeline(this.fieldPipeline);
      p2.setBindGroup(0, this.fieldBG);
      p2.dispatchWorkgroups(fWG, fWG);
      p2.end();

      this._ping = 1 - this._ping;
    }
    this.device.queue.submit([enc.finish()]);
  }

  // Batched single-submit frame: runs N physics substeps + 1 render pass in a single GPU submission
  tickAndRender(steps) {
    const nowMs = performance.now();
    const dtWall = Math.min((nowMs - this._lastTickMs) / 1000, 0.25);
    this._lastTickMs = nowMs;
    if (steps > 0) {
      this.frame++;
      this.simTime += 0.025 * steps;
      this.elapsedSec += dtWall;
      this._writeParams();
    }
    this._writeView();

    const aN = this.tileMode === 1 ? MAX_PARTICLES : this.activeN;
    const aGrid = this.tileMode === 1 ? GRID_SIZE : this.activeGrid;
    const pWG = Math.ceil(aN / WORKGROUP_SIZE);
    const fWG = aGrid / 16;

    const enc = this.device.createCommandEncoder();

    for (let s = 0; s < steps; s++) {
      const p1 = enc.beginComputePass();
      p1.setPipeline(this.clearPipeline);
      p1.setBindGroup(0, this.clearBG);
      p1.dispatchWorkgroups(Math.ceil(Math.max(aN, GRID_OFFSET) / 256));

      p1.setPipeline(this.buildPipeline);
      p1.setBindGroup(0, this.buildBGs[this._ping]);
      p1.dispatchWorkgroups(pWG);

      p1.setPipeline(this.stepPipeline);
      p1.setBindGroup(0, this.stepBGs[this._ping]);
      p1.dispatchWorkgroups(pWG);

      p1.setPipeline(this.finalizePipeline);
      p1.setBindGroup(0, this.finalizeBGs[this._ping]);
      p1.dispatchWorkgroups(pWG);
      p1.end();

      enc.copyBufferToBuffer(this.fieldBuf, 0, this.fieldSnapBuf, 0, GRID_SIZE * GRID_SIZE * 4 * 4);
      const p2 = enc.beginComputePass();
      p2.setPipeline(this.fieldPipeline);
      p2.setBindGroup(0, this.fieldBG);
      p2.dispatchWorkgroups(fWG, fWG);
      p2.end();

      this._ping = 1 - this._ping;
    }

    const camMoved =
      this.center[0] !== this._lastCam[0] ||
      this.center[1] !== this._lastCam[1] ||
      this.zoom !== this._lastCam[2] ||
      this.colorMode !== this._lastCam[3];
    this._lastCam[0] = this.center[0];
    this._lastCam[1] = this.center[1];
    this._lastCam[2] = this.zoom;
    this._lastCam[3] = this.colorMode;

    // Pass 1: Render subtle fluorescence halos & motion wakes into offscreen trail buffer
    if (steps > 0 || camMoved || this._trailDirty) {
      const clearTrail = this._trailDirty || camMoved || this.showTrails === 0 || steps === 0;
      this._trailDirty = false;
      const tpass = enc.beginRenderPass({
        colorAttachments: [{
          view: this.trailView,
          clearValue: { r: 0, g: 0, b: 0, a: 0 },
          loadOp: clearTrail ? 'clear' : 'load',
          storeOp: 'store',
        }],
      });

      if (!clearTrail) {
        tpass.setPipeline(this.fadePipeline);
        tpass.draw(6, 1);
      }

      tpass.setPipeline(this.glowPipeline);
      tpass.setBindGroup(0, this.glowBGs[this._ping]);
      tpass.draw(6, aN);

      tpass.end();
    }

    // Pass 1b: Render fused multicellular organism metaball field (zero motion blur, cleared every frame)
    {
      const bpass = enc.beginRenderPass({
        colorAttachments: [{
          view: this.bodyView,
          clearValue: { r: 0, g: 0, b: 0, a: 0 },
          loadOp: 'clear',
          storeOp: 'store',
        }],
      });
      bpass.setPipeline(this.bodyCellsPipeline);
      bpass.setBindGroup(0, this.bodyCellsBGs[this._ping]);
      bpass.draw(6, aN);

      bpass.setPipeline(this.bodyBondsPipeline);
      bpass.setBindGroup(0, this.bodyBondsBG);
      bpass.draw(6, MAX_BONDS);
      bpass.end();
    }

    // Pass 2: Render dark-field background + trails + iso-contour organism membranes + sharp bonds & cells
    const view = this.context.getCurrentTexture().createView();
    const rpass = enc.beginRenderPass({
      colorAttachments: [{
        view,
        clearValue: { r: 0.004, g: 0.006, b: 0.010, a: 1 },
        loadOp: 'clear',
        storeOp: 'store',
      }],
    });

    rpass.setPipeline(this.bgPipeline);
    rpass.setBindGroup(0, this.bgBG);
    rpass.draw(6, 1);

    rpass.setPipeline(this.compositePipeline);
    rpass.setBindGroup(0, this.compositeBG);
    rpass.draw(6, 1);

    rpass.setPipeline(this.bodyCompositePipeline);
    rpass.setBindGroup(0, this.bodyCompositeBG);
    rpass.draw(6, 1);

    if (this.showBonds === 1) {
      rpass.setPipeline(this.bondPipeline);
      rpass.setBindGroup(0, this.bondBG);
      rpass.draw(6, MAX_BONDS);
    }

    rpass.setPipeline(this.ptPipeline);
    rpass.setBindGroup(0, this.ptBGs[this._ping]);
    rpass.draw(6, aN);

    rpass.end();
    this.device.queue.submit([enc.finish()]);
  }

  _safeUnmap(buf) {
    if (!buf) return;
    try {
      if (buf.mapState === 'mapped') buf.unmap();
    } catch {
      // ignore if already unmapped or device lost
    }
  }

  async readStats() {
    if (this._readingStats && this._statsPromise) return this._statsPromise;
    this._readingStats = true;
    const epoch = this._epoch;
    this._statsPromise = (async () => {
      try {
        const enc = this.device.createCommandEncoder();
        enc.copyBufferToBuffer(this.statsBuf, 0, this.statsReadBuf, 0, STATS_BYTES);
        this.device.queue.submit([enc.finish()]);
        await this.statsReadBuf.mapAsync(GPUMapMode.READ);
        const u = new Uint32Array(this.statsReadBuf.getMappedRange().slice(0));
        this._safeUnmap(this.statsReadBuf);
        if (epoch !== this._epoch) return;
        this.stats = {
          alive: u[0],
          births: u[1],
          deaths: u[2],
          inert: u[3],
          bonds: Math.min(u[5], MAX_BONDS),
        };
      } catch {
        // ignore if device lost
      } finally {
        this._safeUnmap(this.statsReadBuf);
        this._readingStats = false;
        this._statsPromise = null;
      }
    })();
    return this._statsPromise;
  }

  _ufFind(x) {
    const p = this._ufParent;
    let r = x;
    while (p[r] !== r) r = p[r];
    let cur = x;
    while (p[cur] !== r) {
      const nxt = p[cur];
      p[cur] = r;
      cur = nxt;
    }
    return r;
  }

  // Exact O(E) Union-Find connected-component & organism longevity tracker
  async analyzeOrganisms(force = false) {
    if (this._readingOrgs || (this.paused && !force)) return;
    this._readingOrgs = true;
    const epoch = this._epoch;
    const snapTileMode = this.tileMode;
    const snapWorldSize = this.worldSize;
    const snapSimTime = this.simTime;
    try {
      const aN = snapTileMode === 1 ? MAX_PARTICLES : this.activeN;
      // Copy up to the mathematical upper bound (2 * aN undirected bonds for max valence 4)
      // so Turbo bursts never truncate bonds and stale this.stats.bonds === 0 never skips analysis.
      const maxCopyBonds = Math.min(aN * 2, MAX_BONDS);
      const byteLen = maxCopyBonds * 48;
      const pByteLen = aN * PARTICLE_BYTES;
      const enc = this.device.createCommandEncoder();
      enc.copyBufferToBuffer(this.statsBuf, 0, this.orgStatsReadBuf, 0, STATS_BYTES);
      enc.copyBufferToBuffer(this.bondsBuf, 0, this.bondsReadBuf, 0, byteLen);
      enc.copyBufferToBuffer(this.particleBufs[this._ping], 0, this.particleReadBuf, 0, pByteLen);
      this.device.queue.submit([enc.finish()]);
      await Promise.all([
        this.orgStatsReadBuf.mapAsync(GPUMapMode.READ, 0, STATS_BYTES),
        this.bondsReadBuf.mapAsync(GPUMapMode.READ, 0, byteLen),
        this.particleReadBuf.mapAsync(GPUMapMode.READ, 0, pByteLen),
      ]);
      const stU32 = new Uint32Array(this.orgStatsReadBuf.getMappedRange(0, STATS_BYTES).slice(0));
      this._safeUnmap(this.orgStatsReadBuf);
      const raw = this.bondsReadBuf.getMappedRange(0, byteLen);
      const bCopy = raw.slice(0);
      this._safeUnmap(this.bondsReadBuf);
      const pRaw = this.particleReadBuf.getMappedRange(0, pByteLen);
      const pCopy = pRaw.slice(0);
      this._safeUnmap(this.particleReadBuf);

      // Discard stale readback if reset() or mode/worldSize changed while GPU mapAsync was in flight
      if (epoch !== this._epoch || snapTileMode !== this.tileMode || snapWorldSize !== this.worldSize) {
        return;
      }

      this.stats = {
        alive: stU32[0],
        births: stU32[1],
        deaths: stU32[2],
        inert: stU32[3],
        bonds: Math.min(stU32[5], MAX_BONDS),
      };
      const actualBondCount = Math.min(stU32[5], maxCopyBonds);
      const f32 = new Float32Array(bCopy);
      const u32 = new Uint32Array(bCopy);
      const pf = new Float32Array(pCopy);
      const pu = new Uint32Array(pCopy);

      const stamp = ++this._ufStamp;
      const seen = this._ufSeen;
      const parent = this._ufParent;
      const nodes = [];
      const repInfo = new Map(); // nodeIdx -> [x, y, r, g, b]
      const adj = new Map();     // nodeIdx -> number[] (pure topological 1-WL)
      const pStride = PARTICLE_BYTES / 4;
      const period = snapTileMode === 1 ? 0.25 : snapWorldSize;
      const maxBondLen2 = 0.0155 * 0.0155; // strictly reject any stale/broken bond > rBreak

      for (let b = 0; b < actualBondCount; b++) {
        const o = b * 12;
        const a = u32[o + 8];
        const c = u32[o + 9];
        if (a >= aN || c >= aN || a === c) continue;
        const pa = a * pStride;
        const pc = c * pStride;
        if (pu[pa + 193] === 0 || pu[pc + 193] === 0) continue;
        let dx = pf[pc + 0] - pf[pa + 0];
        let dy = pf[pc + 1] - pf[pa + 1];
        dx -= Math.round(dx / period) * period;
        dy -= Math.round(dy / period) * period;
        if (dx * dx + dy * dy > maxBondLen2) continue;

        const rCol = f32[o + 4], gCol = f32[o + 5], bCol = f32[o + 6];
        if (seen[a] !== stamp) {
          seen[a] = stamp;
          parent[a] = a;
          nodes.push(a);
          repInfo.set(a, [pf[pa + 0], pf[pa + 1], rCol, gCol, bCol]);
          adj.set(a, [c]);
        } else {
          adj.get(a).push(c);
        }
        if (seen[c] !== stamp) {
          seen[c] = stamp;
          parent[c] = c;
          nodes.push(c);
          adj.set(c, [a]);
        } else {
          adj.get(c).push(a);
        }
        const ra = this._ufFind(a);
        const rc = this._ufFind(c);
        if (ra !== rc) parent[rc] = ra;
      }

      // Group nodes by root
      const comps = new Map();
      for (let i = 0; i < nodes.length; i++) {
        const n = nodes[i];
        const r = this._ufFind(n);
        let list = comps.get(r);
        if (!list) {
          list = [];
          comps.set(r, list);
        }
        list.push(n);
      }

      // Use simulation-time seconds (1 simSec = 6.0 simTime = 240 steps) so Turbo & Sweep ages match real time
      const now = snapSimTime / 6.0;
      const prevMap = this._prevOrgOfParticle;
      const nextBirths = new Map();
      const nextPositions = new Map();
      const nextSmoothC = new Map();
      const claimedPrev = new Set();

      // Sort components largest-first so if an organism splits, the larger body keeps the lineage ID
      const validComps = [];
      for (const [root, members] of comps.entries()) {
        if (members.length >= 3) validComps.push({ root, members });
      }
      validComps.sort((x, y) => y.members.length - x.members.length);

      let largest = 0;
      const touched = [];
      const leaderboard = [];

      for (const { root, members } of validComps) {
        const size = members.length;
        if (size > largest) largest = size;

        let info = repInfo.get(root);
        if (!info) {
          for (let i = 0; i < size; i++) {
            if (repInfo.has(members[i])) { info = repInfo.get(members[i]); break; }
          }
        }
        if (!info) continue;

        const votes = new Map();
        for (let i = 0; i < size; i++) {
          const pid = prevMap[members[i]];
          if (pid > 0) votes.set(pid, (votes.get(pid) || 0) + 1);
        }
        let bestPrev = 0;
        let bestVotes = 1;
        for (const [pid, cnt] of votes.entries()) {
          if (cnt > bestVotes && !claimedPrev.has(pid)) {
            // Verify spatial continuity (toroidal distance < 0.14) so recycled slots never resurrect a dead ID
            const lp = this._orgLastPos.get(pid);
            if (lp) {
              const period = snapTileMode === 1 ? 0.25 : snapWorldSize;
              let dx = info[0] - lp[0]; dx -= Math.round(dx / period) * period;
              let dy = info[1] - lp[1]; dy -= Math.round(dy / period) * period;
              if (dx * dx + dy * dy > 0.14 * 0.14) continue;
            }
            bestVotes = cnt;
            bestPrev = pid;
          }
        }

        let orgId;
        let birthMs;
        if (bestPrev > 0 && this._orgBirthMs.has(bestPrev)) {
          orgId = bestPrev;
          birthMs = this._orgBirthMs.get(bestPrev);
          claimedPrev.add(bestPrev);
        } else {
          orgId = this._nextOrgId++;
          birthMs = now;
        }
        nextBirths.set(orgId, birthMs);
        nextPositions.set(orgId, [info[0], info[1]]);

        for (let i = 0; i < size; i++) {
          touched.push(members[i], orgId);
        }

        // 1-round topological 1-WL (own degree + sorted neighbor degrees) -> size-scaled LMC complexity.
        // 1-round avoids over-fragmenting 10-40 cell organisms into 100% unique roles,
        // log2(size/2) ensures trimers never beat articulated bodies, and per-lineage EMA kills 1-frame percolation flashes.
        const degOf = new Map();
        for (let i = 0; i < size; i++) {
          const u = members[i];
          degOf.set(u, (adj.get(u) || []).length >>> 0);
        }
        const roleCounts = new Map();
        for (let i = 0; i < size; i++) {
          const u = members[i];
          const nbrs = adj.get(u) || [];
          const nDegs = new Array(nbrs.length);
          for (let k = 0; k < nbrs.length; k++) nDegs[k] = degOf.get(nbrs[k]) || 0;
          nDegs.sort((x, y) => x - y);
          let h = Math.imul((degOf.get(u) || 0) ^ 0x811c9dc5, 16777619) >>> 0;
          for (let k = 0; k < nDegs.length; k++) {
            h = Math.imul(h ^ nDegs[k], 2654435761) >>> 0;
          }
          roleCounts.set(h, (roleCounts.get(h) || 0) + 1);
        }
        let hWL = 0;
        for (const cnt of roleCounts.values()) {
          const prob = cnt / size;
          hWL -= prob * Math.log2(prob);
        }
        const ageSec = now - birthMs;
        const maxH = Math.log2(size);
        const disequilibrium = maxH > 0 ? Math.max(0, 1 - hWL / maxH) : 0;
        const rawC = size >= 4 ? hWL * disequilibrium * Math.log2(size * 0.5) : 0;
        const prevC = this._orgSmoothC.get(orgId);
        const complexity = prevC !== undefined ? (prevC * 0.72 + rawC * 0.28) : (rawC * 0.20);
        nextSmoothC.set(orgId, complexity);

        // Extract genomic centroid (16D Q+K), full 37D genome, differentiation index, speed, valence & puzzle flags
        const pStride = PARTICLE_BYTES / 4;
        const ws = snapTileMode === 1 ? 1.0 : snapWorldSize;
        const gVec = new Float32Array(16);
        const fullGenome = new Float32Array(180); // 64 W_rec + 64 W_msg + 8 bias + 32 W_env + 8 W_grad + mutRate + pMut + emitGain + catRate
        let sumSy = 0, sumSz = 0, sumSw = 0;
        let sumSy2 = 0, sumSz2 = 0, sumSw2 = 0;
        let sumSpd = 0, sumVal = 0, sumDeg = 0, germCount = 0, livingCount = 0;
        let goalHits = 0, plateHits = 0, ventHits = 0, bestProg = 0;
        for (let i = 0; i < size; i++) {
          const u = members[i];
          sumDeg += degOf.get(u) || 0;
          if (u >= aN) continue;
          const po = u * pStride;
          const al = pu[po + 193];
          if (al === 1 || al === 2) {
            livingCount++;
            const sy = pf[po + 8], sz = pf[po + 9], sw = pf[po + 10];
            sumSy += sy; sumSz += sz; sumSw += sw;
            sumSy2 += sy * sy; sumSz2 += sz * sz; sumSw2 += sw * sw;
            if (pf[po + 7] > 0.05) germCount++;
          }
          const vx = pf[po + 2], vy = pf[po + 3];
          sumSpd += Math.hypot(vx, vy);
          for (let m = 0; m < 16; m++) gVec[m] += pf[po + 76 + m];
          for (let m = 0; m < 64; m++) {
            fullGenome[m] += pf[po + 12 + m];
            fullGenome[64 + m] += pf[po + 76 + m];
          }
          for (let m = 0; m < 8; m++) fullGenome[128 + m] += pf[po + 140 + m];
          for (let m = 0; m < 40; m++) fullGenome[136 + m] += pf[po + 148 + m];
          sumVal += pf[po + 197];
          fullGenome[176] += pf[po + 194];
          fullGenome[177] += pf[po + 195];
          fullGenome[178] += pf[po + 196];
          fullGenome[179] += pf[po + 197];
        }
        const invN = 1 / size;
        const invLiv = livingCount > 0 ? 1 / livingCount : 0;
        let gNorm = 0;
        for (let m = 0; m < 16; m++) {
          gVec[m] *= invN;
          gNorm += gVec[m] * gVec[m];
        }
        gNorm = Math.sqrt(gNorm) || 1;
        for (let m = 0; m < 16; m++) gVec[m] /= gNorm;
        for (let m = 0; m < 180; m++) fullGenome[m] *= invN;
        const varY = livingCount > 0 ? Math.max(0, sumSy2 * invLiv - (sumSy * invLiv) ** 2) : 0;
        const varZ = livingCount > 0 ? Math.max(0, sumSz2 * invLiv - (sumSz * invLiv) ** 2) : 0;
        const varW = livingCount > 0 ? Math.max(0, sumSw2 * invLiv - (sumSw * invLiv) ** 2) : 0;
        const diffIdx = Math.sqrt((varY + varZ + varW) / 3);

        leaderboard.push({
          id: orgId,
          ageSec,
          size,
          complexity,
          rawC,
          diffIdx,
          avgSpeed: sumSpd * invN,
          avgValence: sumVal * invN,
          avgDeg: sumDeg * invN,
          germFrac: germCount * invLiv,
          gVec,
          fullGenome,
          inGoal: goalHits >= 2,
          inPlate: plateHits >= 2,
          inVent: ventHits >= 2,
          bestProg,
          tileId: snapTileMode === 1 ? ((Math.min(3, Math.max(0, Math.floor(info[1] * 4))) << 2) | Math.min(3, Math.max(0, Math.floor(info[0] * 4)))) : 0,
          members,
          pos: [info[0], info[1]],
          color: [Math.round(info[2] * 255), Math.round(info[3] * 255), Math.round(info[4] * 255)],
        });
      }

      const topLargest = [...leaderboard].sort((a, b) => b.size - a.size || b.ageSec - a.ageSec).slice(0, 8);
      const topAdvanced = [...leaderboard].sort((a, b) => b.complexity - a.complexity || b.size - a.size).slice(0, 8);
      leaderboard.sort((a, b) => b.ageSec - a.ageSec || b.size - a.size);
      const topOldest = leaderboard.slice(0, 8);
      const oldest = topOldest[0] || null;
      const mostAdvanced = topAdvanced[0] ? topAdvanced[0].complexity : 0;

      // Per-tile stats for 4x4 parallel mini-worlds (16 simultaneous worlds in one GPU pass!)
      if (snapTileMode === 1) {
        const buckets = Array.from({ length: 16 }, () => []);
        for (let i = 0; i < leaderboard.length; i++) {
          const ent = leaderboard[i];
          const tx = Math.min(3, Math.max(0, Math.floor(ent.pos[0] * 4)));
          const ty = Math.min(3, Math.max(0, Math.floor(ent.pos[1] * 4)));
          buckets[(ty << 2) | tx].push(ent);
        }
        this.tileStats = buckets.map((list) => {
          list.sort((a, b) => b.rawC - a.rawC);
          const bySmooth = [...list].sort((a, b) => b.complexity - a.complexity);
          let bondedCells = 0, largestT = 0, sumDiffW = 0;
          for (let i = 0; i < list.length; i++) {
            bondedCells += list[i].size;
            sumDiffW += list[i].diffIdx * list[i].size;
            if (list[i].size > largestT) largestT = list[i].size;
          }
          const topN = Math.min(5, list.length);
          let sumC = 0, sumRawC = 0;
          for (let i = 0; i < topN; i++) {
            sumC += bySmooth[i].complexity;
            sumRawC += list[i].rawC;
          }
          const bio = this._tileBiodiversity(list);
          return {
            orgs: list.length,
            bondedCells,
            largest: largestT,
            peakC: bySmooth[0] ? bySmooth[0].complexity : 0,
            meanTop5C: topN > 0 ? sumC / topN : 0,
            peakRawC: list[0] ? list[0].rawC : 0,
            meanTop5RawC: topN > 0 ? sumRawC / topN : 0,
            avgDiff: bondedCells > 0 ? sumDiffW / bondedCells : 0,
            speciesCount: bio.speciesCount,
            shannon: bio.shannon,
          };
        });
      }

      prevMap.fill(0);
      for (let i = 0; i < touched.length; i += 2) {
        prevMap[touched[i]] = touched[i + 1];
      }
      this._orgBirthMs = nextBirths;
      this._orgLastPos = nextPositions;
      this._orgSmoothC = nextSmoothC;

      const oldestAge = oldest ? oldest.ageSec : 0;
      const recordAge = Math.max(this.orgStats.recordAge, oldestAge);
      this._allOrgs = leaderboard;
      this.speciesStats = this._clusterSpecies(leaderboard);

      this.orgStats = {
        count: validComps.length,
        largest,
        oldestAge,
        oldestSize: oldest ? oldest.size : 0,
        oldestPos: oldest ? oldest.pos : null,
        recordAge,
        mostAdvanced,
        topOldest,
        topLargest,
        topAdvanced,
      };
      this.syncHighlight();
    } catch {
      // ignore if unmapped or device lost
    } finally {
      this._safeUnmap(this.orgStatsReadBuf);
      this._safeUnmap(this.bondsReadBuf);
      this._safeUnmap(this.particleReadBuf);
      this._readingOrgs = false;
    }
  }

  _tileBiodiversity(orgs) {
    if (!orgs || orgs.length < 2) return { speciesCount: 0, shannon: 0 };
    const sorted = [...orgs].sort((a, b) => b.size - a.size);
    const clusters = [];
    for (let i = 0; i < sorted.length; i++) {
      const org = sorted[i];
      let bestC = null;
      let bestSim = 0.84;
      for (let c = 0; c < clusters.length; c++) {
        let s = 0;
        const cen = clusters[c].centroid;
        for (let m = 0; m < 16; m++) s += org.gVec[m] * cen[m];
        if (s > bestSim) { bestSim = s; bestC = clusters[c]; }
      }
      if (bestC) {
        bestC.count++;
        bestC.cells += org.size;
      } else {
        clusters.push({ centroid: org.gVec, count: 1, cells: org.size });
      }
    }
    const valid = clusters.filter((c) => c.count >= 2);
    let totalCells = 0;
    for (let i = 0; i < valid.length; i++) totalCells += valid[i].cells;
    let shannon = 0;
    if (totalCells > 0) {
      for (let i = 0; i < valid.length; i++) {
        const p = valid[i].cells / totalCells;
        if (p > 0) shannon -= p * Math.log(p);
      }
    }
    return { speciesCount: valid.length, shannon };
  }

  _clusterSpecies(orgs) {
    if (!orgs || orgs.length === 0) {
      this._prevSpecies = [];
      return { count: 0, shannon: 0, list: [] };
    }
    const sorted = [...orgs].sort((a, b) => b.size - a.size);
    const clusters = [];
    const cosSim = (a, b) => {
      let s = 0;
      for (let m = 0; m < 16; m++) s += a[m] * b[m];
      return s;
    };

    for (let i = 0; i < sorted.length; i++) {
      const org = sorted[i];
      let bestC = null;
      let bestSim = 0.84; // physical recognition/speciation boundary in 16D Q+K space
      for (let c = 0; c < clusters.length; c++) {
        const sim = cosSim(org.gVec, clusters[c].centroid);
        if (sim > bestSim) {
          bestSim = sim;
          bestC = clusters[c];
        }
      }
      if (bestC) {
        const w0 = bestC.cellCount;
        const w1 = org.size;
        const inv = 1 / (w0 + w1);
        let norm = 0;
        for (let m = 0; m < 16; m++) {
          bestC.centroid[m] = (bestC.centroid[m] * w0 + org.gVec[m] * w1) * inv;
          norm += bestC.centroid[m] * bestC.centroid[m];
        }
        norm = Math.sqrt(norm) || 1;
        for (let m = 0; m < 16; m++) bestC.centroid[m] /= norm;
        bestC.orgs.push(org);
        bestC.cellCount += w1;
      } else {
        clusters.push({
          centroid: new Float32Array(org.gVec),
          orgs: [org],
          cellCount: org.size,
        });
      }
    }

    // Only count true populations (at least 2 distinct organisms) as a species
    const validClusters = clusters.filter((cl) => cl.orgs.length >= 2);
    validClusters.sort((a, b) => b.cellCount - a.cellCount);
    const usedPrev = new Set();
    const list = [];
    let totalCells = 0;
    for (let i = 0; i < validClusters.length; i++) totalCells += validClusters[i].cellCount;

    for (let i = 0; i < validClusters.length; i++) {
      const cl = validClusters[i];
      let bestId = 0;
      let bestSim = 0.84;
      for (let p = 0; p < this._prevSpecies.length; p++) {
        const prev = this._prevSpecies[p];
        if (usedPrev.has(prev.id)) continue;
        const sim = cosSim(cl.centroid, prev.centroid);
        if (sim > bestSim) {
          bestSim = sim;
          bestId = prev.id;
        }
      }
      let spId;
      if (bestId > 0) {
        spId = bestId;
        usedPrev.add(bestId);
      } else {
        spId = this._nextSpeciesId++;
      }

      let sumDiff = 0, sumSpd = 0, sumDeg = 0, sumC = 0, sumGerm = 0;
      const members = [];
      for (let j = 0; j < cl.orgs.length; j++) {
        const o = cl.orgs[j];
        sumDiff += o.diffIdx * o.size;
        sumSpd += o.avgSpeed * o.size;
        sumDeg += o.avgDeg * o.size;
        sumC += o.complexity * o.size;
        sumGerm += o.germFrac * o.size;
        for (let k = 0; k < o.members.length; k++) members.push(o.members[k]);
      }
      const invC = 1 / Math.max(1, cl.cellCount);
      const avgDiff = sumDiff * invC;
      const avgSpeed = sumSpd * invC;
      const avgDeg = sumDeg * invC;
      const avgC = sumC * invC;
      const germFrac = sumGerm * invC;

      let form = 'Cluster';
      if (avgDiff >= 0.16) form = 'Tissue';
      else if (avgDeg < 2.15) form = 'Chain';
      else if (avgC >= 1.2) form = 'Branch';
      const tag = avgSpeed >= 0.015 ? `${form}·Swim` : form;

      const rep = cl.orgs[0];
      list.push({
        id: spId,
        orgCount: cl.orgs.length,
        cellCount: cl.cellCount,
        avgDiff,
        avgSpeed,
        avgDeg,
        germFrac,
        tag,
        centroid: cl.centroid,
        pos: rep.pos,
        color: rep.color,
        members,
      });
    }

    let shannon = 0;
    if (totalCells > 0) {
      for (let i = 0; i < list.length; i++) {
        const p = list[i].cellCount / totalCells;
        if (p > 0) shannon -= p * Math.log(p);
      }
    }
    this._prevSpecies = list.map((s) => ({ id: s.id, centroid: s.centroid }));
    return { count: list.length, shannon, list };
  }

  syncHighlight() {
    if (!this.device || !this.highlightBuf) return 0;
    this._highlightCpu.fill(0);
    let shownCount = this._allOrgs.length;
    if (this.isolateMembers && this.isolateMembers.length > 0) {
      shownCount = 1;
      for (let i = 0; i < this.isolateMembers.length; i++) {
        this._highlightCpu[this.isolateMembers[i]] = 1;
      }
    } else if (this.isolateSpeciesId > 0) {
      const sp = this.speciesStats.list.find((s) => s.id === this.isolateSpeciesId);
      if (sp) {
        shownCount = sp.orgCount;
        for (let i = 0; i < sp.members.length; i++) {
          this._highlightCpu[sp.members[i]] = 1;
        }
      } else {
        this.isolateSpeciesId = 0;
      }
    } else if (this.isolateCutoff > 0.001 && this._allOrgs.length > 0) {
      const sorted = [...this._allOrgs];
      if (this.isolateMode === 'largest') {
        sorted.sort((a, b) => b.size - a.size || b.ageSec - a.ageSec);
      } else if (this.isolateMode === 'oldest') {
        sorted.sort((a, b) => b.ageSec - a.ageSec || b.size - a.size);
      } else {
        sorted.sort((a, b) => b.complexity - a.complexity || b.size - a.size);
      }
      const n = sorted.length;
      const keep = this.isolateCutoff >= 0.995
        ? 1
        : Math.max(1, Math.round(1 + (n - 1) * Math.pow(1 - this.isolateCutoff, 2.0)));
      shownCount = keep;
      for (let k = 0; k < keep; k++) {
        const members = sorted[k].members;
        if (!members) continue;
        for (let i = 0; i < members.length; i++) {
          this._highlightCpu[members[i]] = 1;
        }
      }
    }
    this.device.queue.writeBuffer(this.highlightBuf, 0, this._highlightCpu);
    this._trailDirty = true;
    return shownCount;
  }

  screenToWorld(clientX, clientY) {
    const rect = this.canvas.getBoundingClientRect();
    const ndcX = ((clientX - rect.left) / rect.width) * 2 - 1;
    const ndcY = 1 - ((clientY - rect.top) / rect.height) * 2;
    const aspect = this.canvas.width / Math.max(1, this.canvas.height);
    const wx = this.center[0] + (ndcX * aspect) / (2 * this.zoom);
    const wy = this.center[1] - ndcY / (2 * this.zoom);
    return [wx, wy];
  }

  async measurePhysicsInvariants() {
    if (!this.device) throw new Error('WebGPU device not initialized');
    const aN = this.tileMode === 1 ? MAX_PARTICLES : this.activeN;
    const aGrid = this.tileMode === 1 ? GRID_SIZE : this.activeGrid;
    const pBytes = aN * PARTICLE_BYTES;
    const fBytes = GRID_SIZE * GRID_SIZE * 16;
    if (!this._snapPReadBuf || this._snapPReadBuf.size < pBytes) {
      if (this._snapPReadBuf) this._snapPReadBuf.destroy();
      this._snapPReadBuf = this.device.createBuffer({ size: pBytes, usage: GPUBufferUsage.COPY_DST | GPUBufferUsage.MAP_READ });
    }
    if (!this._snapFReadBuf) {
      this._snapFReadBuf = this.device.createBuffer({ size: fBytes, usage: GPUBufferUsage.COPY_DST | GPUBufferUsage.MAP_READ });
    }
    const enc = this.device.createCommandEncoder();
    enc.copyBufferToBuffer(this.particleBufs[this._ping], 0, this._snapPReadBuf, 0, pBytes);
    enc.copyBufferToBuffer(this.fieldBuf, 0, this._snapFReadBuf, 0, fBytes);
    this.device.queue.submit([enc.finish()]);
    await Promise.all([
      this._snapPReadBuf.mapAsync(GPUMapMode.READ),
      this._snapFReadBuf.mapAsync(GPUMapMode.READ),
    ]);
    const pRaw = this._snapPReadBuf.getMappedRange(0, pBytes);
    const fRaw = this._snapFReadBuf.getMappedRange(0, fBytes);
    const pf = new Float32Array(pRaw);
    const pi = new Int32Array(pRaw);
    const pu = new Uint32Array(pRaw);
    const fi = new Int32Array(fRaw);

    const stride = PARTICLE_BYTES / 4; // 168
    let particleEnergy = 0;
    let directedBonds = 0;
    let alive = 0;
    let px = 0, py = 0;
    let maxSpeed = 0;
    let speedSum = 0;
    for (let i = 0; i < aN; i++) {
      const o = i * stride;
      const vx = pf[o + 2];
      const vy = pf[o + 3];
      const spd = Math.hypot(vx, vy);
      if (spd > maxSpeed) maxSpeed = spd;
      speedSum += spd;
      px += vx;
      py += vy;
      particleEnergy += pf[o + 192];
      if (pu[o + 193] === 1) alive++;
      for (let b = 0; b < 4; b++) {
        if (pi[o + 188 + b] >= 0) directedBonds++;
      }
    }
    const bonds = directedBonds / 2;
    const bondEnergy = directedBonds * BOND_ENERGY;

    let fieldEnergy = 0;
    let chemEnergy = 0;
    let fx = 0, fy = 0;
    for (let y = 0; y < aGrid; y++) {
      for (let x = 0; x < aGrid; x++) {
        const base = (y * GRID_SIZE + x) * 4;
        fieldEnergy += fi[base] / E_SCALE;
        chemEnergy += Math.abs(fi[base + 1]) / E_SCALE * 0.25;
        // m_p / m_f = 0.16 => m_f = 6.25 * m_p
        fx += (fi[base + 2] / E_SCALE) / 0.16;
        fy += (fi[base + 3] / E_SCALE) / 0.16;
      }
    }
    this._safeUnmap(this._snapPReadBuf);
    this._safeUnmap(this._snapFReadBuf);

    return {
      alive,
      bonds,
      particleEnergy,
      bondEnergy,
      fieldEnergy,
      chemEnergy,
      totalFreeEnergy: particleEnergy + bondEnergy + fieldEnergy + chemEnergy,
      particleMomentum: [px, py],
      fluidMomentum: [fx, fy],
      totalMomentum: [px + fx, py + fy],
      meanSpeed: speedSum / aN,
      maxSpeed,
    };
  }

  // ---- Particle Farm Interactive Tools: Tweezers (Grab/Drag) & Specimen Pipette/Stamp ----
  async _readParticlesSnapshot() {
    if (!this.device || this._readingSnap) return null;
    this._readingSnap = true;
    try {
      const aN = this.tileMode === 1 ? MAX_PARTICLES : this.activeN;
      const pBytes = aN * PARTICLE_BYTES;
      if (!this._snapPReadBuf || this._snapPReadBuf.size < pBytes) {
        if (this._snapPReadBuf) this._snapPReadBuf.destroy();
        this._snapPReadBuf = this.device.createBuffer({ size: pBytes, usage: GPUBufferUsage.COPY_DST | GPUBufferUsage.MAP_READ });
      }
      const enc = this.device.createCommandEncoder();
      enc.copyBufferToBuffer(this.particleBufs[this._ping], 0, this._snapPReadBuf, 0, pBytes);
      this.device.queue.submit([enc.finish()]);
      await this._snapPReadBuf.mapAsync(GPUMapMode.READ);
      const copy = this._snapPReadBuf.getMappedRange(0, pBytes).slice(0);
      this._safeUnmap(this._snapPReadBuf);
      return { aN, buf: copy };
    } catch {
      this._safeUnmap(this._snapPReadBuf);
      return null;
    } finally {
      this._readingSnap = false;
    }
  }

  async pickOrganismAt(wx, wy, pickRadius = 0.025) {
    const snap = await this._readParticlesSnapshot();
    if (!snap) return null;
    const { aN, buf } = snap;
    const pf = new Float32Array(buf);
    const pi = new Int32Array(buf);
    const stride = PARTICLE_BYTES / 4; // 168
    const ws = this.worldSize;

    // Find closest active/bonded atom within pickRadius
    let bestIdx = -1;
    let bestD2 = pickRadius * pickRadius;
    for (let i = 0; i < aN; i++) {
      const o = i * stride;
      const e = pf[o + 192];
      const hasB = pi[o + 188] >= 0 || pi[o + 189] >= 0 || pi[o + 190] >= 0 || pi[o + 191] >= 0;
      if (e <= 0.05 && !hasB) continue;
      let dx = pf[o + 0] - wx;
      let dy = pf[o + 1] - wy;
      dx -= Math.round(dx / ws) * ws;
      dy -= Math.round(dy / ws) * ws;
      const d2 = dx * dx + dy * dy;
      if (d2 < bestD2) {
        bestD2 = d2;
        bestIdx = i;
      }
    }
    if (bestIdx < 0) return null;

    // BFS over covalent bonds to collect the entire connected organism
    const visited = new Set([bestIdx]);
    const queue = [bestIdx];
    const members = [];
    while (queue.length > 0 && members.length < 512) {
      const cur = queue.shift();
      members.push(cur);
      const o = cur * stride;
      for (let b = 0; b < 4; b++) {
        const nb = pi[o + 188 + b];
        if (nb >= 0 && nb < aN && !visited.has(nb)) {
          visited.add(nb);
          queue.push(nb);
        }
      }
    }

    // Compute toroidal centroid, relative offsets, bonds, and representative color
    const refO = bestIdx * stride;
    const refX = pf[refO + 0];
    const refY = pf[refO + 1];
    let sumDx = 0, sumDy = 0;
    const rawOffsets = [];
    for (let k = 0; k < members.length; k++) {
      const o = members[k] * stride;
      let dx = pf[o + 0] - refX;
      let dy = pf[o + 1] - refY;
      dx -= Math.round(dx / ws) * ws;
      dy -= Math.round(dy / ws) * ws;
      sumDx += dx;
      sumDy += dy;
      rawOffsets.push([dx, dy]);
    }
    const meanDx = sumDx / members.length;
    const meanDy = sumDy / members.length;
    const cx = ((refX + meanDx) % ws + ws) % ws;
    const cy = ((refY + meanDy) % ws + ws) % ws;

    const idxToLocal = new Map();
    members.forEach((m, k) => idxToLocal.set(m, k));

    let w0x = 0, w0y = 0, w0z = 0, w1x = 0, w1y = 0, w1w = 0;
    const cells = [];
    for (let k = 0; k < members.length; k++) {
      const m = members[k];
      const o = m * stride;
      const genome = new Float32Array(180);
      for (let j = 0; j < 64; j++) {
        genome[j] = pf[o + 12 + j];
        genome[64 + j] = pf[o + 76 + j];
      }
      for (let j = 0; j < 8; j++) genome[128 + j] = pf[o + 140 + j];
      for (let j = 0; j < 40; j++) genome[136 + j] = pf[o + 148 + j];
      genome[176] = pf[o + 194];
      genome[177] = pf[o + 195];
      genome[178] = pf[o + 196];
      genome[179] = pf[o + 197];

      const localBonds = [-1, -1, -1, -1];
      for (let b = 0; b < 4; b++) {
        const nb = pi[o + 188 + b];
        if (idxToLocal.has(nb)) localBonds[b] = idxToLocal.get(nb);
      }

      w0x += pf[o + 76]; w0y += pf[o + 77]; w0z += pf[o + 78];
      w1x += pf[o + 12]; w1y += pf[o + 13]; w1w += pf[o + 15];

      cells.push({
        idx: m,
        dx: rawOffsets[k][0] - meanDx,
        dy: rawOffsets[k][1] - meanDy,
        s0: [pf[o + 4], pf[o + 5], pf[o + 6], pf[o + 7]],
        s1: [pf[o + 8], pf[o + 9], pf[o + 10], pf[o + 11]],
        energy: pf[o + 192],
        bonds: localBonds,
        genome,
      });
    }

    const invN = 1 / members.length;
    const ang = Math.atan2(w0y * invN + w1y * invN * 0.35, w0x * invN + w1x * invN * 0.35);
    const palT = (((ang * 0.15915494 + 0.5 + (w0z + w1w) * invN * 0.14) % 1) + 1) % 1;
    const color = [
      Math.round(Math.max(20, Math.min(255, (0.50 + 0.48 * Math.cos(6.2831853 * (palT + 0.00))) * 255))),
      Math.round(Math.max(20, Math.min(255, (0.50 + 0.45 * Math.cos(6.2831853 * (palT + 0.33))) * 255))),
      Math.round(Math.max(20, Math.min(255, (0.54 + 0.44 * Math.cos(6.2831853 * (palT + 0.67))) * 255))),
    ];

    // Locate all bonds in bondsBuf belonging to this organism using dedicated readback buffers
    // (zero contention with readStats() or analyzeOrganisms()!)
    const bondEntries = [];
    if (!this._pickingBonds) {
      this._pickingBonds = true;
      try {
        const maxCopyBonds = Math.min(aN * 2, MAX_BONDS);
        const bByteLen = maxCopyBonds * 48;
        if (!this._pickStatsReadBuf) {
          this._pickStatsReadBuf = this.device.createBuffer({ size: STATS_BYTES, usage: GPUBufferUsage.COPY_DST | GPUBufferUsage.MAP_READ });
        }
        if (!this._pickBondsReadBuf || this._pickBondsReadBuf.size < bByteLen) {
          if (this._pickBondsReadBuf) this._pickBondsReadBuf.destroy();
          this._pickBondsReadBuf = this.device.createBuffer({ size: bByteLen, usage: GPUBufferUsage.COPY_DST | GPUBufferUsage.MAP_READ });
        }
        const bEnc = this.device.createCommandEncoder();
        bEnc.copyBufferToBuffer(this.statsBuf, 0, this._pickStatsReadBuf, 0, STATS_BYTES);
        bEnc.copyBufferToBuffer(this.bondsBuf, 0, this._pickBondsReadBuf, 0, bByteLen);
        this.device.queue.submit([bEnc.finish()]);
        await Promise.all([
          this._pickStatsReadBuf.mapAsync(GPUMapMode.READ, 0, STATS_BYTES),
          this._pickBondsReadBuf.mapAsync(GPUMapMode.READ, 0, bByteLen),
        ]);
        const stU = new Uint32Array(this._pickStatsReadBuf.getMappedRange(0, STATS_BYTES).slice(0));
        this._safeUnmap(this._pickStatsReadBuf);
        const bCount = Math.min(stU[5], maxCopyBonds);
        const bU32 = new Uint32Array(this._pickBondsReadBuf.getMappedRange(0, bCount * 48).slice(0));
        this._safeUnmap(this._pickBondsReadBuf);
        for (let slot = 0; slot < bCount; slot++) {
          const idxA = bU32[slot * 12 + 8];
          const idxB = bU32[slot * 12 + 9];
          if (idxToLocal.has(idxA) && idxToLocal.has(idxB)) {
            bondEntries.push({ slot, aLocal: idxToLocal.get(idxA), bLocal: idxToLocal.get(idxB) });
          }
        }
      } catch {
        this._safeUnmap(this._pickStatsReadBuf);
        this._safeUnmap(this._pickBondsReadBuf);
      } finally {
        this._pickingBonds = false;
      }
    }

    return { members, anchorIdx: bestIdx, cx, cy, size: members.length, color, cells, bondEntries };
  }

  setOrganismLifted(picked, lifted) {
    if (!picked || !this.device) return;
    const flag = new Float32Array([lifted ? 1.0 : 0.0]);
    const q = this.device.queue;
    for (let k = 0; k < picked.members.length; k++) {
      const byteOff = picked.members[k] * PARTICLE_BYTES + 198 * 4;
      q.writeBuffer(this.particleBufs[0], byteOff, flag);
      q.writeBuffer(this.particleBufs[1], byteOff, flag);
    }
  }

  // Physics-faithful live Tweezers pull: locks the grabbed anchor to the cursor without slipping
  // by taking tiny sub-steps (<= 0.0035 < rBreak) with real GPU physics between them so the body
  // trails, flexes, and sheds wakes through the fluid without ever snapping or slipping!
  pullPickedAnchor(picked, targetX, targetY) {
    if (!picked || !this.device) return;
    const ws = this.worldSize;
    if (!picked._anchorPos) {
      const ac = picked.cells.find((c) => c.idx === picked.anchorIdx);
      picked._anchorPos = ac
        ? [(((picked.cx + ac.dx) % ws) + ws) % ws, (((picked.cy + ac.dy) % ws) + ws) % ws]
        : [targetX, targetY];
    }
    let dx = targetX - picked._anchorPos[0];
    let dy = targetY - picked._anchorPos[1];
    dx -= Math.round(dx / ws) * ws;
    dy -= Math.round(dy / ws) * ws;
    const dist = Math.hypot(dx, dy);
    const maxSub = 0.0035;
    const subSteps = Math.max(1, Math.min(6, Math.ceil(dist / maxSub)));
    const stepX = dx / subSteps;
    const stepY = dy / subSteps;
    const vx = Math.max(-0.18, Math.min(0.18, stepX * 16.0));
    const vy = Math.max(-0.18, Math.min(0.18, stepY * 16.0));
    const byteOff = picked.anchorIdx * PARTICLE_BYTES;
    const q = this.device.queue;
    const posVel = new Float32Array(4);

    for (let s = 0; s < subSteps; s++) {
      const nx = (((picked._anchorPos[0] + stepX) % ws) + ws) % ws;
      const ny = (((picked._anchorPos[1] + stepY) % ws) + ws) % ws;
      picked._anchorPos = [nx, ny];
      posVel[0] = nx;
      posVel[1] = ny;
      posVel[2] = vx;
      posVel[3] = vy;
      q.writeBuffer(this.particleBufs[0], byteOff, posVel);
      q.writeBuffer(this.particleBufs[1], byteOff, posVel);
      if (s < subSteps - 1) {
        this.stepOnly(1);
      }
    }
    picked.cx = picked._anchorPos[0];
    picked.cy = picked._anchorPos[1];
  }

  movePickedOrganism(picked, newCx, newCy) {
    if (!picked || !this.device) return;
    const ws = this.worldSize;
    const posVel = new Float32Array(4);
    const q = this.device.queue;
    const newPositions = new Array(picked.cells.length);
    for (let k = 0; k < picked.cells.length; k++) {
      const c = picked.cells[k];
      const nx = (((newCx + c.dx) % ws) + ws) % ws;
      const ny = (((newCy + c.dy) % ws) + ws) % ws;
      newPositions[k] = [nx, ny];
      posVel[0] = nx;
      posVel[1] = ny;
      posVel[2] = 0;
      posVel[3] = 0;
      const byteOff = c.idx * PARTICLE_BYTES;
      q.writeBuffer(this.particleBufs[0], byteOff, posVel);
      q.writeBuffer(this.particleBufs[1], byteOff, posVel);
    }
    // Move all covalent bond segments in bondsBuf in lockstep so paused dragging moves the whole organism!
    if (picked.bondEntries && picked.bondEntries.length > 0) {
      const bondEnds = new Float32Array(4);
      for (let k = 0; k < picked.bondEntries.length; k++) {
        const be = picked.bondEntries[k];
        const pA = newPositions[be.aLocal];
        const pB = newPositions[be.bLocal];
        bondEnds[0] = pA[0];
        bondEnds[1] = pA[1];
        bondEnds[2] = pB[0];
        bondEnds[3] = pB[1];
        q.writeBuffer(this.bondsBuf, be.slot * 48, bondEnds);
      }
    }
    this._trailDirty = true;
    picked.cx = newCx;
    picked.cy = newCy;
  }

  // Dispense unbonded seed cells carrying the sampled specimen's genome (true ontogeny & self-assembly!)
  async spewGenomeAt(specimen, wx, wy, radius = 0.018, count = 14) {
    if (!specimen || !specimen.cells || specimen.cells.length === 0) return 0;
    const snap = await this._readParticlesSnapshot();
    if (!snap) return 0;
    const { aN, buf } = snap;
    const pf = new Float32Array(buf);
    const pi = new Int32Array(buf);
    const stride = PARTICLE_BYTES / 4;
    const ws = this.worldSize;
    const aGrid = this.activeGrid;

    const isBlocked = (x, y) => {
      if (x < 0.01 || x > ws - 0.01 || y < 0.01 || y > ws - 0.01) return true;
      const gx = Math.max(0, Math.min(aGrid - 1, Math.floor((x / ws) * aGrid)));
      const gy = Math.max(0, Math.min(aGrid - 1, Math.floor((y / ws) * aGrid)));
      return this.envData[(gy * GRID_SIZE + gx) * 4] > 0.5;
    };

    const freeSlots = [];
    for (let i = 0; i < aN && freeSlots.length < count; i++) {
      const o = i * stride;
      if (pf[o + 192] < 0.05 && pi[o + 188] < 0 && pi[o + 189] < 0 && pi[o + 190] < 0 && pi[o + 191] < 0) {
        freeSlots.push(i);
      }
    }
    if (freeSlots.length === 0) return 0;

    const q = this.device.queue;
    const pOne = new ArrayBuffer(PARTICLE_BYTES);
    const of = new Float32Array(pOne);
    const oi = new Int32Array(pOne);
    const ou = new Uint32Array(pOne);

    let spawned = 0;
    for (let k = 0; k < freeSlots.length; k++) {
      let sx = wx, sy = wy;
      let ok = false;
      for (let tries = 0; tries < 8; tries++) {
        const ang = Math.random() * Math.PI * 2;
        const rad = Math.sqrt(Math.random()) * radius;
        sx = wx + Math.cos(ang) * rad;
        sy = wy + Math.sin(ang) * rad;
        if (!isBlocked(sx, sy)) { ok = true; break; }
      }
      if (!ok) continue;

      const srcCell = specimen.cells[Math.floor(Math.random() * specimen.cells.length)];
      of.fill(0);
      of[0] = sx;
      of[1] = sy;
      of[2] = (Math.random() * 2 - 1) * 0.01;
      of[3] = (Math.random() * 2 - 1) * 0.01;
      for (let m = 0; m < 8; m++) of[4 + m] = (Math.random() * 2 - 1) * 0.25;
      for (let m = 0; m < 64; m++) {
        of[12 + m] = srcCell.genome[m];
        of[76 + m] = srcCell.genome[64 + m];
      }
      for (let m = 0; m < 8; m++) of[140 + m] = srcCell.genome[128 + m];
      for (let m = 0; m < 40; m++) of[148 + m] = srcCell.genome[136 + m] ?? 0;
      oi[188] = -1; oi[189] = -1; oi[190] = -1; oi[191] = -1;
      of[192] = 0.65 + Math.random() * 0.40;
      ou[193] = 1;
      of[194] = srcCell.genome[176] ?? 0.012;
      of[195] = srcCell.genome[177] ?? 0.16;
      of[196] = srcCell.genome[178] ?? 0;
      of[197] = srcCell.genome[179] ?? 1.0;

      const byteOff = freeSlots[k] * PARTICLE_BYTES;
      q.writeBuffer(this.particleBufs[0], byteOff, pOne);
      q.writeBuffer(this.particleBufs[1], byteOff, pOne);
      spawned++;
    }
    return spawned;
  }

  async spewRandomAt(wx, wy, radius = 0.018, count = 14) {
    const snap = await this._readParticlesSnapshot();
    if (!snap) return 0;
    const { aN, buf } = snap;
    const pf = new Float32Array(buf);
    const pi = new Int32Array(buf);
    const stride = PARTICLE_BYTES / 4;
    const ws = this.worldSize;
    const aGrid = this.activeGrid;

    const isBlocked = (x, y) => {
      if (x < 0.01 || x > ws - 0.01 || y < 0.01 || y > ws - 0.01) return true;
      const gx = Math.max(0, Math.min(aGrid - 1, Math.floor((x / ws) * aGrid)));
      const gy = Math.max(0, Math.min(aGrid - 1, Math.floor((y / ws) * aGrid)));
      return this.envData[(gy * GRID_SIZE + gx) * 4] > 0.5;
    };

    const freeSlots = [];
    for (let i = 0; i < aN && freeSlots.length < count; i++) {
      const o = i * stride;
      if (pf[o + 192] < 0.05 && pi[o + 188] < 0 && pi[o + 189] < 0 && pi[o + 190] < 0 && pi[o + 191] < 0) {
        freeSlots.push(i);
      }
    }
    if (freeSlots.length === 0) return 0;

    const q = this.device.queue;
    const pOne = new ArrayBuffer(PARTICLE_BYTES);
    const of = new Float32Array(pOne);
    const oi = new Int32Array(pOne);
    const ou = new Uint32Array(pOne);

    let spawned = 0;
    for (let k = 0; k < freeSlots.length; k++) {
      let sx = wx, sy = wy;
      let ok = false;
      for (let tries = 0; tries < 8; tries++) {
        const ang = Math.random() * Math.PI * 2;
        const rad = Math.sqrt(Math.random()) * radius;
        sx = wx + Math.cos(ang) * rad;
        sy = wy + Math.sin(ang) * rad;
        if (!isBlocked(sx, sy)) { ok = true; break; }
      }
      if (!ok) continue;

      of.fill(0);
      of[0] = sx;
      of[1] = sy;
      of[2] = (Math.random() * 2 - 1) * 0.01;
      of[3] = (Math.random() * 2 - 1) * 0.01;
      for (let m = 0; m < 8; m++) of[4 + m] = (Math.random() * 2 - 1) * 0.25;
      for (let m = 0; m < 64; m++) {
        of[12 + m] = (Math.random() * 2 - 1) * 0.55;
        of[76 + m] = (Math.random() * 2 - 1) * 0.55;
      }
      for (let m = 0; m < 8; m++) of[140 + m] = (Math.random() * 2 - 1) * 0.45;
      for (let m = 0; m < 32; m++) of[148 + m] = (Math.random() * 2 - 1) * 0.85;
      for (let m = 0; m < 8; m++) of[180 + m] = (Math.random() * 2 - 1) * 1.0;
      oi[188] = -1; oi[189] = -1; oi[190] = -1; oi[191] = -1;
      of[192] = 0.60 + Math.random() * 0.55;
      ou[193] = 1;
      of[194] = 0.015;
      of[195] = 0.16;
      of[196] = (Math.random() * 2 - 1) * 1.0;
      of[197] = 0.5 + Math.random() * 1.0;

      const byteOff = freeSlots[k] * PARTICLE_BYTES;
      q.writeBuffer(this.particleBufs[0], byteOff, pOne);
      q.writeBuffer(this.particleBufs[1], byteOff, pOne);
      spawned++;
    }
    return spawned;
  }

  // Scalpel tool: extinguishes living cells within cutRadius (back to inert raw matter) AND severs
  // any covalent bonds intersecting the cut segment (x0,y0)->(x1,y1), leaving zero dangling bonds!
  async cutBondsAlong(x0, y0, x1, y1, cutRadius = 0.004) {
    const snap = await this._readParticlesSnapshot();
    if (!snap) return 0;
    const { aN, buf } = snap;
    const pf = new Float32Array(buf);
    const pi = new Int32Array(buf);
    const stride = PARTICLE_BYTES / 4;
    const ws = this.worldSize;

    const wrap = (v) => v - Math.round(v / ws) * ws;
    const sx = wrap(x1 - x0);
    const sy = wrap(y1 - y0);
    const sLen2 = sx * sx + sy * sy;
    const r2Cut = cutRadius * cutRadius;

    const distToSeg2 = (px, py) => {
      const t = sLen2 > 1e-10 ? Math.max(0, Math.min(1, (px * sx + py * sy) / sLen2)) : 0;
      const dx = px - sx * t, dy = py - sy * t;
      return dx * dx + dy * dy;
    };

    const ccw = (ax, ay, bx, by, cx, cy) => (cy - ay) * (bx - ax) > (by - ay) * (cx - ax);
    const segIntersects = (ax, ay, bx, by) => {
      if (sLen2 > 1e-10) {
        if (ccw(0, 0, ax, ay, bx, by) !== ccw(sx, sy, ax, ay, bx, by) &&
            ccw(0, 0, sx, sy, ax, ay) !== ccw(0, 0, sx, sy, bx, by)) {
          return true;
        }
      }
      return distToSeg2(0.5 * (ax + bx), 0.5 * (ay + by)) < r2Cut;
    };

    const deleted = new Set();
    const severedPairs = new Set();
    const touchedBonds = new Map(); // particleIdx -> Int32Array(4)
    const unlinkPair = (i, j) => {
      const a = Math.min(i, j), b = Math.max(i, j);
      severedPairs.add(a * 65536 + b);
      const oi = i * stride;
      let biArr = touchedBonds.get(i);
      if (!biArr) { biArr = new Int32Array([pi[oi + 188], pi[oi + 189], pi[oi + 190], pi[oi + 191]]); touchedBonds.set(i, biArr); }
      for (let k = 0; k < 4; k++) if (biArr[k] === j) biArr[k] = -1;

      const oj = j * stride;
      let bjArr = touchedBonds.get(j);
      if (!bjArr) { bjArr = new Int32Array([pi[oj + 188], pi[oj + 189], pi[oj + 190], pi[oj + 191]]); touchedBonds.set(j, bjArr); }
      for (let k = 0; k < 4; k++) if (bjArr[k] === i) bjArr[k] = -1;
    };

    let cuts = 0;
    const boundX = Math.abs(sx) + cutRadius + 0.025;
    const boundY = Math.abs(sy) + cutRadius + 0.025;

    for (let i = 0; i < aN; i++) {
      const o = i * stride;
      const e = pf[o + 192];
      const b0 = pi[o + 188], b1 = pi[o + 189], b2 = pi[o + 190], b3 = pi[o + 191];
      const hasB = b0 >= 0 || b1 >= 0 || b2 >= 0 || b3 >= 0;
      if (e <= 0.05 && !hasB) continue;

      const ax = wrap(pf[o + 0] - x0);
      const ay = wrap(pf[o + 1] - y0);
      if (Math.abs(ax) > boundX || Math.abs(ay) > boundY) continue;

      // 1. Delete living cells inside the scalpel capsule (return to inert raw matter)
      if (distToSeg2(ax, ay) < r2Cut) {
        deleted.add(i);
        const bs = [b0, b1, b2, b3];
        for (let slot = 0; slot < 4; slot++) {
          const j = bs[slot];
          if (j >= 0 && j < aN) unlinkPair(i, j);
        }
        cuts++;
        continue;
      }

      // 2. Sever any covalent bond crossing the cut segment
      if (hasB) {
        const bs = [b0, b1, b2, b3];
        for (let slot = 0; slot < 4; slot++) {
          const j = bs[slot];
          if (j <= i || j >= aN) continue;
          const jo = j * stride;
          const bx = ax + wrap(pf[jo + 0] - pf[o + 0]);
          const by = ay + wrap(pf[jo + 1] - pf[o + 1]);
          if (segIntersects(ax, ay, bx, by)) {
            unlinkPair(i, j);
            cuts++;
          }
        }
      }
    }

    if (cuts > 0) {
      const q = this.device.queue;
      const zeroState = new Float32Array(8); // s0, s1 = 0
      const deadTail = new ArrayBuffer(24);  // bonds[-1,-1,-1,-1], energy=0, alive=0
      const dI = new Int32Array(deadTail);
      const dF = new Float32Array(deadTail);
      const dU = new Uint32Array(deadTail);
      dI[0] = -1; dI[1] = -1; dI[2] = -1; dI[3] = -1;
      dF[4] = 0.0;
      dU[5] = 0;

      for (const idx of deleted) {
        const base = idx * PARTICLE_BYTES;
        q.writeBuffer(this.particleBufs[0], base + 4 * 4, zeroState);
        q.writeBuffer(this.particleBufs[1], base + 4 * 4, zeroState);
        q.writeBuffer(this.particleBufs[0], base + 188 * 4, deadTail);
        q.writeBuffer(this.particleBufs[1], base + 188 * 4, deadTail);
      }
      for (const [idx, bArr] of touchedBonds.entries()) {
        if (deleted.has(idx)) continue;
        const byteOff = idx * PARTICLE_BYTES + 188 * 4;
        q.writeBuffer(this.particleBufs[0], byteOff, bArr);
        q.writeBuffer(this.particleBufs[1], byteOff, bArr);
      }
      if (this.paused && !this._pickingBonds) {
        this._pickingBonds = true;
        try {
          const maxCopyBonds = Math.min(aN * 2, MAX_BONDS);
          const bByteLen = maxCopyBonds * 48;
          if (!this._pickStatsReadBuf) {
            this._pickStatsReadBuf = this.device.createBuffer({ size: STATS_BYTES, usage: GPUBufferUsage.COPY_DST | GPUBufferUsage.MAP_READ });
          }
          if (!this._pickBondsReadBuf || this._pickBondsReadBuf.size < bByteLen) {
            if (this._pickBondsReadBuf) this._pickBondsReadBuf.destroy();
            this._pickBondsReadBuf = this.device.createBuffer({ size: bByteLen, usage: GPUBufferUsage.COPY_DST | GPUBufferUsage.MAP_READ });
          }
          const bEnc = this.device.createCommandEncoder();
          bEnc.copyBufferToBuffer(this.statsBuf, 0, this._pickStatsReadBuf, 0, STATS_BYTES);
          bEnc.copyBufferToBuffer(this.bondsBuf, 0, this._pickBondsReadBuf, 0, bByteLen);
          q.submit([bEnc.finish()]);
          await Promise.all([
            this._pickStatsReadBuf.mapAsync(GPUMapMode.READ, 0, STATS_BYTES),
            this._pickBondsReadBuf.mapAsync(GPUMapMode.READ, 0, bByteLen),
          ]);
          const stU = new Uint32Array(this._pickStatsReadBuf.getMappedRange(0, STATS_BYTES).slice(0));
          this._safeUnmap(this._pickStatsReadBuf);
          const bCount = Math.min(stU[5], maxCopyBonds);
          const bU32 = new Uint32Array(this._pickBondsReadBuf.getMappedRange(0, bCount * 48).slice(0));
          this._safeUnmap(this._pickBondsReadBuf);
          const hideBond = new Float32Array(8); // posA=posB=0, color=0, strength=0
          for (let slot = 0; slot < bCount; slot++) {
            const idxA = bU32[slot * 12 + 8];
            const idxB = bU32[slot * 12 + 9];
            const key = Math.min(idxA, idxB) * 65536 + Math.max(idxA, idxB);
            if (deleted.has(idxA) || deleted.has(idxB) || severedPairs.has(key)) {
              q.writeBuffer(this.bondsBuf, slot * 48, hideBond);
            }
          }
        } catch {
          this._safeUnmap(this._pickStatsReadBuf);
          this._safeUnmap(this._pickBondsReadBuf);
        } finally {
          this._pickingBonds = false;
        }
        this._trailDirty = true;
      }
    }
    return cuts;
  }

  uploadEnv(envArray) {
    if (!envArray || envArray.length !== this.envData.length) return;
    this.envData.set(envArray);
    if (this.device && this.envBuf) {
      this.device.queue.writeBuffer(this.envBuf, 0, this.envData);
    }
    this._trailDirty = true;
  }

  // Scientific telemetry: Foraging Alignment (mean dot(vel_dir, gradE_dir)), Mean Speed, Left/Right Niche split
  async measureTelemetry() {
    if (!this.device || this._readingSnap) return null;
    this._readingSnap = true;
    const aN = this.activeN;
    const pBytes = aN * PARTICLE_BYTES;
    const fBytes = GRID_SIZE * GRID_SIZE * 16;
    try {
      if (!this._snapPReadBuf || this._snapPReadBuf.size < pBytes) {
        if (this._snapPReadBuf) this._snapPReadBuf.destroy();
        this._snapPReadBuf = this.device.createBuffer({ size: pBytes, usage: GPUBufferUsage.COPY_DST | GPUBufferUsage.MAP_READ });
      }
      if (!this._snapFReadBuf) {
        this._snapFReadBuf = this.device.createBuffer({ size: fBytes, usage: GPUBufferUsage.COPY_DST | GPUBufferUsage.MAP_READ });
      }
      const enc = this.device.createCommandEncoder();
      enc.copyBufferToBuffer(this.particleBufs[this._ping], 0, this._snapPReadBuf, 0, pBytes);
      enc.copyBufferToBuffer(this.fieldBuf, 0, this._snapFReadBuf, 0, fBytes);
      this.device.queue.submit([enc.finish()]);
      await Promise.all([
        this._snapPReadBuf.mapAsync(GPUMapMode.READ, 0, pBytes),
        this._snapFReadBuf.mapAsync(GPUMapMode.READ, 0, fBytes),
      ]);
      const pRaw = this._snapPReadBuf.getMappedRange(0, pBytes);
      const pf = new Float32Array(pRaw);
      const pi = new Int32Array(pRaw);
      const fi = new Int32Array(this._snapFReadBuf.getMappedRange(0, fBytes));

      const stride = PARTICLE_BYTES / 4;
      const ws = this.worldSize;
      const aGrid = this.activeGrid;
      const midX = ws * 0.5;
      let alive = 0, bonds = 0, leftAlive = 0, rightAlive = 0;
      let speedSum = 0, alignSum = 0, alignCount = 0;
      let sumX = 0, sumY = 0;

      for (let i = 0; i < aN; i++) {
        const o = i * stride;
        if (pf[o + 192] <= 0.05) continue;
        alive++;
        for (let b = 0; b < 4; b++) if (pi[o + 188 + b] >= 0) bonds++;
        const px = pf[o + 0], py = pf[o + 1];
        sumX += px;
        sumY += py;
        if (px < midX) leftAlive++; else rightAlive++;
        const vx = pf[o + 2], vy = pf[o + 3];
        const spd = Math.hypot(vx, vy);
        speedSum += spd;

        if (spd > 0.004) {
          const gx = Math.max(1, Math.min(aGrid - 2, Math.floor((px / ws) * aGrid)));
          const gy = Math.max(1, Math.min(aGrid - 2, Math.floor((py / ws) * aGrid)));
          const gEx = fi[(gy * GRID_SIZE + (gx + 1)) * 4] - fi[(gy * GRID_SIZE + (gx - 1)) * 4];
          const gEy = fi[((gy + 1) * GRID_SIZE + gx) * 4] - fi[((gy - 1) * GRID_SIZE + gx) * 4];
          const gMag = Math.hypot(gEx, gEy);
          if (gMag > 20) {
            alignSum += (vx * gEx + vy * gEy) / (spd * gMag);
            alignCount++;
          }
        }
      }

      this._safeUnmap(this._snapPReadBuf);
      this._safeUnmap(this._snapFReadBuf);
      return {
        alive,
        bonds: bonds >> 1,
        leftAlive,
        rightAlive,
        comX: alive > 0 ? sumX / alive : midX,
        comY: alive > 0 ? sumY / alive : midX,
        meanSpeed: alive > 0 ? speedSum / alive : 0,
        foragingAlign: alignCount > 0 ? alignSum / alignCount : 0,
      };
    } catch {
      this._safeUnmap(this._snapPReadBuf);
      this._safeUnmap(this._snapFReadBuf);
      return null;
    } finally {
      this._readingSnap = false;
    }
  }

  async exportSnapshot() {
    if (!this.device) throw new Error('WebGPU device not initialized');
    const aN = this.tileMode === 1 ? MAX_PARTICLES : this.activeN;
    const pBytes = aN * PARTICLE_BYTES;
    const fBytes = GRID_SIZE * GRID_SIZE * 16;
    if (!this._snapPReadBuf || this._snapPReadBuf.size < pBytes) {
      if (this._snapPReadBuf) this._snapPReadBuf.destroy();
      this._snapPReadBuf = this.device.createBuffer({ size: pBytes, usage: GPUBufferUsage.COPY_DST | GPUBufferUsage.MAP_READ });
    }
    if (!this._snapFReadBuf) {
      this._snapFReadBuf = this.device.createBuffer({ size: fBytes, usage: GPUBufferUsage.COPY_DST | GPUBufferUsage.MAP_READ });
    }
    const enc = this.device.createCommandEncoder();
    enc.copyBufferToBuffer(this.particleBufs[this._ping], 0, this._snapPReadBuf, 0, pBytes);
    enc.copyBufferToBuffer(this.fieldBuf, 0, this._snapFReadBuf, 0, fBytes);
    this.device.queue.submit([enc.finish()]);
    await Promise.all([
      this._snapPReadBuf.mapAsync(GPUMapMode.READ),
      this._snapFReadBuf.mapAsync(GPUMapMode.READ),
    ]);
    const pData = new Uint8Array(this._snapPReadBuf.getMappedRange(0, pBytes).slice(0));
    const fData = new Uint8Array(this._snapFReadBuf.getMappedRange(0, fBytes).slice(0));
    this._safeUnmap(this._snapPReadBuf);
    this._safeUnmap(this._snapFReadBuf);

    const meta = {
      version: 12,
      worldSize: this.worldSize,
      tileMode: this.tileMode,
      sunAbundance: this.config.sunAbundance,
      dayNight: this.config.dayNight,
      spawnRate: this.config.spawnRate,
      frame: this.frame,
      simTime: this.simTime,
      activeN: aN,
      particleBytes: PARTICLE_BYTES,
      fieldBytes: fBytes,
      savedAt: new Date().toISOString(),
    };
    const metaRaw = new TextEncoder().encode(JSON.stringify(meta));
    const metaPad = (metaRaw.length + 3) & ~3;
    const out = new Uint8Array(8 + metaPad + pBytes + fBytes);
    const dv = new DataView(out.buffer);
    dv.setUint32(0, 0x4E4D3131, true); // 'NM11'
    dv.setUint32(4, metaPad, true);
    out.set(metaRaw, 8);
    out.set(pData, 8 + metaPad);
    out.set(fData, 8 + metaPad + pBytes);
    return { bytes: out, meta };
  }

  importSnapshot(arrayBuffer) {
    const dv = new DataView(arrayBuffer);
    if (dv.byteLength < 16 || dv.getUint32(0, true) !== 0x4E4D3131) {
      throw new Error('Invalid Neural Matter v11 snapshot file');
    }
    const metaPad = dv.getUint32(4, true);
    const metaStr = new TextDecoder().decode(new Uint8Array(arrayBuffer, 8, metaPad)).replace(/\0+$/, '');
    const meta = JSON.parse(metaStr);
    if (meta.particleBytes !== PARTICLE_BYTES) {
      throw new Error(`Snapshot particle stride mismatch (${meta.particleBytes} vs ${PARTICLE_BYTES})`);
    }
    this._epoch++;
    this.tileMode = meta.tileMode ?? 0;
    this.setWorldSize(meta.worldSize ?? 1.0);
    this.config.sunAbundance = meta.sunAbundance ?? this.config.sunAbundance;
    this.config.dayNight = meta.dayNight ?? 0;
    this.config.spawnRate = meta.spawnRate ?? 0;
    this.frame = meta.frame ?? 0;
    this.simTime = meta.simTime ?? 0;
    this._ping = 0;

    const aN = meta.activeN ?? (this.tileMode === 1 ? MAX_PARTICLES : this.activeN);
    const pBytes = aN * PARTICLE_BYTES;
    const fBytes = meta.fieldBytes ?? (GRID_SIZE * GRID_SIZE * 16);
    const pSlice = new Uint8Array(arrayBuffer, 8 + metaPad, pBytes);
    const fSlice = new Uint8Array(arrayBuffer, 8 + metaPad + pBytes, fBytes);
    this.device.queue.writeBuffer(this.particleBufs[0], 0, pSlice);
    this.device.queue.writeBuffer(this.fieldBuf, 0, fSlice);
    this.device.queue.writeBuffer(this.statsBuf, 0, new Uint32Array(STATS_BYTES / 4));

    this._prevOrgOfParticle.fill(0);
    this._orgBirthMs.clear();
    this._orgLastPos.clear();
    this._orgSmoothC.clear();
    this._allOrgs = [];
    this.isolateMembers = null;
    this.isolateSpeciesId = 0;
    this._trailDirty = true;

    // Run 1 physics step so bondsBuf & statsBuf are immediately populated for the first render frame
    this.stepOnly(1);
    return meta;
  }
}
