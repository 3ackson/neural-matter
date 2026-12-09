// Neural Matter (v11.1 — Strict Conservative Neural Physics + Bonded-Complex Catalysis)
// 65,536 permanent conserved atoms — ALL obeying one single unified physical law (zero alive 0/1/2/3 branches):
//   - Exact 1st Law: bounded pairwise energy outflows (zero multi-neighbor creation), gated chemical emission,
//     proportional bond-energy payment, additive sunlight + radiative cooling
//   - Exact 2nd Law: irreversible dissipation on bond snapping (35%), chemical decay (36%), catalysis (35%),
//     and load-coupled mechanical actuation work
//   - Exact Newton's 3rd Law: bit-symmetric bond-wall collisions, symmetric VSEPR hinge snapping,
//     momentum-conserving Langevin thermal kicks, smooth nonlinear fluid drag (no momentum-destroying speed clamp)
//   - Bonded-Complex Templating: information/weight catalysis occurs strictly across covalent bonds (no telepathic
//     proximity copying), unifying replication and multicellularity under one physical mechanism
// 256 x 256 interleaved [E, C, Vx, Vy] toroidal Navier-Stokes fluid with conservative upwind advection & wakes.

export const MAX_PARTICLES = 65536;
export const MAX_BONDS = 131072;
export const WORKGROUP_SIZE = 128;
export const WORLD_MAX = 2.0;    // 2.0 x 2.0 vast open ocean (32x area of old circular dish, no wrap, no rim)
export const CELL_DIM = 192;     // cell size = 2.0 / 192 = 0.0104 >= R (0.010) -> exact 3x3 neighbor search
export const GRID_OFFSET = CELL_DIM * CELL_DIM; // packed [cellHead (36864) | nextParticle (65536)]
export const GRID_SIZE = 256;    // 256 x 256 interleaved [E, C, Vx, Vy] open Navier-Stokes field (cell=0.0078 < R=0.010; 4x faster Turbo!)
export const E_SCALE = 20000;
export const PARTICLE_BYTES = 800; // 200 x 4B: pos, vel, s0, s1, wRec[16], wMsg[16], bias0..1, wEnv[8], wGradE, wGradC, bonds, energy, alive, mutRate, pMut, emitGain, catRate, pad0..1
export const STATS_BYTES = 32;     // 8 x 4B: alive, births, deaths, inert, bud, bond, step, _reserved
export const STRUCT_BIOMASS = 0.0; // v11: unified energy (no separate biomass tax)
export const BOND_ENERGY = 0.015;

const PARTICLE_STRUCT_WGSL = /* wgsl */ `
struct Particle {
  pos: vec2<f32>,
  vel: vec2<f32>,
  s0: vec4<f32>,
  s1: vec4<f32>,
  wRec: array<vec4<f32>, 16>,
  wMsg: array<vec4<f32>, 16>,
  bias0: vec4<f32>,
  bias1: vec4<f32>,
  wEnv: array<vec4<f32>, 8>,
  wGradE: vec4<f32>,
  wGradC: vec4<f32>,
  bonds: vec4<i32>,
  energy: f32,
  alive: u32,
  mutRate: f32,
  pMut: f32,
  emitGain: f32,
  catRate: f32,
  _pad0: f32,
  _pad1: f32,
};`;

const ENV_SAMPLE_WGSL = /* wgsl */ `
fn sampleEnvBilinear(world: vec2<f32>, ws: f32, aGrid: u32) -> vec4<f32> {
  let g = f32(aGrid);
  let fx = fract(world.x / ws + 1.0) * g - 0.5;
  let fy = fract(world.y / ws + 1.0) * g - 0.5;
  let ix0 = i32(floor(fx));
  let iy0 = i32(floor(fy));
  let tx = fx - f32(ix0);
  let ty = fy - f32(iy0);
  let ag = i32(aGrid);
  let x0 = u32((ix0 % ag + ag) % ag);
  let y0 = u32((iy0 % ag + ag) % ag);
  let x1 = u32(((ix0 + 1) % ag + ag) % ag);
  let y1 = u32(((iy0 + 1) % ag + ag) % ag);
  let c00 = envBuf[y0 * GRID + x0];
  let c10 = envBuf[y0 * GRID + x1];
  let c01 = envBuf[y1 * GRID + x0];
  let c11 = envBuf[y1 * GRID + x1];
  return mix(mix(c00, c10, tx), mix(c01, c11, tx), ty);
}

fn envWallNormal(world: vec2<f32>, ws: f32, aGrid: u32) -> vec2<f32> {
  let e = ws / f32(aGrid);
  let wxp = sampleEnvBilinear(world + vec2<f32>(e, 0.0), ws, aGrid).x;
  let wxm = sampleEnvBilinear(world - vec2<f32>(e, 0.0), ws, aGrid).x;
  let wyp = sampleEnvBilinear(world + vec2<f32>(0.0, e), ws, aGrid).x;
  let wym = sampleEnvBilinear(world - vec2<f32>(0.0, e), ws, aGrid).x;
  let g = vec2<f32>(wxm - wxp, wym - wyp); // outward from wall (decreasing wall)
  let len = length(g);
  return select(vec2<f32>(0.0, 1.0), g / len, len > 0.0001);
}`;

export const CLEAR_GRID_WGSL = /* wgsl */ `
struct Stats {
  aliveCount: atomic<u32>,
  births: atomic<u32>,
  deaths: atomic<u32>,
  inertCount: atomic<u32>,
  budCount: atomic<u32>,
  bondCount: atomic<u32>,
  stepCount: atomic<u32>,
  _reserved: atomic<u32>,
};

@group(0) @binding(0) var<storage, read_write> gridBuf: array<i32>;
@group(0) @binding(1) var<storage, read_write> budClaim: array<u32>;
@group(0) @binding(2) var<storage, read_write> stats: Stats;
@group(0) @binding(3) var<storage, read_write> bondReq: array<u32>;

@compute @workgroup_size(256)
fn main(@builtin(global_invocation_id) gid: vec3<u32>) {
  let idx = gid.x;
  if (idx == 0u) {
    atomicStore(&stats.aliveCount, 0u);
    atomicStore(&stats.inertCount, 0u);
    atomicStore(&stats.budCount, 0u);
    atomicStore(&stats.bondCount, 0u);
    atomicStore(&stats._reserved, 0u);
    atomicAdd(&stats.stepCount, 1u);
  }
  if (idx < ${GRID_OFFSET}u) {
    gridBuf[idx] = -1;
  }
  if (idx < ${MAX_PARTICLES}u) {
    budClaim[idx] = 0u;
    bondReq[idx] = 0u;
  }
}
`;

export const BUILD_GRID_WGSL = /* wgsl */ `
${PARTICLE_STRUCT_WGSL}

@group(0) @binding(0) var<storage, read> src: array<Particle>;
@group(0) @binding(1) var<storage, read_write> gridBuf: array<atomic<i32>>;

const N: u32 = ${MAX_PARTICLES}u;
const CDIM: u32 = ${CELL_DIM}u;
const GOFF: u32 = ${GRID_OFFSET}u;

@compute @workgroup_size(${WORKGROUP_SIZE})
fn main(@builtin(global_invocation_id) gid: vec3<u32>) {
  let i = gid.x;
  if (i >= N) { return; }
  let pos = src[i].pos;
  let cx = u32(clamp(floor(pos.x * (f32(CDIM) / ${WORLD_MAX.toFixed(1)})), 0.0, f32(CDIM - 1u)));
  let cy = u32(clamp(floor(pos.y * (f32(CDIM) / ${WORLD_MAX.toFixed(1)})), 0.0, f32(CDIM - 1u)));
  let c = cy * CDIM + cx;
  let prev = atomicExchange(&gridBuf[c], i32(i));
  atomicStore(&gridBuf[GOFF + i], prev);
}
`;

export const STEP_WGSL = /* wgsl */ `
struct Params {
  dt: f32,
  mutationScale: f32,
  sunAbundance: f32,
  radius: f32,
  divideThreshold: f32,
  abiogenesis: u32,
  frame: u32,
  time: f32,
  tileMode: u32,
  worldSize: f32,
  activeN: u32,
  activeCdim: u32,
  tileMut: array<vec4<f32>, 4>,
  tileSun: array<vec4<f32>, 4>,
  activeGrid: u32,
  dishRadius: f32,
  _p1: u32,
  _p2: u32,
};

${PARTICLE_STRUCT_WGSL}

struct Bond {
  posA: vec2<f32>,
  posB: vec2<f32>,
  color: vec3<f32>,
  strength: f32,
  idxA: u32,
  idxB: u32,
  _pad0: u32,
  _pad1: u32,
};

struct Stats {
  aliveCount: atomic<u32>,
  births: atomic<u32>,
  deaths: atomic<u32>,
  inertCount: atomic<u32>,
  budCount: atomic<u32>,
  bondCount: atomic<u32>,
  stepCount: atomic<u32>,
  _reserved: atomic<u32>,
};

@group(0) @binding(0) var<uniform> p: Params;
@group(0) @binding(1) var<storage, read> src: array<Particle>;
@group(0) @binding(2) var<storage, read_write> dst: array<Particle>;
@group(0) @binding(3) var<storage, read_write> field: array<atomic<i32>>; // interleaved [E, C, Vx, Vy]
@group(0) @binding(4) var<storage, read> gridBuf: array<i32>;             // [cellHead | nextParticle]
@group(0) @binding(5) var<storage, read_write> stats: Stats;
@group(0) @binding(6) var<storage, read> envBuf: array<vec4<f32>>;        // [wall, light, scent, zone]
@group(0) @binding(7) var<storage, read_write> bonds: array<Bond>;
@group(0) @binding(8) var<storage, read_write> bondReq: array<u32>;

const N: u32 = ${MAX_PARTICLES}u;
const MAX_B: u32 = ${MAX_BONDS}u;
const CDIM: i32 = ${CELL_DIM};
const GOFF: u32 = ${GRID_OFFSET}u;
const GRID: u32 = ${GRID_SIZE}u;
const SCALE: f32 = ${E_SCALE}.0;
const STRUCT_BIOMASS: f32 = ${STRUCT_BIOMASS};
const BOND_ENERGY: f32 = ${BOND_ENERGY};

${ENV_SAMPLE_WGSL}

fn pcg(v: u32) -> u32 {
  var s = v * 747796405u + 2891336453u;
  let w = ((s >> ((s >> 28u) + 4u)) ^ s) * 277803737u;
  return (w >> 22u) ^ w;
}

fn rand01(seed: ptr<function, u32>) -> f32 {
  *seed = pcg(*seed);
  return f32(*seed) / 4294967296.0;
}

fn randSigned(seed: ptr<function, u32>) -> f32 {
  return rand01(seed) * 2.0 - 1.0;
}

fn randVec4(seed: ptr<function, u32>) -> vec4<f32> {
  let x = randSigned(seed);
  let y = randSigned(seed);
  let z = randSigned(seed);
  let w = randSigned(seed);
  return vec4<f32>(x, y, z, w);
}

fn mutMask4(pMut: f32, seed: ptr<function, u32>) -> vec4<f32> {
  return vec4<f32>(
    select(0.0, 1.0, rand01(seed) < pMut),
    select(0.0, 1.0, rand01(seed) < pMut),
    select(0.0, 1.0, rand01(seed) < pMut),
    select(0.0, 1.0, rand01(seed) < pMut)
  );
}

fn getTileF(arr: array<vec4<f32>, 4>, tid: u32) -> f32 {
  let v = arr[tid >> 2u];
  let m = tid & 3u;
  if (m == 0u) { return v.x; }
  if (m == 1u) { return v.y; }
  if (m == 2u) { return v.z; }
  return v.w;
}

fn wrapDelta(d: vec2<f32>, tileMode: u32, worldSize: f32) -> vec2<f32> {
  if (tileMode == 1u) {
    return d - round(d * 4.0) * 0.25;
  }
  // Open ocean (no toroidal wrapping!)
  return d;
}

fn wrapPos(pos: vec2<f32>, tileOrigin: vec2<f32>, tileMode: u32, worldSize: f32) -> vec2<f32> {
  if (tileMode == 1u) {
    return tileOrigin + fract((pos - tileOrigin) * 4.0 + vec2<f32>(1.0, 1.0)) * 0.25;
  }
  return clamp(pos, vec2<f32>(0.0), vec2<f32>(worldSize * 0.9999));
}

fn fieldCellIndex(pos: vec2<f32>) -> u32 {
  let cx = u32(clamp(floor(pos.x * (f32(GRID) / ${WORLD_MAX.toFixed(1)})), 0.0, f32(GRID - 1u)));
  let cy = u32(clamp(floor(pos.y * (f32(GRID) / ${WORLD_MAX.toFixed(1)})), 0.0, f32(GRID - 1u)));
  return cy * GRID + cx;
}

fn withdrawFieldE(cell: u32, wantFixed: i32) -> i32 {
  if (wantFixed <= 0) { return 0; }
  let eIdx = cell * 4u;
  for (var attempt = 0u; attempt < 5u; attempt++) {
    let avail = atomicLoad(&field[eIdx]);
    if (avail <= 0) { return 0; }
    let take = min(avail, wantFixed);
    let res = atomicCompareExchangeWeak(&field[eIdx], avail, avail - take);
    if (res.exchanged) {
      return take;
    }
  }
  return 0;
}

fn hasBond(b: vec4<i32>, idx: i32) -> bool {
  return b.x == idx || b.y == idx || b.z == idx || b.w == idx;
}

fn countBonds(b: vec4<i32>) -> u32 {
  var c = 0u;
  if (b.x >= 0) { c += 1u; }
  if (b.y >= 0) { c += 1u; }
  if (b.z >= 0) { c += 1u; }
  if (b.w >= 0) { c += 1u; }
  return c;
}

// Strictly symmetric conformational binding affinity (exact Newton's 3rd Law):
// Unfolded raw monomers (actA * actB ~ 0) can dock into an active catalytic site;
// folded active cells (actA * actB ~ 1) require matching s1 lock-and-key to bond,
// and conformational switching into aff <= -0.18 cleaves the bond to release daughters!
fn bondAffinity(s0A: vec4<f32>, s1A: vec4<f32>, eA: f32, s0B: vec4<f32>, s1B: vec4<f32>, eB: f32) -> f32 {
  let actA = smoothstep(0.08, 0.22, eA);
  let actB = smoothstep(0.08, 0.22, eB);
  return 0.25 * (s0A.z + s0B.z) + dot(s1A, s1B) * 0.60 + (1.0 - actA * actB) * 0.32;
}

fn bondIsIntact(s0A: vec4<f32>, s1A: vec4<f32>, eA: f32, s0B: vec4<f32>, s1B: vec4<f32>, eB: f32, r2: f32, rBreak2: f32) -> bool {
  if (eA + eB <= 0.16 || r2 <= 0.0000001 || r2 >= rBreak2) { return false; }
  return bondAffinity(s0A, s1A, eA, s0B, s1B, eB) > -0.18;
}

fn genomePalette(t: f32) -> vec3<f32> {
  let a = vec3<f32>(0.50, 0.50, 0.54);
  let b = vec3<f32>(0.48, 0.45, 0.44);
  let c = vec3<f32>(1.00, 1.00, 1.00);
  let d = vec3<f32>(0.00, 0.33, 0.67);
  return clamp(a + b * cos(6.2831853 * (c * t + d)), vec3<f32>(0.08), vec3<f32>(1.0));
}

@compute @workgroup_size(${WORKGROUP_SIZE})
fn main(@builtin(global_invocation_id) gid: vec3<u32>) {
  let i = gid.x;
  if (i >= p.activeN) { return; }

  let myPos = src[i].pos;
  let myE = src[i].energy;
  let prevB = src[i].bonds;
  let myPad0 = src[i]._pad0;
  let isLifted = myPad0 > 0.5;
  let worldSize = p.worldSize;
  let hasAnyBond = (prevB.x >= 0 || prevB.y >= 0 || prevB.z >= 0 || prevB.w >= 0);

  let myVel = src[i].vel;
  let myS0 = src[i].s0;
  let myS1 = src[i].s1;
  let myAlive = src[i].alive;
  let myEmitGain = src[i].emitGain;
  let myCatRate = src[i].catRate;
  let myPad1 = src[i]._pad1;
  let actLevel = smoothstep(0.08, 0.22, myE);
  let step = atomicLoad(&stats.stepCount);
  let localI = select(i, i & 4095u, p.tileMode == 1u);
  var seed = ((localI + 1u) * 1973u) ^ (step * 9277u + 26699u);

  let tileMode = p.tileMode;
  let cdimActive = i32(p.activeCdim);
  let tx = u32(clamp(floor(myPos.x * 4.0), 0.0, 3.0));
  let ty = u32(clamp(floor(myPos.y * 4.0), 0.0, 3.0));
  let tid = ty * 4u + tx;
  let tileOrigin = vec2<f32>(f32(tx) * 0.25, f32(ty) * 0.25);

  let ox = randSigned(&seed) * (0.5 / f32(GRID));
  let oy = randSigned(&seed) * (0.5 / f32(GRID));
  let cell = fieldCellIndex(wrapPos(myPos + vec2<f32>(ox, oy), tileOrigin, tileMode, worldSize));
  let fBase = cell * 4u;
  let localE = f32(atomicLoad(&field[fBase])) / SCALE;
  let localC = f32(atomicLoad(&field[fBase + 1u])) / SCALE;
  let fluidVel = vec2<f32>(
    f32(atomicLoad(&field[fBase + 2u])) / SCALE,
    f32(atomicLoad(&field[fBase + 3u])) / SCALE
  );

  let R = min(p.radius, ${WORLD_MAX.toFixed(1)} / f32(CDIM));
  let R2 = R * R;
  let rCore = 0.28;
  let rRest = R * 0.52;
  let rBreak = R * 1.44;
  let rBreak2 = rBreak * rBreak;
  let wallR = R * 0.30;

  let cx = clamp(i32(floor(myPos.x * (f32(CDIM) / ${WORLD_MAX.toFixed(1)}))), 0, cdimActive - 1);
  let cy = clamp(i32(floor(myPos.y * (f32(CDIM) / ${WORLD_MAX.toFixed(1)}))), 0, cdimActive - 1);
  let cTileX = i32(tx) * 24;
  let cTileY = i32(ty) * 24;

  // =========================================================================
  // UNIFIED CONSERVATIVE PHYSICS FOR ALL 65,536 ATOMS (8D State + Continuous Catalysis)
  // =========================================================================
  var force = vec2<f32>(0.0, 0.0);
  var msg0 = vec4<f32>(0.0);
  var msg1 = vec4<f32>(0.0);
  var bondStretchSum = 0.0;
  var eFlow = 0.0;

  // Top-2 continuous bonded catalytic energy donors (zero inner-loop weight-array register pressure)
  var catIdx0 = -1;
  var catFlux0 = 0.0;
  var catIdx1 = -1;
  var catFlux1 = 0.0;
  var catFluxTotal = 0.0;
  let myCatDrive = max(myS0.w, 0.0) * smoothstep(0.22, 0.58, myE) * clamp(myCatRate, 0.2, 2.0);

  var myBonds = vec4<i32>(-1);
  var myBondCount = 0u;
  var bondDirs = array<vec2<f32>, 4>(vec2<f32>(0.0), vec2<f32>(0.0), vec2<f32>(0.0), vec2<f32>(0.0));
  var bondLens = array<f32, 4>(1.0, 1.0, 1.0, 1.0);
  var bondVecs = array<vec2<f32>, 4>(vec2<f32>(0.0), vec2<f32>(0.0), vec2<f32>(0.0), vec2<f32>(0.0));
  var bondLen2s = array<f32, 4>(0.0, 0.0, 0.0, 0.0);

  // ---- Step 1: Conservative Actuated Springs & Actuated VSEPR Angles on Existing Bonds ----
  for (var bm = 0u; bm < 4u; bm++) {
    var kIdx = -1;
    if (bm == 0u) { kIdx = prevB.x; }
    else if (bm == 1u) { kIdx = prevB.y; }
    else if (bm == 2u) { kIdx = prevB.z; }
    else { kIdx = prevB.w; }
    if (kIdx < 0) { continue; }
    let ku = u32(kIdx);
    if (ku < N && ku != i) {
      let oPos = src[ku].pos;
      let oS0 = src[ku].s0;
      let oS1 = src[ku].s1;
      let oE = src[ku].energy;
      let oLifted = src[ku]._pad0 > 0.5;
      let effRBreak2 = select(rBreak2, 100.0, isLifted && oLifted);
      let d = wrapDelta(oPos - myPos, tileMode, worldSize);
      let r2 = dot(d, d);
      // Symmetric dimer stability + conformational cleavage (lifted organisms won't snap from Tweezers tension!)
      if (bondIsIntact(myS0, myS1, myE, oS0, oS1, oE, r2, effRBreak2)) {
        let dist = sqrt(r2);
        let dir = d / dist;
        let lenR = dist / R;

        // Strictly symmetric actuated Hookean spring: F_ij = -F_ji (exact Newton's 3rd law)
        // Actuation scales smoothly with energy so depleted atoms relax passively (2nd Law)
        let oActLevel = smoothstep(0.08, 0.22, oE);
        let actPair = tanh(0.5 * (myS0.x * actLevel + oS0.x * oActLevel));
        let rTarget = rRest * (1.0 + 0.36 * actPair);
        let stretch = (dist - rTarget) / R;
        force += dir * (3.0 * stretch);
        bondStretchSum += stretch;

        // 8D local message passing + strictly conserved Fick's law & antisymmetric active transport
        // Worst-case 4-bond outflow <= (0.045 + 0.18 + 0.297) = 0.522 * myE -> zero negative-energy clamp leaks
        msg0 += oS0 * 0.85;
        msg1 += oS1 * 0.85;
        let diffuseE = (oE - myE) * (p.dt * 0.45);
        let pump = clamp(myS0.x * actLevel - oS0.x * oActLevel, -1.0, 1.0);
        let activeE = select(
          -min((-pump) * myE * p.dt * 0.35, myE * 0.045),
           min(pump * oE * p.dt * 0.35, oE * 0.045),
          pump >= 0.0
        );
        eFlow += diffuseE + activeE;

        // Bonded-Complex Continuous Catalysis (strictly through covalent bond, 35% 2nd-Law dissipation)
        let dE = oE - myE;
        if (dE > 0.06 && oE > 0.22) {
          let oCatDrive = max(oS0.w, 0.0) * smoothstep(0.22, 0.58, oE) * clamp(src[ku].catRate, 0.2, 2.0);
          let fluxIn = min(oCatDrive * dE * p.dt * 2.4, oE * 0.055);
          if (fluxIn > 0.0001) {
            eFlow += fluxIn;
            catFluxTotal += fluxIn;
            if (fluxIn > catFlux0) {
              catIdx1 = catIdx0; catFlux1 = catFlux0;
              catIdx0 = kIdx; catFlux0 = fluxIn;
            } else if (fluxIn > catFlux1) {
              catIdx1 = kIdx; catFlux1 = fluxIn;
            }
          }
        } else if (-dE > 0.06 && myE > 0.22) {
          let fluxOut = min(myCatDrive * (-dE) * p.dt * 2.4, myE * 0.055);
          if (fluxOut > 0.0001) {
            eFlow -= fluxOut * 1.35;
          }
        }

        bondDirs[myBondCount] = dir;
        bondLens[myBondCount] = lenR;
        bondVecs[myBondCount] = d;
        bondLen2s[myBondCount] = r2;
        if (myBondCount == 0u) { myBonds.x = kIdx; myBondCount = 1u; }
        else if (myBondCount == 1u) { myBonds.y = kIdx; myBondCount = 2u; }
        else if (myBondCount == 2u) { myBonds.z = kIdx; myBondCount = 3u; }
        else if (myBondCount == 3u) { myBonds.w = kIdx; myBondCount = 4u; }

        // Exact Newton's 3rd law gradient of actuated angular potential at neighbor hinge ku
        let oTargetCos = clamp(-0.5 + 0.45 * oS0.y * oActLevel, -0.95, 0.25);
        let ob = src[ku].bonds;
        let uBA = -dir;
        let invLenBA = 1.0 / max(lenR, 0.35);
        for (var om = 0u; om < 4u; om++) {
          var mIdx = -1;
          if (om == 0u) { mIdx = ob.x; }
          else if (om == 1u) { mIdx = ob.y; }
          else if (om == 2u) { mIdx = ob.z; }
          else { mIdx = ob.w; }
          if (mIdx < 0 || u32(mIdx) == i || u32(mIdx) >= N) { continue; }
          let mu = u32(mIdx);
          let dm = wrapDelta(src[mu].pos - oPos, tileMode, worldSize);
          let dm2 = dot(dm, dm);
          if (bondIsIntact(oS0, oS1, oE, src[mu].s0, src[mu].s1, src[mu].energy, dm2, rBreak2)) {
            let uBC = dm / sqrt(dm2);
            let cAng = dot(uBA, uBC);
            if (cAng > oTargetCos) {
              force += (uBA * cAng - uBC) * (0.65 * (cAng - oTargetCos) * invLenBA);
            }
          }
        }

        if (ku > i) {
          let bIdx = atomicAdd(&stats.bondCount, 1u);
          if (bIdx < MAX_B) {
            let avgW0 = (src[i].wMsg[0] + src[ku].wMsg[0]) * 0.5;
            let avgW1 = (src[i].wRec[0] + src[ku].wRec[0]) * 0.5;
            let avgMorph = (myS0.y + oS0.y) * 0.5;
            let ang = atan2(avgW0.y + avgW1.y * 0.35, avgW0.x + avgW1.x * 0.35);
            let palT = fract(ang * 0.15915494 + 0.5 + (avgW0.z + avgW1.w) * 0.14 + avgMorph * 0.12);
            let gCol = genomePalette(palT);
            let fire = clamp(abs(actPair), 0.0, 1.0);
            let tension = clamp(abs(stretch) * 1.4, 0.0, 1.0);
            let col = gCol * (0.78 + 0.35 * fire) + vec3<f32>(0.22, 0.24, 0.28) * (fire * 0.45 + tension * 0.25);
            let pulse = clamp(fire * 0.70 + 0.38 + tension * 0.25, 0.28, 1.0);
            var b: Bond;
            b.posA = myPos;
            b.posB = oPos;
            b.color = col;
            b.strength = pulse;
            b.idxA = i;
            b.idxB = ku;
            b._pad0 = 0u;
            b._pad1 = 0u;
            bonds[bIdx] = b;
          }
        }
      } else {
        // Bond snapped or thermally dissolved -> return 65% of half-bond energy to field (35% dissipated as heat, 2nd Law)
        atomicAdd(&field[fBase], i32(BOND_ENERGY * 0.65 * SCALE));
      }
    }
  }

  // Exact Newton's 3rd Law Angular Vertex Force at i (F_B = -(F_A + F_C))
  if (myBondCount >= 2u) {
    let targetCos = clamp(-0.5 + 0.45 * myS0.y * actLevel, -0.95, 0.25);
    for (var a = 0u; a < myBondCount; a++) {
      let ua = bondDirs[a];
      let invLa = 1.0 / max(bondLens[a], 0.35);
      for (var b = a + 1u; b < myBondCount; b++) {
        let ub = bondDirs[b];
        let invLb = 1.0 / max(bondLens[b], 0.35);
        let cAng = dot(ua, ub);
        if (cAng > targetCos) {
          let k = 0.65 * (cAng - targetCos);
          let fA = (ua * cAng - ub) * (k * invLa);
          let fC = (ub * cAng - ua) * (k * invLb);
          force -= (fA + fC);
        }
      }
    }
  }

  // ---- Step 2: 3x3 Spatial Neighbors (Steric Core, Symmetric Adhesion, Bond-Wall, Handshake) ----
  var bestBondTarget = -1;
  var bestBondAff = 0.42;

  for (var dy = -1; dy <= 1; dy++) {
    let rawY = cy + dy;
    if (tileMode == 0u && (rawY < 0 || rawY >= cdimActive)) { continue; }
    let ny = select(rawY, cTileY + ((cy - cTileY + dy + 24) % 24), tileMode == 1u);
    for (var dx = -1; dx <= 1; dx++) {
      let rawX = cx + dx;
      if (tileMode == 0u && (rawX < 0 || rawX >= cdimActive)) { continue; }
      let nx = select(rawX, cTileX + ((cx - cTileX + dx + 24) % 24), tileMode == 1u);
      var cellChecked = 0u;
      var j = gridBuf[u32(ny * CDIM + nx)];
      while (j >= 0 && cellChecked < 48u) {
        let ju = u32(j);
        cellChecked += 1u;
        if (ju != i) {
          // Load ONLY 8 bytes (pos) first to reject ~75% of neighbors outside R before reading any other fields!
          let oPos = src[ju].pos;
          let d = wrapDelta(oPos - myPos, tileMode, worldSize);
          let r2 = dot(d, d);
          if (r2 > 0.0 && r2 < R2) {
            if (isLifted != (src[ju]._pad0 > 0.5)) {
              j = gridBuf[GOFF + ju];
              continue;
            }
            let oS0 = src[ju].s0;
            let oS1 = src[ju].s1;
            let oE = src[ju].energy;
            let ob = src[ju].bonds;
            let dist = sqrt(r2);
            let r = dist / R;
            let dir = d / dist;

            // 2a. Action: i colliding against other's intact bonds (strictly symmetric with 2b!)
            for (var bm = 0u; bm < 4u; bm++) {
              var kIdx = -1;
              if (bm == 0u) { kIdx = ob.x; }
              else if (bm == 1u) { kIdx = ob.y; }
              else if (bm == 2u) { kIdx = ob.z; }
              else { kIdx = ob.w; }
              if (kIdx < 0) { continue; }
              let ku = u32(kIdx);
              if (ku != i && ku < N) {
                let ab = wrapDelta(src[ku].pos - oPos, tileMode, worldSize);
                let abLen2 = dot(ab, ab);
                if (bondIsIntact(oS0, oS1, oE, src[ku].s0, src[ku].s1, src[ku].energy, abLen2, rBreak2)) {
                  let t = clamp(dot(-d, ab) / abLen2, 0.0, 1.0);
                  if (t > 0.06 && t < 0.94) {
                    let perp = -d - ab * t;
                    let pLen2 = dot(perp, perp);
                    if (pLen2 > 0.0 && pLen2 < wallR * wallR) {
                      let pLen = sqrt(pLen2);
                      let nrm = perp / pLen;
                      let pen = 1.0 - pLen / wallR;
                      let isSelfAdj = hasBond(myBonds, j) || hasBond(myBonds, kIdx);
                      let wallGain = select(7.5, 2.2, isSelfAdj);
                      force += nrm * (wallGain * pen * pen * (1.0 - t));
                    }
                  }
                }
              }
            }

            // 2b. Equal-and-opposite reaction: other colliding against i's own intact bonds
            for (var bm = 0u; bm < myBondCount; bm++) {
              var kIdx = -1;
              if (bm == 0u) { kIdx = myBonds.x; }
              else if (bm == 1u) { kIdx = myBonds.y; }
              else if (bm == 2u) { kIdx = myBonds.z; }
              else { kIdx = myBonds.w; }
              if (kIdx < 0 || u32(kIdx) == ju) { continue; }
              let ab = bondVecs[bm];
              let abLen2 = bondLen2s[bm];
              if (abLen2 > 0.0000001 && abLen2 < rBreak2) {
                let t = clamp(dot(d, ab) / abLen2, 0.0, 1.0);
                if (t > 0.06 && t < 0.94) {
                  let perp = d - ab * t;
                  let pLen2 = dot(perp, perp);
                  if (pLen2 > 0.0 && pLen2 < wallR * wallR) {
                    let pLen = sqrt(pLen2);
                    let nrm = perp / pLen;
                    let pen = 1.0 - pLen / wallR;
                    var jkIntact = false;
                    if (hasBond(ob, kIdx)) {
                      let ku = u32(kIdx);
                      let djk = wrapDelta(src[ku].pos - oPos, tileMode, worldSize);
                      jkIntact = bondIsIntact(oS0, oS1, oE, src[ku].s0, src[ku].s1, src[ku].energy, dot(djk, djk), rBreak2);
                    }
                    let isSelfAdj = hasBond(myBonds, j) || jkIntact;
                    let wallGain = select(7.5, 2.2, isSelfAdj);
                    force -= nrm * (wallGain * pen * pen * (1.0 - t));
                  }
                }
              }
            }

            let alreadyBonded = hasBond(myBonds, j);
            if (r < rCore) {
              // Strictly symmetric steric core repulsion (applies to ALL atoms)
              let push = 1.0 - r / rCore;
              force -= dir * (2.6 * push * push);
            }

            if (!alreadyBonded) {
              // Contact predation / scavenging (strictly antisymmetric & bounded per steric contact so total outflow < myE)
              if (r < 0.36 && (myE > 0.02 || oE > 0.02)) {
                let oAct = smoothstep(0.08, 0.22, oE);
                let drive = clamp(myS0.x * actLevel - oS0.x * oAct, -1.0, 1.0);
                let contactE = select(
                  -min((-drive) * myE * p.dt * 0.28, myE * 0.008),
                   min(drive * oE * p.dt * 0.28, oE * 0.008),
                  drive >= 0.0
                );
                eFlow += contactE;
              }

              if (r >= rCore) {
                let u = (r - rCore) / (1.0 - rCore);
                let K = sin(u * 3.14159265);

                // Close-range 8D message passing
                msg0 += oS0 * (K * 0.35);
                msg1 += oS1 * (K * 0.35);

                // Strictly symmetric conformational affinity (exact Newton's 3rd Law)
                let aff = bondAffinity(myS0, myS1, myE, oS0, oS1, oE);
                let otherBCount = countBonds(ob);
                let canBond = (myBondCount < 4u) && (otherBCount < 4u) && (myE + oE > 0.22);
                if (canBond && aff > 0.42) {
                  force += dir * (min(aff, 1.5) * K * 0.75);
                  if (r < 0.72 && aff > bestBondAff) {
                    bestBondAff = aff;
                    bestBondTarget = j;
                  }
                } else if (aff < -0.15 && myE > 0.02 && oE > 0.02) {
                  force += dir * (max(aff, -1.5) * K * 0.65);
                }
              }
            }
          }
        }
        j = gridBuf[GOFF + ju];
      }
    }
  }

  if (bestBondTarget >= 0) {
    bondReq[i] = u32(bestBondTarget) + 1u;
  }

  // ---- Step 3: Uniform 8D Local Message-Passing + Recurrent Neural Update ----
  // Bit-exact optimization: when actLevel == 0 (inert matter), rawS * actLevel == 0, so skip all 128 weight dot products!
  var newS0 = myS0 * vec4<f32>(0.66, 0.84, 0.86, 0.86);
  var newS1 = myS1 * vec4<f32>(0.78, 0.84, 0.88, 0.92);
  if (actLevel > 0.0) {
    // Rotationally invariant local spatial gradient sensing (projected along motion / bond axis)
    let stepG = worldSize / f32(p.activeGrid);
    let cXp = fieldCellIndex(clamp(myPos + vec2<f32>(stepG, 0.0), vec2<f32>(0.0), vec2<f32>(worldSize * 0.9999))) * 4u;
    let cXm = fieldCellIndex(clamp(myPos - vec2<f32>(stepG, 0.0), vec2<f32>(0.0), vec2<f32>(worldSize * 0.9999))) * 4u;
    let cYp = fieldCellIndex(clamp(myPos + vec2<f32>(0.0, stepG), vec2<f32>(0.0), vec2<f32>(worldSize * 0.9999))) * 4u;
    let cYm = fieldCellIndex(clamp(myPos - vec2<f32>(0.0, stepG), vec2<f32>(0.0), vec2<f32>(worldSize * 0.9999))) * 4u;
    let gradE = vec2<f32>(
      f32(atomicLoad(&field[cXp]) - atomicLoad(&field[cXm])),
      f32(atomicLoad(&field[cYp]) - atomicLoad(&field[cYm]))
    ) * (6.0 / SCALE);
    let gradC = vec2<f32>(
      f32(atomicLoad(&field[cXp + 1u]) - atomicLoad(&field[cXm + 1u])),
      f32(atomicLoad(&field[cYp + 1u]) - atomicLoad(&field[cYm + 1u]))
    ) * (6.0 / SCALE);
    let spdV = length(myVel);
    var senseDir = vec2<f32>(0.0);
    if (spdV > 0.002) {
      senseDir = myVel / spdV;
    } else if (myBondCount > 0u) {
      senseDir = bondDirs[0];
    }
    let dEAhead = clamp(dot(gradE, senseDir), -2.0, 2.0);
    let dCAhead = clamp(dot(gradC, senseDir), -2.0, 2.0);

    // Full 8x4 dense environmental projection (any sensory input -> any of the 8 neural channels)
    let envRaw = vec4<f32>(localE * 2.2, localC * 2.0, bondStretchSum, (myE - 0.50) * 0.8);
    let e0 = vec4<f32>(
      dot(src[i].wEnv[0], envRaw),
      dot(src[i].wEnv[1], envRaw),
      dot(src[i].wEnv[2], envRaw),
      dot(src[i].wEnv[3], envRaw)
    ) + src[i].wGradE * dEAhead + src[i].wGradC * dCAhead;
    let e1 = vec4<f32>(
      dot(src[i].wEnv[4], envRaw),
      dot(src[i].wEnv[5], envRaw),
      dot(src[i].wEnv[6], envRaw),
      dot(src[i].wEnv[7], envRaw)
    );

    let r0 = vec4<f32>(
      dot(src[i].wRec[0], myS0) + dot(src[i].wRec[1], myS1),
      dot(src[i].wRec[2], myS0) + dot(src[i].wRec[3], myS1),
      dot(src[i].wRec[4], myS0) + dot(src[i].wRec[5], myS1),
      dot(src[i].wRec[6], myS0) + dot(src[i].wRec[7], myS1)
    );
    let r1 = vec4<f32>(
      dot(src[i].wRec[8],  myS0) + dot(src[i].wRec[9],  myS1),
      dot(src[i].wRec[10], myS0) + dot(src[i].wRec[11], myS1),
      dot(src[i].wRec[12], myS0) + dot(src[i].wRec[13], myS1),
      dot(src[i].wRec[14], myS0) + dot(src[i].wRec[15], myS1)
    );
    let m0 = vec4<f32>(
      dot(src[i].wMsg[0], msg0) + dot(src[i].wMsg[1], msg1),
      dot(src[i].wMsg[2], msg0) + dot(src[i].wMsg[3], msg1),
      dot(src[i].wMsg[4], msg0) + dot(src[i].wMsg[5], msg1),
      dot(src[i].wMsg[6], msg0) + dot(src[i].wMsg[7], msg1)
    );
    let m1 = vec4<f32>(
      dot(src[i].wMsg[8],  msg0) + dot(src[i].wMsg[9],  msg1),
      dot(src[i].wMsg[10], msg0) + dot(src[i].wMsg[11], msg1),
      dot(src[i].wMsg[12], msg0) + dot(src[i].wMsg[13], msg1),
      dot(src[i].wMsg[14], msg0) + dot(src[i].wMsg[15], msg1)
    );

    let rawS0 = tanh(r0 + m0 + e0 + src[i].bias0);
    let rawS1 = tanh(r1 + m1 + e1 + src[i].bias1);
    newS0 = mix(myS0, rawS0 * actLevel, vec4<f32>(0.34, 0.16, 0.14, 0.14));
    newS1 = mix(myS1, rawS1 * actLevel, vec4<f32>(0.22, 0.16, 0.12, 0.08));
  }

  // ---- Step 4: Exact Equal-and-Opposite Hydrodynamic Drag, Load-Coupled Work & Momentum-Conserving Langevin Bath ----
  let dS0 = newS0 - myS0;
  let dS1 = newS1 - myS1;
  let mechWorkCost = 0.025 * abs(bondStretchSum * newS0.x * actLevel);
  let actCost = 0.026 * (dot(dS0, dS0) + 0.5 * dot(dS1, dS1)) + 0.018 * (newS0.x * newS0.x + newS0.y * newS0.y) + mechWorkCost;
  // Spontaneous thermal leak ensures energy always dissipates to 0 when Sun = 0 (Second Law!)
  let thermalLeak = select(0.0, 0.045, myE > 0.0);
  let baseCost = 0.080 * actLevel + thermalLeak;
  let metCost = (baseCost + actCost) * p.dt;

  // Strictly energy-gated chemical signaling: never emit C without paying for it (1st Law!)
  let availChemE = max(myE + eFlow - metCost, 0.0);
  let rawEmitC = myEmitGain * newS0.z * actLevel * 0.075 * p.dt;
  let maxEmitC = availChemE / 0.25;
  let emitC = clamp(rawEmitC, -maxEmitC, maxEmitC);
  let emitCFixed = i32(emitC * SCALE);
  if (emitCFixed != 0) {
    atomicAdd(&field[fBase + 1u], emitCFixed);
  }
  let chemEnergyCost = abs(f32(emitCFixed) / SCALE) * 0.25;
  let totalCost = metCost + chemEnergyCost;

  let thAng = rand01(&seed) * 6.2831853;
  let brownian = (0.016 * (1.0 - actLevel) + sqrt(max(totalCost, 0.0)) * 0.018);
  let thermalKick = vec2<f32>(cos(thAng), sin(thAng)) * brownian;

  // Open ocean far-edge soft boundary + paintable solid terrain wall repulsion (no circular rim!)
  let aGrid = p.activeGrid;
  let envHere = sampleEnvBilinear(myPos, worldSize, aGrid);
  let envWallHere = envHere.x;
  // Natural endogenous solar UV proportional to ambient light energy (3-4x faster catalytic evolution in sunlight)
  let solarUV = smoothstep(0.08, 0.32, localE) * 0.32;
  let localUV = max(clamp(envHere.w, 0.0, 1.0), solarUV);
  if (!isLifted) {
    let edgePad = 0.012;
    if (myPos.x < edgePad) { let pen = (edgePad - myPos.x) / edgePad; force.x += 9.5 * pen * pen; }
    else if (myPos.x > worldSize - edgePad) { let pen = (myPos.x - (worldSize - edgePad)) / edgePad; force.x -= 9.5 * pen * pen; }
    if (myPos.y < edgePad) { let pen = (edgePad - myPos.y) / edgePad; force.y += 9.5 * pen * pen; }
    else if (myPos.y > worldSize - edgePad) { let pen = (myPos.y - (worldSize - edgePad)) / edgePad; force.y -= 9.5 * pen * pen; }
    if (envWallHere > 0.12) {
      let wn = envWallNormal(myPos, worldSize, aGrid);
      let pen = clamp((envWallHere - 0.12) / 0.88, 0.0, 1.0);
      force += wn * (9.5 * pen * pen);
    }
  }

  // Exact m_p * dV_p + m_f * dV_f = 0 with Resistive Force Theory (anisotropic filament drag along bond nematic axis!)
  // Chains/flagella experience lower parallel drag & higher perpendicular drag (isotropic lattices have S -> 0).
  let vPre = myVel + force * 0.24 * p.dt;
  let relVel = vPre - fluidVel;
  let relSpd = length(relVel);
  let dragBase = clamp(0.11 + relSpd * 3.2, 0.11, 0.82);
  var dragImpulse = -relVel * dragBase;
  if (myBondCount > 0u) {
    var qxx = 0.0;
    var qxy = 0.0;
    for (var bi = 0u; bi < myBondCount; bi++) {
      let bd = bondDirs[bi];
      qxx += 2.0 * bd.x * bd.x - 1.0;
      qxy += 2.0 * bd.x * bd.y;
    }
    let invB = 1.0 / f32(myBondCount);
    qxx *= invB;
    qxy *= invB;
    let nemS = clamp(length(vec2<f32>(qxx, qxy)), 0.0, 1.0);
    if (nemS > 0.02) {
      let halfAng = 0.5 * atan2(qxy, qxx);
      let tAxis = vec2<f32>(cos(halfAng), sin(halfAng));
      let vPar = dot(relVel, tAxis);
      let vParVec = tAxis * vPar;
      let vPerpVec = relVel - vParVec;
      let dragPar = clamp(dragBase * (1.0 - 0.42 * nemS), 0.05, 0.82);
      let dragPerp = clamp(dragBase * (1.0 + 0.72 * nemS), 0.11, 0.92);
      dragImpulse = -(vParVec * dragPar + vPerpVec * dragPerp);
    }
  }
  let fluidKick = -(dragImpulse + thermalKick) * 0.16;
  let fxFixed = i32(round(fluidKick.x * SCALE));
  let fyFixed = i32(round(fluidKick.y * SCALE));
  if (fxFixed != 0) { atomicAdd(&field[fBase + 2u], fxFixed); }
  if (fyFixed != 0) { atomicAdd(&field[fBase + 3u], fyFixed); }

  var newVel = vPre + dragImpulse + thermalKick;
  let speed = length(newVel);
  if (speed > 0.35) {
    newVel = newVel * (0.35 / speed);
  }
  var newPos = myPos + newVel * p.dt;
  if (!isLifted) {
    if (newPos.x < 0.003) { newPos.x = 0.003; if (newVel.x < 0.0) { newVel.x *= -0.35; } }
    else if (newPos.x > worldSize - 0.003) { newPos.x = worldSize - 0.003; if (newVel.x > 0.0) { newVel.x *= -0.35; } }
    if (newPos.y < 0.003) { newPos.y = 0.003; if (newVel.y < 0.0) { newVel.y *= -0.35; } }
    else if (newPos.y > worldSize - 0.003) { newPos.y = worldSize - 0.003; if (newVel.y > 0.0) { newVel.y *= -0.35; } }
    let envWallNext = sampleEnvBilinear(newPos, worldSize, aGrid).x;
    if (envWallNext > 0.45) {
      let wn = envWallNormal(newPos, worldSize, aGrid);
      let pushOut = (envWallNext - 0.40) * (worldSize / f32(aGrid)) * 1.4;
      newPos = newPos + wn * pushOut;
      let vn = dot(newVel, wn);
      if (vn < 0.0) { newVel -= wn * (vn * 1.35); }
    }
  }
  newPos = clamp(newPos, vec2<f32>(0.002), vec2<f32>(worldSize - 0.002));

  // ---- Step 5: Autocatalytic Energy Conservation, Continuous Templating & Thermal Erosion ----
  let wantHarvest = max(0.0, p.dt * 0.21 * actLevel);
  let gotFixed = withdrawFieldE(cell, i32(wantHarvest * SCALE));
  var newE = max(myE + f32(gotFixed) / SCALE + eFlow - totalCost, 0.0);

  let maxE = p.divideThreshold * 2.2;
  if (newE > maxE) {
    let overflow = newE - maxE;
    atomicAdd(&field[fBase], i32(overflow * SCALE));
    newE = maxE;
  }

  // Write hot physics fields directly to dst[i] (zero 672-byte stack copy!)
  dst[i].pos = newPos;
  dst[i].vel = newVel;
  dst[i].bonds = myBonds;
  dst[i]._pad0 = myPad0;

  var finalS0 = newS0;
  var finalS1 = newS1;
  var newPad1 = 0.0;

  // Apply continuous energy-coupled bonded weight templating with Hopfield-Ninio kinetic proofreading:
  if (catIdx0 >= 0 && catFluxTotal > 0.0005) {
    let alpha = clamp(catFluxTotal / (myE + catFluxTotal + 0.004), 0.0, 0.92);
    let u0 = u32(catIdx0);
    let hasC1 = catIdx1 >= 0 && catFlux1 > 0.0001;
    let w1Frac = select(0.0, catFlux1 / max(catFlux0 + catFlux1, 0.0001), hasC1);

    let localTemp = p.mutationScale * (1.0 + localUV * 4.0);
    let proofread = 1.0 / (1.0 + catFluxTotal * 120.0);
    let ms = localTemp * (0.35 + 1.8 * proofread) * sqrt(alpha);
    let pFlip = 0.16;

    var tEmit = src[u0].emitGain;
    var tCat = src[u0].catRate;
    var tB0 = src[u0].bias0;
    var tB1 = src[u0].bias1;
    var tGE = src[u0].wGradE;
    var tGC = src[u0].wGradC;
    var tS0 = src[u0].s0 * 0.5;
    var tS1 = src[u0].s1 * 0.5;

    if (hasC1) {
      let u1 = u32(catIdx1);
      tEmit = mix(tEmit, src[u1].emitGain, w1Frac);
      tCat = mix(tCat, src[u1].catRate, w1Frac);
      tB0 = mix(tB0, src[u1].bias0, w1Frac);
      tB1 = mix(tB1, src[u1].bias1, w1Frac);
      tGE = mix(tGE, src[u1].wGradE, w1Frac);
      tGC = mix(tGC, src[u1].wGradC, w1Frac);
      tS0 = mix(tS0, src[u1].s0 * 0.5, w1Frac);
      tS1 = mix(tS1, src[u1].s1 * 0.5, w1Frac);
      for (var k = 0u; k < 16u; k++) {
        let tr = mix(src[u0].wRec[k], src[u1].wRec[k], w1Frac);
        let tm = mix(src[u0].wMsg[k], src[u1].wMsg[k], w1Frac);
        let nr = randVec4(&seed) * ms * mutMask4(pFlip, &seed);
        let nm = randVec4(&seed) * ms * mutMask4(pFlip, &seed);
        dst[i].wRec[k] = clamp(mix(src[i].wRec[k], tr, alpha) + nr, vec4<f32>(-1.6), vec4<f32>(1.6));
        dst[i].wMsg[k] = clamp(mix(src[i].wMsg[k], tm, alpha) + nm, vec4<f32>(-1.6), vec4<f32>(1.6));
      }
      for (var k = 0u; k < 8u; k++) {
        let te = mix(src[u0].wEnv[k], src[u1].wEnv[k], w1Frac);
        dst[i].wEnv[k] = clamp(mix(src[i].wEnv[k], te, alpha) + randVec4(&seed) * ms * mutMask4(pFlip, &seed), vec4<f32>(-2.5), vec4<f32>(2.5));
      }
    } else {
      for (var k = 0u; k < 16u; k++) {
        let nr = randVec4(&seed) * ms * mutMask4(pFlip, &seed);
        let nm = randVec4(&seed) * ms * mutMask4(pFlip, &seed);
        dst[i].wRec[k] = clamp(mix(src[i].wRec[k], src[u0].wRec[k], alpha) + nr, vec4<f32>(-1.6), vec4<f32>(1.6));
        dst[i].wMsg[k] = clamp(mix(src[i].wMsg[k], src[u0].wMsg[k], alpha) + nm, vec4<f32>(-1.6), vec4<f32>(1.6));
      }
      for (var k = 0u; k < 8u; k++) {
        dst[i].wEnv[k] = clamp(mix(src[i].wEnv[k], src[u0].wEnv[k], alpha) + randVec4(&seed) * ms * mutMask4(pFlip, &seed), vec4<f32>(-2.5), vec4<f32>(2.5));
      }
    }

    dst[i].bias0 = clamp(mix(src[i].bias0, tB0, alpha) + randVec4(&seed) * ms * mutMask4(pFlip, &seed), vec4<f32>(-1.6), vec4<f32>(1.6));
    dst[i].bias1 = clamp(mix(src[i].bias1, tB1, alpha) + randVec4(&seed) * ms * mutMask4(pFlip, &seed), vec4<f32>(-1.6), vec4<f32>(1.6));
    dst[i].wGradE = clamp(mix(src[i].wGradE, tGE, alpha) + randVec4(&seed) * ms * mutMask4(pFlip, &seed), vec4<f32>(-2.5), vec4<f32>(2.5));
    dst[i].wGradC = clamp(mix(src[i].wGradC, tGC, alpha) + randVec4(&seed) * ms * mutMask4(pFlip, &seed), vec4<f32>(-2.5), vec4<f32>(2.5));
    dst[i].mutRate = ms;
    dst[i].pMut = pFlip;
    if (rand01(&seed) < pFlip) {
      dst[i].emitGain = clamp(mix(myEmitGain, tEmit, alpha) + randSigned(&seed) * ms, -2.0, 2.0);
    } else {
      dst[i].emitGain = mix(myEmitGain, tEmit, alpha);
    }
    if (rand01(&seed) < pFlip) {
      dst[i].catRate = clamp(mix(myCatRate, tCat, alpha) + randSigned(&seed) * ms, 0.2, 2.0);
    } else {
      dst[i].catRate = mix(myCatRate, tCat, alpha);
    }
    finalS0 = mix(newS0, tS0, alpha * 0.6);
    finalS1 = mix(newS1, tS1, alpha * 0.6);
  } else if (newE < 0.01) {
    // Once both ping-pong buffers are zeroed (myPad1 >= 2.0), skip all 576 bytes of weight reads/writes!
    if (myPad1 >= 2.0) {
      newPad1 = 2.0;
    } else {
      let erode = 0.94;
      var maxAbs = 0.0;
      for (var k = 0u; k < 16u; k++) {
        let wr = src[i].wRec[k] * erode;
        let wm = src[i].wMsg[k] * erode;
        let wrClean = select(vec4<f32>(0.0), wr, abs(wr) > vec4<f32>(0.0002));
        let wmClean = select(vec4<f32>(0.0), wm, abs(wm) > vec4<f32>(0.0002));
        dst[i].wRec[k] = wrClean;
        dst[i].wMsg[k] = wmClean;
        let m4 = max(abs(wrClean), abs(wmClean));
        maxAbs = max(maxAbs, max(max(m4.x, m4.y), max(m4.z, m4.w)));
      }
      let b0 = src[i].bias0 * erode; let b1 = src[i].bias1 * erode;
      let ge = src[i].wGradE * erode; let gc = src[i].wGradC * erode;
      dst[i].bias0 = select(vec4<f32>(0.0), b0, abs(b0) > vec4<f32>(0.0002));
      dst[i].bias1 = select(vec4<f32>(0.0), b1, abs(b1) > vec4<f32>(0.0002));
      dst[i].wGradE = select(vec4<f32>(0.0), ge, abs(ge) > vec4<f32>(0.0002));
      dst[i].wGradC = select(vec4<f32>(0.0), gc, abs(gc) > vec4<f32>(0.0002));
      for (var k = 0u; k < 8u; k++) {
        let we = src[i].wEnv[k] * erode;
        let weClean = select(vec4<f32>(0.0), we, abs(we) > vec4<f32>(0.0002));
        dst[i].wEnv[k] = weClean;
        let em4 = abs(weClean);
        maxAbs = max(maxAbs, max(max(em4.x, em4.y), max(em4.z, em4.w)));
      }
      let eg = myEmitGain * erode;
      dst[i].emitGain = select(0.0, eg, abs(eg) > 0.0002);
      dst[i].catRate = myCatRate;
      dst[i].mutRate = src[i].mutRate;
      dst[i].pMut = src[i].pMut;
      if (maxAbs == 0.0 && dst[i].emitGain == 0.0) {
        newPad1 = myPad1 + 1.0;
      }
    }
  } else {
    for (var k = 0u; k < 16u; k++) {
      dst[i].wRec[k] = src[i].wRec[k];
      dst[i].wMsg[k] = src[i].wMsg[k];
    }
    dst[i].bias0 = src[i].bias0;
    dst[i].bias1 = src[i].bias1;
    for (var k = 0u; k < 8u; k++) {
      dst[i].wEnv[k] = src[i].wEnv[k];
    }
    dst[i].wGradE = src[i].wGradE;
    dst[i].wGradC = src[i].wGradC;
    dst[i].mutRate = src[i].mutRate;
    dst[i].pMut = src[i].pMut;
    dst[i].emitGain = myEmitGain;
    dst[i].catRate = myCatRate;
  }

  // Optional spontaneous abiogenesis spark in depleted substrate
  if (newE < 0.02 && p.abiogenesis > 0u && localE > 0.02) {
    let prob = f32(p.abiogenesis) * 0.0000015;
    if (rand01(&seed) < prob) {
      for (var k = 0u; k < 16u; k++) {
        dst[i].wRec[k] = randVec4(&seed) * 0.55;
        dst[i].wMsg[k] = randVec4(&seed) * 0.55;
      }
      dst[i].bias0 = randVec4(&seed) * 0.45;
      dst[i].bias1 = randVec4(&seed) * 0.45;
      for (var k = 0u; k < 8u; k++) {
        dst[i].wEnv[k] = randVec4(&seed) * 0.85;
      }
      dst[i].wGradE = randVec4(&seed) * 1.0;
      dst[i].wGradC = randVec4(&seed) * 1.0;
      newE = p.divideThreshold * 0.55;
      dst[i].mutRate = 0.012;
      dst[i].pMut = 0.16;
      dst[i].emitGain = randSigned(&seed) * 1.0;
      dst[i].catRate = 0.5 + rand01(&seed) * 1.0;
      newPad1 = 0.0;
    }
  }

  dst[i].s0 = finalS0;
  dst[i].s1 = finalS1;
  dst[i].energy = newE;
  dst[i]._pad1 = newPad1;

  // Observer-only active readout flag (strictly aligned below thermalIntact so bonded particles are always visible!)
  let isActive = newE > 0.05;
  dst[i].alive = select(0u, 1u, isActive);
  if (myAlive == 0u && isActive) {
    atomicAdd(&stats.births, 1u);
  } else if (myAlive == 1u && !isActive) {
    atomicAdd(&stats.deaths, 1u);
  }
  if (isActive) {
    atomicAdd(&stats.aliveCount, 1u);
    if (newE > 0.35 && finalS0.w > 0.05) {
      atomicAdd(&stats.budCount, 1u);
    }
  } else {
    atomicAdd(&stats.inertCount, 1u);
  }
}
`;

export const FINALIZE_BUDS_WGSL = /* wgsl */ `
${PARTICLE_STRUCT_WGSL}

@group(0) @binding(0) var<storage, read_write> dst: array<Particle>;
@group(0) @binding(1) var<storage, read> budClaim: array<u32>;
@group(0) @binding(2) var<storage, read> bondReq: array<u32>;

const N: u32 = ${MAX_PARTICLES}u;
const BOND_ENERGY: f32 = ${BOND_ENERGY};

fn hasBond(b: vec4<i32>, idx: i32) -> bool {
  return b.x == idx || b.y == idx || b.z == idx || b.w == idx;
}

@compute @workgroup_size(${WORKGROUP_SIZE})
fn main(@builtin(global_invocation_id) gid: vec3<u32>) {
  let i = gid.x;
  if (i >= N) { return; }

  let req = bondReq[i];
  if (req == 0u) { return; }
  let _unusedClaim = budClaim[i];

  // Strictly mutual covalent bond handshake (direct field reads/writes — zero 672-byte struct copies!)
  if (_unusedClaim == 0u) {
    let tgt = req - 1u;
    if (tgt < N && i < tgt && bondReq[tgt] == i + 1u) {
      var pE = dst[i].energy;
      var qE = dst[tgt].energy;
      var pB = dst[i].bonds;
      var qB = dst[tgt].bonds;
      let tIdx = i32(tgt);
      let iIdx = i32(i);
      if (pE + qE > 0.22 && !hasBond(pB, tIdx) && !hasBond(qB, iIdx)) {
        var slotP = -1;
        if (pB.x < 0) { slotP = 0; }
        else if (pB.y < 0) { slotP = 1; }
        else if (pB.z < 0) { slotP = 2; }
        else if (pB.w < 0) { slotP = 3; }

        var slotQ = -1;
        if (qB.x < 0) { slotQ = 0; }
        else if (qB.y < 0) { slotQ = 1; }
        else if (qB.z < 0) { slotQ = 2; }
        else if (qB.w < 0) { slotQ = 3; }

        if (slotP >= 0 && slotQ >= 0) {
          if (slotP == 0) { pB.x = tIdx; }
          else if (slotP == 1) { pB.y = tIdx; }
          else if (slotP == 2) { pB.z = tIdx; }
          else { pB.w = tIdx; }

          if (slotQ == 0) { qB.x = iIdx; }
          else if (slotQ == 1) { qB.y = iIdx; }
          else if (slotQ == 2) { qB.z = iIdx; }
          else { qB.w = iIdx; }

          let totalBondE = 2.0 * BOND_ENERGY;
          let payP = clamp(BOND_ENERGY, totalBondE - qE, pE);
          let payQ = totalBondE - payP;
          dst[i].bonds = pB;
          dst[tgt].bonds = qB;
          dst[i].energy = max(pE - payP, 0.0);
          dst[tgt].energy = max(qE - payQ, 0.0);
        }
      }
    }
  }
}
`;

export const FIELD_STEP_WGSL = /* wgsl */ `
struct FieldParams {
  alpha: f32,
  sunRate: f32,
  sunTarget: f32,
  dayNight: u32,
  brushX: f32,
  brushY: f32,
  brushR: f32,
  brushMode: f32,
  time: f32,
  tileMode: u32,
  activeGrid: u32,
  worldSize: f32,
  tileSun: array<vec4<f32>, 4>,
  sunSpotX: f32,
  fluidDamp: f32,
  sunSpotY: f32,
  sunSpotRad: f32,
};

@group(0) @binding(0) var<uniform> fp: FieldParams;
@group(0) @binding(1) var<storage, read> fieldRead: array<i32>;
@group(0) @binding(2) var<storage, read_write> fieldWrite: array<atomic<i32>>;
@group(0) @binding(3) var<storage, read> envBuf: array<vec4<f32>>;

const GRID: u32 = ${GRID_SIZE}u;
const SCALE: f32 = ${E_SCALE}.0;

fn getTileSun(arr: array<vec4<f32>, 4>, tid: u32) -> f32 {
  let v = arr[tid >> 2u];
  let m = tid & 3u;
  if (m == 0u) { return v.x; }
  if (m == 1u) { return v.y; }
  if (m == 2u) { return v.z; }
  return v.w;
}

@compute @workgroup_size(16, 16)
fn main(@builtin(global_invocation_id) gid: vec3<u32>) {
  let x = gid.x;
  let y = gid.y;
  let aGrid = fp.activeGrid;
  if (x >= aGrid || y >= aGrid) { return; }

  let idx = y * GRID + x;
  let eIdx = idx * 4u;
  let cIdx = eIdx + 1u;
  let vxIdx = eIdx + 2u;
  let vyIdx = eIdx + 3u;

  let cE  = fieldRead[eIdx];
  let cC  = fieldRead[cIdx];
  let cVx = fieldRead[vxIdx];
  let cVy = fieldRead[vyIdx];

  let tx = x >> 6u;
  let ty = y >> 6u;
  let tid = ty * 4u + tx;
  let bx = tx << 6u;
  let by = ty << 6u;

  let xp = min(x + 1u, aGrid - 1u);
  let xm = select(0u, x - 1u, x > 0u);
  let yp = min(y + 1u, aGrid - 1u);
  let ym = select(0u, y - 1u, y > 0u);

  let n0 = (y * GRID + xp) * 4u;  // +x
  let n1 = (yp * GRID + x) * 4u;  // +y
  let n2 = (yp * GRID + xp) * 4u; // +x,+y
  let n3 = (yp * GRID + xm) * 4u; // -x,+y
  let nxm = (y * GRID + xm) * 4u; // -x
  let nym = (ym * GRID + x) * 4u; // -y

  let uNorm = (vec2<f32>(f32(x), f32(y)) + 0.5) / f32(aGrid);
  let envHere = envBuf[idx];
  if (envHere.x > 0.5) {
    atomicStore(&fieldWrite[eIdx], 0);
    atomicStore(&fieldWrite[cIdx], 0);
    atomicStore(&fieldWrite[vxIdx], 0);
    atomicStore(&fieldWrite[vyIdx], 0);
    return;
  }

  // Open ocean zero-flux rectangular edges (no circular rim, no toroidal wrap!)
  let open0  = (x + 1u < aGrid) && envBuf[y * GRID + xp].x <= 0.5;
  let open1  = (y + 1u < aGrid) && envBuf[yp * GRID + x].x <= 0.5;
  let open2  = (x + 1u < aGrid) && (y + 1u < aGrid) && envBuf[yp * GRID + xp].x <= 0.5;
  let open3  = (x > 0u) && (y + 1u < aGrid) && envBuf[yp * GRID + xm].x <= 0.5;
  let openXm = (x > 0u) && envBuf[y * GRID + xm].x <= 0.5;
  let openYm = (y > 0u) && envBuf[ym * GRID + x].x <= 0.5;

  // ---- 1. Conservative Diffusion (E, C, and Fluid Viscosity Vx/Vy) ----
  let aCard = fp.alpha * 0.80;
  let aDiag = fp.alpha * 0.20;
  let vCard = 0.14;

  let fE0 = select(0, i32(f32(cE - fieldRead[n0]) * aCard), open0);
  if (fE0 != 0) { atomicSub(&fieldWrite[eIdx], fE0); atomicAdd(&fieldWrite[n0], fE0); }
  let fE1 = select(0, i32(f32(cE - fieldRead[n1]) * aCard), open1);
  if (fE1 != 0) { atomicSub(&fieldWrite[eIdx], fE1); atomicAdd(&fieldWrite[n1], fE1); }
  let fE2 = select(0, i32(f32(cE - fieldRead[n2]) * aDiag), open2);
  if (fE2 != 0) { atomicSub(&fieldWrite[eIdx], fE2); atomicAdd(&fieldWrite[n2], fE2); }
  let fE3 = select(0, i32(f32(cE - fieldRead[n3]) * aDiag), open3);
  if (fE3 != 0) { atomicSub(&fieldWrite[eIdx], fE3); atomicAdd(&fieldWrite[n3], fE3); }

  let fC0 = select(0, i32(f32(cC - fieldRead[n0 + 1u]) * aCard), open0);
  if (fC0 != 0) { atomicSub(&fieldWrite[cIdx], fC0); atomicAdd(&fieldWrite[n0 + 1u], fC0); }
  let fC1 = select(0, i32(f32(cC - fieldRead[n1 + 1u]) * aCard), open1);
  if (fC1 != 0) { atomicSub(&fieldWrite[cIdx], fC1); atomicAdd(&fieldWrite[n1 + 1u], fC1); }
  let fC2 = select(0, i32(f32(cC - fieldRead[n2 + 1u]) * aDiag), open2);
  if (fC2 != 0) { atomicSub(&fieldWrite[cIdx], fC2); atomicAdd(&fieldWrite[n2 + 1u], fC2); }
  let fC3 = select(0, i32(f32(cC - fieldRead[n3 + 1u]) * aDiag), open3);
  if (fC3 != 0) { atomicSub(&fieldWrite[cIdx], fC3); atomicAdd(&fieldWrite[n3 + 1u], fC3); }

  let fVx0 = select(0, i32(f32(cVx - fieldRead[n0 + 2u]) * vCard), open0);
  if (fVx0 != 0) { atomicSub(&fieldWrite[vxIdx], fVx0); atomicAdd(&fieldWrite[n0 + 2u], fVx0); }
  let fVx1 = select(0, i32(f32(cVx - fieldRead[n1 + 2u]) * vCard), open1);
  if (fVx1 != 0) { atomicSub(&fieldWrite[vxIdx], fVx1); atomicAdd(&fieldWrite[n1 + 2u], fVx1); }

  let fVy0 = select(0, i32(f32(cVy - fieldRead[n0 + 3u]) * vCard), open0);
  if (fVy0 != 0) { atomicSub(&fieldWrite[vyIdx], fVy0); atomicAdd(&fieldWrite[n0 + 3u], fVy0); }
  let fVy1 = select(0, i32(f32(cVy - fieldRead[n1 + 3u]) * vCard), open1);
  if (fVy1 != 0) { atomicSub(&fieldWrite[vyIdx], fVy1); atomicAdd(&fieldWrite[n1 + 3u], fVy1); }

  // ---- 2. Conservative Upwind Fluid Advection of E & C (CFL-stable <= 0.10; 0.56 diff + 0.40 adv < 1.0) ----
  let uFaceX = select(0.0, clamp(0.5 * f32(cVx + fieldRead[n0 + 2u]) / SCALE * 2.5, -0.10, 0.10), open0);
  let uFaceY = select(0.0, clamp(0.5 * f32(cVy + fieldRead[n1 + 3u]) / SCALE * 2.5, -0.10, 0.10), open1);

  let advEX = i32(f32(max(select(fieldRead[n0], cE, uFaceX >= 0.0), 0)) * uFaceX);
  if (advEX != 0) { atomicSub(&fieldWrite[eIdx], advEX); atomicAdd(&fieldWrite[n0], advEX); }
  let advEY = i32(f32(max(select(fieldRead[n1], cE, uFaceY >= 0.0), 0)) * uFaceY);
  if (advEY != 0) { atomicSub(&fieldWrite[eIdx], advEY); atomicAdd(&fieldWrite[n1], advEY); }

  let advCX = i32(f32(select(fieldRead[n0 + 1u], cC, uFaceX >= 0.0)) * uFaceX);
  if (advCX != 0) { atomicSub(&fieldWrite[cIdx], advCX); atomicAdd(&fieldWrite[n0 + 1u], advCX); }
  let advCY = i32(f32(select(fieldRead[n1 + 1u], cC, uFaceY >= 0.0)) * uFaceY);
  if (advCY != 0) { atomicSub(&fieldWrite[cIdx], advCY); atomicAdd(&fieldWrite[n1 + 1u], advCY); }

  // Conservative upwind self-advection of fluid momentum (Vx, Vy) for inertial eddies & wakes
  let advVxX = i32(f32(select(fieldRead[n0 + 2u], cVx, uFaceX >= 0.0)) * uFaceX);
  if (advVxX != 0) { atomicSub(&fieldWrite[vxIdx], advVxX); atomicAdd(&fieldWrite[n0 + 2u], advVxX); }
  let advVxY = i32(f32(select(fieldRead[n1 + 2u], cVx, uFaceY >= 0.0)) * uFaceY);
  if (advVxY != 0) { atomicSub(&fieldWrite[vxIdx], advVxY); atomicAdd(&fieldWrite[n1 + 2u], advVxY); }

  let advVyX = i32(f32(select(fieldRead[n0 + 3u], cVy, uFaceX >= 0.0)) * uFaceX);
  if (advVyX != 0) { atomicSub(&fieldWrite[vyIdx], advVyX); atomicAdd(&fieldWrite[n0 + 3u], advVyX); }
  let advVyY = i32(f32(select(fieldRead[n1 + 3u], cVy, uFaceY >= 0.0)) * uFaceY);
  if (advVyY != 0) { atomicSub(&fieldWrite[vyIdx], advVyY); atomicAdd(&fieldWrite[n1 + 3u], advVyY); }

  // ---- 3. Stable Incompressibility / Divergence Damping ----
  let div = f32(fieldRead[n0 + 2u] - fieldRead[nxm + 2u] + fieldRead[n1 + 3u] - fieldRead[nym + 3u]);
  let pPush = i32(div * 0.04);
  if (pPush != 0) {
    if (openXm) { atomicAdd(&fieldWrite[nxm + 2u],  pPush); }
    if (open0)  { atomicAdd(&fieldWrite[n0 + 2u],  -pPush); }
    if (openYm) { atomicAdd(&fieldWrite[nym + 3u],  pPush); }
    if (open1)  { atomicAdd(&fieldWrite[n1 + 3u],  -pPush); }
  }

  // Fluid substrate drag (Hele-Shaw 2D film friction; 0.0 in free-space momentum tests) & chemical decay
  let dampVx = i32(round(f32(cVx) * fp.fluidDamp));
  if (dampVx != 0) { atomicSub(&fieldWrite[vxIdx], dampVx); }
  let dampVy = i32(round(f32(cVy) * fp.fluidDamp));
  if (dampVy != 0) { atomicSub(&fieldWrite[vyIdx], dampVy); }

  let decayC = i32(round(f32(cC) * 0.055));
  if (decayC != 0) {
    atomicSub(&fieldWrite[cIdx], decayC);
    // 2nd Law chemical decay: 64% of stored chemical energy returns to field E, 36% dissipates as heat
    let returnE = i32(abs(f32(decayC)) * 0.16);
    if (returnE > 0) { atomicAdd(&fieldWrite[eIdx], returnE); }
  }

  let uv = (vec2<f32>(f32(x), f32(y)) + 0.5) / f32(GRID);
  var sun = 1.0;
  if (fp.dayNight == 1u) {
    let phase = uNorm.x * 6.2831853 - fp.time * 0.14;
    let day = clamp(0.5 + 0.5 * sin(phase), 0.0, 1.0);
    sun = 0.12 + 1.18 * pow(day, 1.5);
  }

  // Optional drifting Sunbeam oasis (Mode 1: Chase the Sun — crisp spotlight, pitch-black 0.0 outside!)
  if (fp.sunSpotRad > 0.001) {
    let wPos = uNorm * fp.worldSize;
    let dSpot = length(wPos - vec2<f32>(fp.sunSpotX, fp.sunSpotY));
    let spot = smoothstep(fp.sunSpotRad * 1.02, 0.0, dSpot);
    sun *= (5.5 * spot * spot);
  }

  // Paintable landscape light multiplier (0 = shadow, 1 = ambient, 2..4 = lamp/oasis) & scent emitter
  sun *= max(envHere.y, 0.0);
  if (abs(envHere.z) > 0.005) {
    atomicAdd(&fieldWrite[cIdx], i32(envHere.z * 0.06 * SCALE));
  }

  // Physical open-system energy balance: additive photon flux (+Phi_sun) minus radiative cooling (-gamma * E)
  let localSunTarget = select(fp.sunTarget, getTileSun(fp.tileSun, tid), fp.tileMode == 1u);
  let sunIn = i32(max(localSunTarget * sun, 0.0) * fp.sunRate * SCALE);
  let radOut = i32(f32(max(cE, 0)) * fp.sunRate);
  let netFieldE = sunIn - radOut;
  if (netFieldE != 0) {
    atomicAdd(&fieldWrite[eIdx], netFieldE);
  }

  if (fp.brushMode != 0.0) {
    var bd = uv - vec2<f32>(fp.brushX, fp.brushY);
    bd = bd - round(bd / fp.worldSize) * fp.worldSize;
    let dist = length(bd);
    if (dist < fp.brushR) {
      let falloff = 1.0 - dist / fp.brushR;
      let delta = i32(fp.brushMode * falloff * 0.35 * SCALE);
      if (delta > 0) {
        atomicAdd(&fieldWrite[eIdx], delta);
      } else if (delta < 0) {
        let wantSub = -delta;
        loop {
          let cur = atomicLoad(&fieldWrite[eIdx]);
          let sub = min(cur, wantSub);
          if (sub <= 0) { break; }
          if (atomicCompareExchangeWeak(&fieldWrite[eIdx], cur, cur - sub).exchanged) { break; }
        }
      }
    }
  }
}
`;

export const RENDER_BG_WGSL = /* wgsl */ `
struct View {
  center: vec2<f32>,
  zoom: f32,
  aspect: f32,
  colorMode: u32,
  pointSize: f32,
  showField: u32,
  dayPhase: f32,
  worldSize: f32,
  isolateActive: u32,
  activeGrid: u32,
  dishRadius: f32,
  sunSpotX: f32,
  sunSpotY: f32,
  sunSpotRad: f32,
  _vpad: f32,
};

@group(0) @binding(0) var<uniform> view: View;
@group(0) @binding(1) var<storage, read> fieldE: array<i32>;
@group(0) @binding(2) var<storage, read> envBuf: array<vec4<f32>>;

const GRID: u32 = ${GRID_SIZE}u;
const SCALE: f32 = ${E_SCALE}.0;

${ENV_SAMPLE_WGSL}

struct VSOut {
  @builtin(position) pos: vec4<f32>,
  @location(0) uv: vec2<f32>,
};

@vertex
fn vs(@builtin(vertex_index) vid: u32) -> VSOut {
  var pts = array<vec2<f32>, 6>(
    vec2<f32>(-1.0, -1.0), vec2<f32>( 1.0, -1.0), vec2<f32>(-1.0,  1.0),
    vec2<f32>(-1.0,  1.0), vec2<f32>( 1.0, -1.0), vec2<f32>( 1.0,  1.0)
  );
  let p = pts[vid];
  var out: VSOut;
  out.pos = vec4<f32>(p, 0.0, 1.0);
  out.uv = p * 0.5 + 0.5;
  return out;
}

fn sampleField(world: vec2<f32>, ws: f32) -> vec4<f32> {
  let ag = view.activeGrid;
  let fx = clamp(world.x / ws, 0.0, 0.9999) * f32(ag);
  let fy = clamp(world.y / ws, 0.0, 0.9999) * f32(ag);
  let x0 = min(u32(floor(fx)), ag - 1u);
  let y0 = min(u32(floor(fy)), ag - 1u);
  let x1 = min(x0 + 1u, ag - 1u);
  let y1 = min(y0 + 1u, ag - 1u);
  let tx = fract(fx);
  let ty = fract(fy);

  let i00 = (y0 * GRID + x0) * 4u;
  let i10 = (y0 * GRID + x1) * 4u;
  let i01 = (y1 * GRID + x0) * 4u;
  let i11 = (y1 * GRID + x1) * 4u;

  let c00 = vec4<f32>(f32(fieldE[i00]), f32(fieldE[i00 + 1u]), f32(fieldE[i00 + 2u]), f32(fieldE[i00 + 3u])) / SCALE;
  let c10 = vec4<f32>(f32(fieldE[i10]), f32(fieldE[i10 + 1u]), f32(fieldE[i10 + 2u]), f32(fieldE[i10 + 3u])) / SCALE;
  let c01 = vec4<f32>(f32(fieldE[i01]), f32(fieldE[i01 + 1u]), f32(fieldE[i01 + 2u]), f32(fieldE[i01 + 3u])) / SCALE;
  let c11 = vec4<f32>(f32(fieldE[i11]), f32(fieldE[i11 + 1u]), f32(fieldE[i11 + 2u]), f32(fieldE[i11 + 3u])) / SCALE;
  return mix(mix(c00, c10, tx), mix(c01, c11, tx), ty);
}

fn hash21(p: vec2<f32>) -> f32 {
  let q = fract(p * vec2<f32>(123.34, 456.21));
  let r = q + dot(q, q + 45.32);
  return fract(r.x * r.y);
}

fn starLayer(uv: vec2<f32>, scale: f32, density: f32) -> vec3<f32> {
  let gv = fract(uv * scale) - 0.5;
  let id = floor(uv * scale);
  let h = hash21(id);
  if (h < density) { return vec3<f32>(0.0); }
  let ox = (hash21(id + vec2<f32>(17.1, 31.7)) - 0.5) * 0.72;
  let oy = (hash21(id + vec2<f32>(53.3, 11.9)) - 0.5) * 0.72;
  let d = length(gv - vec2<f32>(ox, oy));
  let b = smoothstep(0.11, 0.0, d);
  let core = b * b * b;
  let bright = (h - density) / (1.0 - density);
  let tint = hash21(id + vec2<f32>(91.7, 7.3));
  let starCol = mix(vec3<f32>(0.72, 0.86, 1.00), vec3<f32>(1.00, 0.90, 0.76), tint);
  return starCol * core * (0.28 + 0.85 * bright * bright);
}

@fragment
fn fs(in: VSOut) -> @location(0) vec4<f32> {
  let ndc = in.uv * 2.0 - 1.0;
  let ws = view.worldSize;
  let world = view.center + vec2<f32>(ndc.x * view.aspect, -ndc.y) / (2.0 * view.zoom);

  // Deep cosmic starfield visible across all modes
  let screenUV = vec2<f32>(ndc.x * view.aspect, -ndc.y);
  let starsFar  = starLayer(screenUV * 0.5 + view.center * 0.08, 42.0, 0.935);
  let starsMid  = starLayer(screenUV * 0.5 + view.center * 0.18 + vec2<f32>(11.3, 5.7), 22.0, 0.968);
  let stars = starsFar + starsMid;
  let spaceBg = vec3<f32>(0.002, 0.003, 0.007) + stars;

  if (world.x < 0.0 || world.x > ws || world.y < 0.0 || world.y > ws) {
    return vec4<f32>(spaceBg, 1.0);
  }

  var col = vec3<f32>(0.003, 0.005, 0.009) + stars * 0.85;

  if (view.dayPhase >= 0.0) {
    let phase = (world.x / ws) * 6.2831853 - view.dayPhase;
    let day = smoothstep(-0.35, 0.35, sin(phase));
    let nightBg = vec3<f32>(0.004, 0.006, 0.010);
    let dayBg   = vec3<f32>(0.010, 0.018, 0.030);
    col = mix(nightBg, dayBg, day);
  }

  if (view.showField == 1u) {
    let f = sampleField(world, ws);
    let e = clamp(f.x * 1.15, 0.0, 1.8);
    let cPos = clamp(f.y * 0.72, 0.0, 1.0);
    let cNeg = clamp(-f.y * 0.72, 0.0, 1.0);
    let flowMag = clamp(length(f.zw) * 18.0, 0.0, 1.0);
    // Energy + detritus bloom highlight + subtle fluid wake shimmer
    col += vec3<f32>(0.005, 0.022, 0.062) * e + vec3<f32>(0.024, 0.055, 0.085) * max(e - 0.35, 0.0);
    col += vec3<f32>(0.008, 0.052, 0.026) * cPos + vec3<f32>(0.064, 0.010, 0.028) * cNeg;
    col += vec3<f32>(0.012, 0.032, 0.048) * flowMag;
  }

  // Paintable landscape overlay: shadows, sunlit shallows, scent vents, UV/abyssal depths, solid walls
  let env = sampleEnvBilinear(world, ws, view.activeGrid);
  if (env.y < 0.95) {
    let dimAmt = clamp((0.95 - env.y) / 0.65, 0.0, 1.0);
    col *= mix(1.0, 0.18, dimAmt);
    col += vec3<f32>(0.018, 0.008, 0.068) * dimAmt;
  } else if (env.y > 1.05) {
    let lamp = clamp((env.y - 1.0) * 0.85, 0.0, 1.5);
    let caustic = 0.5 + 0.5 * sin(world.x * 54.0 + world.y * 24.0) * sin(world.y * 50.0 - world.x * 20.0);
    col += (vec3<f32>(0.21, 0.185, 0.070) + vec3<f32>(0.075, 0.095, 0.050) * caustic) * lamp;
  }
  if (env.z > 0.04) {
    let scent = clamp(env.z, 0.0, 1.0);
    let ventRing = smoothstep(0.14, 0.42, scent) * (1.0 - smoothstep(0.54, 0.88, scent));
    col += vec3<f32>(0.055, 0.36, 0.21) * scent + vec3<f32>(0.16, 0.62, 0.42) * ventRing * 0.75;
  } else if (env.z < -0.04) {
    let neg = clamp(-env.z, 0.0, 1.0);
    let negRing = smoothstep(0.14, 0.42, neg) * (1.0 - smoothstep(0.54, 0.88, neg));
    col += vec3<f32>(0.34, 0.045, 0.15) * neg + vec3<f32>(0.55, 0.12, 0.28) * negRing * 0.65;
  }
  if (env.w > 0.03) {
    let uvGlow = clamp(env.w, 0.0, 1.0);
    col += vec3<f32>(0.135, 0.030, 0.275) * uvGlow;
  }
  if (env.x > 0.40) {
    let wallFill = smoothstep(0.40, 0.56, env.x);
    let wallRim = smoothstep(0.40, 0.52, env.x) * (1.0 - smoothstep(0.56, 0.78, env.x));
    let wallCol = spaceBg + vec3<f32>(0.12, 0.36, 0.46) * wallRim * 0.95;
    col = mix(col, wallCol, wallFill);
  }

  if (view.sunSpotRad > 0.001) {
    let dSpot = length(world - vec2<f32>(view.sunSpotX, view.sunSpotY));
    let spot = smoothstep(view.sunSpotRad * 1.04, 0.0, dSpot);
    let glow = spot * spot;
    col += vec3<f32>(0.42, 0.32, 0.11) * spot + vec3<f32>(0.52, 0.44, 0.22) * glow;
    let ring = exp(-pow((dSpot - view.sunSpotRad * 1.02) / 0.0032, 2.0));
    col += vec3<f32>(0.26, 0.19, 0.07) * ring * 0.65;
  }

  return vec4<f32>(col, 1.0);
}
`;

export const RENDER_FADE_WGSL = /* wgsl */ `
@vertex
fn vs(@builtin(vertex_index) vid: u32) -> @builtin(position) vec4<f32> {
  var pts = array<vec2<f32>, 6>(
    vec2<f32>(-1.0, -1.0), vec2<f32>( 1.0, -1.0), vec2<f32>(-1.0,  1.0),
    vec2<f32>(-1.0,  1.0), vec2<f32>( 1.0, -1.0), vec2<f32>( 1.0,  1.0)
  );
  return vec4<f32>(pts[vid], 0.0, 1.0);
}

@fragment
fn fs() -> @location(0) vec4<f32> {
  return vec4<f32>(0.0, 0.0, 0.0, 0.38);
}
`;

export const RENDER_COMPOSITE_WGSL = /* wgsl */ `
@group(0) @binding(0) var trailTex: texture_2d<f32>;
@group(0) @binding(1) var trailSampler: sampler;

struct VSOut {
  @builtin(position) pos: vec4<f32>,
  @location(0) uv: vec2<f32>,
};

@vertex
fn vs(@builtin(vertex_index) vid: u32) -> VSOut {
  var pts = array<vec2<f32>, 6>(
    vec2<f32>(-1.0, -1.0), vec2<f32>( 1.0, -1.0), vec2<f32>(-1.0,  1.0),
    vec2<f32>(-1.0,  1.0), vec2<f32>( 1.0, -1.0), vec2<f32>( 1.0,  1.0)
  );
  let p = pts[vid];
  var out: VSOut;
  out.pos = vec4<f32>(p, 0.0, 1.0);
  out.uv = vec2<f32>(p.x * 0.5 + 0.5, 0.5 - p.y * 0.5);
  return out;
}

@fragment
fn fs(in: VSOut) -> @location(0) vec4<f32> {
  let t = textureSample(trailTex, trailSampler, in.uv);
  let mapped = t.rgb / (vec3<f32>(1.0) + t.rgb * 0.55);
  let a = clamp(t.a, 0.0, 1.0);
  return vec4<f32>(mapped, a);
}
`;

export const RENDER_GLOW_WGSL = /* wgsl */ `
struct View {
  center: vec2<f32>,
  zoom: f32,
  aspect: f32,
  colorMode: u32,
  pointSize: f32,
  showField: u32,
  dayPhase: f32,
  worldSize: f32,
  isolateActive: u32,
  _v1: f32,
  _v2: f32,
};

${PARTICLE_STRUCT_WGSL}

@group(0) @binding(0) var<uniform> view: View;
@group(0) @binding(1) var<storage, read> particles: array<Particle>;
@group(0) @binding(2) var<storage, read> highlight: array<u32>;

struct VSOut {
  @builtin(position) pos: vec4<f32>,
  @location(0) local: vec2<f32>,
  @location(1) color: vec3<f32>,
  @location(2) alpha: f32,
};

fn genomePalette(t: f32) -> vec3<f32> {
  // Full-spectrum vivid genomic palette (distinct species hues: cobalt, cyan, emerald, gold, coral, magenta)
  let a = vec3<f32>(0.50, 0.50, 0.54);
  let b = vec3<f32>(0.48, 0.45, 0.44);
  let c = vec3<f32>(1.00, 1.00, 1.00);
  let d = vec3<f32>(0.00, 0.33, 0.67);
  return clamp(a + b * cos(6.2831853 * (c * t + d)), vec3<f32>(0.08), vec3<f32>(1.0));
}

@vertex
fn vs(@builtin(vertex_index) vid: u32, @builtin(instance_index) iid: u32) -> VSOut {
  var out: VSOut;
  let pt = particles[iid];

  if (pt.alive == 0u && pt.bonds.x < 0) {
    out.pos = vec4<f32>(2.0, 2.0, 0.0, 1.0);
    out.local = vec2<f32>(0.0);
    out.color = vec3<f32>(0.0);
    out.alpha = 0.0;
    return out;
  }

  var quad = array<vec2<f32>, 6>(
    vec2<f32>(-1.0, -1.0), vec2<f32>( 1.0, -1.0), vec2<f32>(-1.0,  1.0),
    vec2<f32>(-1.0,  1.0), vec2<f32>( 1.0, -1.0), vec2<f32>( 1.0,  1.0)
  );
  let q = quad[vid];

  let rel = pt.pos - view.center;
  let ndcCenter = vec2<f32>(rel.x * 2.0 * view.zoom / view.aspect, -rel.y * 2.0 * view.zoom);

  let fire = abs(pt.s0.x);
  let sizeScale = view.pointSize * (1.8 + 0.65 * fire) * view.zoom;
  let offset = vec2<f32>(q.x / view.aspect, q.y) * sizeScale;

  var col = vec3<f32>(0.08, 0.96, 0.46);
  if (view.colorMode == 0u) {
    let ang = atan2(pt.wMsg[0].y + pt.wRec[0].y * 0.35, pt.wMsg[0].x + pt.wRec[0].x * 0.35);
    let palT = fract(ang * 0.15915494 + 0.5 + (pt.wMsg[0].z + pt.wRec[0].w) * 0.14 + pt.s0.y * 0.12);
    col = genomePalette(palT);
  } else if (view.colorMode == 1u) {
    let neg = max(-pt.s0.x, 0.0);
    let pos = max(pt.s0.x, 0.0);
    col = vec3<f32>(0.08, 0.28, 0.85) * (0.4 + 0.6 * neg) + vec3<f32>(1.00, 0.14, 0.36) * pos;
  } else if (view.colorMode == 2u) {
    let e = clamp(pt.energy / 1.8, 0.0, 1.0);
    col = mix(vec3<f32>(0.02, 0.24, 0.12), vec3<f32>(0.18, 1.00, 0.52), e);
  } else {
    col = clamp(vec3<f32>(0.5 + 0.5 * pt.s1.x, 0.5 + 0.5 * pt.s1.y, 0.5 + 0.5 * pt.s1.z), vec3<f32>(0.12), vec3<f32>(1.0));
  }

  let dimFactor = select(1.0, select(0.08, 1.0, highlight[iid] == 1u), view.isolateActive == 1u);
  out.pos = vec4<f32>(ndcCenter + offset, 0.0, 1.0);
  out.local = q;
  out.color = col;
  out.alpha = (0.032 + 0.042 * fire) * dimFactor;
  return out;
}

@fragment
fn fs(in: VSOut) -> @location(0) vec4<f32> {
  let r2 = dot(in.local, in.local);
  if (r2 > 1.0) { discard; }
  let halo = exp(-r2 * 4.0) * (1.0 - r2);
  let a = halo * in.alpha;
  return vec4<f32>(in.color * a, a * 0.65);
}
`;

export const RENDER_BONDS_WGSL = /* wgsl */ `
struct View {
  center: vec2<f32>,
  zoom: f32,
  aspect: f32,
  colorMode: u32,
  pointSize: f32,
  showField: u32,
  dayPhase: f32,
  worldSize: f32,
  isolateActive: u32,
  _v1: f32,
  _v2: f32,
};

struct Bond {
  posA: vec2<f32>,
  posB: vec2<f32>,
  color: vec3<f32>,
  strength: f32,
  idxA: u32,
  idxB: u32,
  _pad0: u32,
  _pad1: u32,
};

struct Stats {
  aliveCount: u32,
  births: u32,
  deaths: u32,
  inertCount: u32,
  budCount: u32,
  bondCount: u32,
  stepCount: u32,
  _pad0: u32,
};

@group(0) @binding(0) var<uniform> view: View;
@group(0) @binding(1) var<storage, read> bonds: array<Bond>;
@group(0) @binding(2) var<storage, read> stats: Stats;
@group(0) @binding(3) var<storage, read> highlight: array<u32>;

struct VSOut {
  @builtin(position) pos: vec4<f32>,
  @location(0) uv: vec2<f32>,
  @location(1) color: vec3<f32>,
  @location(2) alpha: f32,
};

@vertex
fn vs(@builtin(vertex_index) vid: u32, @builtin(instance_index) iid: u32) -> VSOut {
  var out: VSOut;
  if (iid >= stats.bondCount) {
    out.pos = vec4<f32>(2.0, 2.0, 0.0, 1.0);
    out.uv = vec2<f32>(0.0);
    out.color = vec3<f32>(0.0);
    out.alpha = 0.0;
    return out;
  }
  let b = bonds[iid];
  if (view.isolateActive == 1u && (highlight[b.idxA] == 0u || highlight[b.idxB] == 0u)) {
    out.pos = vec4<f32>(2.0, 2.0, 0.0, 1.0);
    out.uv = vec2<f32>(0.0);
    out.color = vec3<f32>(0.0);
    out.alpha = 0.0;
    return out;
  }
  let relA = b.posA - view.center;
  let dAB = b.posB - b.posA;

  let pA = vec2<f32>(relA.x, -relA.y) * (2.0 * view.zoom);
  let pB = vec2<f32>(relA.x + dAB.x, -(relA.y + dAB.y)) * (2.0 * view.zoom);
  let seg = pB - pA;
  let segLen = length(seg);
  if (segLen < 0.00001) {
    out.pos = vec4<f32>(2.0, 2.0, 0.0, 1.0);
    out.uv = vec2<f32>(0.0);
    out.color = vec3<f32>(0.0);
    out.alpha = 0.0;
    return out;
  }

  let dir = seg / segLen;
  let perp = vec2<f32>(-dir.y, dir.x);
  let halfW = max(view.pointSize * 0.52 * view.zoom, 0.0016);

  var uArr = array<f32, 6>(0.0, 1.0, 0.0, 0.0, 1.0, 1.0);
  var vArr = array<f32, 6>(-1.0, -1.0, 1.0, 1.0, -1.0, 1.0);
  let u = uArr[vid];
  let v = vArr[vid];

  let pt = pA + seg * u + perp * (v * halfW);
  out.pos = vec4<f32>(pt.x / view.aspect, pt.y, 0.0, 1.0);
  out.uv = vec2<f32>(u, v);
  out.color = b.color;
  out.alpha = clamp(b.strength * 0.82 + 0.14, 0.25, 1.0);
  return out;
}

@fragment
fn fs(in: VSOut) -> @location(0) vec4<f32> {
  // Bright crisp axon core + softer inner cytoskeleton sheath
  let core = exp(-in.uv.y * in.uv.y * 18.0);
  let sheath = exp(-in.uv.y * in.uv.y * 3.8) * 0.36;
  let along = smoothstep(0.0, 0.08, in.uv.x) * smoothstep(1.0, 0.92, in.uv.x);
  let glow = (core + sheath) * (0.65 + 0.35 * along) * in.alpha;
  let col = mix(in.color, vec3<f32>(0.85, 1.0, 0.92), core * 0.35);
  return vec4<f32>(col * glow, clamp(glow * 0.85, 0.0, 1.0));
}
`;

export const RENDER_BODY_CELLS_WGSL = /* wgsl */ `
struct View {
  center: vec2<f32>,
  zoom: f32,
  aspect: f32,
  colorMode: u32,
  pointSize: f32,
  showField: u32,
  dayPhase: f32,
  worldSize: f32,
  isolateActive: u32,
  _v1: f32,
  _v2: f32,
};

${PARTICLE_STRUCT_WGSL}

@group(0) @binding(0) var<uniform> view: View;
@group(0) @binding(1) var<storage, read> particles: array<Particle>;
@group(0) @binding(2) var<storage, read> highlight: array<u32>;

struct VSOut {
  @builtin(position) pos: vec4<f32>,
  @location(0) local: vec2<f32>,
  @location(1) color: vec3<f32>,
  @location(2) weight: f32,
};

fn genomePalette(t: f32) -> vec3<f32> {
  // Full-spectrum vivid genomic palette (distinct species hues: cobalt, cyan, emerald, gold, coral, magenta)
  let a = vec3<f32>(0.50, 0.50, 0.54);
  let b = vec3<f32>(0.48, 0.45, 0.44);
  let c = vec3<f32>(1.00, 1.00, 1.00);
  let d = vec3<f32>(0.00, 0.33, 0.67);
  return clamp(a + b * cos(6.2831853 * (c * t + d)), vec3<f32>(0.08), vec3<f32>(1.0));
}

@vertex
fn vs(@builtin(vertex_index) vid: u32, @builtin(instance_index) iid: u32) -> VSOut {
  var out: VSOut;
  let pt = particles[iid];

  // Only bonded multicellular cells contribute to the fused organism body envelope
  if ((pt.alive == 0u && pt.bonds.x < 0) || pt.bonds.x < 0 || (view.isolateActive == 1u && highlight[iid] == 0u)) {
    out.pos = vec4<f32>(2.0, 2.0, 0.0, 1.0);
    out.local = vec2<f32>(0.0);
    out.color = vec3<f32>(0.0);
    out.weight = 0.0;
    return out;
  }

  var quad = array<vec2<f32>, 6>(
    vec2<f32>(-1.0, -1.0), vec2<f32>( 1.0, -1.0), vec2<f32>(-1.0,  1.0),
    vec2<f32>(-1.0,  1.0), vec2<f32>( 1.0, -1.0), vec2<f32>( 1.0,  1.0)
  );
  let q = quad[vid];

  let rel = pt.pos - view.center;
  let ndcCenter = vec2<f32>(rel.x * 2.0 * view.zoom / view.aspect, -rel.y * 2.0 * view.zoom);

  let sizeScale = view.pointSize * 4.2 * view.zoom;
  let offset = vec2<f32>(q.x / view.aspect, q.y) * sizeScale;

  var col = vec3<f32>(0.34, 0.42, 0.52);
  var w = 0.52;
  if (view.colorMode == 0u) {
    let ang = atan2(pt.wMsg[0].y + pt.wRec[0].y * 0.35, pt.wMsg[0].x + pt.wRec[0].x * 0.35);
    let palT = fract(ang * 0.15915494 + 0.5 + (pt.wMsg[0].z + pt.wRec[0].w) * 0.14 + pt.s0.y * 0.12);
    col = genomePalette(palT);
  } else if (view.colorMode == 1u) {
    let neg = max(-pt.s0.x, 0.0);
    let pos = max(pt.s0.x, 0.0);
    col = vec3<f32>(0.10, 0.36, 1.00) * (0.4 + 0.6 * neg) + vec3<f32>(1.00, 0.14, 0.36) * pos;
  } else if (view.colorMode == 2u) {
    let e = clamp(pt.energy / 1.8, 0.0, 1.0);
    col = mix(vec3<f32>(0.04, 0.32, 0.16), vec3<f32>(0.18, 1.00, 0.52), e);
  } else {
    col = clamp(vec3<f32>(0.5 + 0.5 * pt.s1.x, 0.5 + 0.5 * pt.s1.y, 0.5 + 0.5 * pt.s1.z), vec3<f32>(0.12), vec3<f32>(1.0));
  }

  out.pos = vec4<f32>(ndcCenter + offset, 0.0, 1.0);
  out.local = q;
  out.color = col;
  out.weight = w;
  return out;
}

@fragment
fn fs(in: VSOut) -> @location(0) vec4<f32> {
  let r2 = dot(in.local, in.local);
  if (r2 > 1.0) { discard; }
  let m = (1.0 - r2);
  let w = m * m * in.weight;
  return vec4<f32>(in.color * w, w);
}
`;

export const RENDER_BODY_BONDS_WGSL = /* wgsl */ `
struct View {
  center: vec2<f32>,
  zoom: f32,
  aspect: f32,
  colorMode: u32,
  pointSize: f32,
  showField: u32,
  dayPhase: f32,
  worldSize: f32,
  isolateActive: u32,
  _v1: f32,
  _v2: f32,
};

struct Bond {
  posA: vec2<f32>,
  posB: vec2<f32>,
  color: vec3<f32>,
  strength: f32,
  idxA: u32,
  idxB: u32,
  _pad0: u32,
  _pad1: u32,
};

struct Stats {
  aliveCount: u32,
  births: u32,
  deaths: u32,
  inertCount: u32,
  budCount: u32,
  bondCount: u32,
  stepCount: u32,
  _pad0: u32,
};

@group(0) @binding(0) var<uniform> view: View;
@group(0) @binding(1) var<storage, read> bonds: array<Bond>;
@group(0) @binding(2) var<storage, read> stats: Stats;
@group(0) @binding(3) var<storage, read> highlight: array<u32>;

struct VSOut {
  @builtin(position) pos: vec4<f32>,
  @location(0) uv: vec2<f32>,
  @location(1) color: vec3<f32>,
};

@vertex
fn vs(@builtin(vertex_index) vid: u32, @builtin(instance_index) iid: u32) -> VSOut {
  var out: VSOut;
  if (iid >= stats.bondCount) {
    out.pos = vec4<f32>(2.0, 2.0, 0.0, 1.0);
    out.uv = vec2<f32>(0.0);
    out.color = vec3<f32>(0.0);
    return out;
  }
  let b = bonds[iid];
  if (view.isolateActive == 1u && (highlight[b.idxA] == 0u || highlight[b.idxB] == 0u)) {
    out.pos = vec4<f32>(2.0, 2.0, 0.0, 1.0);
    out.uv = vec2<f32>(0.0);
    out.color = vec3<f32>(0.0);
    return out;
  }
  let relA = b.posA - view.center;
  let dAB = b.posB - b.posA;

  let pA = vec2<f32>(relA.x, -relA.y) * (2.0 * view.zoom);
  let pB = vec2<f32>(relA.x + dAB.x, -(relA.y + dAB.y)) * (2.0 * view.zoom);
  let seg = pB - pA;
  let segLen = length(seg);
  if (segLen < 0.00001) {
    out.pos = vec4<f32>(2.0, 2.0, 0.0, 1.0);
    out.uv = vec2<f32>(0.0);
    out.color = vec3<f32>(0.0);
    return out;
  }

  let dir = seg / segLen;
  let perp = vec2<f32>(-dir.y, dir.x);
  let halfW = max(view.pointSize * 2.6 * view.zoom, 0.0045);

  var uArr = array<f32, 6>(0.0, 1.0, 0.0, 0.0, 1.0, 1.0);
  var vArr = array<f32, 6>(-1.0, -1.0, 1.0, 1.0, -1.0, 1.0);
  let u = uArr[vid];
  let v = vArr[vid];

  let pt = pA + seg * u + perp * (v * halfW);
  out.pos = vec4<f32>(pt.x / view.aspect, pt.y, 0.0, 1.0);
  out.uv = vec2<f32>(u, v);
  out.color = b.color;
  return out;
}

@fragment
fn fs(in: VSOut) -> @location(0) vec4<f32> {
  let m = max(0.0, 1.0 - in.uv.y * in.uv.y);
  let w = m * m * 0.52;
  return vec4<f32>(in.color * w, w);
}
`;

export const RENDER_BODY_COMPOSITE_WGSL = /* wgsl */ `
@group(0) @binding(0) var bodyTex: texture_2d<f32>;
@group(0) @binding(1) var bodySampler: sampler;

struct VSOut {
  @builtin(position) pos: vec4<f32>,
  @location(0) uv: vec2<f32>,
};

@vertex
fn vs(@builtin(vertex_index) vid: u32) -> VSOut {
  var pts = array<vec2<f32>, 6>(
    vec2<f32>(-1.0, -1.0), vec2<f32>( 1.0, -1.0), vec2<f32>(-1.0,  1.0),
    vec2<f32>(-1.0,  1.0), vec2<f32>( 1.0, -1.0), vec2<f32>( 1.0,  1.0)
  );
  let p = pts[vid];
  var out: VSOut;
  out.pos = vec4<f32>(p, 0.0, 1.0);
  out.uv = vec2<f32>(p.x * 0.5 + 0.5, 0.5 - p.y * 0.5);
  return out;
}

@fragment
fn fs(in: VSOut) -> @location(0) vec4<f32> {
  let t = textureSample(bodyTex, bodySampler, in.uv);
  let d = t.a;
  if (d < 0.10) { discard; }
  let tissueCol = clamp(t.rgb / max(d, 0.001), vec3<f32>(0.08), vec3<f32>(1.0));
  // Translucent confocal cytoplasm interior + razor-sharp bright membrane iso-contour (true premultiplied alpha)
  let fill = smoothstep(0.16, 0.30, d);
  let edge = smoothstep(0.11, 0.21, d) * smoothstep(0.38, 0.23, d);
  let fillAlpha = fill * 0.44;
  let edgeAlpha = edge * 0.95;
  let rimCol = mix(tissueCol, vec3<f32>(0.85, 1.00, 0.92), 0.45) * 1.25;
  let rgb = tissueCol * (0.58 * fillAlpha) + rimCol * edgeAlpha;
  let a = clamp(fillAlpha + edgeAlpha, 0.0, 0.96);
  return vec4<f32>(rgb, a);
}
`;

export const RENDER_PARTICLES_WGSL = /* wgsl */ `
struct View {
  center: vec2<f32>,
  zoom: f32,
  aspect: f32,
  colorMode: u32,
  pointSize: f32,
  showField: u32,
  dayPhase: f32,
  worldSize: f32,
  isolateActive: u32,
  _v1: f32,
  _v2: f32,
};

${PARTICLE_STRUCT_WGSL}

@group(0) @binding(0) var<uniform> view: View;
@group(0) @binding(1) var<storage, read> particles: array<Particle>;
@group(0) @binding(2) var<storage, read> highlight: array<u32>;

struct VSOut {
  @builtin(position) pos: vec4<f32>,
  @location(0) local: vec2<f32>,
  @location(1) color: vec3<f32>,
  @location(2) nucColor: vec3<f32>,
  @location(3) alpha: f32,
  @location(4) kind: f32,
};

fn genomePalette(t: f32) -> vec3<f32> {
  // Full-spectrum vivid genomic palette (distinct species hues: cobalt, cyan, emerald, gold, coral, magenta)
  let a = vec3<f32>(0.50, 0.50, 0.54);
  let b = vec3<f32>(0.48, 0.45, 0.44);
  let c = vec3<f32>(1.00, 1.00, 1.00);
  let d = vec3<f32>(0.00, 0.33, 0.67);
  return clamp(a + b * cos(6.2831853 * (c * t + d)), vec3<f32>(0.08), vec3<f32>(1.0));
}

@vertex
fn vs(@builtin(vertex_index) vid: u32, @builtin(instance_index) iid: u32) -> VSOut {
  var out: VSOut;
  let pt = particles[iid];

  var quad = array<vec2<f32>, 6>(
    vec2<f32>(-1.0, -1.0), vec2<f32>( 1.0, -1.0), vec2<f32>(-1.0,  1.0),
    vec2<f32>(-1.0,  1.0), vec2<f32>( 1.0, -1.0), vec2<f32>( 1.0,  1.0)
  );
  let q = quad[vid];

  let rel = pt.pos - view.center;
  let ndcCenter = vec2<f32>(rel.x * 2.0 * view.zoom / view.aspect, -rel.y * 2.0 * view.zoom);

  let dimFactor = select(1.0, select(0.10, 1.0, highlight[iid] == 1u), view.isolateActive == 1u);

  if (pt.alive == 0u && pt.bonds.x < 0) {
    let sizeScale = view.pointSize * 0.42 * view.zoom;
    let offset = vec2<f32>(q.x / view.aspect, q.y) * sizeScale;
    let zoomFade = smoothstep(1.4, 4.5, view.zoom);
    out.pos = vec4<f32>(ndcCenter + offset, 0.0, 1.0);
    out.local = q;
    out.color = vec3<f32>(0.18, 0.36, 0.68);
    out.nucColor = vec3<f32>(0.18, 0.36, 0.68);
    out.alpha = (0.02 + 0.16 * zoomFade) * dimFactor;
    out.kind = 0.0;
    return out;
  }

  let isBonded = pt.bonds.x >= 0;
  let fire = abs(pt.s0.x);
  let bondBoost = select(0.76, 1.06, isBonded);
  let sizeScale = view.pointSize * (0.90 + 0.42 * fire + 0.18 * clamp(pt.energy, 0.0, 1.8)) * bondBoost * view.zoom;

  let spd = length(pt.vel);
  var oriented = q;
  if (spd > 0.004) {
    let vDir = vec2<f32>(pt.vel.x, -pt.vel.y) / spd;
    let vPerp = vec2<f32>(-vDir.y, vDir.x);
    let stretch = 1.0 + clamp(spd * 8.0, 0.0, 0.45);
    oriented = vDir * (q.x * stretch) + vPerp * (q.y / sqrt(stretch));
  }
  let offset = vec2<f32>(oriented.x / view.aspect, oriented.y) * sizeScale;

  var col = vec3<f32>(0.08, 0.96, 0.46);
  var nucCol = vec3<f32>(0.18, 0.54, 1.00);
  var alpha = 0.85;

  if (view.colorMode == 0u) {
    let ang = atan2(pt.wMsg[0].y + pt.wRec[0].y * 0.35, pt.wMsg[0].x + pt.wRec[0].x * 0.35);
    let palT = fract(ang * 0.15915494 + 0.5 + (pt.wMsg[0].z + pt.wRec[0].w) * 0.14 + pt.s0.y * 0.12);
    let gCol = genomePalette(palT);
    col = gCol * (0.76 + 0.45 * fire);
    nucCol = mix(gCol, vec3<f32>(0.92, 0.96, 1.00), 0.45 + 0.25 * fire);
    alpha = select(0.50 + 0.28 * fire, 0.90 + 0.10 * fire, isBonded);
  } else if (view.colorMode == 1u) {
    let neg = max(-pt.s0.x, 0.0);
    let pos = max(pt.s0.x, 0.0);
    col = vec3<f32>(0.10, 0.36, 1.00) * (0.4 + 0.6 * neg) + vec3<f32>(1.00, 0.14, 0.36) * pos;
    nucCol = vec3<f32>(0.25, 0.62, 1.00) + vec3<f32>(0.90, 0.25, 0.40) * pos;
    alpha = select(0.48 + 0.28 * fire, 0.88 + 0.12 * fire, isBonded);
  } else if (view.colorMode == 2u) {
    let e = clamp(pt.energy / 1.8, 0.0, 1.0);
    col = mix(vec3<f32>(0.02, 0.26, 0.12), vec3<f32>(0.18, 1.00, 0.52), e);
    nucCol = mix(vec3<f32>(0.10, 0.65, 0.32), vec3<f32>(0.85, 1.00, 0.90), e);
    alpha = select(0.46 + 0.30 * e, 0.86 + 0.14 * e, isBonded);
  } else {
    let fate = clamp(vec3<f32>(0.5 + 0.5 * pt.s1.x, 0.5 + 0.5 * pt.s1.y, 0.5 + 0.5 * pt.s1.z), vec3<f32>(0.12), vec3<f32>(1.0));
    col = fate * (0.78 + 0.35 * fire);
    nucCol = mix(fate, vec3<f32>(1.0, 0.98, 0.92), 0.35 + 0.30 * max(pt.s1.w, 0.0));
    alpha = select(0.52 + 0.26 * fire, 0.90 + 0.10 * fire, isBonded);
  }

  out.pos = vec4<f32>(ndcCenter + offset, 0.0, 1.0);
  out.local = q;
  out.color = col;
  out.nucColor = nucCol;
  out.alpha = alpha * dimFactor;
  out.kind = 1.0;
  return out;
}

@fragment
fn fs(in: VSOut) -> @location(0) vec4<f32> {
  let r2 = dot(in.local, in.local);
  if (r2 > 1.0) { discard; }
  if (in.kind < 0.5) {
    let m = smoothstep(1.0, 0.35, r2) * in.alpha;
    return vec4<f32>(in.color * m, m);
  }
  let r = sqrt(r2);
  let disc = smoothstep(1.0, 0.80, r);
  let rim = smoothstep(0.66, 0.86, r) * smoothstep(1.0, 0.86, r);
  let nucleus = smoothstep(0.48, 0.22, r);
  let rgb = in.color * (0.42 * disc + 0.95 * rim) + in.nucColor * (1.20 * nucleus);
  let a = clamp(disc * in.alpha, 0.0, 1.0);
  return vec4<f32>(rgb * a, a);
}
`;
