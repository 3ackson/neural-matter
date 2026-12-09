#!/usr/bin/env node
// Zero-dependency headless WebGPU experiment runner for Neural Matter v10.
// Uses macOS Google Chrome (Metal WebGPU) + native Node fetch & WebSocket CDP.
//
// Usage:
//   node experiment.mjs --mode pbt     --puzzle gate --gens 25 --steps 3000 --out lineage-gate.json
//   node experiment.mjs --mode replay  --in lineage-gate.json --out evolution-reel.webm
//   node experiment.mjs --mode islands --puzzle gate --gens 8  --steps 3000 --out best-gate.json
//   node experiment.mjs --mode sweep   --puzzle maze --steps 8000
//   node experiment.mjs --mode evolve  --puzzle gate --steps 6000

import http from 'node:http';
import fs from 'node:fs';
import path from 'node:path';
import { spawn } from 'node:child_process';
import { fileURLToPath } from 'node:url';

const __dirname = path.dirname(fileURLToPath(import.meta.url));
const CHROME_PATH = process.env.CHROME_PATH || '/Applications/Google Chrome.app/Contents/MacOS/Google Chrome';

// Parse CLI args
const args = {};
for (let i = 2; i < process.argv.length; i++) {
  if (process.argv[i].startsWith('--')) {
    const k = process.argv[i].slice(2);
    const v = process.argv[i + 1] && !process.argv[i + 1].startsWith('--') ? process.argv[++i] : 'true';
    args[k] = v;
  }
}
const MODE = args.mode || 'sweep';       // 'sweep' | 'evolve' | 'islands'
const PUZZLE = args.puzzle || 'gate';    // 'maze' | 'gate'
const STEPS = Number(args.steps || 6000);
const GENS = Number(args.gens || 8);
const MUT = Number(args.mut || 0.04);
const START_SUN = Number(args.sun || 0.24);
const WORLD_SIZE = Number(args.world || 0.25);
const SAMPLE_EVERY = Number(args.sample || 500);
const PUZZLE_ID = PUZZLE === 'gate' ? 2 : 1;

const MIME = {
  '.html': 'text/html; charset=utf-8',
  '.js': 'application/javascript; charset=utf-8',
  '.mjs': 'application/javascript; charset=utf-8',
  '.css': 'text/css; charset=utf-8',
  '.json': 'application/json; charset=utf-8',
};

function startStaticServer(rootDir) {
  return new Promise((resolve) => {
    const server = http.createServer((req, res) => {
      const cleanUrl = (req.url || '/').split('?')[0];
      if (req.method === 'POST' && cleanUrl === '/__save_snapshot') {
        const targetName = path.basename(new URL(req.url, 'http://localhost').searchParams.get('name') || 'overnight-latest.bin');
        const dstPath = path.join(rootDir, targetName);
        const tmpPath = `${dstPath}.tmp`;
        const ws = fs.createWriteStream(tmpPath);
        req.pipe(ws);
        ws.on('finish', () => {
          try {
            fs.renameSync(tmpPath, dstPath);
            res.writeHead(200, { 'Content-Type': 'application/json' });
            res.end(JSON.stringify({ ok: true, path: dstPath }));
          } catch (e) {
            res.writeHead(500);
            res.end(String(e));
          }
        });
        ws.on('error', (e) => { res.writeHead(500); res.end(String(e)); });
        return;
      }
      if (req.method === 'POST' && cleanUrl === '/__save_frame') {
        const name = path.basename(new URL(req.url, 'http://localhost').searchParams.get('name') || 'frame.png');
        const dir = path.join(rootDir, 'overnight-frames');
        if (!fs.existsSync(dir)) fs.mkdirSync(dir, { recursive: true });
        const dstPath = path.join(dir, name);
        const ws = fs.createWriteStream(dstPath);
        req.pipe(ws);
        ws.on('finish', () => { res.writeHead(200); res.end('ok'); });
        ws.on('error', (e) => { res.writeHead(500); res.end(String(e)); });
        return;
      }
      const filePath = path.join(rootDir, cleanUrl === '/' ? 'index.html' : cleanUrl);
      if (!filePath.startsWith(rootDir) || !fs.existsSync(filePath)) {
        res.writeHead(404);
        res.end('Not found');
        return;
      }
      const ext = path.extname(filePath);
      res.writeHead(200, { 'Content-Type': MIME[ext] || 'application/octet-stream' });
      fs.createReadStream(filePath).pipe(res);
    });
    server.listen(0, '127.0.0.1', () => {
      resolve({ server, port: server.address().port });
    });
  });
}

async function launchChrome(url) {
  const port = 9222 + Math.floor(Math.random() * 500);
  const proc = spawn(CHROME_PATH, [
    '--headless=new',
    '--no-first-run',
    '--no-default-browser-check',
    '--enable-unsafe-webgpu',
    '--use-angle=metal',
    '--enable-features=Vulkan,UseSkiaRenderer',
    '--disable-gpu-sandbox',
    `--remote-debugging-port=${port}`,
    '--window-size=640,640',
    url,
  ], { stdio: ['ignore', 'ignore', 'ignore'] });

  let wsUrl = null;
  for (let tries = 0; tries < 60; tries++) {
    await new Promise((r) => setTimeout(r, 150));
    try {
      const res = await fetch(`http://127.0.0.1:${port}/json`);
      const targets = await res.json();
      const page = targets.find((t) => t.type === 'page' && t.webSocketDebuggerUrl);
      if (page) {
        wsUrl = page.webSocketDebuggerUrl;
        break;
      }
    } catch {
      // waiting for Chrome to start
    }
  }
  if (!wsUrl) {
    proc.kill('SIGKILL');
    throw new Error('Could not connect to Chrome DevTools Protocol.');
  }
  return { proc, wsUrl };
}

class CDPClient {
  constructor(wsUrl) {
    this.ws = new WebSocket(wsUrl);
    this.id = 0;
    this.pending = new Map();
    this.ready = new Promise((resolve, reject) => {
      this.ws.addEventListener('open', resolve);
      this.ws.addEventListener('error', reject);
    });
    const rejectAll = (reason) => {
      for (const { reject } of this.pending.values()) reject(reason);
      this.pending.clear();
    };
    this.ws.addEventListener('close', () => rejectAll(new Error('CDP WebSocket closed unexpectedly.')));
    this.ws.addEventListener('error', () => rejectAll(new Error('CDP WebSocket error.')));
    this.ws.addEventListener('message', (ev) => {
      const msg = JSON.parse(ev.data.toString());
      if (msg.id && this.pending.has(msg.id)) {
        const { resolve, reject } = this.pending.get(msg.id);
        this.pending.delete(msg.id);
        if (msg.error) reject(new Error(msg.error.message));
        else resolve(msg.result);
      }
    });
  }

  send(method, params = {}) {
    const id = ++this.id;
    return new Promise((resolve, reject) => {
      this.pending.set(id, { resolve, reject });
      this.ws.send(JSON.stringify({ id, method, params }));
    });
  }

  async evalAsync(expr) {
    const res = await this.send('Runtime.evaluate', {
      expression: `(async () => { ${expr} })()`,
      awaitPromise: true,
      returnByValue: true,
    });
    if (res.exceptionDetails) {
      throw new Error(res.exceptionDetails.exception?.description || res.exceptionDetails.text);
    }
    return res.result?.value;
  }

  close() {
    this.ws.close();
  }
}

async function runTrial(cdp, { sun, mut, steps, puzzleId, worldSize, seedGenomes = null, seedJitter = 0.03 }) {
  const payload = JSON.stringify({ sun, mut, steps, puzzleId, worldSize, sampleEvery: SAMPLE_EVERY, seedGenomes, seedJitter });
  return cdp.evalAsync(`
    const cfg = ${payload};
    const sim = window.sim;
    sim.paused = true;
    sim.tileMode = 0;
    sim.setWorldSize(cfg.worldSize);
    sim.puzzleMode = cfg.puzzleId;
    sim.config.sunAbundance = cfg.sun;
    sim.config.mutationScale = cfg.mut;
    sim.config.dayNight = 0;
    sim.config.spawnRate = 0;
    sim.reset(cfg.seedGenomes, cfg.seedJitter);

    let done = 0;
    let firstGoalCellStep = -1;
    let firstGoalOrgStep = -1;
    let firstBridgeStep = -1;
    let peakGoalCells = 0, peakGoalOrgs = 0, peakProg = 0;
    let peakPlate = 0, peakVent = 0, peakBridge = 0;
    let sustainedGoalSamples = 0, sustainedBridgeSamples = 0;
    let bestWinners = [];
    let bestWinnersSolved = false;

    const burst = 64;
    let nextSample = cfg.sampleEvery;
    while (done < cfg.steps) {
      const n = Math.min(burst, cfg.steps - done);
      sim.stepOnly(n);
      done += n;
      if (done >= nextSample || done >= cfg.steps) {
        await sim.device.queue.onSubmittedWorkDone();
        while (sim._readingOrgs) await new Promise((r) => setTimeout(r, 4));
        await sim.readStats();
        await sim.analyzeOrganisms(true);
        const ps = sim.puzzleStats;
        if (ps.goalCells > 0 && firstGoalCellStep < 0) firstGoalCellStep = done;
        if (ps.goalOrgs > 0 && firstGoalOrgStep < 0) firstGoalOrgStep = done;
        if (ps.bridgeOrgs > 0 && firstBridgeStep < 0) firstBridgeStep = done;
        if (ps.goalCells > peakGoalCells) peakGoalCells = ps.goalCells;
        if (ps.goalOrgs > peakGoalOrgs) peakGoalOrgs = ps.goalOrgs;
        if (ps.maxProgress > peakProg) peakProg = ps.maxProgress;
        if (ps.plateCells > peakPlate) peakPlate = ps.plateCells;
        if (ps.ventCells > peakVent) peakVent = ps.ventCells;
        if (ps.bridgeOrgs > peakBridge) peakBridge = ps.bridgeOrgs;
        if (ps.goalOrgs > 0) sustainedGoalSamples++;
        if (ps.bridgeOrgs > 0) sustainedBridgeSamples++;
        if (ps.winners && ps.winners.length > 0) {
          const sampleSolved = (cfg.puzzleId === 1 && ps.goalOrgs > 0) || (cfg.puzzleId === 2 && ps.bridgeOrgs > 0);
          if (sampleSolved || !bestWinnersSolved) {
            bestWinners = ps.winners;
            if (sampleSolved) bestWinnersSolved = true;
          }
        }
        nextSample += cfg.sampleEvery;
        if (sim.stats.alive === 0) break;
      }
    }
    return {
      sun: cfg.sun,
      mut: cfg.mut,
      stepsRun: done,
      alive: sim.stats.alive,
      orgs: sim.orgStats.count,
      species: sim.speciesStats.count,
      shannon: Number(sim.speciesStats.shannon.toFixed(3)),
      firstGoalCellStep,
      firstGoalOrgStep,
      firstBridgeStep,
      peakGoalCells,
      peakGoalOrgs,
      peakProg: Number(peakProg.toFixed(3)),
      peakPlate,
      peakVent,
      peakBridge,
      sustainedGoalSamples,
      sustainedBridgeSamples,
      winners: bestWinners.slice(0, 6),
    };
  `);
}

async function runIslandGen(cdp, { sun, mut, steps, puzzleId, perTilePools = null, seedJitter = 0.03 }) {
  const payload = JSON.stringify({ sun, mut, steps, puzzleId, sampleEvery: SAMPLE_EVERY, perTilePools, seedJitter });
  return cdp.evalAsync(`
    const cfg = ${payload};
    const sim = window.sim;
    sim.paused = true;
    sim.tileMode = 1;
    sim.puzzleMode = cfg.puzzleId;
    sim.config.sunAbundance = cfg.sun;
    sim.config.mutationScale = cfg.mut;
    sim.config.dayNight = 0;
    sim.config.spawnRate = 0;
    sim.tileSun.fill(cfg.sun);
    // Spread mutation slightly around cfg.mut across the 16 islands (0.5x .. 1.5x) for built-in exploration
    for (let t = 0; t < 16; t++) {
      const f = 0.5 + (t / 15) * 1.0;
      sim.tileMut[t] = Math.max(0.004, Math.min(0.12, cfg.mut * f));
    }
    sim.reset(cfg.perTilePools ? { perTile: cfg.perTilePools } : null, cfg.seedJitter);

    const tileBest = Array.from({ length: 16 }, (_, t) => ({
      tileId: t,
      solved: false,
      solvedSamples: 0,
      solvedAtFinal: false,
      firstSolveStep: -1,
      peakBridge: 0,
      peakGoalOrgs: 0,
      peakProg: 0,
      peakPlate: 0,
      peakVent: 0,
      bestScore: -1,
      bestWinners: [],
    }));

    const burst = 8;
    let done = 0;
    let nextSample = cfg.sampleEvery;
    while (done < cfg.steps) {
      const n = Math.min(burst, cfg.steps - done);
      sim.stepOnly(n);
      done += n;
      if (done % 64 === 0) await sim.device.queue.onSubmittedWorkDone();
      if (done >= nextSample || done >= cfg.steps) {
        const isFinal = done >= cfg.steps;
        await sim.device.queue.onSubmittedWorkDone();
        while (sim._readingOrgs) await new Promise((r) => setTimeout(r, 4));
        await sim.analyzePuzzleFast(isFinal);
        const ptArr = sim.puzzleStats?.perTile;
        if (ptArr) {
          for (let t = 0; t < 16; t++) {
            const pt = ptArr[t];
            const tb = tileBest[t];
            if (pt.bridgeOrgs > tb.peakBridge) tb.peakBridge = pt.bridgeOrgs;
            if (pt.goalOrgs > tb.peakGoalOrgs) tb.peakGoalOrgs = pt.goalOrgs;
            if (pt.maxProgress > tb.peakProg) tb.peakProg = pt.maxProgress;
            if (pt.plateCells > tb.peakPlate) tb.peakPlate = pt.plateCells;
            if (pt.ventCells > tb.peakVent) tb.peakVent = pt.ventCells;
            const solvedNow = (cfg.puzzleId === 1 && pt.goalOrgs > 0) || (cfg.puzzleId === 2 && pt.bridgeOrgs > 0);
            if (solvedNow) {
              tb.solvedSamples++;
              if (tb.firstSolveStep < 0) tb.firstSolveStep = done;
              if (isFinal) tb.solvedAtFinal = true;
            }
            const score = solvedNow
              ? 1000 + tb.solvedSamples * 120 + (cfg.steps - tb.firstSolveStep) * 0.1 + (cfg.puzzleId === 2 ? pt.bridgeOrgs * 50 : pt.goalOrgs * 50)
              : (cfg.puzzleId === 2 ? Math.min(pt.plateCells, pt.ventCells) * 5 + pt.plateCells + pt.ventCells : pt.maxProgress * 100);
            if (pt.winners && pt.winners.length > 0 && (solvedNow ? (!tb.bestWinners.some((w) => w.solved) || score >= tb.bestScore) : (!tb.bestWinners.some((w) => w.solved) && score > tb.bestScore))) {
              tb.bestScore = score;
              tb.bestWinners = pt.winners.map((w) => ({ size: w.size, diffIdx: w.diffIdx, solved: !!w.solved, cellGenomes: w.cellGenomes, genome: w.genome }));
            }
          }
        }
        nextSample += cfg.sampleEvery;
        if (sim.stats.alive === 0) break;
      }
    }
    for (let t = 0; t < 16; t++) {
      const tb = tileBest[t];
      tb.solved = tb.solvedSamples >= 2 || tb.solvedAtFinal;
    }
    return {
      sun: cfg.sun,
      mut: cfg.mut,
      stepsRun: done,
      alive: sim.stats.alive,
      orgs: sim.orgStats.count,
      solvedTiles: tileBest.filter((t) => t.solved).length,
      tiles: tileBest,
    };
  `);
}

// Block-level crossover + sparse mutation for 148-float v11b 8D neural genomes
function reproduceGenome(gA, gB, crossRate, jitter) {
  const useCross = gB && Math.random() < crossRate;
  const out = new Array(148);
  const pick = (lo, hi) => {
    const src = (useCross && Math.random() < 0.5) ? gB : gA;
    for (let m = lo; m < hi; m++) out[m] = src[m] ?? 0;
  };
  pick(0, 32);    // W_rec rows 0..3
  pick(32, 64);   // W_rec rows 4..7
  pick(64, 96);   // W_msg rows 0..3
  pick(96, 128);  // W_msg rows 4..7
  pick(128, 136); // bias0..1
  pick(136, 144); // wEnv0..1
  const mutA = (gA.length >= 145 && Number.isFinite(gA[144])) ? gA[144] : 0.04;
  const mutB = (gB && gB.length >= 145 && Number.isFinite(gB[144])) ? gB[144] : mutA;
  out[144] = Math.max(0.002, Math.min(0.35, ((useCross && Math.random() < 0.5) ? mutB : mutA) * Math.exp((Math.random() * 2 - 1) * 0.25)));
  const pmA = (gA.length >= 146 && Number.isFinite(gA[145])) ? gA[145] : 0.16;
  const pmB = (gB && gB.length >= 146 && Number.isFinite(gB[145])) ? gB[145] : pmA;
  out[145] = Math.max(0.04, Math.min(0.50, ((useCross && Math.random() < 0.5) ? pmB : pmA) * Math.exp((Math.random() * 2 - 1) * 0.20)));
  out[146] = ((useCross && Math.random() < 0.5) ? gB[146] : gA[146]) ?? 0;
  out[147] = ((useCross && Math.random() < 0.5) ? gB[147] : gA[147]) ?? 1.0;
  for (let m = 0; m < 148; m++) {
    if (m === 144 || m === 145) continue;
    if (Math.random() < 0.18) out[m] += (Math.random() * 2 - 1) * jitter;
  }
  out[147] = Math.max(0.2, Math.min(2.0, out[147]));
  return out;
}

function breedIslands(tiles, jitter = 0.015) {
  // Never mix unsolved islands into elites when any island solved
  const withWinners = tiles.filter((t) => t.bestWinners && t.bestWinners.length > 0);
  const solvedOnly = withWinners.filter((t) => t.solved);
  const poolSource = solvedOnly.length > 0 ? solvedOnly : withWinners;
  const ranked = [...poolSource].sort((a, b) => (Number(b.solved) - Number(a.solved)) || (b.bestScore - a.bestScore));
  if (ranked.length === 0) return { perTilePools: null, bestGenome: null };

  const extractPool = (t) => t.bestWinners.flatMap((w) => w.cellGenomes || (w.genome ? [w.genome] : [])).slice(0, 24);
  const elitePools = ranked.slice(0, 6).map(extractPool).filter((p) => p.length > 0);
  if (elitePools.length === 0) return { perTilePools: null, bestGenome: null };

  // 16 islands:
  //   0..3:  top elites preserved clonally
  //   4..13: module-preserving crossover/mutation between elites
  //   14..15: fresh random-soup explorer islands (prevent premature convergence)
  const perTilePools = new Array(16).fill(null);
  for (let t = 0; t < 4; t++) {
    perTilePools[t] = elitePools[t % elitePools.length];
  }
  for (let t = 4; t < 14; t++) {
    const pA = elitePools[Math.floor(Math.random() * elitePools.length)];
    const pB = elitePools[Math.floor(Math.random() * elitePools.length)];
    const pool = [];
    for (let k = 0; k < 20; k++) {
      pool.push(reproduceGenome(pA[Math.floor(Math.random() * pA.length)], pB[Math.floor(Math.random() * pB.length)], 0.35, jitter));
    }
    perTilePools[t] = pool;
  }
  return { perTilePools, bestGenome: elitePools[0][0] };
}

async function runPBTGen(cdp, { islands, steps, puzzleId, rngSeed }) {
  const payload = JSON.stringify({
    suns: islands.map((x) => x.sun),
    muts: islands.map((x) => x.mut),
    jitters: islands.map((x) => x.jitter),
    pools: islands.map((x) => x.pool),
    steps,
    puzzleId,
    sampleEvery: SAMPLE_EVERY,
    rngSeed,
  });
  return cdp.evalAsync(`
    const cfg = ${payload};
    const sim = window.sim;
    sim.paused = true;
    sim.tileMode = 1;
    sim.puzzleMode = cfg.puzzleId;
    sim.config.dayNight = 0;
    sim.config.spawnRate = 0;
    for (let t = 0; t < 16; t++) {
      sim.tileSun[t] = cfg.suns[t];
      sim.tileMut[t] = cfg.muts[t];
    }
    sim.reset({ perTile: cfg.pools, perTileJitter: cfg.jitters }, 0.015, cfg.rngSeed);

    const tileBest = Array.from({ length: 16 }, (_, t) => ({
      tileId: t,
      sun: cfg.suns[t],
      mut: cfg.muts[t],
      jitter: cfg.jitters[t],
      solved: false,
      solvedSamples: 0,
      solvedAtFinal: false,
      firstSolveStep: -1,
      peakBridge: 0,
      peakGoalOrgs: 0,
      peakProg: 0,
      peakPlate: 0,
      peakVent: 0,
      bestSize: 0,
      bestDiff: 0,
      bestScore: -1,
      bestWinners: [],
    }));

    const burst = 8;
    let done = 0;
    let nextSample = cfg.sampleEvery;
    while (done < cfg.steps) {
      const n = Math.min(burst, cfg.steps - done);
      sim.stepOnly(n);
      done += n;
      if (done % 64 === 0) await sim.device.queue.onSubmittedWorkDone();
      if (done >= nextSample || done >= cfg.steps) {
        const isFinal = done >= cfg.steps;
        await sim.device.queue.onSubmittedWorkDone();
        while (sim._readingOrgs) await new Promise((r) => setTimeout(r, 4));
        await sim.analyzePuzzleFast(isFinal);
        const ptArr = sim.puzzleStats?.perTile;
        if (ptArr) {
          for (let t = 0; t < 16; t++) {
            const pt = ptArr[t];
            const tb = tileBest[t];
            if (pt.bridgeOrgs > tb.peakBridge) tb.peakBridge = pt.bridgeOrgs;
            if (pt.goalOrgs > tb.peakGoalOrgs) tb.peakGoalOrgs = pt.goalOrgs;
            if (pt.maxProgress > tb.peakProg) tb.peakProg = pt.maxProgress;
            if (pt.plateCells > tb.peakPlate) tb.peakPlate = pt.plateCells;
            if (pt.ventCells > tb.peakVent) tb.peakVent = pt.ventCells;
            const solvedNow = (cfg.puzzleId === 1 && pt.goalOrgs > 0) || (cfg.puzzleId === 2 && pt.bridgeOrgs > 0);
            if (solvedNow) {
              tb.solvedSamples++;
              if (tb.firstSolveStep < 0) tb.firstSolveStep = done;
              if (isFinal) tb.solvedAtFinal = true;
            }
            // Bitter-Lesson mastery score: lower sunlight, sustained colonization, speed
            const sunBonus = (0.32 - tb.sun) * 4000;
            const score = solvedNow
              ? 2000 + sunBonus + tb.solvedSamples * 120 + (cfg.steps - tb.firstSolveStep) * 0.15 + (cfg.puzzleId === 2 ? pt.bridgeOrgs * 35 : pt.goalOrgs * 35)
              : (cfg.puzzleId === 2 ? Math.min(pt.plateCells, pt.ventCells) * 6 + pt.plateCells + pt.ventCells : pt.maxProgress * 120);
            if (pt.winners && pt.winners.length > 0 && (solvedNow ? (!tb.bestWinners.some((w) => w.solved) || score >= tb.bestScore) : (!tb.bestWinners.some((w) => w.solved) && score > tb.bestScore))) {
              tb.bestScore = score;
              tb.bestSize = pt.winners[0].size || 0;
              tb.bestDiff = pt.winners[0].diffIdx || 0;
              tb.bestWinners = pt.winners.map((w) => ({ size: w.size, diffIdx: w.diffIdx, solved: !!w.solved, cellGenomes: w.cellGenomes, genome: w.genome }));
            }
          }
        }
        nextSample += cfg.sampleEvery;
        if (sim.stats.alive === 0) break;
      }
    }
    // Require sustained solve (>= 2 samples or intact at final sample) to reject 1-frame transient drift
    for (let t = 0; t < 16; t++) {
      const tb = tileBest[t];
      tb.solved = tb.solvedSamples >= 2 || tb.solvedAtFinal;
      if (!tb.solved && tb.bestScore >= 2000) {
        tb.bestScore = cfg.puzzleId === 2
          ? Math.min(tb.peakPlate, tb.peakVent) * 6 + tb.peakPlate + tb.peakVent
          : tb.peakProg * 120;
      }
    }
    return {
      stepsRun: done,
      alive: sim.stats.alive,
      orgs: sim.orgStats.count,
      solvedTiles: tileBest.filter((t) => t.solved).length,
      tiles: tileBest,
    };
  `);
}

function pbtStep(islands, tileResults, nextGen) {
  const clamp = (v, lo, hi) => Math.max(lo, Math.min(hi, v));
  const round3 = (v) => Math.round(v * 1000) / 1000;
  const round4 = (v) => Math.round(v * 10000) / 10000;
  const extractPool = (tb) => (tb.bestWinners || []).flatMap((w) => w.cellGenomes || (w.genome ? [w.genome] : [])).slice(0, 24);
  const reproducePool = (pA, pB, rate, jit) => {
    const out = [];
    for (let k = 0; k < 20; k++) {
      const gA = pA[Math.floor(Math.random() * pA.length)];
      const gB = pB ? pB[Math.floor(Math.random() * pB.length)] : null;
      out.push(reproduceGenome(gA, gB, rate, jit));
    }
    return out;
  };

  const candidates = tileResults
    .map((tb, idx) => ({ tb, hp: islands[idx], pool: extractPool(tb) }))
    .filter((r) => r.pool.length > 0);
  // Strict elite isolation: if any islands achieved sustained solves, NEVER contaminate elites with unsolved failures
  const solvedCandidates = candidates.filter((r) => r.tb.solved);
  const eliteSource = solvedCandidates.length > 0 ? solvedCandidates : candidates;
  const ranked = eliteSource.sort((a, b) => (Number(b.tb.solved) - Number(a.tb.solved)) || (b.tb.bestScore - a.tb.bestScore));

  const elites = ranked.slice(0, 4);
  if (elites.length === 0) {
    // All extinct -> raise sunlight & slightly raise mutation within heritable range
    return islands.map((hp, i) => ({
      nodeId: `g${nextGen}_t${i}`,
      parentId: hp.nodeId,
      sun: round3(clamp(hp.sun + 0.02, 0.05, 0.30)),
      mut: round4(clamp(hp.mut * 1.2, 0.008, 0.12)),
      jitter: round4(clamp(hp.jitter * 1.15, 0.002, 0.03)),
      crossRate: hp.crossRate,
      pool: null,
    }));
  }

  const next = new Array(16);
  // 0..1: Consolidation elites — hold exact sun to verify repeatability across new RNG seeds
  for (let i = 0; i < 2; i++) {
    const e = elites[i % elites.length];
    next[i] = {
      nodeId: `g${nextGen}_t${i}`,
      parentId: e.hp.nodeId,
      sun: round3(e.hp.sun),
      mut: round4(clamp(e.hp.mut * (e.tb.solved ? 0.90 : 1.10), 0.004, 0.12)),
      jitter: round4(clamp(e.hp.jitter * (e.tb.solved ? 0.90 : 1.10), 0.002, 0.03)),
      crossRate: e.hp.crossRate,
      pool: e.pool,
    };
  }
  // 2..5: Curriculum elites — push solved elites to lower sunlight
  for (let i = 2; i < 6; i++) {
    const e = elites[i % elites.length];
    next[i] = {
      nodeId: `g${nextGen}_t${i}`,
      parentId: e.hp.nodeId,
      sun: round3(clamp(e.tb.solved ? e.hp.sun - (0.010 + Math.random() * 0.015) : e.hp.sun + 0.01, 0.04, 0.30)),
      mut: round4(clamp(e.hp.mut * (e.tb.solved ? 0.85 : 1.15), 0.004, 0.12)),
      jitter: round4(clamp(e.hp.jitter * (e.tb.solved ? 0.85 : 1.15), 0.002, 0.03)),
      crossRate: e.hp.crossRate,
      pool: e.pool,
    };
  }
  // 6..13: PBT Exploit + Explore — perturb hyperparams & module-preserving reproduction
  for (let i = 6; i < 14; i++) {
    const p1 = elites[Math.floor(Math.random() * elites.length)];
    const p2 = elites[Math.floor(Math.random() * elites.length)];
    const mutFactor = 0.7 + Math.random() * 0.6; // 0.7x .. 1.3x
    const jitFactor = 0.7 + Math.random() * 0.6;
    // Half consolidate near parent sun, half push harder
    const sunDelta = p1.tb.solved
      ? (i < 10 ? -(Math.random() * 0.012) : -(0.010 + Math.random() * 0.020))
      : (Math.random() * 0.025 - 0.005);
    const crossRate = clamp(p1.hp.crossRate + (Math.random() * 0.2 - 0.1), 0.05, 0.60);
    const jitter = round4(clamp(p1.hp.jitter * jitFactor, 0.002, 0.03));
    next[i] = {
      nodeId: `g${nextGen}_t${i}`,
      parentId: p1.hp.nodeId,
      sun: round3(clamp(p1.hp.sun + sunDelta, 0.04, 0.30)),
      mut: round4(clamp(p1.hp.mut * mutFactor, 0.004, 0.12)),
      jitter,
      crossRate,
      pool: reproducePool(p1.pool, p2.pool, crossRate, jitter),
    };
  }
  // 14..15: Fresh random-soup explorer islands (live baseline + anti-local-optima)
  for (let i = 14; i < 16; i++) {
    next[i] = {
      nodeId: `g${nextGen}_t${i}`,
      parentId: null,
      sun: round3(clamp(elites[0].hp.sun + (i === 14 ? 0.0 : 0.025), 0.06, 0.30)),
      mut: round4(0.015 + Math.random() * 0.06),
      jitter: 0.015,
      crossRate: 0.25,
      pool: null,
    };
  }
  return next;
}

async function main() {
  const { server, port } = await startStaticServer(__dirname);
  const url = `http://127.0.0.1:${port}/`;
  console.log(`[experiment] Serving ${__dirname} on ${url}`);
  const { proc, wsUrl } = await launchChrome(url);
  const cdp = new CDPClient(wsUrl);
  await cdp.ready;

  try {
    // Wait for window.sim to finish full WebGPU init (retry if initial navigation destroys about:blank context)
    let ok = false;
    for (let attempt = 0; attempt < 5 && !ok; attempt++) {
      try {
        ok = await cdp.evalAsync(`
          for (let i = 0; i < 100; i++) {
            if (window.sim && window.sim.fieldBG && window.sim.ptPipeline) return true;
            const errEl = document.getElementById('error-msg');
            if (errEl && errEl.textContent) throw new Error('WebGPU sim init error: ' + errEl.textContent);
            await new Promise((r) => setTimeout(r, 100));
          }
          throw new Error('WebGPU sim failed to initialize in headless Chrome.');
        `);
      } catch (e) {
        if (!String(e.message).includes('Execution context was destroyed') || attempt === 4) throw e;
        await new Promise((r) => setTimeout(r, 300));
      }
    }
    if (!ok) throw new Error('Sim init timeout');

    const results = [];

    if (MODE === 'sweep') {
      const suns = args.suns
        ? args.suns.split(',').map(Number)
        : [0.05, 0.07, 0.09, 0.11, 0.14, 0.18, 0.24];
      console.log(`\n=== Headless Sunlight Sweep | Puzzle: ${PUZZLE.toUpperCase()} | Steps: ${STEPS} | Mut: ${MUT} ===`);
      for (const sun of suns) {
        const t0 = Date.now();
        const r = await runTrial(cdp, { sun, mut: MUT, steps: STEPS, puzzleId: PUZZLE_ID, worldSize: WORLD_SIZE });
        const sec = ((Date.now() - t0) / 1000).toFixed(1);
        results.push({ ...r, winners: undefined, winnerCount: r.winners.length });
        if (PUZZLE === 'maze') {
          console.log(
            `sun=${sun.toFixed(3)} | alive=${String(r.alive).padStart(4)} orgs=${String(r.orgs).padStart(3)} sp=${String(r.species).padStart(2)} | ` +
            `prog=${(r.peakProg * 100).toFixed(0).padStart(3)}% goalCells=${String(r.peakGoalCells).padStart(3)} goalOrgs=${String(r.peakGoalOrgs).padStart(2)} ` +
            `1stOrg=${String(r.firstGoalOrgStep).padStart(5)} (${sec}s)`
          );
        } else {
          console.log(
            `sun=${sun.toFixed(3)} | alive=${String(r.alive).padStart(4)} orgs=${String(r.orgs).padStart(3)} sp=${String(r.species).padStart(2)} | ` +
            `plate=${String(r.peakPlate).padStart(3)} vent=${String(r.peakVent).padStart(3)} bridges=${String(r.peakBridge).padStart(2)} ` +
            `1stBridge=${String(r.firstBridgeStep).padStart(5)} (${sec}s)`
          );
        }
      }
    } else if (MODE === 'verify-physics') {
      console.log('\n=== GPU Physics Invariant Verification (v11.1) ===');
      // Test 1: Closed-system 1st Law (no energy creation), 2nd Law (decay), 3rd Law (momentum conservation)
      const closed = await cdp.evalAsync(`
        const sim = window.sim;
        sim.paused = true;
        sim.tileMode = 0;
        sim.puzzleMode = 0;
        sim.setWorldSize(0.25);
        sim.config.initialCount = 12000;
        sim.config.sunAbundance = 0.16;
        sim.config.dayNight = 0;
        sim.config.spawnRate = 0;
        sim.fluidDamp = 0.0;
        sim.reset();
        // Warm up 40 steps so bonds, wakes, and collisions are active
        sim.stepOnly(40);
        // Close the system (sun = 0, abiogenesis = 0, free-space fluidDamp = 0)
        sim.config.sunAbundance = 0.0;
        const m0 = await sim.measurePhysicsInvariants();
        let prevE = m0.totalFreeEnergy;
        let maxPosDeltaE = 0;
        let maxMomDrift = 0;
        let maxSpdSeen = m0.maxSpeed;
        const p0x = m0.totalMomentum[0];
        const p0y = m0.totalMomentum[1];
        const trace = [{ step: 0, ...m0 }];
        for (let k = 1; k <= 20; k++) {
          sim.stepOnly(5);
          const m = await sim.measurePhysicsInvariants();
          const dE = m.totalFreeEnergy - prevE;
          if (dE > maxPosDeltaE) maxPosDeltaE = dE;
          const mDrift = Math.hypot(m.totalMomentum[0] - p0x, m.totalMomentum[1] - p0y);
          if (mDrift > maxMomDrift) maxMomDrift = mDrift;
          if (m.maxSpeed > maxSpdSeen) maxSpdSeen = m.maxSpeed;
          prevE = m.totalFreeEnergy;
          if (k === 1 || k === 5 || k === 10 || k === 20) trace.push({ step: k * 5, ...m });
        }
        // Deep decay check (400 more steps)
        sim.stepOnly(400);
        const mEnd = await sim.measurePhysicsInvariants();
        trace.push({ step: 500, ...mEnd });
        return { m0, mEnd, maxPosDeltaE, maxMomDrift, maxSpdSeen, trace };
      `);

      const eRatio = closed.mEnd.totalFreeEnergy / Math.max(closed.m0.totalFreeEnergy, 1e-6);
      console.log(`  [1st Law] Start E=${closed.m0.totalFreeEnergy.toFixed(2)} (part=${closed.m0.particleEnergy.toFixed(1)}, bond=${closed.m0.bondEnergy.toFixed(1)}, field=${closed.m0.fieldEnergy.toFixed(1)}, chem=${closed.m0.chemEnergy.toFixed(2)})`);
      console.log(`  [1st Law] Max positive dE/5steps = ${closed.maxPosDeltaE.toFixed(6)} (must be <= 0.001)`);
      console.log(`  [2nd Law] After 500 steps at Sun=0: E=${closed.mEnd.totalFreeEnergy.toFixed(2)} (${(eRatio * 100).toFixed(1)}% remaining, alive=${closed.mEnd.alive}, bonds=${closed.mEnd.bonds})`);
      console.log(`  [3rd Law] Start P=(${closed.m0.totalMomentum[0].toFixed(4)}, ${closed.m0.totalMomentum[1].toFixed(4)}) | Max |dP| over 100 steps = ${closed.maxMomDrift.toFixed(4)} | maxSpeed=${closed.maxSpdSeen.toFixed(4)}`);

      // Test 2: Open-system living & multicellular bonding smoke test
      const smokeSteps = Number(args.steps || 1500);
      const smokeSun = Number(args.sun || 0.14);
      const open = await cdp.evalAsync(`
        const sim = window.sim;
        sim.paused = true;
        sim.tileMode = 0;
        sim.clearEnv();
        // Paint a sample wall divider + bright lamp oasis to verify paintable terrain physics
        sim.paintEnv(0.125, 0.125, 0.025, 'wall', 1.0);
        sim.paintEnv(0.20, 0.20, 0.035, 'lamp', 1.0);
        sim.setWorldSize(0.25);
        sim.config.initialCount = 12000;
        sim.config.sunAbundance = ${smokeSun};
        sim.config.dayNight = 0;
        sim.config.spawnRate = 1;
        sim.fluidDamp = 0.045;
        sim.reset();
        const samples = [];
        for (let s = 300; s <= ${smokeSteps}; s += 300) {
          sim.stepOnly(300);
          await sim.analyzeOrganisms(true);
          const m = await sim.measurePhysicsInvariants();
          samples.push({
            step: s,
            alive: m.alive,
            bonds: m.bonds,
            orgs: sim.orgStats.count,
            largest: sim.orgStats.largest,
            species: sim.speciesStats.count,
            totalE: Number(m.totalFreeEnergy.toFixed(1)),
          });
        }
        return samples;
      `);
      console.log(`\n=== Open-System Multicellular Smoke Test (sun=${smokeSun}, ${smokeSteps} steps) ===`);
      for (const s of open) {
        console.log(`  step=${String(s.step).padStart(4)} | alive=${String(s.alive).padStart(4)} bonds=${String(s.bonds).padStart(4)} (${(s.bonds / Math.max(s.alive, 1)).toFixed(2)}/cell) | orgs=${String(s.orgs).padStart(3)} largest=${String(s.largest).padStart(3)} sp=${String(s.species).padStart(2)} | E=${s.totalE}`);
      }
      // Test 3: Full 65,536-atom GPU throughput benchmark
      const bench = await cdp.evalAsync(`
        const sim = window.sim;
        sim.paused = true;
        sim.tileMode = 0;
        sim.clearEnv();
        sim.setWorldSize(1.0);
        sim.dishRadius = 0.475;
        sim.config.initialCount = 12000;
        sim.config.sunAbundance = 0.14;
        sim.reset();
        sim.stepOnly(20);
        await sim.device.queue.onSubmittedWorkDone();
        const t0 = performance.now();
        sim.stepOnly(200);
        await sim.device.queue.onSubmittedWorkDone();
        const ms = performance.now() - t0;
        return { ms, sps: 200 / (ms / 1000) };
      `);
      console.log(`\n=== 65K-Atom Throughput Benchmark (200 steps) ===`);
      console.log(`  ${bench.ms.toFixed(1)} ms total (${bench.sps.toFixed(1)} steps/sec, ${(bench.ms / 200).toFixed(2)} ms/step)`);
      results.push({ closed, open, bench });
    } else if (MODE === 'openended') {
      const ws = Number(args.world || 1.0);
      const sun = Number(args.sun || 0.14);
      const dayNight = args.daynight === '0' ? 0 : 1;
      const totalSteps = Number(args.steps || 500000);
      const saveEvery = Number(args.saveEvery || 1000);
      const snapName = args.out || 'overnight-latest.bin';
      const logPath = path.join(__dirname, args.log || 'overnight-log.jsonl');
      const resumeFile = args.resume || null;
      const tStart = Date.now();
      console.log(`\n=== Open-Ended Ecosystem | World: ${ws.toFixed(2)} (${Math.round(65536 * ws * ws)} atoms) | Sun: ${sun.toFixed(3)} | DayNight: ${dayNight} | Steps: ${totalSteps} | SaveEvery: ${saveEvery} ===`);

      await cdp.evalAsync(`
        const sim = window.sim;
        sim.paused = true;
        sim.tileMode = 0;
        sim.puzzleMode = 0;
        sim.setWorldSize(${ws});
        sim.config.sunAbundance = ${sun};
        sim.config.dayNight = ${dayNight};
        sim.config.spawnRate = 1;
        sim.reset();
        if (${JSON.stringify(resumeFile)}) {
          const r = await fetch('/' + ${JSON.stringify(resumeFile)});
          if (r.ok) {
            sim.importSnapshot(await r.arrayBuffer());
            sim.config.sunAbundance = ${sun};
            sim.config.dayNight = ${dayNight};
          }
        }
        return true;
      `);

      let stepDone = 0;
      let frameIdx = 0;
      while (stepDone < totalSteps) {
        const chunk = Math.min(saveEvery, totalSteps - stepDone);
        const saveFrame = (stepDone % (saveEvery * 2) === 0);
        const frameName = `frame_${String(frameIdx).padStart(5, '0')}.png`;
        if (saveFrame) frameIdx++;
        const stats = await cdp.evalAsync(`
          const sim = window.sim;
          const burst = 8;
          let rem = ${chunk};
          let sinceSync = 0;
          while (rem > 0) {
            const n = Math.min(burst, rem);
            sim.stepOnly(n);
            rem -= n;
            sinceSync += n;
            if (sinceSync >= 64) {
              await sim.device.queue.onSubmittedWorkDone();
              sinceSync = 0;
            }
          }
          await sim.device.queue.onSubmittedWorkDone();
          await sim.readStats();
          await sim.analyzeOrganisms(true);
          const { bytes, meta } = await sim.exportSnapshot();
          await fetch('/__save_snapshot?name=' + encodeURIComponent(${JSON.stringify(snapName)}), {
            method: 'POST',
            body: bytes,
          });
          if (${saveFrame}) {
            sim.tickAndRender(0);
            await sim.device.queue.onSubmittedWorkDone();
            const blob = await new Promise((res) => sim.canvas.toBlob(res, 'image/png'));
            if (blob) {
              await fetch('/__save_frame?name=' + encodeURIComponent(${JSON.stringify(frameName)}), {
                method: 'POST',
                body: blob,
              });
            }
          }
          return {
            frame: sim.frame,
            simTime: sim.simTime,
            alive: sim.stats.alive,
            births: sim.stats.births,
            deaths: sim.stats.deaths,
            bonds: sim.stats.bonds,
            orgs: sim.orgStats.count,
            largest: sim.orgStats.largest,
            peakC: sim.orgStats.mostAdvanced,
            species: sim.speciesStats.count,
            shannon: sim.speciesStats.shannon,
          };
        `);
        stepDone += chunk;
        const elapsedMin = ((Date.now() - tStart) / 60000).toFixed(1);
        const entry = { ts: new Date().toISOString(), step: stepDone, elapsedMin: Number(elapsedMin), ...stats };
        fs.appendFileSync(logPath, JSON.stringify(entry) + '\n');
        console.log(
          `[openended] step=${String(stepDone).padStart(6)} | t=${stats.simTime.toFixed(0).padStart(5)} | ` +
          `alive=${String(stats.alive).padStart(5)} orgs=${String(stats.orgs).padStart(4)} max=${String(stats.largest).padStart(3)}n ` +
          `sp=${String(stats.species).padStart(2)} C=${stats.peakC.toFixed(2)} bonds=${stats.bonds} (${elapsedMin}m)`
        );
      }
    } else if (MODE === 'replay') {
      const inPath = args.in;
      if (!inPath || !fs.existsSync(inPath)) {
        throw new Error('Pass --in <lineage.json> for --mode replay');
      }
      const data = JSON.parse(fs.readFileSync(inPath, 'utf8'));
      const maxSteps = Number(args.steps || 2400);
      const spf = Number(args.spf || 16);
      console.log(`\n=== Headless Evolution Reel Replay | ${data.milestones.length} milestones from ${inPath} ===`);
      const t0 = Date.now();
      const payload = JSON.stringify({ data, maxSteps, spf });
      const res = await cdp.evalAsync(`
        const cfg = ${payload};
        if (typeof window.runLineageReplayToBase64 !== 'function') {
          throw new Error('runLineageReplayToBase64 not found on window');
        }
        return await window.runLineageReplayToBase64(cfg.data, { maxStepsPerMilestone: cfg.maxSteps, stepsPerFrame: cfg.spf });
      `);
      if (!res || !res.base64) throw new Error('Replay produced empty video.');
      const outFile = args.out || `evolution-reel-${data.puzzle || 'gate'}.${res.ext}`;
      fs.writeFileSync(outFile, Buffer.from(res.base64, 'base64'));
      const sec = ((Date.now() - t0) / 1000).toFixed(1);
      console.log(`[replay] Wrote ${outFile} (${(res.bytes / 1_000_000).toFixed(2)} MB, ${res.ext}) in ${sec}s`);
      args.out = null;
    } else if (MODE === 'pbt') {
      const outPath = args.out || `lineage-${PUZZLE}.json`;
      console.log(`\n=== Unattended 16-Island PBT | Puzzle: ${PUZZLE.toUpperCase()} | Gens: ${GENS} | Steps/Gen: ${STEPS} | Out: ${outPath} ===`);
      let islands = Array.from({ length: 16 }, (_, t) => ({
        nodeId: `g1_t${t}`,
        parentId: null,
        sun: Math.round(Math.max(0.06, Math.min(0.30, START_SUN - 0.03 + (t / 15) * 0.06)) * 1000) / 1000,
        mut: Math.round(Math.max(0.008, Math.min(0.08, 0.008 + (t / 15) * 0.072)) * 10000) / 10000,
        jitter: Math.round((0.005 + (t / 15) * 0.020) * 10000) / 10000,
        crossRate: 0.25,
        pool: null,
      }));

      // Full pedigree tree of every island run so we can trace the Champion's exact direct ancestry
      const pedigree = new Map();
      let championNodeId = null;
      let championScore = -Infinity;
      let championSolved = false;

      const lineage = {
        version: 3,
        puzzle: PUZZLE,
        puzzleId: PUZZLE_ID,
        createdAt: new Date().toISOString(),
        champion: null,
        benchmark: null,
        milestones: [],
        history: [],
      };

      const traceChampionAncestry = () => {
        if (!championNodeId) return [];
        const chain = [];
        let cur = pedigree.get(championNodeId);
        while (cur) {
          chain.push(cur);
          cur = cur.parentId ? pedigree.get(cur.parentId) : null;
        }
        chain.reverse();
        const total = chain.length;
        return chain.map((n, idx) => {
          const role = idx === 0 ? 'Gen 1 · Founder' : (idx === total - 1 ? `Gen ${n.gen} · Champion` : `Gen ${n.gen} · Ancestor`);
          return {
            gen: n.gen,
            nodeId: n.nodeId,
            parentId: n.parentId,
            label: role,
            sun: n.sun,
            mut: n.mut,
            jitter: n.jitter,
            rngSeed: n.rngSeed,
            solved: n.solved,
            solvedSamples: n.solvedSamples,
            stepsToSolve: n.stepsToSolve,
            bestSize: n.bestSize,
            diffIdx: n.diffIdx,
            pool: n.pool,
            winningPool: n.winningPool,
          };
        });
      };

      const saveLineage = () => {
        lineage.milestones = traceChampionAncestry();
        const champ = championNodeId ? pedigree.get(championNodeId) : null;
        lineage.champion = champ ? {
          gen: champ.gen,
          nodeId: champ.nodeId,
          sun: champ.sun,
          mut: champ.mut,
          jitter: champ.jitter,
          rngSeed: champ.rngSeed,
          solved: champ.solved,
          solvedSamples: champ.solvedSamples,
          stepsToSolve: champ.stepsToSolve,
          bestSize: champ.bestSize,
          diffIdx: champ.diffIdx,
          pool: champ.winningPool && champ.winningPool.length > 0 ? champ.winningPool : champ.pool,
        } : null;
        fs.writeFileSync(outPath, JSON.stringify(lineage, null, 2));
      };

      for (let g = 1; g <= GENS; g++) {
        const rngSeed = (g * 2654435761) >>> 0;
        const t0 = Date.now();
        const r = await runPBTGen(cdp, { islands, steps: STEPS, puzzleId: PUZZLE_ID, rngSeed });
        const sec = ((Date.now() - t0) / 1000).toFixed(1);

        // Record all 16 islands into the pedigree tree with both their exact input seed pool (for bit-exact replay)
        // and their extracted winningPool (the actual evolved genomes from this generation)
        for (let t = 0; t < 16; t++) {
          const hp = islands[t];
          const tb = r.tiles[t];
          const tileRngSeed = (rngSeed ^ Math.imul(t + 1, 0x9e3779b9)) >>> 0;
          const winningPool = (tb.bestWinners || []).flatMap((w) => w.cellGenomes || (w.genome ? [w.genome] : [])).slice(0, 24);
          pedigree.set(hp.nodeId, {
            nodeId: hp.nodeId,
            parentId: hp.parentId,
            gen: g,
            tileId: t,
            sun: hp.sun,
            mut: hp.mut,
            jitter: Number(hp.jitter.toFixed(4)),
            rngSeed: tileRngSeed,
            solved: tb.solved,
            solvedSamples: tb.solvedSamples || 0,
            stepsToSolve: tb.firstSolveStep,
            bestSize: tb.bestSize,
            diffIdx: Number((tb.bestDiff || 0).toFixed(3)),
            pool: hp.pool ? hp.pool.slice(0, 24) : null,
            winningPool: winningPool.length > 0 ? winningPool : null,
            score: tb.bestScore,
          });
          if (tb.solved && (!championSolved || tb.bestScore > championScore)) {
            championSolved = true;
            championScore = tb.bestScore;
            championNodeId = hp.nodeId;
          } else if (!championSolved && tb.bestScore > championScore) {
            championScore = tb.bestScore;
            championNodeId = hp.nodeId;
          }
        }

        const solvedList = r.tiles
          .filter((t) => t.solved && t.bestWinners.length > 0)
          .sort((a, b) => a.sun - b.sun || a.firstSolveStep - b.firstSolveStep);
        const topSolved = solvedList[0] || null;
        const minSunSolved = topSolved ? topSolved.sun : null;
        const fastestStep = topSolved ? topSolved.firstSolveStep : -1;

        lineage.history.push({
          gen: g,
          alive: r.alive,
          orgs: r.orgs,
          solvedTiles: r.solvedTiles,
          minSunSolved,
          fastestStep,
          avgSun: Number((islands.reduce((s, x) => s + x.sun, 0) / 16).toFixed(3)),
          avgMut: Number((islands.reduce((s, x) => s + x.mut, 0) / 16).toFixed(4)),
        });

        saveLineage();

        const sunRange = `${Math.min(...islands.map((x) => x.sun)).toFixed(3)}..${Math.max(...islands.map((x) => x.sun)).toFixed(3)}`;
        const mutRange = `${Math.min(...islands.map((x) => x.mut)).toFixed(3)}..${Math.max(...islands.map((x) => x.mut)).toFixed(3)}`;
        console.log(
          `Gen ${String(g).padStart(2)} (sun=${sunRange} mut=${mutRange}) | alive=${String(r.alive).padStart(5)} orgs=${String(r.orgs).padStart(4)} | ` +
          `solved=${String(r.solvedTiles).padStart(2)}/16 bestSun=${minSunSolved !== null ? minSunSolved.toFixed(3) : '  —  '} fast=${String(fastestStep).padStart(4)} | ancestry=${lineage.milestones.length} gens (${sec}s)`
        );

        islands = pbtStep(islands, r.tiles, g + 1);
      }

      // Head-to-head control benchmark: 8 tiles of Champion winningPool vs 8 tiles of random soup at Champion's sun & mut
      const champNode = championNodeId ? pedigree.get(championNodeId) : null;
      const champPool = champNode ? (champNode.winningPool || champNode.pool) : null;
      if (champNode && champPool && champPool.length > 0 && args.nobench !== 'true') {
        const benchSeed = ((GENS + 101) * 2654435761) >>> 0;
        const benchIslands = Array.from({ length: 16 }, (_, t) => ({
          nodeId: `bench_t${t}`,
          parentId: null,
          sun: champNode.sun,
          mut: champNode.mut,
          jitter: champNode.jitter,
          crossRate: 0.25,
          pool: t < 8 ? champPool : null,
        }));
        const t0 = Date.now();
        const br = await runPBTGen(cdp, { islands: benchIslands, steps: STEPS, puzzleId: PUZZLE_ID, rngSeed: benchSeed });
        const sec = ((Date.now() - t0) / 1000).toFixed(1);
        const evolvedTiles = br.tiles.slice(0, 8);
        const soupTiles = br.tiles.slice(8, 16);
        const evSolved = evolvedTiles.filter((t) => t.solved).length;
        const soupSolved = soupTiles.filter((t) => t.solved).length;
        const meanSamples = (arr) => Number((arr.reduce((s, x) => s + (x.solvedSamples || 0), 0) / arr.length).toFixed(2));
        lineage.benchmark = {
          sun: champNode.sun,
          mut: champNode.mut,
          steps: STEPS,
          evolvedSolved: evSolved,
          soupSolved,
          evolvedMeanSolvedSamples: meanSamples(evolvedTiles),
          soupMeanSolvedSamples: meanSamples(soupTiles),
        };
        console.log(
          `\n[benchmark] Head-to-head @ sun=${champNode.sun.toFixed(3)} mut=${champNode.mut.toFixed(4)} (${STEPS} steps, ${sec}s): ` +
          `Evolved ${evSolved}/8 (avg ${lineage.benchmark.evolvedMeanSolvedSamples} samples) vs Random Soup ${soupSolved}/8 (avg ${lineage.benchmark.soupMeanSolvedSamples} samples)`
        );
      }

      saveLineage();
      console.log(`\n[pbt] Saved champion direct ancestry (${lineage.milestones.length} sequential generations) to ${outPath}`);
      args.out = null;
    } else if (MODE === 'islands') {
      console.log(`\n=== 16x Parallel Island Evolution | Puzzle: ${PUZZLE.toUpperCase()} | Gens: ${GENS} | Steps/Gen: ${STEPS} ===`);
      let curSun = START_SUN;
      let curMut = MUT;
      let curJitter = 0.015;
      let perTilePools = null;
      let champion = null;

      for (let g = 0; g < GENS; g++) {
        const t0 = Date.now();
        const r = await runIslandGen(cdp, {
          sun: curSun,
          mut: curMut,
          steps: STEPS,
          puzzleId: PUZZLE_ID,
          perTilePools,
          seedJitter: curJitter,
        });
        const sec = ((Date.now() - t0) / 1000).toFixed(1);
        const solvedTiles = r.solvedTiles;
        const fastest = r.tiles.filter((t) => t.solved).reduce((m, t) => Math.min(m, t.firstSolveStep), Infinity);
        const { perTilePools: nextPools, bestGenome } = breedIslands(r.tiles, curJitter);

        if (solvedTiles > 0) {
          if (bestGenome) champion = { gen: g + 1, sun: curSun, mut: curMut, solvedTiles, fastestStep: fastest, genome: bestGenome };
          if (nextPools) perTilePools = nextPools;
          // Adaptive annealing within heritable mutation range
          curSun = Math.max(0.05, Math.round((curSun - 0.015) * 1000) / 1000);
          curMut = Math.max(0.004, Math.round(curMut * 0.85 * 10000) / 10000);
          curJitter = Math.max(0.002, curJitter * 0.85);
        } else {
          if (nextPools && !perTilePools) perTilePools = nextPools;
          // Increase sun & mut on failure (clamped to heritable ceiling)
          curSun = Math.min(0.30, Math.round((curSun + 0.02) * 1000) / 1000);
          curMut = Math.min(0.12, Math.round(curMut * 1.25 * 10000) / 10000);
          curJitter = Math.min(0.030, curJitter * 1.20);
        }

        results.push({
          gen: g + 1,
          sun: r.sun,
          mut: r.mut,
          alive: r.alive,
          orgs: r.orgs,
          solvedTiles,
          fastestStep: Number.isFinite(fastest) ? fastest : -1,
        });
        console.log(
          `Gen ${String(g + 1).padStart(2)} (sun=${r.sun.toFixed(3)} mut=${r.mut.toFixed(4)}) | alive=${String(r.alive).padStart(5)} orgs=${String(r.orgs).padStart(4)} | ` +
          `solved=${String(solvedTiles).padStart(2)}/16 fastest=${Number.isFinite(fastest) ? fastest : -1} (${sec}s)`
        );
      }
      if (champion) {
        console.log(`\n[champion] Gen ${champion.gen} | sun=${champion.sun.toFixed(3)} | ${champion.solvedTiles}/16 islands solved (fastest ${champion.fastestStep} steps)`);
        if (args.out && MODE !== 'openended' && MODE !== 'replay' && MODE !== 'pbt') {
          fs.writeFileSync(args.out, JSON.stringify({ mode: MODE, puzzle: PUZZLE, steps: STEPS, champion, results }, null, 2));
          console.log(`[experiment] Saved champion & results to ${args.out}`);
          args.out = null;
        }
      }
    } else if (MODE === 'evolve') {
      const ladder = args.suns
        ? args.suns.split(',').map(Number)
        : [0.16, 0.13, 0.105, 0.085, 0.070];
      console.log(`\n=== Serial-Passage Curriculum | Puzzle: ${PUZZLE.toUpperCase()} | Steps/Gen: ${STEPS} ===`);
      let seedGenomes = null;
      for (let g = 0; g < ladder.length; g++) {
        const sun = ladder[g];
        const t0 = Date.now();
        const r = await runTrial(cdp, {
          sun,
          mut: MUT,
          steps: STEPS,
          puzzleId: PUZZLE_ID,
          worldSize: WORLD_SIZE,
          seedGenomes,
          seedJitter: 0.025,
        });
        const sec = ((Date.now() - t0) / 1000).toFixed(1);
        const extracted = r.winners.flatMap((w) => w.cellGenomes || (w.genome ? [w.genome] : []));
        if (extracted.length > 0) seedGenomes = extracted;
        results.push({ gen: g + 1, ...r, winners: undefined, seededFrom: extracted.length });
        console.log(
          `Gen ${g + 1} (sun=${sun.toFixed(3)}) | alive=${String(r.alive).padStart(4)} orgs=${String(r.orgs).padStart(3)} | ` +
          (PUZZLE === 'maze'
            ? `prog=${(r.peakProg * 100).toFixed(0).padStart(3)}% goalOrgs=${r.peakGoalOrgs} 1stOrg=${r.firstGoalOrgStep}`
            : `plate=${r.peakPlate} vent=${r.peakVent} bridges=${r.peakBridge} 1stBridge=${r.firstBridgeStep}`) +
          ` | cloned=${extracted.length} (${sec}s)`
        );
      }
      // Control run at the hardest sunlight with random soup
      const hardSun = ladder[ladder.length - 1];
      const t0 = Date.now();
      const ctrl = await runTrial(cdp, { sun: hardSun, mut: MUT, steps: STEPS, puzzleId: PUZZLE_ID, worldSize: WORLD_SIZE, seedGenomes: null });
      const sec = ((Date.now() - t0) / 1000).toFixed(1);
      results.push({ gen: 'control', ...ctrl, winners: undefined });
      console.log(
        `CTRL  (sun=${hardSun.toFixed(3)}) | alive=${String(ctrl.alive).padStart(4)} orgs=${String(ctrl.orgs).padStart(3)} | ` +
        (PUZZLE === 'maze'
          ? `prog=${(ctrl.peakProg * 100).toFixed(0).padStart(3)}% goalOrgs=${ctrl.peakGoalOrgs} 1stOrg=${ctrl.firstGoalOrgStep}`
          : `plate=${ctrl.peakPlate} vent=${ctrl.peakVent} bridges=${ctrl.peakBridge} 1stBridge=${ctrl.firstBridgeStep}`) +
        ` (${sec}s)`
      );
    }

    if (args.out && MODE !== 'openended' && MODE !== 'replay' && MODE !== 'pbt') {
      fs.writeFileSync(args.out, JSON.stringify({ mode: MODE, puzzle: PUZZLE, steps: STEPS, results }, null, 2));
      console.log(`[experiment] Saved results to ${args.out}`);
    }
  } finally {
    cdp.close();
    proc.kill('SIGTERM');
    server.close();
  }
}

main().catch((err) => {
  console.error('[experiment] Error:', err);
  process.exit(1);
});
