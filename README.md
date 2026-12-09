# Neural Matter

**Live WebGPU Demo:** [jacksoncrook.xyz/alife](https://jacksoncrook.xyz/alife/) *(Chrome, Edge, or Safari 18+)*

WebGPU-accelerated artificial life simulation built on two principles: **the Bitter Lesson** (general evolvable mechanisms + scale, zero hand-coded biology) and **truth to physics**.

- **65,536 conserved atoms** in a toroidal `[0, 1]²` world (`inert dust` ↔ `living cell` → `decaying corpse` → `inert dust`)
- **Developmental differentiation via evolvable 4×4 GRN:** Every cell has a **4D dynamic internal state** (`fast activation + 3 morphogen/fate channels`) updated by an evolvable `4×4` Gene Regulatory Network. Cell state modulates expressed **8D Query/Key (`q`, `k`)**, **dynamic valence (`1–4`)**, and **germline vs. soma budding** so clonal organisms can differentiate distinct tissues from one shared genome
- **Strict energy & biomass conservation:** Structural biomass (`0.20`) and covalent bond energy (`0.015`/side) are paid out of parent metabolic energy at birth/bonding and returned on decay/snapping; pairwise predation, scavenging, and storage overflow are energy-conserving
- **Exact Newton's 3rd Law & mutual bonds:** Stranger covalent bonds require a mutual handshake (zero one-sided springs), VSEPR bond-angle hinges use exact potential gradients (`F_A + F_B + F_C = 0`), and impenetrable bond-wall collisions apply equal-and-opposite lever-arm reactions (`1 - t`, `t`) conserving linear & angular momentum
- **2D Navier-Stokes viscous fluid (`256×256` `[E, C, Vx, Vy]`):** Active muscle wakes transfer momentum into water with conservative upwind advection of energy, chemicals, and fluid momentum itself
- **Crisp Fluorescence Confocal Microscopy** renderer (`Genome` / `Firing` / `Energy` / `Fate`)

## Run locally

```bash
python3 -m http.server 8765
```

Then open http://localhost:8765/ in a WebGPU-capable browser (Chrome, Edge, or Safari 18+).
