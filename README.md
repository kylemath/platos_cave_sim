# Plato's Cave Sim

A multi-level computational epistemology, philosophy-of-science, and evolutionary civilization simulator—runnable both as a high-speed Python terminal simulation (`platos-cave`) and as a standalone retro CRT sandboxed web terminal (**PLATO-84**).

<p align="center">
  <img src="screenshot.png" alt="Plato's Cave Sim" width="720" />
</p>

**[Launch Live Retro CRT Terminal (GitHub Pages)](https://kylemath.github.io/platos_cave_sim/)**

---

## Core Architecture

- **Multi-Level Reductive Reality (`world.py`)**:
  - **Level 0 (Substrate):** `360×142` (`51,120`-cell) procedural continental-archipelago grid with deep seas, coastal shallows, fertile river valleys, plains, highlands, alpine mountain barriers, and deserts, plus dynamic geological shifts (sea-level rise, mountain uplift, aridification).
  - **Level 1 (Shadows):** Noisy proximal sensory projections observed by uninstrumented agents.
  - **Level 2 (16D Multi-Stratum Hidden Laws):** Local circuit mechanics, biome-gated distal field laws, and deep reductive "pinball circuit" eigenstructure. Agents start in genuine ignorance (`<10%` solved) and unlock deeper strata through instruments, migration, and paradigm shifts.
- **Cognitive Ensemble & Epistemologies (`cognition.py`, `epistemology.py`)**:
  - Zero-allocation 4-head lightweight ensemble governing agent decisions, with pluggable `Empiricist`, `Kuhnian` (normal science → anomaly crisis → revolution), `Dogmatic`, and `Pragmatic Exploiter` epistemologies.
  - Late-stage agents probe other agents (`MindProbe`) and themselves (`IntroProbe`) to reverse-engineer cognitive ensemble structure.
- **Human-Evolution Lifecycle, Economy & Geopolitics (`agent.py`, `culture.py`, `simulation.py`)**:
  - Two genders (`F`/`M`) with gender-biased workforce weights across **6 jobs** (`farmer`, `engineer`, `warrior`, `explorer`, `inventor`, `theorist`), individual lifespans, reproductive windows, biparental genome crossover, and childhood education with maternal energy transfers.
  - **Science-linked production:** Local scientific and inventive progress directly scales food production, textile/tech engineering, and weapons tiers.
  - **Peace, War & Polarization:** Maladaptive localized belief polarization vs. adaptive local cohesion; giving/trade, raiding/stealing, heritable aggression vs. peacefulness, regional institutional regimes, zeitgeist waves with cultural exclusions, and coordinated battles & conquests.
- **Low-Level Performance (`spatial.py`)**:
  - Compact `float32`/`uint8`/`int16` buffers, zero-allocation in-place world steps, slotted dataclasses, and an $O(1)$ spatial hash & occupancy grid.

## Quick Start (Python CLI)

```bash
cd ~/platos_cave_sim
uv venv && uv pip install -e ".[dev]"

# Live Rich terminal dashboard
.venv/bin/platos-cave --preset mixed_regimes --origin archipelago --ticks 200 --delay 0

# Fast headless preset comparison (central migration vs. isolated archipelago communities)
.venv/bin/platos-cave --compare-origins --ticks 180 --seed 42

# Run test suite
.venv/bin/pytest -v
```

## Standalone Retro CRT Web Terminal

Open [index.html](index.html) directly in any browser or visit the live [GitHub Pages demo](https://kylemath.github.io/platos_cave_sim/) to run the sandboxed `PLATO-84` workstation with `P31 Green`, `P39 Amber`, and `Ice-Cyan` phosphor themes.
