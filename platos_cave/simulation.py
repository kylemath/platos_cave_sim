"""Simulation engine orchestrating archipelago reality, migration, belief waves, and generations."""

from __future__ import annotations

from collections import deque
from dataclasses import dataclass, field
import math
from typing import Dict, List, Optional, Set, Tuple
import numpy as np

from .agent import EpistemicAgent
from .cognition import CognitiveGenome, random_genome
from .config import SimulationConfig
from .culture import CulturalField, CulturalMessage, PARADIGM_STAGES
from .instruments import invent_instrument
from .spatial import SpatialIndex
from .world import MACRO_DIMS, ReductiveWorld, TERRAIN_PLAINS, TERRAIN_SHALLOWS

# Precomputed 1-step & 2-step continental movement offsets (avoids per-call list comprehension)
_MOVE_OFFSETS: Tuple[Tuple[int, int], ...] = tuple(
    (dx, dy)
    for dx in (-2, -1, 0, 1, 2)
    for dy in (-2, -1, 0, 1, 2)
    if not (dx == 0 and dy == 0)
    and ((abs(dx) <= 1 and abs(dy) <= 1) or (abs(dx) in (0, 2) and abs(dy) in (0, 2)))
)


@dataclass(slots=True)
class TickMetrics:
    """Quantitative snapshot of epistemological, geographic, and cultural state at a single tick."""

    tick: int
    population: int
    max_generation: int
    mean_generation: float
    mean_shadow_accuracy: float
    mean_macro_accuracy: float
    mean_other_accuracy: float
    mean_self_accuracy: float
    reality_solved_score: float
    mean_anomaly: float
    dominant_paradigm: str
    paradigm_shifts_cum: int
    inventions_cum: int
    adoptions_cum: int
    epistemic_conversions_cum: int
    lexicon_size: int
    mean_instruments: float
    mean_energy: float
    # Rich geographic, evolutionary, and belief-diversity measures
    exploration_coverage: float
    islands_colonized: int
    total_islands: int
    belief_polarization: float
    between_island_divergence: float
    mean_model_complexity: float
    mean_seafaring_tier: float
    mean_migration_dist: float
    # Human-evolution demography, polarization fitness & land balance
    pop_density_per_100_land: float
    carrying_capacity: float
    mean_local_polarization: float
    mean_local_cohesion: float
    mean_age: float
    births_cum: int
    deaths_cum: int
    geological_events_cum: int
    cultural_exclusions_cum: int
    cultural_regime_shifts_cum: int
    # Socio-economic & geopolitical counters (linked to science/invention!)
    gifts_cum: int
    thefts_cum: int
    battles_cum: int
    conquests_cum: int
    mean_food_store: float
    mean_textile_tier: float
    mean_engineering_tier: float
    mean_weapon_tier: float
    # Lifecycle, gender & maternal care demographics
    female_ratio: float
    juvenile_count: int
    adult_count: int
    elder_count: int
    mean_lifespan: float
    maternal_care_cum: int
    cultural_epoch: str
    active_wave_names: List[str] = field(default_factory=list)
    role_counts: Dict[str, int] = field(default_factory=dict)
    epistemology_counts: Dict[str, int] = field(default_factory=dict)
    island_summaries: Dict[int, Dict[str, object]] = field(default_factory=dict)
    events: List[str] = field(default_factory=list)


class Simulation:
    """Object-oriented runner for Plato's Cave computational epistemology experiments."""

    def __init__(self, config: SimulationConfig) -> None:
        self.config = config
        self.rng = np.random.default_rng(config.seed)
        self.world = ReductiveWorld(config.reality, self.rng)
        self.culture = CulturalField(config.culture, self.rng)
        self.spatial = SpatialIndex(self.world.width, self.world.height, cell_size=12)
        self.agents: List[EpistemicAgent] = []
        self.history: List[TickMetrics] = []
        self.event_log: List[str] = []
        self._max_event_log: int = 500
        self._next_agent_num: int = 1
        self._colonized_islands_seen: Set[int] = set()
        self._contacted_island_pairs: Set[Tuple[int, int]] = set()
        self._next_wave_tick: int = max(12, int(config.culture.zeitgeist_wave_interval * 0.7))
        geo_int = config.reality.geological_event_interval
        self._next_geo_tick: int = max(25, int(geo_int * 0.8)) if geo_int > 0 else 0
        reg_int = config.culture.regime_drift_interval
        self._next_regime_tick: int = max(20, int(reg_int * 0.85)) if (reg_int > 0 and config.culture.enable_regional_regimes) else 0
        self.births_cum: int = 0
        self.deaths_cum: int = 0
        self.geological_events_cum: int = 0
        # Socio-economic & conflict state
        self.gifts_cum: int = 0
        self.thefts_cum: int = 0
        self.battles_cum: int = 0
        self.conquests_cum: int = 0
        self.maternal_care_cum: int = 0
        # Faction/island grievance table: (faction_a, faction_b) -> hostility in [0, 3]
        self._hostility: Dict[Tuple[str, str], float] = {}
        # Per-island conquest cooldown (prevents rapid conquest spam on the same landmass)
        self._conquest_cooldown: Dict[int, int] = {}

        self._spawn_initial_population()

    def _jitter_mix(self, mix: Dict[str, float], jitter: float) -> Dict[str, float]:
        """Introduce intra-preset starting composition variation across seeds/communities."""
        keys = list(mix.keys())
        vals = np.array([mix[k] for k in keys], dtype=float)
        if jitter > 0:
            vals = np.clip(vals + self.rng.normal(0.0, jitter, size=len(vals)), 0.03, 2.0)
        vals /= vals.sum()
        return {k: float(v) for k, v in zip(keys, vals)}

    def _sample_from_mix(self, mix: Dict[str, float]) -> str:
        keys = list(mix.keys())
        probs = np.array([mix[k] for k in keys], dtype=float)
        probs /= probs.sum()
        return str(self.rng.choice(keys, p=probs))

    def _sample_gendered_role(self, base_mix: Dict[str, float], gender: str) -> str:
        """Sample a job using base role_mix modulated by gender-biased job force weights."""
        g_weights = (
            self.config.culture.female_role_weights
            if gender == "F"
            else self.config.culture.male_role_weights
        )
        keys = list(base_mix.keys())
        probs = np.array([base_mix[k] * g_weights.get(k, 1.0) for k in keys], dtype=float)
        s = float(probs.sum())
        probs = probs / s if s > 0 else np.full(len(keys), 1.0 / len(keys))
        return str(self.rng.choice(keys, p=probs))

    def _spawn_initial_population(self) -> None:
        """Spawn agents either in a single central cradle (`central`) or across isolated islands (`archipelago`)."""
        base_epist_mix = self._jitter_mix(self.config.epistemology_mix, self.config.composition_jitter)
        base_role_mix = self._jitter_mix(self.config.role_mix, self.config.composition_jitter * 0.6)
        epist_keys = list(base_epist_mix.keys())

        island_ids = sorted(self.world.island_cells.keys())
        if not island_ids:
            return

        # Initialize distinct regional institutional/cultural regimes across islands
        self.culture.init_regional_regimes(island_ids)

        # Precompute geographically concentrated starting belief priors & epistemology biases per island
        island_belief_priors: Dict[int, np.ndarray] = {}
        island_epist_mixes: Dict[int, Dict[str, float]] = {}
        for idx, isl in enumerate(island_ids):
            # Distinct regional starting worldview (blind men & the elephant)
            regional_prior = np.clip(
                0.28 + self.rng.normal(0.0, self.config.culture.regional_belief_variance, size=MACRO_DIMS),
                0.05,
                0.95,
            )
            island_belief_priors[isl] = regional_prior
            # Give each island a geographically concentrated epistemic flavor
            local_mix = dict(base_epist_mix)
            featured_epist = epist_keys[idx % len(epist_keys)]
            local_mix[featured_epist] = local_mix.get(featured_epist, 0.2) + 0.45 * self.config.culture.regional_belief_variance * 3.0
            total = sum(local_mix.values())
            island_epist_mixes[isl] = {k: v / total for k, v in local_mix.items()}

        for i in range(self.config.initial_agents):
            if self.config.origin_mode == "archipelago" and len(island_ids) > 1:
                isl = island_ids[i % len(island_ids)]
                cells = self.world.island_cells[isl]
                pos = cells[int(self.rng.integers(0, len(cells)))]
                epist_mix = island_epist_mixes[isl]
                prior_center = island_belief_priors[isl]
            else:
                # Central single-seed migration: start as a small ancestral band in the fertile heart of Island 0
                isl = island_ids[0]
                center = self.world.island_centers[isl]
                cells = self.world.island_cells[isl]
                # Prefer fertile/plains cells tightly clustered near the cradle center (like a Rift Valley origin)
                near_center = sorted(
                    cells,
                    key=lambda c: (
                        (c[0] - center[0]) ** 2 + (c[1] - center[1]) ** 2
                        - (6.0 if self.world.terrain_at(c) == 5 else 0.0)
                    ),
                )
                # Spread the 160-200 ancestral individuals across a realistic cradle region of Island 0
                pool = near_center[: max(80, min(450, (len(near_center) * 2) // 3))]
                pos = pool[int(self.rng.integers(0, len(pool)))]
                side_shift = 0.14 if pos[0] >= center[0] else -0.14
                epist_mix = base_epist_mix
                prior_center = np.clip(island_belief_priors[isl] + side_shift, 0.05, 0.95)

            gender = "F" if (i % 2 == 0) else "M"
            role = self._sample_gendered_role(base_role_mix, gender)
            epist = self._sample_from_mix(epist_mix)
            genome = random_genome(self.rng, role)
            ind_lifespan = int(
                np.clip(self.rng.normal(self.config.max_lifespan, 9.0), 34, 96)
            )
            start_age = int(
                self.rng.integers(self.config.maturity_age, self.config.maturity_age + 14)
            )
            agent = EpistemicAgent(
                id=f"A{self._next_agent_num:03d}",
                pos=pos,
                role=role,
                epistemology_name=epist,
                genome=genome,
                energy=self.config.initial_energy,
                generation=1,
                age=start_age,
                gender=gender,
                lifespan=ind_lifespan,
                education_progress=1.0,
                origin_pos=pos,
                origin_island=isl,
                current_island=isl,
                backend=self.config.llm_backend,
                model_names=self.config.llm_models,
            )
            # True Plato's Cave starting ignorance: very naive priors & almost zero conceptual awareness!
            agent.macro_belief = np.clip(
                prior_center * 0.25 + self.rng.normal(0.0, 0.12, size=MACRO_DIMS), 0.0, 0.6
            )
            agent.discovered_dims = np.zeros(MACRO_DIMS, dtype=float)
            agent.discovered_dims[0:2] = 0.12  # Only faintest local proximal intuition at tick 0
            agent.self_model = np.zeros(6, dtype=float)
            agent.self_awareness = 0.0
            agent.shadow_model = self.rng.normal(0.0, 0.85, size=2)  # Uncalibrated shadow predictor
            agent.last_shadow_error = 1.4
            agent.biomes_visited.add(self.world.terrain_at(pos))
            self.world.mark_explored(pos, radius=2)
            self._colonized_islands_seen.add(isl)
            self._next_agent_num += 1
            self.agents.append(agent)

    def _neighbors(
        self, agent: EpistemicAgent, radius: float = 9.0, max_neighbors: int = 8
    ) -> List[Tuple[EpistemicAgent, float]]:
        best_inst = agent.best_instrument("env")
        relay = best_inst.reach if best_inst else 1.0
        eff_radius = radius + 0.85 * max(0.0, relay - 1.0)
        eff_r2 = eff_radius * eff_radius
        ax, ay = agent.pos
        aid = agent.id
        a_isl = agent.current_island
        candidates = self.spatial.query_radius(agent.pos, eff_radius)
        # Dunbar-style local interaction cap: sample up to max_neighbors when dense so scaling stays O(N)!
        if len(candidates) > max_neighbors * 2:
            idx = self.rng.integers(0, len(candidates), size=max_neighbors * 2)
            candidates = [candidates[int(i)] for i in idx]
        out = []
        seen: Set[str] = {aid}
        for other in candidates:
            oid = other.id
            if oid in seen:
                continue
            seen.add(oid)
            dx = ax - other.pos[0]
            dy = ay - other.pos[1]
            d2 = dx * dx + dy * dy
            if d2 <= eff_r2:
                # Skip line-of-sight barrier check for immediate same-island neighbors (d2 <= 9)
                crossed = False if (a_isl >= 0 and a_isl == other.current_island and d2 <= 9) else self.world.water_between(agent.pos, other.pos)
                w = self.culture.proximity_weight(
                    agent.pos, other.pos, water_crossed=crossed, relay_reach=relay
                )
                if w >= 0.12:
                    out.append((other, w))
                    if len(out) >= max_neighbors:
                        break
        return out

    def _local_crowd_count(self, pos: Tuple[int, int], exclude_id: str = "") -> int:
        """O(1) local foraging competition count using the dense spatial occupancy grid."""
        r_int = max(1, int(round(self.config.reality.crowding_radius)))
        return self.spatial.crowd_count(pos, r_int, exclude_self=bool(exclude_id))

    def _choose_move(self, agent: EpistemicAgent) -> Tuple[Tuple[int, int], float]:
        """Resource-limited, crowding-aware migration & exploration step (O(1) crowd lookups)."""
        x0, y0 = agent.pos
        sea_tier = agent.seafaring_tier
        r_int = max(1, int(round(self.config.reality.crowding_radius)))
        cur_crowd = self.spatial.crowd_count(agent.pos, r_int, exclude_self=True)
        best_pos = agent.pos
        best_cost = 0.0
        best_score = -1e9
        found = False

        w_lim = self.world.width
        h_lim = self.world.height
        max_e_cost = agent.energy * 0.55
        resources = self.world.resources
        explored = self.world.explored
        terrain = self.world.terrain
        island_id = self.world.island_id
        curiosity = agent.genome.curiosity_bias
        on_water = int(terrain[y0, x0]) <= TERRAIN_SHALLOWS
        local_res = float(resources[y0, x0])
        scarcity_base = 0.55 if local_res < 0.35 else 0.0
        biomes_v = agent.biomes_visited
        islands_v = agent.islands_visited

        for dx, dy in _MOVE_OFFSETS:
            nx, ny = x0 + dx, y0 + dy
            if nx < 0 or nx >= w_lim or ny < 0 or ny >= h_lim:
                continue
            if dx == 2 or dx == -2 or dy == 2 or dy == -2:
                mx, my = x0 + (dx >> 1), y0 + (dy >> 1)
                mid_cost, mid_ok = self.world.movement_cost((mx, my), seafaring_tier=sea_tier)
                if not mid_ok:
                    continue
                end_cost, passable = self.world.movement_cost((nx, ny), seafaring_tier=sea_tier)
                cost = (mid_cost + end_cost) * 0.75
            else:
                cost, passable = self.world.movement_cost((nx, ny), seafaring_tier=sea_tier)
            if not passable or cost > max_e_cost:
                continue

            t = int(terrain[ny, nx])
            res = float(resources[ny, nx])
            cand_crowd = self.spatial.crowd_count((nx, ny), r_int, exclude_self=False)
            unexplored_bonus = 0.75 if not explored[ny, nx] else 0.0
            new_biome_bonus = 0.45 if (t >= TERRAIN_PLAINS and t not in biomes_v) else 0.0
            isl = int(island_id[ny, nx])
            new_island_bonus = 1.25 if (isl >= 0 and isl not in islands_v) else 0.0

            land_pull = 1.20 if (on_water and t >= TERRAIN_PLAINS) else 0.0
            disp = 0.35 * (cur_crowd - cand_crowd if cur_crowd > cand_crowd else 0) + scarcity_base

            score = (
                1.05 * res
                + (0.5 + curiosity) * (unexplored_bonus + new_biome_bonus + new_island_bonus)
                + land_pull
                + disp
                - 0.25 * cand_crowd
                - 1.65 * cost
                + float(self.rng.normal(0.0, 0.22))
            )
            if not found or score > best_score:
                found = True
                best_score = score
                best_pos = (nx, ny)
                best_cost = cost

        return best_pos, best_cost

    def _apply_zeitgeist_waves(self, tick_events: List[str]) -> None:
        """Spawn and apply geographically concentrated belief/epistemology waves over time windows."""
        t = self.world.tick
        self.culture.prune_waves(t)

        # Periodically trigger a new localized zeitgeist wave on an inhabited island
        interval = self.config.culture.zeitgeist_wave_interval
        if interval > 0 and t >= self._next_wave_tick and self.agents:
            anchor = self.agents[int(self.rng.integers(0, len(self.agents)))]
            isl = anchor.current_island
            wave = self.culture.spawn_zeitgeist_wave(
                tick=t,
                epicenter=anchor.pos,
                island_id=isl,
                macro_dims=MACRO_DIMS,
                duration=max(18, int(interval * 0.75)),
            )
            excl_tag = " [EXCLUSION TABOO]" if wave.exclusive else ""
            tick_events.append(
                f"t={t}: ZEITGEIST '{wave.name}' ({wave.target_epistemology}) on Isl#{isl}{excl_tag}"
            )
            self._next_wave_tick = t + int(self.rng.integers(max(12, interval - 8), interval + 12))

        # Apply active waves to geographically proximate agents
        for wave in self.culture.active_waves:
            for agent in self.agents:
                dist = float(
                    np.hypot(agent.pos[0] - wave.epicenter[0], agent.pos[1] - wave.epicenter[1])
                )
                if dist <= wave.radius:
                    local_pull = wave.strength * (1.0 - dist / (wave.radius + 1e-6))
                    # Subtle regional ideological drift in macro-belief
                    drift = 0.04 * local_pull * self.config.culture.conformity_weight
                    agent.macro_belief = np.clip(
                        (1.0 - drift) * agent.macro_belief + drift * wave.belief_bias,
                        0.0,
                        1.5,
                    )
                    # Possible localized epistemic conversion
                    conv_prob = (
                        self.config.culture.epistemic_conversion_rate
                        * local_pull
                        * (0.5 + agent.genome.social_openness)
                    )
                    if self.rng.random() < conv_prob:
                        if agent.switch_epistemology(wave.target_epistemology):
                            self.culture.epistemic_conversions_total += 1

    def step(self) -> TickMetrics:
        """Advance the entire world, agents, migration, waves, culture, and generations by one tick."""
        tick_events: List[str] = []
        self.world.step()
        if self.config.reality.regime_shift_tick == self.world.tick or (
            self.config.reality.recurring_physics_shift_interval > 0
            and self.world.tick % self.config.reality.recurring_physics_shift_interval == 0
        ):
            tick_events.append(
                f"t={self.world.tick}: REALITY REGIME SHIFT (hidden 16D macro-laws shifted!)"
            )

        # Localized cultural/epistemic waves
        self._apply_zeitgeist_waves(tick_events)

        # Periodic temporal institutional/cultural regime shift on an inhabited island
        if self._next_regime_tick > 0 and self.world.tick >= self._next_regime_tick and self.agents:
            inhabited = list({a.current_island for a in self.agents if a.current_island >= 0})
            if inhabited:
                target_isl = inhabited[int(self.rng.integers(0, len(inhabited)))]
                isl_agents = [a for a in self.agents if a.current_island == target_isl]
                mean_an = float(np.mean([a.anomaly_load for a in isl_agents])) if isl_agents else 0.0
                shifted = self.culture.shift_island_regime(target_isl, mean_anomaly=mean_an)
                if shifted is not None:
                    old_name, new_reg = shifted
                    tick_events.append(
                        f"t={self.world.tick}: CULTURAL REGIME SHIFT Isl#{target_isl}: {old_name} -> {new_reg.name}"
                    )
                    # Gently nudge a few local agents toward the new institutional ethos
                    for a in isl_agents:
                        if self.rng.random() < 0.25 * a.genome.social_openness:
                            if a.switch_epistemology(new_reg.favored_epistemology):
                                self.culture.epistemic_conversions_total += 1
            reg_int = self.config.culture.regime_drift_interval
            self._next_regime_tick = self.world.tick + int(
                self.rng.integers(max(20, reg_int - 10), reg_int + 14)
            )

        # Dynamic geological isolation events (sea-level rise, mountain uplift, aridification)
        if self._next_geo_tick > 0 and self.world.tick >= self._next_geo_tick:
            geo_msg = self.world.apply_geological_event()
            self.geological_events_cum += 1
            tick_events.append(f"t={self.world.tick}: {geo_msg}")
            # Refresh island IDs for all agents & displace any agent caught on a newly uplifted mountain peak
            for a in self.agents:
                if not self.world.is_land(a.pos) and self.world.terrain_at(a.pos) == 6:
                    for dx in (-1, 0, 1):
                        for dy in (-1, 0, 1):
                            nx = int(np.clip(a.pos[0] + dx, 0, self.world.width - 1))
                            ny = int(np.clip(a.pos[1] + dy, 0, self.world.height - 1))
                            if self.world.is_land((nx, ny)):
                                a.pos = (nx, ny)
                                break
                isl_now = self.world.island_at(a.pos)
                if isl_now >= 0:
                    a.current_island = isl_now
            geo_int = self.config.reality.geological_event_interval
            self._next_geo_tick = self.world.tick + int(
                self.rng.integers(max(30, geo_int - 10), geo_int + 18)
            )

        # Precompute per-island science/invention level once per tick (O(N))
        # Links Theorists, Experimenters, and Inventors directly to Food, Tech, and Weapons production!
        true_macro = self.world.true_macro_vector()
        isl_sci_acc: Dict[int, List[float]] = {}
        for a in self.agents:
            sci_val = 0.55 * a.macro_accuracy(true_macro) + 0.25 * ((a.model_complexity - 1.0) / 3.0) + 0.20 * min(1.0, len(a.instruments) / 4.0)
            isl_sci_acc.setdefault(a.current_island, []).append(sci_val)
        isl_science: Dict[int, float] = {k: float(np.mean(v)) for k, v in isl_sci_acc.items()}

        # Gentle decay of inter-faction hostility each tick
        if self._hostility:
            for fk in list(self._hostility.keys()):
                nv = self._hostility[fk] * 0.96
                if nv < 0.02:
                    del self._hostility[fk]
                else:
                    self._hostility[fk] = nv

        # Rebuild O(N) spatial hash grid + occupancy map once per tick
        self.spatial.rebuild(self.agents)
        agents_by_id = {a.id: a for a in self.agents}
        maturity = self.config.maturity_age

        broadcasts: List[CulturalMessage] = []

        order = list(self.agents)
        self.rng.shuffle(order)

        for agent in order:
            agent.age += 1
            if agent.repro_cooldown > 0:
                agent.repro_cooldown -= 1
            # Textiles reduce metabolic / environmental wear!
            metab = self.config.base_metabolism * (1.0 - 0.11 * agent.textile_tier)
            # Juveniles have lower baseline metabolism while growing
            if agent.age < maturity:
                metab *= 0.65
            agent.energy -= metab
            # Consume stored food automatically when hungry
            if agent.energy < 1.15 and agent.food_store > 0.05:
                eat = min(agent.food_store, 0.65)
                agent.food_store -= eat
                agent.energy += eat
            # Modest passive subsistence foraging on habitable land (so scientists/engineers/warriors don't starve between harvests)
            if self.world.is_land(agent.pos):
                local_r = float(self.world.resources[agent.pos[1], agent.pos[0]])
                agent.energy += 0.024 * (0.4 + 0.6 * local_r)
            # Slight extra energy drain if stranded on open water
            if self.world.terrain_at(agent.pos) <= TERRAIN_SHALLOWS:
                agent.energy -= 0.03 * (1.0 - 0.12 * agent.textile_tier)

            # Period of Childhood Education & Maternal Care (`age < maturity_age`)
            if agent.age < maturity:
                mother = agents_by_id.get(agent.parent_id) if agent.parent_id else None
                fid = self.config.culture.onboarding_fidelity
                if mother is not None and (mother.energy > 0.35 or mother.food_store > 0.08):
                    # Efficient maternal provisioning: modest maternal cost yields strong juvenile nourishment
                    if mother.food_store >= 0.06:
                        mother.food_store -= 0.06
                        agent.energy += 0.11
                    else:
                        mother.energy -= 0.045
                        agent.energy += 0.10
                    self.maternal_care_cum += 1
                    # Active education: child progressively absorbs mother's knowledge & instruments!
                    edu_step = (1.0 / max(1, maturity)) * (0.65 + 0.35 * fid)
                    agent.education_progress = min(1.0, agent.education_progress + edu_step)
                    blend = np.float32(0.18 * fid)
                    agent.macro_belief = (np.float32(1.0) - blend) * agent.macro_belief + blend * mother.macro_belief
                    agent.discovered_dims = np.maximum(
                        agent.discovered_dims,
                        (np.float32(1.0) - blend) * agent.discovered_dims + blend * mother.discovered_dims,
                    )
                    if mother.paradigm_level > agent.paradigm_level and self.rng.random() < 0.25 * fid:
                        agent.paradigm_level = mother.paradigm_level
                    if mother.model_complexity > agent.model_complexity and self.rng.random() < 0.25 * fid:
                        agent.model_complexity = mother.model_complexity
                    # Follow mother closely while dependent
                    if mother.pos != agent.pos and self.rng.random() < 0.6:
                        old_p = agent.pos
                        agent.pos = mother.pos
                        self.spatial.move(agent, old_p, mother.pos)
                    # Learn mother's tools during education
                    if agent.age == maturity - 1:
                        for dom in ("env", "nav"):
                            bi = mother.best_instrument(dom)
                            if bi is not None and self.rng.random() < fid:
                                agent.adopt_instrument(bi)
                else:
                    # Orphaned child receives communal/extended-family care & slower education
                    agent.energy += 0.065
                    agent.education_progress = min(1.0, agent.education_progress + 0.50 / max(1, maturity))
                # Juveniles stay out of adult warfare/raiding; focus on shadow observation & growth
                obs_j = self.world.observe_and_ping(agent.pos, instrument=None, active_ping=False)
                s_err = float(np.linalg.norm(obs_j.shadow - agent.shadow_model))
                agent.last_shadow_error = 0.82 * agent.last_shadow_error + 0.18 * s_err
                agent.shadow_model = (
                    np.float32(1.0 - agent.genome.learning_rate * 0.5) * agent.shadow_model
                    + np.float32(agent.genome.learning_rate * 0.5) * obs_j.shadow
                )
                agent.last_action = "education_care"
                continue

            # 1. Proximal observation (Level 1 shadows)
            best_env_inst = agent.best_instrument("env")
            obs = self.world.observe_and_ping(
                agent.pos,
                instrument=best_env_inst,
                active_ping=False,
                paradigm_level=agent.paradigm_level,
            )
            agent.biomes_visited.add(obs.terrain)
            if obs.island_id >= 0:
                agent.current_island = obs.island_id
                agent.islands_visited.add(obs.island_id)

            shadow_err = float(np.linalg.norm(obs.shadow - agent.shadow_model))
            # Smooth running shadow error so early agents start poorly calibrated and improve steadily
            agent.last_shadow_error = 0.82 * agent.last_shadow_error + 0.18 * shadow_err
            agent.shadow_model = (
                (1.0 - agent.genome.learning_rate * 0.5) * agent.shadow_model
                + (agent.genome.learning_rate * 0.5) * obs.shadow
            )

            # 2. Decide action via lightweight LLM cognitive ensemble
            neighbors = self._neighbors(agent)
            # Compute localized belief polarization vs. social cohesion among nearby neighbors
            if neighbors:
                # Vectorized local polarization across sampled neighbors (single mat op instead of N norms!)
                nb_beliefs = np.array([nb.macro_belief for nb, _ in neighbors], dtype=np.float32)
                diffs_sq = np.sum((nb_beliefs - agent.macro_belief) ** 2, axis=1)
                ep_pen = sum(0.25 for nb, _ in neighbors if nb.epistemology_name != agent.epistemology_name)
                local_pol = (float(np.sum(np.sqrt(diffs_sq))) + ep_pen) / len(neighbors)
            else:
                local_pol = 0.0
            local_coh = math.exp(-2.2 * local_pol)
            # Store transiently on agent for demography & metrics
            agent._local_pol = local_pol
            agent._local_coh = local_coh

            # Maladaptive cost of localized belief polarization (conflict / failed coordination)
            # vs. adaptive cooperative metabolic savings from high local cohesion!
            if neighbors:
                if local_pol > 0.25:
                    agent.energy -= 0.065 * (local_pol - 0.25)
                else:
                    agent.energy += 0.018 * local_coh

            # Look up this agent's current island/regional institutional regime (O(1))
            reg = self.culture.get_regime(agent.current_island)
            local_sci = isl_science.get(agent.current_island, 0.05)

            # Compute local hostility with nearby neighbors from rival factions
            local_host = 0.0
            if neighbors and self._hostility:
                a_fac = f"{agent.origin_island}:{agent.epistemology_name}"
                h_sum = 0.0
                for nb, _ in neighbors:
                    b_fac = f"{nb.origin_island}:{nb.epistemology_name}"
                    if a_fac != b_fac:
                        key = (a_fac, b_fac) if a_fac < b_fac else (b_fac, a_fac)
                        h_sum += self._hostility.get(key, 0.0)
                local_host = h_sum / len(neighbors)

            macro_acc = agent.macro_accuracy(true_macro)
            action = agent.cognition.decide(
                rng=self.rng,
                energy=agent.energy,
                local_resource=obs.local_resource,
                anomaly_load=agent.anomaly_load,
                has_neighbors=len(neighbors) > 0,
                instrument_count=len(agent.instruments),
                world_model_accuracy=macro_acc,
                productivity_pressure=reg.productivity_pressure,
                novelty_reward=reg.novelty_reward,
                conformity_weight=reg.conformity_weight,
                role=agent.role,
                local_polarization=local_pol,
                local_hostility=local_host,
                food_surplus=agent.food_store,
                regional_war_propensity=reg.war_propensity,
            )
            agent.last_action = action

            # 3. Execute action
            if action == "harvest":
                # Food production linked directly to science (local_sci + macro_acc), engineering_tier & farmer job!
                local_crowd = self._local_crowd_count(agent.pos, exclude_id=agent.id)
                crowd_penalty = 1.0 / (1.0 + 0.025 * local_crowd)
                coop_mult = 0.72 + 0.48 * getattr(agent, "_local_coh", 1.0)
                farmer_mult = 1.45 if agent.role in ("farmer", "exploiter") else 1.0
                science_food_mult = 1.0 + 0.95 * local_sci + 0.25 * agent.engineering_tier
                tech_boost = (0.34 + 0.48 * macro_acc + 0.08 * (agent.model_complexity - 1)) * farmer_mult * science_food_mult
                tile_draw = min(0.65, tech_boost * crowd_penalty * coop_mult * 0.28)
                gained = self.world.harvest_resource(agent.pos, amount=tile_draw)
                caloric = (gained / 0.28) * (0.90 + 0.30 * reg.productivity_pressure)
                agent.energy += caloric * 0.85
                agent.food_store = min(3.5, agent.food_store + caloric * 0.45)

            elif action == "move_explore":
                old_pos = agent.pos
                new_pos, move_cost = self._choose_move(agent)
                # Textiles reduce harsh terrain/weather travel costs!
                move_cost *= (1.0 - 0.13 * agent.textile_tier)
                agent.pos = new_pos
                self.spatial.move(agent, old_pos, new_pos)
                agent.energy -= move_cost
                self.world.mark_explored(new_pos, radius=2)
                new_isl = self.world.island_at(new_pos)
                new_t = self.world.terrain_at(new_pos)
                agent.biomes_visited.add(new_t)
                # Exploration foraging / discovery dividend on land
                if new_t >= TERRAIN_PLAINS:
                    foraged = self.world.harvest_resource(new_pos, amount=0.22)
                    agent.energy += foraged * 0.85
                if new_isl >= 0:
                    agent.current_island = new_isl
                    if new_isl not in agent.islands_visited:
                        agent.islands_visited.add(new_isl)
                        # Exploration discovery bonus
                        agent.energy += 0.15 * self.config.culture.novelty_reward
                    if new_isl not in self._colonized_islands_seen:
                        self._colonized_islands_seen.add(new_isl)
                        tick_events.append(
                            f"t={self.world.tick}: {agent.id} COLONIZED Island #{new_isl} (seafaring T{agent.seafaring_tier})!"
                        )

            elif action == "ping_env":
                inst = best_env_inst
                cost = inst.energy_cost * 0.45 if inst else 0.04
                agent.energy -= cost
                probe = self.world.observe_and_ping(
                    agent.pos,
                    instrument=inst,
                    active_ping=True,
                    paradigm_level=agent.paradigm_level,
                )
                agent.pings_performed += 1

                if inst is not None:
                    sig_quality = float(
                        np.clip(
                            0.18 + 0.11 * inst.reach + 0.10 * inst.extra_channels - 0.3 * probe.noise_level,
                            0.12,
                            0.95,
                        )
                    )
                else:
                    sig_quality = float(np.clip(0.14 - 0.3 * probe.noise_level, 0.05, 0.20))

                # Biome + tech visibility mask gates which of the 16D strata can be conceptualized & learned!
                vis = probe.biome_visibility_mask
                # Gradually unlock conceptual discovery on visible dimensions (dogmatic agents discover slower!)
                ep_disc_mult = 0.25 if agent.epistemology_name == "dogmatic" else 1.0
                disc_gain = 0.16 * sig_quality * vis * ep_disc_mult
                agent.discovered_dims = np.clip(agent.discovered_dims + disc_gain, 0.0, 1.0)

                noise_scale = (1.0 - sig_quality * vis) * 0.42
                noisy_macro_obs = true_macro + self.rng.normal(0.0, noise_scale)
                effective_vis = vis * np.maximum(agent.discovered_dims, 0.10)
                effective_target = effective_vis * noisy_macro_obs + (1.0 - effective_vis) * agent.macro_belief

                new_belief, new_anom, res = agent.epistemology.update_world_model(
                    rng=self.rng,
                    macro_belief=agent.macro_belief,
                    true_macro_signal=effective_target,
                    signal_quality=sig_quality,
                    learning_rate=agent.genome.learning_rate,
                    anomaly_load=agent.anomaly_load,
                    crisis_threshold=reg.kuhn_crisis_threshold,
                    paradigm_level=agent.paradigm_level,
                )
                agent.macro_belief = np.clip(new_belief, 0.0, 2.0)
                agent.anomaly_load = new_anom
                agent.paradigm_level = min(res.new_paradigm_level, len(PARADIGM_STAGES) - 1)

                # Update agent's model complexity tier based on discovered strata, instruments & biomes
                mean_disc_a = float(np.mean(agent.discovered_dims[0:5]))
                mean_disc_b = float(np.mean(agent.discovered_dims[5:11]))
                mean_disc_c = float(np.mean(agent.discovered_dims[11:16]))
                if len(agent.instruments) >= 1 and mean_disc_a > 0.35 and agent.model_complexity < 2:
                    agent.model_complexity = 2
                if (len(agent.biomes_visited) >= 2 or len(agent.islands_visited) >= 2) and mean_disc_b > 0.30:
                    agent.model_complexity = max(agent.model_complexity, 3)
                if mean_disc_c > 0.30 and agent.self_awareness > 0.35:
                    agent.model_complexity = 4

                # Scientific patronage / applied knowledge yield when pings improve understanding
                agent.energy += 0.14 * sig_quality * (0.4 + reg.novelty_reward)

                if res.paradigm_shifted:
                    agent.paradigm_shifts += 1
                    self.culture.paradigm_shifts_total += 1
                    # Paradigm shift opens conceptual visibility to the next deeper stratum!
                    if agent.paradigm_level >= 1:
                        agent.discovered_dims[0:5] = np.maximum(agent.discovered_dims[0:5], 0.45)
                    if agent.paradigm_level >= 2:
                        agent.discovered_dims[5:11] = np.maximum(agent.discovered_dims[5:11], 0.30)
                    if agent.paradigm_level >= 3:
                        agent.discovered_dims[11:16] = np.maximum(agent.discovered_dims[11:16], 0.25)
                    narration = agent.cognition.narrate_paradigm_shift(agent.paradigm_name, new_anom)
                    tick_events.append(
                        f"t={self.world.tick}: {agent.id} (Isl #{agent.current_island}) PARADIGM SHIFT -> {agent.paradigm_name}"
                    )
                    agent.energy += 0.25 * self.config.culture.novelty_reward

            elif action == "invent":
                agent.energy -= 0.08
                # Encourage inventing navigation/seafaring tech when resources are tight or still on 1 island
                if agent.seafaring_tier == 0 and self.rng.random() < 0.38:
                    pref = "nav"
                elif macro_acc < 0.50:
                    pref = "env"
                elif self.rng.random() < 0.45:
                    pref = "agent"
                elif self.rng.random() < 0.65:
                    pref = "self"
                else:
                    pref = "nav"

                inst = invent_instrument(
                    self.rng,
                    inventor_id=agent.id,
                    tick=self.world.tick,
                    existing_blueprints=agent.instruments,
                    preferred_domain=pref,
                )
                # Institutional / cultural prestige reward for useful invention & sharing
                if agent.adopt_instrument(inst):
                    agent.inventions += 1
                    is_novel = self.culture.register_invention(inst)
                    if is_novel:
                        agent.energy += 0.45 * (0.5 + self.config.culture.novelty_reward)
                        tag = f" [SEA T{inst.seafaring_tier}]" if inst.seafaring_tier > 0 else ""
                        tick_events.append(
                            f"t={self.world.tick}: {agent.id} invented {inst.name}{tag}"
                        )

            elif action == "ping_other" and neighbors:
                target, prox_w = neighbors[int(self.rng.integers(0, len(neighbors)))]
                inst = agent.best_instrument("agent")
                has_mind_probe = inst is not None and inst.target_domain == "agent"
                noise = 0.18 * (inst.noise_multiplier if inst else 1.0) / max(prox_w, 0.25)
                sig = target.cognition.respond_to_cognitive_ping(self.rng, noise=noise)
                prev = agent.other_models.get(target.id, np.zeros(6, dtype=float))
                lr = agent.genome.learning_rate * (0.85 if has_mind_probe else 0.35)
                agent.other_models[target.id] = (1.0 - lr) * prev + lr * sig
                # Gradually unlock cognitive theory-of-mind awareness (much faster with MindProbe!)
                prev_aw = agent.other_awareness.get(target.id, 0.0)
                aw_gain = (0.22 if has_mind_probe else 0.07) * (0.5 + 0.5 * min(1.0, agent.model_complexity / 3.0))
                agent.other_awareness[target.id] = min(1.0, prev_aw + aw_gain)
                agent.energy -= 0.03

            elif action == "introspect":
                inst = agent.best_instrument("self")
                has_self_probe = inst is not None and inst.target_domain == "self"
                noise = 0.16 * (inst.noise_multiplier if inst else 1.0)
                sig = agent.cognition.respond_to_cognitive_ping(self.rng, noise=noise)
                lr = (
                    agent.genome.learning_rate
                    * (0.95 if has_self_probe else 0.30)
                    * (0.4 + agent.genome.meta_capacity)
                )
                agent.self_model = (1.0 - lr) * agent.self_model + lr * sig
                # Meta-cognition unlocks slowly early on, accelerates once world modeling & IntroProbes mature!
                aw_gain = (
                    (0.18 if has_self_probe else 0.04)
                    * (0.3 + 0.7 * agent.genome.meta_capacity)
                    * (0.4 + 0.6 * min(1.0, agent.paradigm_level / 2.0))
                )
                agent.self_awareness = min(1.0, agent.self_awareness + aw_gain)
                if macro_acc > 0.50 and agent.self_accuracy() > 0.45:
                    agent.paradigm_level = max(agent.paradigm_level, len(PARADIGM_STAGES) - 1)
                    agent.model_complexity = 4
                agent.energy += 0.06 * self.config.culture.novelty_reward
            elif action == "communicate" and neighbors:
                # Share either best nav or best env blueprint so seafaring spreads culturally!
                nav_inst = agent.best_instrument("nav")
                env_inst = agent.best_instrument("env")
                bp = nav_inst if (nav_inst and nav_inst.seafaring_tier > 0 and self.rng.random() < 0.45) else env_inst
                msg = self.culture.encode_message(
                    sender_id=agent.id,
                    sender_pos=agent.pos,
                    sender_epistemology=agent.epistemology_name,
                    macro_belief=agent.macro_belief,
                    discovered_dims=agent.discovered_dims,
                    paradigm_level=agent.paradigm_level,
                    accuracy_signal=macro_acc,
                    blueprint=bp,
                )
                broadcasts.append(msg)
                self.world.emit_perturbation(agent.pos, np.array([0.05, 0.05]), radius=1)
                agent.energy -= 0.02

            elif action == "craft_gear":
                # Science, invention & engineering directly unlock higher Textile, Tech & Weapon tiers!
                # Max craftable tier scales with local_sci + instrument knowledge (0..3)
                max_tier = 1 + int(local_sci * 2.8 + (0.6 if len(agent.instruments) >= 2 else 0.0))
                if max_tier > 3:
                    max_tier = 3
                craft_prob = float(np.clip(0.28 + 0.55 * local_sci + (0.20 if agent.role == "engineer" else 0.0), 0.15, 0.95))
                agent.energy -= 0.05
                if self.rng.random() < craft_prob:
                    if agent.role == "warrior" and agent.weapon_tier < max_tier:
                        agent.weapon_tier += 1
                    elif agent.role == "engineer":
                        if agent.textile_tier <= agent.engineering_tier and agent.textile_tier < max_tier:
                            agent.textile_tier += 1
                        elif agent.engineering_tier < max_tier:
                            agent.engineering_tier += 1
                        elif agent.weapon_tier < max_tier:
                            agent.weapon_tier += 1
                    else:
                        # Any role can craft basic textiles or weapons up to science-gated cap
                        if agent.textile_tier < max_tier and self.rng.random() < 0.6:
                            agent.textile_tier += 1
                        elif agent.weapon_tier < max_tier:
                            agent.weapon_tier += 1
                    agent.energy += 0.12 * (0.5 + reg.productivity_pressure)

            elif action == "give_neighbor" and neighbors:
                # Altruistic sharing/trade: transfer surplus food or equip neighbor with textiles/gear!
                # Prefer cohesive / same-epistemology or needy neighbors
                target = min(neighbors, key=lambda pair: pair[0].energy)[0]
                if agent.food_store > 0.20:
                    gift = min(agent.food_store * 0.45, 0.55)
                    agent.food_store -= gift
                    target.food_store = min(3.5, target.food_store + gift)
                    target.energy += gift * 0.35
                    self.gifts_cum += 1
                    # Equip neighbor with higher textiles/engineering/weapons if crafted
                    if agent.textile_tier > target.textile_tier and self.rng.random() < 0.4:
                        target.textile_tier = agent.textile_tier
                    if agent.weapon_tier > target.weapon_tier and target.role == "warrior" and self.rng.random() < 0.4:
                        target.weapon_tier = agent.weapon_tier
                    # Giving reduces inter-faction hostility & rewards social reciprocity
                    a_fac = f"{agent.origin_island}:{agent.epistemology_name}"
                    b_fac = f"{target.origin_island}:{target.epistemology_name}"
                    if a_fac != b_fac:
                        fk = (a_fac, b_fac) if a_fac < b_fac else (b_fac, a_fac)
                        if fk in self._hostility:
                            self._hostility[fk] = max(0.0, self._hostility[fk] - 0.28)
                    agent.energy += 0.04 * getattr(agent, "_local_coh", 0.5)

            elif action == "steal_neighbor" and neighbors:
                # Attempt to raid/steal food or gear from a neighbor (prefer out-group or wealthier target)
                outgroup = [nb for nb, _ in neighbors if nb.epistemology_name != agent.epistemology_name or nb.origin_island != agent.origin_island]
                pool_t = outgroup if outgroup else [nb for nb, _ in neighbors]
                target = max(pool_t, key=lambda nb: nb.food_store + nb.energy)
                # Success depends on attacker vs defender combat power (weapons & warriors!)
                atk = agent.combat_power * (0.8 + 0.4 * self.rng.random())
                dfn = target.combat_power * (0.85 + 0.4 * self.rng.random())
                self.thefts_cum += 1
                a_fac = f"{agent.origin_island}:{agent.epistemology_name}"
                b_fac = f"{target.origin_island}:{target.epistemology_name}"
                if a_fac != b_fac:
                    fk = (a_fac, b_fac) if a_fac < b_fac else (b_fac, a_fac)
                    self._hostility[fk] = min(3.0, self._hostility.get(fk, 0.0) + 0.35)
                if atk > dfn:
                    loot = min(target.food_store, 0.65)
                    target.food_store -= loot
                    agent.food_store = min(3.5, agent.food_store + loot)
                    e_loot = min(target.energy * 0.25, 0.35)
                    target.energy -= e_loot
                    agent.energy += e_loot * 0.85
                    if target.weapon_tier > agent.weapon_tier and self.rng.random() < 0.25:
                        agent.weapon_tier = target.weapon_tier
                else:
                    # Repelled raid costs attacker energy
                    agent.energy -= 0.18

            elif action == "rally_battle" and neighbors:
                # Coordinated battle: rally nearby allies vs nearby rival-faction defenders!
                a_fac = f"{agent.origin_island}:{agent.epistemology_name}"
                allies = [agent] + [
                    nb for nb, _ in neighbors
                    if (nb.origin_island == agent.origin_island and nb.epistemology_name == agent.epistemology_name)
                ]
                rivals = [
                    nb for nb, _ in neighbors
                    if (nb.origin_island != agent.origin_island or nb.epistemology_name != agent.epistemology_name)
                ]
                if rivals:
                    self.battles_cum += 1
                    # Coordinated force scales with weapons, engineering, warriors & scientific advantage!
                    atk_force = sum(al.combat_power * (1.0 + 0.25 * isl_science.get(al.current_island, 0.0)) for al in allies)
                    def_force = sum(rv.combat_power * (1.0 + 0.25 * isl_science.get(rv.current_island, 0.0)) for rv in rivals)
                    atk_roll = atk_force * (0.85 + 0.30 * self.rng.random())
                    def_roll = def_force * (0.85 + 0.30 * self.rng.random())

                    if atk_roll > def_roll:
                        winners, losers = allies, rivals
                        atk_won = True
                    else:
                        winners, losers = rivals, allies
                        atk_won = False

                    # Apply battle casualties, tribute, and blueprint capture
                    for ls in losers:
                        ls.energy -= 0.22
                        tribute = min(ls.food_store, 0.35)
                        ls.food_store -= tribute
                        winners[0].food_store = min(3.5, winners[0].food_store + tribute * 0.5)
                    for wn in winners:
                        wn.energy -= 0.08

                    # Escalate into CONQUEST only on a genuine large decisive battle + off cooldown!
                    ratio = max(atk_roll, def_roll) / max(min(atk_roll, def_roll), 0.1)
                    target_isl = rivals[0].current_island
                    last_conq_t = self._conquest_cooldown.get(target_isl, -999)
                    if (
                        atk_won
                        and len(allies) >= 4
                        and len(rivals) >= 2
                        and ratio >= 1.50
                        and (self.world.tick - last_conq_t) >= 25
                    ):
                        self._conquest_cooldown[target_isl] = self.world.tick
                        self.conquests_cum += 1
                        victor_reg = self.culture.get_regime(agent.origin_island)
                        self.culture.regional_regimes[target_isl] = victor_reg
                        for ls in losers:
                            if self.rng.random() < 0.60:
                                if ls.switch_epistemology(agent.epistemology_name):
                                    self.culture.epistemic_conversions_total += 1
                        # Peace treaty / reset hostility after decisive conquest
                        b_fac = f"{rivals[0].origin_island}:{rivals[0].epistemology_name}"
                        fk = (a_fac, b_fac) if a_fac < b_fac else (b_fac, a_fac)
                        self._hostility[fk] = max(0.0, self._hostility.get(fk, 0.0) - 1.2)
                        tick_events.append(
                            f"t={self.world.tick}: CONQUEST! {agent.id}'s coalition ({len(allies)}v{len(rivals)}) conquered Isl#{target_isl} -> {victor_reg.name}"
                        )

        # 4. Deliver cultural broadcasts via O(k) spatial hash lookup (no O(N^2) scan!)
        agents_by_id = {a.id: a for a in self.agents}
        for msg in broadcasts:
            sender = agents_by_id.get(msg.sender_id)
            relay = sender.best_instrument("env").reach if (sender and sender.best_instrument("env")) else 1.0
            # Effective cutoff radius where exp(-eff_decay * dist) >= 0.18
            eff_decay = self.config.culture.proximity_decay / max(1.0, 0.7 + 0.15 * relay)
            max_comm_dist = min(45.0, math.log(1.0 / 0.18) / max(eff_decay, 1e-4))
            recv_cands = self.spatial.query_radius(msg.sender_pos, max_comm_dist)
            if len(recv_cands) > 10:
                idx = self.rng.integers(0, len(recv_cands), size=10)
                recv_cands = [recv_cands[int(i)] for i in idx]
            for receiver in recv_cands:
                if receiver.id == msg.sender_id:
                    continue
                crossed = self.world.water_between(msg.sender_pos, receiver.pos)
                prox = self.culture.proximity_weight(
                    msg.sender_pos, receiver.pos, water_crossed=crossed, relay_reach=relay
                )
                if prox < 0.18:
                    continue

                # Cultural exclusion / sectarian taboo blocks cross-epistemology communication & trade!
                if self.culture.is_culturally_excluded(
                    msg.sender_pos, msg.sender_epistemology, receiver.pos, receiver.epistemology_name
                ):
                    self.culture.cultural_exclusions_total += 1
                    continue

                # Check for First Contact between communities originating on different islands!
                if sender is not None and sender.origin_island != receiver.origin_island:
                    pair = tuple(sorted((sender.origin_island, receiver.origin_island)))
                    if pair not in self._contacted_island_pairs:
                        self._contacted_island_pairs.add(pair)
                        tick_events.append(
                            f"t={self.world.tick}: FIRST CONTACT between Island #{pair[0]} and Island #{pair[1]} cultures!"
                        )

                recv_reg = self.culture.get_regime(receiver.current_island)
                receiver.macro_belief = receiver.epistemology.adopt_social_belief(
                    own_belief=receiver.macro_belief,
                    other_belief=msg.macro_belief,
                    proximity_weight=prox,
                    social_openness=receiver.genome.social_openness,
                    replication_rigor=recv_reg.replication_rigor,
                    other_accuracy_signal=msg.accuracy_signal,
                )
                # Cultural language transmits newly discovered concepts (scaled by regional bandwidth & openness)
                concept_transfer = float(
                    np.clip(prox * receiver.genome.social_openness * (recv_reg.language_bandwidth / 8.0), 0.0, 0.45)
                )
                receiver.discovered_dims = np.maximum(
                    receiver.discovered_dims,
                    (1.0 - concept_transfer) * receiver.discovered_dims + concept_transfer * msg.discovered_dims,
                )
                # Paradigm contagion
                if (
                    msg.paradigm_level > receiver.paradigm_level
                    and msg.accuracy_signal > 0.52
                    and self.rng.random() < prox * recv_reg.conformity_weight
                ):
                    receiver.paradigm_level = msg.paradigm_level
                # Epistemic conversion toward successful nearby communicators
                if (
                    msg.sender_epistemology != receiver.epistemology_name
                    and msg.accuracy_signal > receiver.macro_accuracy(true_macro) + 0.08
                    and self.rng.random()
                    < prox * self.config.culture.epistemic_conversion_rate * receiver.genome.social_openness
                ):
                    if receiver.switch_epistemology(msg.sender_epistemology):
                        self.culture.epistemic_conversions_total += 1
                # Adopt blueprint (including seafaring vessels!)
                if (
                    msg.blueprint is not None
                    and self.rng.random() < prox * receiver.genome.social_openness
                ):
                    if receiver.adopt_instrument(msg.blueprint):
                        self.culture.adoptions_total += 1

        # 5. Biparental Reproduction (fertile F + nearby fertile M) & Individual-Lifespan Mortality
        new_offspring: List[EpistemicAgent] = []
        survivors: List[EpistemicAgent] = []
        mean_macro_now = (
            float(np.mean([a.macro_accuracy(true_macro) for a in self.agents])) if self.agents else 0.0
        )
        mean_comp_now = (
            float(np.mean([a.model_complexity for a in self.agents])) if self.agents else 1.0
        )
        tech_factor = 0.65 * mean_macro_now + 0.35 * ((mean_comp_now - 1.0) / 3.0)
        eco_cap = self.world.estimated_carrying_capacity(tech_factor=tech_factor)
        cap_ratio = len(self.agents) / max(eco_cap, 8.0)

        f_repro_end = self.config.female_repro_end
        m_repro_end = self.config.male_repro_end

        for agent in self.agents:
            # Individual life length with age-dependent senescence mortality
            ind_life = max(25, agent.lifespan)
            senescence_death = False
            if agent.age >= ind_life:
                senescence_death = True
            elif agent.age > int(ind_life * 0.80):
                age_frac = (agent.age - ind_life * 0.80) / max(1.0, ind_life * 0.20)
                senescence_death = bool(self.rng.random() < 0.12 * age_frac)

            starved = agent.energy <= 0.0
            local_pol = float(getattr(agent, "_local_pol", 0.0))
            local_coh = float(getattr(agent, "_local_coh", 1.0))
            conflict_death = local_pol > 0.55 and bool(self.rng.random() < 0.08 * (local_pol - 0.50))

            if (starved or senescence_death or conflict_death) and len(survivors) + len(new_offspring) + (len(self.agents) - 1) > 20:
                self.deaths_cum += 1
                continue
            agent.energy = max(agent.energy, 0.15)
            survivors.append(agent)

            # Biparental Reproduction: fertile female within reproductive window pairs with nearby fertile male!
            eff_repro_e = self.config.reproduction_energy * (0.65 if cap_ratio < 0.50 else 1.0)
            if (
                agent.gender != "F"
                or agent.age < maturity
                or agent.age > f_repro_end
                or agent.repro_cooldown > 0
                or (agent.energy + agent.food_store) < eff_repro_e
            ):
                continue

            local_crowd = self._local_crowd_count(agent.pos, exclude_id=agent.id)
            local_crowd_limit = 28 + int(tech_factor * 32.0)
            cohesion_fert = float(np.clip(0.75 + 0.65 * local_coh - 0.30 * local_pol, 0.35, 1.35))
            # Strong demographic rebound when below carrying capacity (frontier / post-collapse recovery!)
            logistic_birth_prob = float(np.clip((1.85 - 1.05 * cap_ratio) * cohesion_fert, 0.08, 1.0))

            if (
                local_crowd <= local_crowd_limit
                and len(survivors) + len(new_offspring) < self.config.max_agents
                and self.rng.random() < logistic_birth_prob
            ):
                # Find a fertile male partner via O(k) spatial query (wider seasonal clan radius when sparse!)
                mate_radius = 28.0 if cap_ratio < 0.45 else 16.0
                partner: Optional[EpistemicAgent] = None
                for cand in self.spatial.query_radius(agent.pos, mate_radius):
                    if (
                        cand.gender == "M"
                        and maturity <= cand.age <= m_repro_end
                        and cand.energy > 0.30
                    ):
                        partner = cand
                        break
                # Sparse post-collapse fallback: allow pairing with a fertile male on the same island
                if partner is None and cap_ratio < 0.35:
                    for cand in self.agents:
                        if (
                            cand.gender == "M"
                            and cand.current_island == agent.current_island
                            and maturity <= cand.age <= m_repro_end
                        ):
                            partner = cand
                            break
                if partner is None:
                    continue

                # Sustainable maternal birth investment & shorter cooldown during post-collapse rebound
                agent.energy *= 0.82
                agent.repro_cooldown = 2 if cap_ratio < 0.45 else self.config.maternal_cooldown
                partner.energy = max(0.25, partner.energy - 0.04)

                # Twin/rebound birth when recovering from low population
                n_babies = 2 if (cap_ratio < 0.45 and self.rng.random() < 0.30 and len(survivors) + len(new_offspring) + 1 < self.config.max_agents) else 1

                for _ in range(n_babies):
                    child_pos = agent.pos
                    child_isl = self.world.island_at(child_pos)
                    if child_isl < 0:
                        child_isl = agent.current_island

                    child_genome = CognitiveGenome.crossover(
                        agent.genome, partner.genome, self.rng, self.config.mutation_rate
                    )
                    child_gender = "F" if self.rng.random() < 0.50 else "M"
                    child_role = self._sample_gendered_role(self.config.role_mix, child_gender)
                    mean_life = 0.5 * (agent.lifespan + partner.lifespan)
                    child_lifespan = int(np.clip(mean_life + self.rng.normal(0.0, 6.0), 38, 100))
                    child_epist = agent.epistemology_name if self.rng.random() < 0.72 else partner.epistemology_name

                    child = EpistemicAgent(
                        id=f"A{self._next_agent_num:03d}",
                        pos=child_pos,
                        role=child_role,
                        epistemology_name=child_epist,
                        genome=child_genome,
                        energy=0.95,
                        generation=max(agent.generation, partner.generation) + 1,
                        age=0,
                        gender=child_gender,
                        lifespan=child_lifespan,
                        education_progress=0.0,
                        parent_id=agent.id,
                        father_id=partner.id,
                        origin_pos=child_pos,
                        origin_island=child_isl,
                        current_island=child_isl,
                        backend=self.config.llm_backend,
                        model_names=self.config.llm_models,
                    )
                    self._next_agent_num += 1
                    self.births_cum += 1

                    child.macro_belief = np.clip(
                        0.20 * agent.macro_belief + 0.10 * partner.macro_belief + self.rng.normal(0.0, 0.08, size=MACRO_DIMS),
                        0.0,
                        2.0,
                    ).astype(np.float32)
                    child.discovered_dims = np.clip(0.25 * agent.discovered_dims, 0.0, 1.0).astype(np.float32)
                    child.self_awareness = 0.0
                    child.paradigm_level = max(0, agent.paradigm_level - 1)
                    child.model_complexity = 1
                    child.biomes_visited.add(self.world.terrain_at(child_pos))
                    self.world.mark_explored(child_pos, radius=2)
                    new_offspring.append(child)

        self.agents = survivors + new_offspring

        # Periodic dead-reference pruning from `other_models` so memory stays bounded across 100s of generations
        if self.world.tick % 20 == 0:
            alive_ids = {a.id for a in self.agents}
            for a in self.agents:
                a.prune_dead_others(alive_ids)

        # 6. Collect rich quantitative metrics
        agents_by_id = {a.id: a for a in self.agents}
        # True ignorance-calibrated shadow skill: starts low (~5-12%) when uncalibrated and climbs toward ~85%+
        shadow_accs = [float(np.clip(1.0 - a.last_shadow_error / 1.45, 0.0, 1.0)) for a in self.agents]
        macro_accs = [a.macro_accuracy(true_macro) for a in self.agents]
        other_accs = [a.other_accuracy(agents_by_id) for a in self.agents]
        self_accs = [a.self_accuracy() for a in self.agents]

        paradigm_counts: Dict[str, int] = {}
        role_counts: Dict[str, int] = {
            "farmer": 0,
            "engineer": 0,
            "warrior": 0,
            "explorer": 0,
            "inventor": 0,
            "theorist": 0,
        }
        epistemology_counts: Dict[str, int] = {
            "empiricist": 0,
            "kuhnian": 0,
            "dogmatic": 0,
            "exploiter": 0,
        }
        by_island: Dict[int, List[EpistemicAgent]] = {}
        for a in self.agents:
            paradigm_counts[a.paradigm_name] = paradigm_counts.get(a.paradigm_name, 0) + 1
            r_key = "farmer" if a.role == "exploiter" else a.role
            role_counts[r_key] = role_counts.get(r_key, 0) + 1
            epistemology_counts[a.epistemology_name] = (
                epistemology_counts.get(a.epistemology_name, 0) + 1
            )
            if a.current_island >= 0:
                by_island.setdefault(a.current_island, []).append(a)

        dom_paradigm = max(paradigm_counts, key=paradigm_counts.get) if paradigm_counts else "None"

        mean_shadow = float(np.mean(shadow_accs)) if shadow_accs else 0.0
        mean_macro = float(np.mean(macro_accs)) if macro_accs else 0.0
        mean_other = float(np.mean(other_accs)) if other_accs else 0.0
        mean_self = float(np.mean(self_accs)) if self_accs else 0.0
        reality_solved = 0.15 * mean_shadow + 0.45 * mean_macro + 0.20 * mean_other + 0.20 * mean_self

        # Belief polarization (std across all agents' 8D macro beliefs)
        if len(self.agents) >= 2:
            belief_mat = np.vstack([a.macro_belief for a in self.agents])
            polarization = float(np.mean(np.std(belief_mat, axis=0)))
        else:
            polarization = 0.0

        # Between-island belief divergence & per-island summaries
        island_means: List[np.ndarray] = []
        island_summaries: Dict[int, Dict[str, object]] = {}
        for isl, group in sorted(by_island.items()):
            mean_b = np.mean([a.macro_belief for a in group], axis=0)
            island_means.append(mean_b)
            ep_c: Dict[str, int] = {}
            for a in group:
                ep_c[a.epistemology_name] = ep_c.get(a.epistemology_name, 0) + 1
            dom_ep = max(ep_c, key=ep_c.get)
            isl_reg = self.culture.get_regime(isl)
            island_summaries[isl] = {
                "pop": len(group),
                "dominant_epistemology": dom_ep,
                "regime": isl_reg.short_code,
                "macro_acc": float(np.mean([a.macro_accuracy(true_macro) for a in group])),
            }

        if len(island_means) >= 2:
            dists = []
            for i in range(len(island_means)):
                for j in range(i + 1, len(island_means)):
                    dists.append(float(np.linalg.norm(island_means[i] - island_means[j])))
            between_div = float(np.mean(dists))
        else:
            between_div = 0.0

        hab_cells = max(1, self.world.habitable_cell_count)
        pop_density = 100.0 * len(self.agents) / hab_cells
        mean_comp = float(np.mean([a.model_complexity for a in self.agents])) if self.agents else 1.0
        mean_sea = float(np.mean([a.seafaring_tier for a in self.agents])) if self.agents else 0.0
        exp_cov = self.world.exploration_coverage()

        # Emergent human-evolution cultural epoch classification (calibrated for 10x pop & 2x vast land)
        if reality_solved >= 0.65 and mean_comp >= 3.3:
            epoch = "Scientific Civilization"
        elif len(by_island) >= 3 and mean_sea >= 1.5:
            epoch = "Age of Navigation"
        elif mean_macro >= 0.45 and len(self.agents) >= 240:
            epoch = "Agrarian Expansion"
        elif exp_cov >= 0.12 or mean_sea >= 0.6:
            epoch = "Coastal Dispersal"
        else:
            epoch = "Paleolithic Foragers"

        metrics = TickMetrics(
            tick=self.world.tick,
            population=len(self.agents),
            max_generation=max((a.generation for a in self.agents), default=1),
            mean_generation=float(np.mean([a.generation for a in self.agents])) if self.agents else 1.0,
            mean_shadow_accuracy=mean_shadow,
            mean_macro_accuracy=mean_macro,
            mean_other_accuracy=mean_other,
            mean_self_accuracy=mean_self,
            reality_solved_score=reality_solved,
            mean_anomaly=float(np.mean([a.anomaly_load for a in self.agents])) if self.agents else 0.0,
            dominant_paradigm=dom_paradigm,
            paradigm_shifts_cum=self.culture.paradigm_shifts_total,
            inventions_cum=self.culture.inventions_total,
            adoptions_cum=self.culture.adoptions_total,
            epistemic_conversions_cum=self.culture.epistemic_conversions_total,
            lexicon_size=len(self.culture.lexicon),
            mean_instruments=float(np.mean([len(a.instruments) for a in self.agents])) if self.agents else 0.0,
            mean_energy=float(np.mean([a.energy for a in self.agents])) if self.agents else 0.0,
            exploration_coverage=exp_cov,
            islands_colonized=len(by_island),
            total_islands=self.world.num_islands,
            belief_polarization=polarization,
            between_island_divergence=between_div,
            mean_model_complexity=mean_comp,
            mean_seafaring_tier=mean_sea,
            mean_migration_dist=float(np.mean([a.migration_distance for a in self.agents])) if self.agents else 0.0,
            pop_density_per_100_land=pop_density,
            carrying_capacity=eco_cap,
            mean_local_polarization=float(np.mean([getattr(a, "_local_pol", 0.0) for a in self.agents])) if self.agents else 0.0,
            mean_local_cohesion=float(np.mean([getattr(a, "_local_coh", 1.0) for a in self.agents])) if self.agents else 1.0,
            mean_age=float(np.mean([a.age for a in self.agents])) if self.agents else 0.0,
            births_cum=self.births_cum,
            deaths_cum=self.deaths_cum,
            geological_events_cum=self.geological_events_cum,
            cultural_exclusions_cum=self.culture.cultural_exclusions_total,
            cultural_regime_shifts_cum=self.culture.regime_shifts_total,
            gifts_cum=self.gifts_cum,
            thefts_cum=self.thefts_cum,
            battles_cum=self.battles_cum,
            conquests_cum=self.conquests_cum,
            mean_food_store=float(np.mean([a.food_store for a in self.agents])) if self.agents else 0.0,
            mean_textile_tier=float(np.mean([a.textile_tier for a in self.agents])) if self.agents else 0.0,
            mean_engineering_tier=float(np.mean([a.engineering_tier for a in self.agents])) if self.agents else 0.0,
            mean_weapon_tier=float(np.mean([a.weapon_tier for a in self.agents])) if self.agents else 0.0,
            female_ratio=float(np.mean([1.0 if a.gender == "F" else 0.0 for a in self.agents])) if self.agents else 0.5,
            juvenile_count=sum(1 for a in self.agents if a.age < maturity),
            adult_count=sum(
                1
                for a in self.agents
                if maturity <= a.age <= (f_repro_end if a.gender == "F" else m_repro_end)
            ),
            elder_count=sum(
                1
                for a in self.agents
                if a.age > (f_repro_end if a.gender == "F" else m_repro_end)
            ),
            mean_lifespan=float(np.mean([a.lifespan for a in self.agents])) if self.agents else float(self.config.max_lifespan),
            maternal_care_cum=self.maternal_care_cum,
            cultural_epoch=epoch,
            active_wave_names=[
                f"{w.name}{'[EXCL]' if w.exclusive else ''}@Isl#{w.island_id}"
                for w in self.culture.active_waves
            ],
            role_counts=role_counts,
            epistemology_counts=epistemology_counts,
            island_summaries=island_summaries,
            events=tick_events,
        )
        self.history.append(metrics)
        if tick_events:
            self.event_log.extend(tick_events)
            if len(self.event_log) > self._max_event_log:
                del self.event_log[: len(self.event_log) - self._max_event_log]
        return metrics

    def run(self, ticks: Optional[int] = None) -> List[TickMetrics]:
        """Run the simulation for `ticks` steps and return full history."""
        n = ticks if ticks is not None else self.config.ticks
        for _ in range(n):
            self.step()
        return self.history
