"""Unit and integration tests for platos_cave_sim (archipelago geography, migration & epistemics)."""

from platos_cave.presets import PRESET_DESCRIPTIONS, get_preset
from platos_cave.simulation import Simulation
from platos_cave.world import TERRAIN_DEEP_SEA, TERRAIN_PLAINS


def test_all_presets_run_cleanly_both_origins():
    for origin in ("central", "archipelago"):
        for name in PRESET_DESCRIPTIONS:
            cfg = get_preset(name, seed=7, ticks=35, origin_mode=origin)
            sim = Simulation(cfg)
            hist = sim.run()
            assert len(hist) == 35
            assert hist[-1].population >= 4
            assert 0.0 <= hist[-1].mean_macro_accuracy <= 1.0
            assert 0.0 <= hist[-1].reality_solved_score <= 1.0
            assert sim.world.num_islands >= 2
            assert (sim.world.terrain == TERRAIN_DEEP_SEA).any()
            assert (sim.world.terrain == TERRAIN_PLAINS).any()


def test_central_vs_archipelago_origin_semantics():
    cfg_central = get_preset("pinball_circuit", seed=42, ticks=120, origin_mode="central")
    sim_c = Simulation(cfg_central)
    # All initial agents start on Island 0 in central mode
    assert {a.origin_island for a in sim_c.agents} == {0}
    hist_c = sim_c.run()
    # Exploration should expand over time
    assert hist_c[-1].exploration_coverage > hist_c[0].exploration_coverage

    cfg_arch = get_preset("dogma_vs_empiricism", seed=42, ticks=120, origin_mode="archipelago")
    sim_a = Simulation(cfg_arch)
    # Agents start distributed across multiple isolated islands
    assert len({a.origin_island for a in sim_a.agents}) >= 2
    hist_a = sim_a.run()
    # Geographically concentrated starting priors produce measurable between-island divergence
    assert hist_a[0].between_island_divergence > 0.0


def test_epistemic_progression_and_zeitgeist_waves():
    cfg = get_preset("self_discovery", seed=42, ticks=160, origin_mode="archipelago")
    sim = Simulation(cfg)
    hist = sim.run()
    # Agents must start in true Plato's Cave ignorance (<10% of reality solved!) and steadily climb
    assert hist[0].reality_solved_score < 0.10
    assert hist[-1].reality_solved_score > hist[0].reality_solved_score + 0.12
    assert hist[-1].mean_macro_accuracy > hist[0].mean_macro_accuracy
    assert hist[-1].inventions_cum > 0
    assert hist[-1].mean_model_complexity > 1.0
    assert any("ZEITGEIST" in ev for ev in sim.event_log)


def test_kuhn_paradigm_shift_triggers_revolutions():
    cfg = get_preset("kuhn_paradigm_shift", seed=42, ticks=120, origin_mode="central")
    sim = Simulation(cfg)
    hist = sim.run()
    assert sim.world.regime_shifted is True
    assert hist[-1].paradigm_shifts_cum > 0


def test_human_evolution_land_balance_geology_and_cultural_exclusion():
    cfg = get_preset("dogma_vs_empiricism", seed=42, ticks=120, origin_mode="central")
    sim = Simulation(cfg)
    # 4x vast habitable land (~18,000-21,000 tiles) with 10x individual population!
    assert sim.world.habitable_cell_count >= 14000
    assert len(sim.agents) >= 150
    hist = sim.run()
    last = hist[-1]
    assert last.population >= 100
    assert last.geological_events_cum >= 2
    assert last.births_cum > 0 and last.deaths_cum > 0
    assert 0.0 <= last.mean_local_cohesion <= 1.0
    assert last.mean_local_polarization >= 0.0
    assert any("GEOLOGY:" in ev for ev in sim.event_log)
    # Verify explicit geological event types work cleanly
    msg_sea = sim.world.apply_geological_event("sea_level_rise")
    msg_mtn = sim.world.apply_geological_event("mountain_uplift")
    msg_dry = sim.world.apply_geological_event("aridification")
    assert "Sea-Level Rise" in msg_sea
    assert "Mountain Uplift" in msg_mtn
    assert "Aridification" in msg_dry


def test_mixed_regimes_spatial_and_temporal_variation():
    cfg = get_preset("mixed_regimes", seed=42, ticks=160, origin_mode="archipelago")
    sim = Simulation(cfg)
    # Multiple distinct institutional regimes assigned across islands at tick 0
    initial_regimes = {r.name for r in sim.culture.regional_regimes.values()}
    assert len(initial_regimes) >= 2
    hist = sim.run()
    last = hist[-1]
    assert last.cultural_regime_shifts_cum >= 2
    assert sim.world.regime_shifted is True
    assert any("CULTURAL REGIME SHIFT" in ev for ev in sim.event_log)
    assert all("regime" in info for info in last.island_summaries.values())


def test_jobs_economy_give_steal_and_battles():
    cfg = get_preset("mixed_regimes", seed=42, ticks=100, origin_mode="central")
    sim = Simulation(cfg)
    hist = sim.run()
    last = hist[-1]
    # Verify expanded 6-job economy & science-linked crafting/giving/stealing/conflict
    assert set(last.role_counts.keys()) == {"farmer", "engineer", "warrior", "explorer", "inventor", "theorist"}
    assert last.gifts_cum > 0
    assert last.thefts_cum > 0
    assert last.battles_cum > 0
    assert last.mean_textile_tier > 0.0
    assert last.mean_weapon_tier > 0.0


def test_biparental_lifecycle_genders_and_maternal_care():
    cfg = get_preset("mixed_regimes", seed=42, ticks=90, origin_mode="central")
    sim = Simulation(cfg)
    # Check gender-biased job composition at initialization (warriors skewed male, engineers/farmers skewed female)
    m_warriors = sum(1 for a in sim.agents if a.gender == "M" and a.role == "warrior")
    f_warriors = sum(1 for a in sim.agents if a.gender == "F" and a.role == "warrior")
    assert m_warriors > f_warriors
    # Individual lifespans vary across population
    assert len({a.lifespan for a in sim.agents}) > 5

    hist = sim.run()
    last = hist[-1]
    assert last.births_cum > 0
    assert last.maternal_care_cum > 0
    assert 0.25 < last.female_ratio < 0.75
    assert last.juvenile_count + last.adult_count + last.elder_count == last.population
    # Offspring have both mother (parent_id) and father (father_id) from biparental pairing
    children = [a for a in sim.agents if a.generation >= 2]
    assert len(children) > 0
    assert all(c.parent_id is not None and c.father_id is not None for c in children)


def test_population_recovers_after_severe_collapse():
    cfg = get_preset("mixed_regimes", seed=42, ticks=120, origin_mode="central")
    sim = Simulation(cfg)
    sim.run(25)
    # Simulate a catastrophic age-stratified population bottleneck / plague down to ~35 survivors
    stride = max(1, len(sim.agents) // 35)
    sim.agents = sim.agents[::stride][:35]
    bottleneck_pop = len(sim.agents)
    assert bottleneck_pop <= 35
    # Run 75 more ticks and verify the population recovers strongly!
    sim.run(75)
    assert len(sim.agents) > bottleneck_pop * 2.0
