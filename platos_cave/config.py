"""Quantitative, parameterized configurations for realities, geography, cultures, and experiments."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Dict, List


@dataclass
class RealityConfig:
    """Parameters defining a multi-level reductive world with realistic archipelago geography.

    Level 0 (Substrate): 2D terrain + spatial dynamical system (fields, circuits, couplings)
        with biome-modulated physics (so exploring multiple islands reveals new regimes!).
    Level 1 (Phenomenology / Shadows): Noisy, proximal sensory projections seen by agents.
    Level 2 (Macro-Laws / Forms): Hidden 8D global + biome-coupled invariants & causal laws.
    """

    name: str = "pinball_circuit"
    grid_width: int = 360
    grid_height: int = 142
    grid_size: int = 142  # Backwards-compat alias (min dim)
    latent_dims: int = 4  # Hidden substrate channels per cell (voltage, flux, heat, phase)
    shadow_dims: int = 2  # Proximal observable "shadow" channels without instruments
    coupling_strength: float = 0.28  # Spatial diffusion / circuit coupling
    nonlinearity: float = 0.35  # Nonlinear threshold/saturation ("pinball bumper" dynamics)
    dissipation: float = 0.08  # Energy decay per tick
    resource_regen: float = 0.14  # Ecological replenishment supporting 10x individual settlements
    sensor_noise: float = 0.12  # Observation noise on raw shadows
    process_noise: float = 0.03  # Intrinsic stochasticity of substrate
    hidden_frequency: float = 0.25  # Macro-level oscillatory / driving law frequency
    hidden_threshold: float = 0.65  # Macro-level phase-transition / bumper trigger threshold
    regime_shift_tick: int = 0  # Optional tick where hidden macro parameters shift (0 = none)
    # Geography parameters (4x vast world: ~19,500+ habitable land tiles)
    island_count: int = 11  # Outer continents & island chains around ancestral cradle landmass
    sea_level: float = 0.39  # Lower sea level -> vast continents + island chains
    sea_crossing_cost: float = 0.28  # Base energy cost to traverse open water (reduced by tech)
    biome_physics_variance: float = 0.30  # How much local physics differs across biomes/islands
    crowding_radius: float = 4.5  # Local foraging/settlement radius
    geological_event_interval: int = 55  # Dynamic sea-level rise / mountain uplift / desertification (0 = off)
    recurring_physics_shift_interval: int = 0  # Optional periodic hidden-law drift every N ticks (0 = off)


@dataclass
class CultureConfig:
    """Parameters governing communication, onboarding, regional belief waves, and incentives."""

    language_bandwidth: int = 4  # Symbols/concepts per message
    semantic_noise: float = 0.08  # Distortion during cultural transmission
    onboarding_fidelity: float = 0.75  # How much of parent/local paradigm offspring inherit
    productivity_pressure: float = 0.45  # Reward weight for immediate resource extraction
    novelty_reward: float = 0.35  # Reward weight for discovering anomalies / inventing probes
    replication_rigor: float = 0.50  # Weight placed on empirical verification before adoption
    conformity_weight: float = 0.32  # Social/zeitgeist pull toward dominant local paradigm
    kuhn_crisis_threshold: float = 0.52  # Anomaly load triggering a paradigm shift
    proximity_decay: float = 0.11  # Spatial decay tuned for vast 180x70 continental geography
    water_comm_penalty: float = 0.55  # Communication attenuation across water barriers
    # Dynamic intra-run variation in beliefs, epistemologies & social isolation
    regional_belief_variance: float = 0.30  # Geographic divergence in starting beliefs/epistemologies
    zeitgeist_wave_interval: int = 35  # Every N ticks, a localized ideological/epistemic movement can arise
    epistemic_conversion_rate: float = 0.06  # Rate at which agents adopt dominant local epistemology
    cultural_exclusion_prob: float = 0.35  # Chance a dogmatic/sectarian wave imposes outsider exclusion/taboo
    # Spatial & temporal intra-run regime variation (regional institutional presets + epochal drift)
    enable_regional_regimes: bool = True  # Assign distinct cultural/institutional regimes per island/region
    regime_drift_interval: int = 45  # Every N ticks, an inhabited island can undergo an institutional regime shift (0 = off)
    # Gender-biased job force weights (differing across jobs, configurable per culture/experiment)
    female_role_weights: Dict[str, float] = field(
        default_factory=lambda: {
            "farmer": 1.35,
            "engineer": 1.35,   # Textile & tech engineering
            "warrior": 0.30,
            "explorer": 0.65,
            "inventor": 1.05,
            "theorist": 1.15,
        }
    )
    male_role_weights: Dict[str, float] = field(
        default_factory=lambda: {
            "farmer": 0.85,
            "engineer": 0.80,
            "warrior": 1.85,
            "explorer": 1.40,
            "inventor": 1.00,
            "theorist": 0.95,
        }
    )


@dataclass
class SimulationConfig:
    """Top-level configuration for a full epistemological experiment."""

    seed: int = 42
    ticks: int = 200
    origin_mode: str = "central"  # "central" (Out-of-Cradle migration) or "archipelago" (isolated bands)
    initial_agents: int = 160  # 10x larger ancestral population across 2x larger world (~9,500 land tiles)
    max_agents: int = 600  # 10x individual scale with ecological carrying capacity governing real pop
    max_lifespan: int = 68  # Mean individual life length (individuals vary around this)
    maturity_age: int = 9   # End of childhood education & maternal care period
    female_repro_end: int = 44  # End of female reproductive window (post-repro elder mentor phase follows)
    male_repro_end: int = 56  # End of male reproductive window
    maternal_cooldown: int = 3  # Minimum ticks between births for a mother
    composition_jitter: float = 0.15  # Intra-preset variation in starting epistemology/role mix
    epistemology_mix: Dict[str, float] = field(
        default_factory=lambda: {
            "empiricist": 0.35,
            "kuhnian": 0.35,
            "dogmatic": 0.15,
            "exploiter": 0.15,
        }
    )
    role_mix: Dict[str, float] = field(
        default_factory=lambda: {
            "farmer": 0.24,
            "engineer": 0.16,
            "warrior": 0.14,
            "explorer": 0.18,
            "inventor": 0.14,
            "theorist": 0.14,
        }
    )
    mutation_rate: float = 0.10
    reproduction_energy: float = 1.15
    initial_energy: float = 1.45
    base_metabolism: float = 0.032
    llm_backend: str = "local-ensemble"  # "local-ensemble" or "ollama"
    llm_models: List[str] = field(
        default_factory=lambda: ["percept-tiny", "causal-micro", "critic-mini", "social-nano"]
    )
    reality: RealityConfig = field(default_factory=RealityConfig)
    culture: CultureConfig = field(default_factory=CultureConfig)
