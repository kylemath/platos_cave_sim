"""Curated epistemological experiment presets (10x individual scale on 2x vast 256x100 world)."""

from __future__ import annotations

from typing import Dict

from .config import CultureConfig, RealityConfig, SimulationConfig


def get_preset(
    name: str,
    seed: int = 42,
    ticks: int = 180,
    origin_mode: str = "central",
) -> SimulationConfig:
    """Return a pre-configured SimulationConfig for classic epistemological experiments."""
    if name == "pinball_circuit":
        return SimulationConfig(
            seed=seed,
            ticks=ticks,
            origin_mode=origin_mode,
            initial_agents=160,
            max_agents=600,
            composition_jitter=0.14,
            reality=RealityConfig(
                name="pinball_circuit",
                grid_width=360,
                grid_height=142,
                coupling_strength=0.32,
                nonlinearity=0.55,
                hidden_threshold=0.55,
                sensor_noise=0.13,
                island_count=11,
                geological_event_interval=55,
            ),
            culture=CultureConfig(
                language_bandwidth=4,
                novelty_reward=0.45,
                replication_rigor=0.60,
                zeitgeist_wave_interval=38,
            ),
        )

    if name == "kuhn_paradigm_shift":
        return SimulationConfig(
            seed=seed,
            ticks=ticks,
            origin_mode=origin_mode,
            initial_agents=180,
            max_agents=600,
            composition_jitter=0.12,
            epistemology_mix={"kuhnian": 0.65, "empiricist": 0.20, "dogmatic": 0.15},
            reality=RealityConfig(
                name="kuhn_paradigm_shift",
                grid_width=360,
                grid_height=142,
                coupling_strength=0.25,
                nonlinearity=0.42,
                regime_shift_tick=max(30, ticks // 2),
                island_count=11,
                geological_event_interval=50,
            ),
            culture=CultureConfig(
                kuhn_crisis_threshold=0.48,
                conformity_weight=0.45,
                onboarding_fidelity=0.82,
                zeitgeist_wave_interval=32,
            ),
        )

    if name == "dogma_vs_empiricism":
        return SimulationConfig(
            seed=seed,
            ticks=ticks,
            origin_mode=origin_mode,
            initial_agents=160,
            max_agents=600,
            composition_jitter=0.16,
            epistemology_mix={"dogmatic": 0.60, "empiricist": 0.30, "kuhnian": 0.10},
            reality=RealityConfig(
                name="dogma_vs_empiricism",
                grid_width=360,
                grid_height=142,
                sensor_noise=0.10,
                island_count=11,
                geological_event_interval=48,
            ),
            culture=CultureConfig(
                conformity_weight=0.62,
                replication_rigor=0.28,
                novelty_reward=0.22,
                regional_belief_variance=0.42,
                zeitgeist_wave_interval=28,
                cultural_exclusion_prob=0.60,
            ),
        )

    if name == "self_discovery":
        return SimulationConfig(
            seed=seed,
            ticks=ticks,
            origin_mode=origin_mode,
            initial_agents=180,
            max_agents=600,
            composition_jitter=0.12,
            epistemology_mix={"empiricist": 0.45, "kuhnian": 0.45, "dogmatic": 0.10},
            role_mix={
                "theorist": 0.24,
                "inventor": 0.22,
                "explorer": 0.16,
                "farmer": 0.16,
                "engineer": 0.14,
                "warrior": 0.08,
            },
            reality=RealityConfig(
                name="self_discovery",
                grid_width=360,
                grid_height=142,
                sensor_noise=0.08,
                island_count=11,
                geological_event_interval=60,
            ),
            culture=CultureConfig(
                language_bandwidth=6,
                novelty_reward=0.55,
                replication_rigor=0.70,
                onboarding_fidelity=0.85,
                zeitgeist_wave_interval=42,
            ),
        )

    if name == "mixed_regimes":
        return SimulationConfig(
            seed=seed,
            ticks=ticks,
            origin_mode=origin_mode,
            initial_agents=200,
            max_agents=650,
            composition_jitter=0.18,
            epistemology_mix={"empiricist": 0.25, "kuhnian": 0.25, "dogmatic": 0.25, "exploiter": 0.25},
            reality=RealityConfig(
                name="mixed_regimes",
                grid_width=360,
                grid_height=142,
                coupling_strength=0.30,
                nonlinearity=0.48,
                sensor_noise=0.11,
                island_count=11,
                geological_event_interval=50,
                recurring_physics_shift_interval=90,
            ),
            culture=CultureConfig(
                enable_regional_regimes=True,
                regime_drift_interval=36,
                regional_belief_variance=0.40,
                zeitgeist_wave_interval=30,
                cultural_exclusion_prob=0.45,
            ),
        )

    raise ValueError(
        f"Unknown preset '{name}'. Available: {list(PRESET_DESCRIPTIONS.keys())}"
    )


PRESET_DESCRIPTIONS: Dict[str, str] = {
    "pinball_circuit": "Inferring a biome-modulated nonlinear 'pinball machine' circuit via migration & probes.",
    "kuhn_paradigm_shift": "Kuhnian normal science, anomaly buildup, geological shifts, and regime-shift revolutions.",
    "dogma_vs_empiricism": "Geographically isolated dogmatic enclaves, sectarian cultural exclusion & empirical inquiry.",
    "self_discovery": "Multi-stage unfolding across vast landmasses to solve 16D reality, other minds, and self-ensemble.",
    "mixed_regimes": "All 4 epistemic regimes co-evolving across continents with epochal cultural & physical regime shifts.",
}
