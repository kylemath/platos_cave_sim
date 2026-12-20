"""Base components and composable scientific & navigational instruments (slotted + precomputed)."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Dict, List, Tuple
import numpy as np


@dataclass(frozen=True, slots=True)
class BaseComponent:
    """Primitive physical/informational building block for instruments."""

    name: str
    energy_cost: float
    reach_bonus: float
    bandwidth_bonus: int
    noise_reduction: float
    perturbation_power: float
    seafaring_bonus: int
    target_affinity: str


BASE_COMPONENTS: Dict[str, BaseComponent] = {
    "resonator": BaseComponent("resonator", 0.08, 1.2, 1, 0.15, 0.25, 0, "env"),
    "coupler": BaseComponent("coupler", 0.10, 1.5, 1, 0.10, 0.35, 0, "env"),
    "filter": BaseComponent("filter", 0.06, 0.4, 0, 0.35, 0.05, 0, "any"),
    "amplifier": BaseComponent("amplifier", 0.12, 2.0, 1, -0.05, 0.50, 0, "env"),
    "mirror_latch": BaseComponent("mirror_latch", 0.09, 0.5, 1, 0.20, 0.20, 0, "self"),
    "social_ping": BaseComponent("social_ping", 0.09, 1.8, 1, 0.15, 0.30, 0, "agent"),
    "splitter": BaseComponent("splitter", 0.07, 1.0, 1, 0.10, 0.15, 0, "any"),
    "hull_float": BaseComponent("hull_float", 0.08, 1.0, 0, 0.05, 0.05, 1, "nav"),
    "compass_coil": BaseComponent("compass_coil", 0.09, 2.2, 1, 0.12, 0.10, 1, "nav"),
}

_COMP_NAMES: Tuple[str, ...] = tuple(BASE_COMPONENTS.keys())
_DOMAIN_WEIGHTS: Dict[str, np.ndarray] = {}
for _dom in ("env", "agent", "self", "nav"):
    _w = np.array(
        [2.6 if BASE_COMPONENTS[c].target_affinity in (_dom, "any") else 0.7 for c in _COMP_NAMES],
        dtype=np.float64,
    )
    _w /= _w.sum()
    _DOMAIN_WEIGHTS[_dom] = np.cumsum(_w)

_DOMAIN_PREFIX = {"env": "Field", "agent": "Mind", "self": "Intro", "nav": "Vessel"}


@dataclass(slots=True)
class Instrument:
    """A composed probe or navigational tool with all stats precomputed at creation."""

    id: str
    name: str
    components: Tuple[str, ...]
    inventor_id: str
    created_tick: int
    generation: int = 1
    adoptions: int = 1

    # Precomputed O(1) fields
    energy_cost: float = field(init=False)
    reach: float = field(init=False)
    extra_channels: int = field(init=False)
    noise_multiplier: float = field(init=False)
    perturbation_power: float = field(init=False)
    seafaring_tier: int = field(init=False)
    target_domain: str = field(init=False)
    complexity: int = field(init=False)
    _signature: Tuple[str, ...] = field(init=False)
    _base_score: float = field(init=False)

    def __post_init__(self) -> None:
        e_cost = 0.0
        reach_b = 0.0
        bw = 0
        n_red = 0.0
        p_pow = 0.0
        sea = 0
        c_env = c_agent = c_self = c_nav = 0
        for c in self.components:
            bc = BASE_COMPONENTS[c]
            e_cost += bc.energy_cost
            reach_b += bc.reach_bonus
            bw += bc.bandwidth_bonus
            n_red += bc.noise_reduction
            p_pow += bc.perturbation_power
            sea += bc.seafaring_bonus
            aff = bc.target_affinity
            if aff == "env":
                c_env += 1
            elif aff == "agent":
                c_agent += 1
            elif aff == "self":
                c_self += 1
            elif aff == "nav":
                c_nav += 1

        self.energy_cost = e_cost
        self.reach = 1.0 + reach_b
        self.extra_channels = bw
        nm = 1.0 - n_red
        self.noise_multiplier = 0.15 if nm < 0.15 else (1.2 if nm > 1.2 else nm)
        self.perturbation_power = p_pow
        self.seafaring_tier = sea
        self.complexity = len(self.components)
        self._signature = tuple(sorted(self.components))
        self._base_score = self.reach + self.extra_channels + self.perturbation_power + 1.2 * self.seafaring_tier

        best_dom = "env"
        best_cnt = c_env
        if c_agent > best_cnt:
            best_dom, best_cnt = "agent", c_agent
        if c_self > best_cnt:
            best_dom, best_cnt = "self", c_self
        if c_nav > best_cnt:
            best_dom, best_cnt = "nav", c_nav
        self.target_domain = best_dom

    def signature(self) -> Tuple[str, ...]:
        return self._signature


def _pick_comp(rng: np.random.Generator, cdf: np.ndarray) -> str:
    idx = int(np.searchsorted(cdf, rng.random()))
    return _COMP_NAMES[idx if idx < len(_COMP_NAMES) else len(_COMP_NAMES) - 1]


def invent_instrument(
    rng: np.random.Generator,
    inventor_id: str,
    tick: int,
    existing_blueprints: List[Instrument],
    preferred_domain: str = "env",
    max_components: int = 4,
) -> Instrument:
    """Compose a novel instrument from base components or by upgrading an existing one."""
    cdf = _DOMAIN_WEIGHTS.get(preferred_domain, _DOMAIN_WEIGHTS["env"])

    if existing_blueprints and rng.random() < 0.65:
        parent = existing_blueprints[int(rng.integers(0, len(existing_blueprints)))]
        if len(parent.components) < max_components:
            comps = parent.components + (_pick_comp(rng, cdf),)
            gen = parent.generation + 1
        else:
            n_c = int(rng.integers(2, max_components + 1))
            comps = tuple(_pick_comp(rng, cdf) for _ in range(n_c))
            gen = parent.generation + 1
    else:
        n_c = int(rng.integers(1, min(3, max_components) + 1))
        comps = tuple(_pick_comp(rng, cdf) for _ in range(n_c))
        gen = 1

    inst_id = f"inst_{tick}_{inventor_id}_{int(rng.integers(100, 999))}"
    short_parts = "-".join(c[:3].capitalize() for c in comps)
    tmp = Instrument(
        id=inst_id,
        name="",
        components=comps,
        inventor_id=inventor_id,
        created_tick=tick,
        generation=gen,
    )
    tmp.name = f"{_DOMAIN_PREFIX[tmp.target_domain]}Probe[{short_parts}]"
    return tmp
