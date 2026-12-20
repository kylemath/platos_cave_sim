"""Cognitive architecture: slotted, zero-alloc lightweight LLM ensemble governing agent decisions.

Supports 10 embodied actions spanning survival, food production, crafting (textiles/engineering/weapons),
scientific inquiry, giving/trade, stealing/raiding, and coordinated battles/conquests.
"""

from __future__ import annotations

from dataclasses import dataclass, field
import json
import math
from typing import List, Optional
import urllib.request
import numpy as np


ACTIONS = (
    "harvest",         # 0: Food production / farming / foraging
    "move_explore",    # 1: Move to explore new spatial cells / migrate
    "ping_env",        # 2: Actively perturb & measure the environment
    "invent",          # 3: Compose a new scientific/seafaring instrument
    "ping_other",      # 4: Probe a nearby agent to infer their model/cognition
    "introspect",      # 5: Probe own cognitive ensemble (meta-epistemology)
    "communicate",     # 6: Broadcast hypothesis/blueprint to nearby agents
    "craft_gear",      # 7: Engineer textiles, tech gear, or forge weapons
    "give_neighbor",   # 8: Share food/gear with cohesive/allied neighbor
    "steal_neighbor",  # 9: Raid/steal from neighbor (escalates hostility -> battles!)
    "rally_battle",    # 10: Launch coordinated battle / conquest with local allies
)


@dataclass(slots=True)
class CognitiveGenome:
    """Heritable parameters of an agent's lightweight LLM ensemble (precomputed vector)."""

    ensemble_weights: np.ndarray
    temperature: float
    learning_rate: float
    curiosity_bias: float
    social_openness: float
    meta_capacity: float
    aggression: float = 0.25  # Individual personality: 0.0 (pacifist/diplomat) <-> 1.0 (bellicose/raider)
    _norm_w: np.ndarray = field(init=False)
    _vec: np.ndarray = field(init=False)

    def __post_init__(self) -> None:
        w = np.asarray(self.ensemble_weights, dtype=np.float32)
        s = float(np.sum(w)) + 1e-8
        nw = w / np.float32(s)
        self.ensemble_weights = nw
        self._norm_w = nw
        self._vec = np.array(
            [nw[0], nw[1], nw[2], nw[3], self.temperature, self.curiosity_bias],
            dtype=np.float32,
        )

    def to_vector(self) -> np.ndarray:
        return self._vec

    def mutate(self, rng: np.random.Generator, rate: float) -> "CognitiveGenome":
        w = np.clip(self.ensemble_weights + rng.normal(0.0, rate, size=4).astype(np.float32), 0.05, 2.0)
        return CognitiveGenome(
            ensemble_weights=w,
            temperature=float(np.clip(self.temperature + rng.normal(0.0, rate * 0.5), 0.15, 1.5)),
            learning_rate=float(np.clip(self.learning_rate + rng.normal(0.0, rate * 0.3), 0.03, 0.5)),
            curiosity_bias=float(np.clip(self.curiosity_bias + rng.normal(0.0, rate), 0.05, 1.0)),
            social_openness=float(np.clip(self.social_openness + rng.normal(0.0, rate), 0.05, 1.0)),
            meta_capacity=float(np.clip(self.meta_capacity + rng.normal(0.0, rate), 0.05, 1.0)),
            aggression=float(np.clip(self.aggression + rng.normal(0.0, rate), 0.02, 0.95)),
        )

    @staticmethod
    def crossover(
        mother: "CognitiveGenome",
        father: "CognitiveGenome",
        rng: np.random.Generator,
        rate: float,
    ) -> "CognitiveGenome":
        """Biparental sexual recombination: mix traits from both parents + random genetic variation."""
        # Per-gene random blending weight (continuous recombination) + Gaussian mutation
        alpha_w = rng.uniform(0.25, 0.75, size=4).astype(np.float32)
        w = alpha_w * mother.ensemble_weights + (np.float32(1.0) - alpha_w) * father.ensemble_weights
        w = np.clip(w + rng.normal(0.0, rate, size=4).astype(np.float32), 0.05, 2.0)

        def _mix(a: float, b: float, std: float, lo: float, hi: float) -> float:
            p = rng.random()
            val = p * a + (1.0 - p) * b + float(rng.normal(0.0, std))
            return lo if val < lo else (hi if val > hi else val)

        return CognitiveGenome(
            ensemble_weights=w,
            temperature=_mix(mother.temperature, father.temperature, rate * 0.5, 0.15, 1.5),
            learning_rate=_mix(mother.learning_rate, father.learning_rate, rate * 0.3, 0.03, 0.5),
            curiosity_bias=_mix(mother.curiosity_bias, father.curiosity_bias, rate, 0.05, 1.0),
            social_openness=_mix(mother.social_openness, father.social_openness, rate, 0.05, 1.0),
            meta_capacity=_mix(mother.meta_capacity, father.meta_capacity, rate, 0.05, 1.0),
            aggression=_mix(mother.aggression, father.aggression, rate, 0.02, 0.95),
        )


_ROLE_BASES = {
    "explorer": np.array([0.25, 0.25, 0.40, 0.10], dtype=np.float32),
    "inventor": np.array([0.20, 0.35, 0.35, 0.10], dtype=np.float32),
    "theorist": np.array([0.15, 0.40, 0.20, 0.25], dtype=np.float32),
    "farmer": np.array([0.48, 0.15, 0.10, 0.27], dtype=np.float32),
    "exploiter": np.array([0.45, 0.20, 0.10, 0.25], dtype=np.float32),
    "engineer": np.array([0.30, 0.36, 0.20, 0.14], dtype=np.float32),
    "warrior": np.array([0.38, 0.14, 0.14, 0.34], dtype=np.float32),
}
_DEFAULT_BASE = np.array([0.25, 0.25, 0.25, 0.25], dtype=np.float32)


def random_genome(rng: np.random.Generator, role: str) -> CognitiveGenome:
    """Initialize a genome biased by job/archetype."""
    base = _ROLE_BASES.get(role, _DEFAULT_BASE)
    w = np.clip(base + rng.normal(0.0, 0.06, size=4).astype(np.float32), 0.05, 1.0)
    agg_base = 0.52 if role == "warrior" else (0.28 if role == "explorer" else 0.18)
    return CognitiveGenome(
        ensemble_weights=w,
        temperature=float(np.clip(rng.normal(0.55, 0.15), 0.2, 1.2)),
        learning_rate=float(np.clip(rng.normal(0.18, 0.05), 0.05, 0.4)),
        curiosity_bias=float(np.clip(float(base[2]) + rng.normal(0.0, 0.1), 0.1, 0.95)),
        social_openness=float(np.clip(float(base[3]) + rng.normal(0.0, 0.1), 0.1, 0.95)),
        meta_capacity=float(np.clip(rng.normal(0.35, 0.15), 0.1, 0.9)),
        aggression=float(np.clip(rng.normal(agg_base, 0.14), 0.03, 0.92)),
    )


class CognitiveEnsemble:
    """Zero-allocation multi-head lightweight LLM ensemble governing an agent's action selection."""

    __slots__ = ("genome", "backend", "model_names", "last_action")

    def __init__(
        self,
        genome: CognitiveGenome,
        backend: str = "local-ensemble",
        model_names: Optional[List[str]] = None,
    ) -> None:
        self.genome = genome
        self.backend = backend
        self.model_names = model_names or [
            "percept-tiny",
            "causal-micro",
            "critic-mini",
            "social-nano",
        ]
        self.last_action: str = "harvest"

    def decide(
        self,
        rng: np.random.Generator,
        energy: float,
        local_resource: float,
        anomaly_load: float,
        has_neighbors: bool,
        instrument_count: int,
        world_model_accuracy: float,
        productivity_pressure: float,
        novelty_reward: float,
        conformity_weight: float,
        role: str = "farmer",
        local_polarization: float = 0.0,
        local_hostility: float = 0.0,
        food_surplus: float = 0.0,
        regional_war_propensity: float = 0.30,
    ) -> str:
        """Compute weighted ensemble logits across 4 heads with pure scalar math (zero heap allocs)."""
        g = self.genome
        w = g._norm_w
        w0, w1, w2, w3 = float(w[0]), float(w[1]), float(w[2]), float(w[3])
        cur = g.curiosity_bias
        soc = g.social_openness
        meta = g.meta_capacity
        agg = g.aggression
        peace = 1.0 - agg

        e_low = 1.5 if energy < 0.7 else 0.2
        ic = instrument_count if instrument_count < 4 else 4

        # Role affinity boosts for specialized jobs
        b_farm = 0.75 if role in ("farmer", "exploiter") else 0.0
        b_eng = 0.95 if role == "engineer" else (0.45 if role == "warrior" else 0.0)
        b_war = 0.85 if role == "warrior" else 0.0
        b_exp = 0.55 if role == "explorer" else 0.0
        b_inv = 0.50 if role == "inventor" else 0.0

        l0 = w0 * (1.8 * local_resource + e_low + productivity_pressure) + w1 * 0.2 + w2 * 0.1 + w3 * (0.3 * productivity_pressure) + b_farm
        l1 = w0 * (0.9 * (1.0 - local_resource)) + w1 * 0.5 + w2 * (1.1 * cur) + w3 * 0.3 + b_exp
        l2 = w0 * 0.3 + w1 * (1.4 + 0.8 * anomaly_load) + w2 * (1.2 * cur + anomaly_load) + w3 * 0.2
        l3 = w0 * 0.1 + w1 * (0.9 + 0.9 * novelty_reward - 0.15 * ic) + w2 * (1.1 * cur + 0.5 * novelty_reward) + w3 * 0.3 + b_inv
        l5 = w0 * 0.05 + w1 * (0.35 + (0.9 * meta if world_model_accuracy > 0.5 else 0.0)) + w2 * (0.6 * meta + 0.5 * anomaly_load) + w3 * 0.3
        # 7: craft_gear (textiles, engineering, weapons)
        l7 = w0 * (0.45 + 0.35 * productivity_pressure) + w1 * 0.55 + w2 * 0.25 + w3 * 0.25 + b_eng

        if has_neighbors:
            l4 = w0 * 0.1 + w1 * (0.6 + (0.6 if world_model_accuracy > 0.45 else 0.0)) + w2 * (0.7 * cur) + w3 * (1.1 * soc)
            l6 = w0 * 0.15 + w1 * 0.4 + w2 * 0.3 + w3 * (1.4 * soc + 0.6 * conformity_weight)
            # 8: give_neighbor (altruistic sharing & diplomacy: favored by peaceful/open individuals & peaceful cultures)
            l8 = (
                w0 * (0.45 * food_surplus)
                + w3 * (1.35 * soc * peace * max(0.15, 1.0 - local_polarization))
                + (0.45 if role in ("farmer", "engineer") else 0.0)
                + 0.35 * (1.0 - regional_war_propensity)
            )
            # 9: steal_neighbor (raiding gated by individual aggression + scarcity + collective war ethos)
            desperation = 0.65 if energy < 0.70 else 0.0
            l9 = (
                -0.85
                + agg * (1.25 + 0.65 * regional_war_propensity + 0.55 * local_hostility + 0.40 * local_polarization)
                + w0 * desperation
                + (0.25 if role == "warrior" else 0.0)
            )
            # 10: rally_battle (requires real escalated hostility + aggressive/warlike disposition!)
            if local_hostility > 0.45 and (agg > 0.35 or role == "warrior"):
                l10 = (
                    -0.65
                    + 0.95 * agg
                    + 0.80 * regional_war_propensity
                    + 0.85 * min(1.5, local_hostility)
                    + (0.50 if role == "warrior" else 0.0)
                )
            else:
                l10 = -1e6
        else:
            l4 = l6 = l8 = l9 = l10 = -1e6

        logits = (l0, l1, l2, l3, l4, l5, l6, l7, l8, l9, l10)
        inv_t = 1.0 / (g.temperature if g.temperature > 0.1 else 0.1)
        m_val = max(logits)
        exps = [
            (math.exp((logits[i] - m_val) * inv_t) if logits[i] > -1e5 else 0.0)
            for i in range(11)
        ]
        total = sum(exps)
        r = rng.random() * total
        acc = 0.0
        chosen = ACTIONS[0]
        for i, ev in enumerate(exps):
            acc += ev
            if r <= acc:
                chosen = ACTIONS[i]
                break
        self.last_action = chosen
        return chosen

    def respond_to_cognitive_ping(self, rng: np.random.Generator, noise: float = 0.08) -> np.ndarray:
        true_sig = self.genome._vec
        return np.clip(true_sig + rng.normal(0.0, noise, size=6).astype(np.float32), 0.0, 1.5)

    def narrate_paradigm_shift(self, paradigm_name: str, anomaly: float) -> str:
        if self.backend == "ollama":
            try:
                payload = json.dumps(
                    {
                        "model": self.model_names[0],
                        "prompt": (
                            f"In one short sentence, name a new scientific paradigm replacing "
                            f"'{paradigm_name}' after anomaly level {anomaly:.2f}."
                        ),
                        "stream": False,
                    }
                ).encode("utf-8")
                req = urllib.request.Request(
                    "http://localhost:11434/api/generate",
                    data=payload,
                    headers={"Content-Type": "application/json"},
                )
                with urllib.request.urlopen(req, timeout=2.0) as resp:
                    data = json.loads(resp.read().decode("utf-8"))
                    text = data.get("response", "").strip()
                    if text:
                        return text[:90]
            except Exception:
                pass
        return f"Shift from {paradigm_name} (anomaly={anomaly:.2f})"
