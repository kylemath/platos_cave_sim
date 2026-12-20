"""EpistemicAgent: slotted, cache-accelerated embodied agent with float32 internal models."""

from __future__ import annotations

from dataclasses import dataclass, field
import math
from typing import Dict, List, Optional, Set, Tuple
import numpy as np

from .cognition import CognitiveEnsemble, CognitiveGenome
from .culture import PARADIGM_STAGES
from .epistemology import Epistemology, make_epistemology
from .instruments import Instrument
from .world import MACRO_DIMS


@dataclass(slots=True)
class EpistemicAgent:
    """An agent situated in the archipelago world with cached O(1) instrument & model queries."""

    id: str
    pos: Tuple[int, int]
    role: str
    epistemology_name: str
    genome: CognitiveGenome
    energy: float
    generation: int = 1
    age: int = 0
    gender: str = "F"  # "F" or "M"
    lifespan: int = 62  # Individual life length (heritable + random variation)
    repro_cooldown: int = 0  # Maternal care/gestation cooldown ticks
    education_progress: float = 1.0  # [0, 1] rises during childhood care & education period
    parent_id: Optional[str] = None  # Mother ID
    father_id: Optional[str] = None  # Father ID
    origin_pos: Optional[Tuple[int, int]] = None
    origin_island: int = 0
    current_island: int = 0
    backend: str = "local-ensemble"
    model_names: Optional[List[str]] = None

    # Internal models (float32 for compact memory)
    epistemology: Epistemology = field(init=False)
    cognition: CognitiveEnsemble = field(init=False)
    shadow_model: np.ndarray = field(init=False)
    macro_belief: np.ndarray = field(init=False)
    discovered_dims: np.ndarray = field(init=False)
    self_model: np.ndarray = field(init=False)
    self_awareness: float = 0.0
    other_models: Dict[str, np.ndarray] = field(default_factory=dict)
    other_awareness: Dict[str, float] = field(default_factory=dict)

    instruments: List[Instrument] = field(default_factory=list)
    _instrument_sigs: Set[Tuple[str, ...]] = field(default_factory=set)
    _best_cache: Dict[str, Optional[Instrument]] = field(default_factory=dict)
    _seafaring_tier: int = 0

    biomes_visited: Set[int] = field(default_factory=set)
    islands_visited: Set[int] = field(default_factory=set)
    model_complexity: int = 1
    anomaly_load: float = 0.0
    paradigm_level: int = 0
    paradigm_shifts: int = 0
    inventions: int = 0
    pings_performed: int = 0
    last_action: str = "init"
    last_shadow_error: float = 1.0
    _local_pol: float = 0.0
    _local_coh: float = 1.0
    # Economic & military inventory (slotted primitives — zero overhead!)
    food_store: float = 0.25
    textile_tier: int = 0      # 0..3: cuts metabolism & harsh terrain/cold/desert cost
    engineering_tier: int = 0  # 0..3: boosts farming, instrument precision & fortification
    weapon_tier: int = 0       # 0..3: boosts raid defense & coordinated battle force

    def __post_init__(self) -> None:
        self.epistemology = make_epistemology(self.epistemology_name)
        self.cognition = CognitiveEnsemble(
            self.genome, backend=self.backend, model_names=self.model_names
        )
        if self.origin_pos is None:
            self.origin_pos = self.pos
        self.shadow_model = np.zeros(2, dtype=np.float32)
        self.macro_belief = np.zeros(MACRO_DIMS, dtype=np.float32)
        self.discovered_dims = np.zeros(MACRO_DIMS, dtype=np.float32)
        self.discovered_dims[0:2] = np.float32(0.12)
        self.self_model = np.zeros(6, dtype=np.float32)
        self.self_awareness = 0.0
        if self.origin_island >= 0:
            self.islands_visited.add(self.origin_island)

    @property
    def paradigm_name(self) -> str:
        idx = self.paradigm_level
        n = len(PARADIGM_STAGES) - 1
        return PARADIGM_STAGES[idx if idx < n else n]

    @property
    def seafaring_tier(self) -> int:
        return self._seafaring_tier

    @property
    def combat_power(self) -> float:
        """Quantitative combat strength from role, forged weapons, and engineering."""
        role_bonus = 1.6 if self.role == "warrior" else 1.0
        return role_bonus * (1.0 + 0.85 * self.weapon_tier + 0.30 * self.engineering_tier + 0.15 * self.textile_tier)

    @property
    def migration_distance(self) -> float:
        if self.origin_pos is None:
            return 0.0
        return math.hypot(self.pos[0] - self.origin_pos[0], self.pos[1] - self.origin_pos[1])

    def switch_epistemology(self, new_epist: str) -> bool:
        if new_epist == self.epistemology_name:
            return False
        self.epistemology_name = new_epist
        self.epistemology = make_epistemology(new_epist)
        return True

    def best_instrument(self, domain: str = "env") -> Optional[Instrument]:
        """O(1) cached lookup of the most capable instrument for `domain`."""
        if not self.instruments:
            return None
        cached = self._best_cache.get(domain)
        if cached is not None:
            return cached
        best: Optional[Instrument] = None
        best_s = -1.0
        for inst in self.instruments:
            s = inst._base_score * (1.6 if inst.target_domain == domain else 1.0)
            if s > best_s:
                best_s = s
                best = inst
        self._best_cache[domain] = best
        return best

    def adopt_instrument(self, inst: Instrument) -> bool:
        """O(1) signature check + incremental cache update."""
        sig = inst._signature
        if sig not in self._instrument_sigs:
            self._instrument_sigs.add(sig)
            self.instruments.append(inst)
            inst.adoptions += 1
            if inst.seafaring_tier > self._seafaring_tier:
                self._seafaring_tier = inst.seafaring_tier
            self._best_cache.clear()
            return True
        return False

    def prune_dead_others(self, alive_ids: Set[str]) -> None:
        """Prevent unbounded memory growth in `other_models` across many generations."""
        if not self.other_models:
            return
        dead = [oid for oid in self.other_models if oid not in alive_ids]
        for oid in dead:
            del self.other_models[oid]
            self.other_awareness.pop(oid, None)

    def macro_accuracy(self, true_macro: np.ndarray) -> float:
        """Calibrated [0, 1] skill score across all 16D strata gated by conceptual discovery."""
        scale = np.maximum(np.abs(true_macro), np.float32(0.55))
        dim_skill = np.clip(np.float32(1.0) - np.abs(self.macro_belief - true_macro) / scale, 0.0, 1.0)
        return float(np.mean(self.discovered_dims * dim_skill))

    def self_accuracy(self) -> float:
        """Calibrated [0, 1] accuracy of agent's model of its own cognitive ensemble."""
        if self.self_awareness <= 0.01:
            return 0.0
        true_self = self.genome._vec
        scale = np.maximum(np.abs(true_self), np.float32(0.35))
        dim_skill = np.clip(np.float32(1.0) - np.abs(self.self_model - true_self) / scale, 0.0, 1.0)
        return float(self.self_awareness * float(np.mean(dim_skill)))

    def other_accuracy(self, agents_by_id: Dict[str, "EpistemicAgent"]) -> float:
        """Mean calibrated [0, 1] accuracy of agent's models of other agents."""
        if not self.other_models:
            return 0.0
        total = 0.0
        cnt = 0
        for oid, est in self.other_models.items():
            other = agents_by_id.get(oid)
            aw = self.other_awareness.get(oid, 0.0)
            if other is not None and aw > 0.01:
                true_o = other.genome._vec
                scale = np.maximum(np.abs(true_o), np.float32(0.35))
                dim_skill = np.clip(np.float32(1.0) - np.abs(est - true_o) / scale, 0.0, 1.0)
                total += aw * float(np.mean(dim_skill))
                cnt += 1
        return total / cnt if cnt else 0.0
