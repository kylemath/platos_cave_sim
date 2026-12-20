"""Culture, evolving communication language, paradigms, regional belief waves, and onboarding."""

from __future__ import annotations

from dataclasses import dataclass, field
import math
from typing import Dict, List, Optional, Tuple
import numpy as np

from .config import CultureConfig
from .instruments import Instrument


PARADIGM_STAGES = [
    "Shadow-Animism",        # Stage 0: Purely proximal shadow associations
    "Local-Mechanics",       # Stage 1: Local coupling & impulse-response rules
    "Circuit-Dynamics",      # Stage 2: Distal spatial propagation & nonlinear thresholds
    "Field-Unification",     # Stage 3: Full multi-biome macro-law & harmonic synthesis
    "Reflexive-Epistemics",  # Stage 4: Joint world + mind + self cognitive modeling
]

ZEITGEIST_MOVEMENTS = [
    ("Enlightenment", "empiricist", "Empirical inquiry wave spreads", False),
    ("Paradigm-Crisis", "kuhnian", "Revolutionary anomaly discourse erupts", False),
    ("Orthodoxy-Revival", "dogmatic", "Dogmatic orthodoxy consolidates", True),
    ("Sectarian-Taboo", "dogmatic", "Insular cultural exclusion closes borders", True),
    ("Mercantile-Pragmatism", "exploiter", "Resource-extraction pragmatism surges", False),
]


@dataclass(slots=True)
class RegionalRegime:
    """Island/region-specific cultural & institutional parameters (enables multi-preset single runs)."""

    name: str
    short_code: str
    favored_epistemology: str
    language_bandwidth: int
    productivity_pressure: float
    novelty_reward: float
    replication_rigor: float
    conformity_weight: float
    kuhn_crisis_threshold: float
    cultural_exclusion_prob: float
    war_propensity: float = 0.30  # Collective peace <-> war ethos (0.10 pacifist .. 0.65 bellicose)


REGIONAL_REGIME_TEMPLATES: Tuple[RegionalRegime, ...] = (
    RegionalRegime("Empirical-Academy", "Acad", "empiricist", 6, 0.35, 0.55, 0.75, 0.20, 0.50, 0.10, 0.15),
    RegionalRegime("Kuhnian-Frontier", "Kuhn", "kuhnian", 5, 0.40, 0.50, 0.55, 0.42, 0.42, 0.25, 0.38),
    RegionalRegime("Dogmatic-Orthodoxy", "Orth", "dogmatic", 3, 0.45, 0.18, 0.22, 0.72, 0.78, 0.70, 0.62),
    RegionalRegime("Mercantile-Guild", "Merc", "exploiter", 4, 0.72, 0.32, 0.45, 0.35, 0.60, 0.25, 0.22),
    RegionalRegime("Reflexive-Monastery", "Refl", "empiricist", 6, 0.25, 0.62, 0.72, 0.28, 0.46, 0.15, 0.10),
)


@dataclass(slots=True)
class CulturalMessage:
    """A bandwidth-limited message broadcast by an agent in the cultural language."""

    sender_id: str
    sender_pos: Tuple[int, int]
    sender_epistemology: str
    macro_belief: np.ndarray
    discovered_dims: np.ndarray
    paradigm_name: str
    paradigm_level: int
    accuracy_signal: float
    blueprint: Optional[Instrument] = None
    tokens: List[str] = field(default_factory=list)


@dataclass(slots=True)
class ZeitgeistWave:
    """A geographically localized cultural/epistemic movement active during a time window."""

    name: str
    target_epistemology: str
    epicenter: Tuple[int, int]
    island_id: int
    radius: float
    start_tick: int
    end_tick: int
    belief_bias: np.ndarray  # (MACRO_DIMS,) ideological pull vector
    strength: float = 0.35
    exclusive: bool = False  # If True, imposes cultural exclusion / taboo against outsider epistemologies


class CulturalField:
    """Tracks shared language lexicon, active paradigms, regional waves, and cultural exclusion."""

    def __init__(self, config: CultureConfig, rng: np.random.Generator) -> None:
        self.config = config
        self.rng = rng
        self.lexicon: List[str] = ["shadow", "flux", "yield", "pulse", "shore", "tide"]
        self.paradigm_shifts_total: int = 0
        self.inventions_total: int = 0
        self.adoptions_total: int = 0
        self.epistemic_conversions_total: int = 0
        self.cultural_exclusions_total: int = 0
        self.global_blueprints: Dict[Tuple[str, ...], Instrument] = {}
        self.active_waves: List[ZeitgeistWave] = []
        self.regional_regimes: Dict[int, RegionalRegime] = {}
        self.regime_shifts_total: int = 0

    def init_regional_regimes(self, island_ids: List[int]) -> None:
        """Assign distinct institutional/cultural regimes across islands (with slight per-seed jitter)."""
        self.regional_regimes.clear()
        if not self.config.enable_regional_regimes or not island_ids:
            return
        n_tpl = len(REGIONAL_REGIME_TEMPLATES)
        perm = self.rng.permutation(n_tpl)
        for i, isl in enumerate(island_ids):
            tpl = REGIONAL_REGIME_TEMPLATES[int(perm[i % n_tpl])]
            self.regional_regimes[isl] = self._jitter_regime(tpl)

    def _jitter_regime(self, tpl: RegionalRegime) -> RegionalRegime:
        j = lambda v, lo, hi: float(np.clip(v + self.rng.normal(0.0, 0.05), lo, hi))
        return RegionalRegime(
            name=tpl.name,
            short_code=tpl.short_code,
            favored_epistemology=tpl.favored_epistemology,
            language_bandwidth=tpl.language_bandwidth,
            productivity_pressure=j(tpl.productivity_pressure, 0.1, 0.9),
            novelty_reward=j(tpl.novelty_reward, 0.1, 0.9),
            replication_rigor=j(tpl.replication_rigor, 0.1, 0.9),
            conformity_weight=j(tpl.conformity_weight, 0.1, 0.9),
            kuhn_crisis_threshold=j(tpl.kuhn_crisis_threshold, 0.30, 0.85),
            cultural_exclusion_prob=j(tpl.cultural_exclusion_prob, 0.05, 0.9),
            war_propensity=j(tpl.war_propensity, 0.05, 0.85),
        )

    def get_regime(self, island_id: int) -> RegionalRegime:
        """O(1) lookup of the active institutional regime for `island_id`."""
        reg = self.regional_regimes.get(island_id)
        if reg is not None:
            return reg
        # Lazily assign a regime if geological uplift/flooding created a brand-new island!
        if self.config.enable_regional_regimes and island_id >= 0:
            tpl = REGIONAL_REGIME_TEMPLATES[int(self.rng.integers(0, len(REGIONAL_REGIME_TEMPLATES)))]
            reg = self._jitter_regime(tpl)
            self.regional_regimes[island_id] = reg
            return reg
        # Fallback to global CultureConfig
        c = self.config
        return RegionalRegime(
            name="Global-Default",
            short_code="Glob",
            favored_epistemology="empiricist",
            language_bandwidth=c.language_bandwidth,
            productivity_pressure=c.productivity_pressure,
            novelty_reward=c.novelty_reward,
            replication_rigor=c.replication_rigor,
            conformity_weight=c.conformity_weight,
            kuhn_crisis_threshold=c.kuhn_crisis_threshold,
            cultural_exclusion_prob=c.cultural_exclusion_prob,
        )

    def shift_island_regime(self, island_id: int, mean_anomaly: float = 0.0) -> Optional[Tuple[str, RegionalRegime]]:
        """Trigger a temporal institutional/cultural regime shift on an inhabited island."""
        old = self.get_regime(island_id)
        candidates = [t for t in REGIONAL_REGIME_TEMPLATES if t.name != old.name]
        if not candidates:
            return None
        # High anomaly makes a Kuhnian or Empirical breakthrough more likely; low anomaly can drift dogmatic/mercantile
        weights = np.ones(len(candidates), dtype=np.float64)
        for i, t in enumerate(candidates):
            if mean_anomaly > 0.22 and t.favored_epistemology in ("kuhnian", "empiricist"):
                weights[i] = 2.4
            elif mean_anomaly <= 0.14 and t.favored_epistemology in ("dogmatic", "exploiter"):
                weights[i] = 1.8
        weights /= weights.sum()
        idx = int(np.searchsorted(np.cumsum(weights), self.rng.random()))
        tpl = candidates[idx if idx < len(candidates) else len(candidates) - 1]
        new_reg = self._jitter_regime(tpl)
        self.regional_regimes[island_id] = new_reg
        self.regime_shifts_total += 1
        return old.name, new_reg

    def register_invention(self, inst: Instrument) -> bool:
        """Register a newly invented instrument in the cultural record. Returns True if novel."""
        sig = inst.signature()
        if sig not in self.global_blueprints:
            self.global_blueprints[sig] = inst
            self.inventions_total += 1
            term = f"sym:{inst.name.lower()[:14]}"
            if term not in self.lexicon:
                self.lexicon.append(term)
            return True
        return False

    def spawn_zeitgeist_wave(
        self,
        tick: int,
        epicenter: Tuple[int, int],
        island_id: int,
        macro_dims: int,
        duration: int = 28,
    ) -> ZeitgeistWave:
        """Create a geographically concentrated cultural/epistemic wave (potentially exclusive)."""
        idx = int(self.rng.integers(0, len(ZEITGEIST_MOVEMENTS)))
        name, target_epist, _, default_excl = ZEITGEIST_MOVEMENTS[idx]
        bias = np.clip(self.rng.normal(0.45, 0.25, size=macro_dims), 0.05, 1.1).astype(np.float32)
        is_excl = bool(default_excl or (self.rng.random() < self.config.cultural_exclusion_prob * 0.4))
        wave = ZeitgeistWave(
            name=name,
            target_epistemology=target_epist,
            epicenter=epicenter,
            island_id=island_id,
            radius=float(self.rng.uniform(22.0, 38.0)),
            start_tick=tick,
            end_tick=tick + duration,
            belief_bias=bias,
            strength=float(self.rng.uniform(0.28, 0.52)),
            exclusive=is_excl,
        )
        self.active_waves.append(wave)
        return wave

    def is_culturally_excluded(
        self,
        sender_pos: Tuple[int, int],
        sender_epist: str,
        receiver_pos: Tuple[int, int],
        receiver_epist: str,
    ) -> bool:
        """Return True if an active cultural-exclusion/taboo zone blocks cross-epistemology exchange."""
        if sender_epist == receiver_epist:
            return False
        for w in self.active_waves:
            if not w.exclusive:
                continue
            d_recv = float(np.hypot(receiver_pos[0] - w.epicenter[0], receiver_pos[1] - w.epicenter[1]))
            d_send = float(np.hypot(sender_pos[0] - w.epicenter[0], sender_pos[1] - w.epicenter[1]))
            if d_recv <= w.radius or d_send <= w.radius:
                return True
        return False

    def prune_waves(self, tick: int) -> None:
        self.active_waves = [w for w in self.active_waves if w.end_tick >= tick]

    def encode_message(
        self,
        sender_id: str,
        sender_pos: Tuple[int, int],
        sender_epistemology: str,
        macro_belief: np.ndarray,
        discovered_dims: np.ndarray,
        paradigm_level: int,
        accuracy_signal: float,
        blueprint: Optional[Instrument],
    ) -> CulturalMessage:
        """Compress an agent's belief & conceptual vocabulary into a finite-bandwidth message."""
        bw_factor = min(1.0, self.config.language_bandwidth / max(len(macro_belief) * 0.5, 1))
        noise_std = self.config.semantic_noise * (1.5 - bw_factor)
        transmitted = macro_belief + self.rng.normal(0.0, noise_std, size=macro_belief.shape).astype(np.float32)

        stage_idx = min(paradigm_level, len(PARADIGM_STAGES) - 1)
        p_name = PARADIGM_STAGES[stage_idx]
        n_tokens = min(self.config.language_bandwidth, len(self.lexicon))
        tokens = list(self.rng.choice(self.lexicon, size=n_tokens, replace=False))
        return CulturalMessage(
            sender_id=sender_id,
            sender_pos=sender_pos,
            sender_epistemology=sender_epistemology,
            macro_belief=transmitted,
            discovered_dims=discovered_dims.copy(),
            paradigm_name=p_name,
            paradigm_level=paradigm_level,
            accuracy_signal=accuracy_signal,
            blueprint=blueprint,
            tokens=tokens,
        )

    def proximity_weight(
        self,
        pos_a: Tuple[int, int],
        pos_b: Tuple[int, int],
        water_crossed: bool = False,
        relay_reach: float = 1.0,
    ) -> float:
        """Fast scalar Euclidean proximity weight attenuated by open water/mountain barriers."""
        dist = math.hypot(pos_a[0] - pos_b[0], pos_a[1] - pos_b[1])
        denom = 0.7 + 0.15 * relay_reach
        eff_decay = self.config.proximity_decay / (denom if denom > 1.0 else 1.0)
        w = math.exp(-eff_decay * dist)
        if water_crossed:
            wf = (1.0 - self.config.water_comm_penalty) + 0.10 * (relay_reach - 1.5 if relay_reach > 1.5 else 0.0)
            if wf < 0.15:
                wf = 0.15
            elif wf > 0.95:
                wf = 0.95
            w *= wf
        return w
