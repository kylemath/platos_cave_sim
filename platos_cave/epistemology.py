"""Epistemological frameworks governing belief updating, anomaly handling, and theory change.

Supports comparing scientific vs belief-based epistemologies:
- EmpiricistEpistemology: Continuous Bayesian/gradient updating from active pings.
- KuhnianEpistemology: Normal science within a paradigm until accumulated anomalies
  cross a crisis threshold, triggering a revolutionary paradigm shift.
- DogmaticBeliefEpistemology: Strong prior anchoring & prestige conformity; resists
  anomalous evidence.
- PragmaticExploiterEpistemology: Updates only proximal shadow models needed for
  immediate resource yield; ignores distal/macro theory.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Tuple
import numpy as np


@dataclass(slots=True)
class EpistemicUpdateResult:
    """Outcome of a single epistemic update step."""

    prediction_error: float
    paradigm_shifted: bool = False
    new_paradigm_level: int = 0


class Epistemology:
    """Base class for agent epistemologies."""

    name: str = "base"

    def update_world_model(
        self,
        rng: np.random.Generator,
        macro_belief: np.ndarray,
        true_macro_signal: np.ndarray,
        signal_quality: float,
        learning_rate: float,
        anomaly_load: float,
        crisis_threshold: float,
        paradigm_level: int,
    ) -> Tuple[np.ndarray, float, EpistemicUpdateResult]:
        raise NotImplementedError

    def adopt_social_belief(
        self,
        own_belief: np.ndarray,
        other_belief: np.ndarray,
        proximity_weight: float,
        social_openness: float,
        replication_rigor: float,
        other_accuracy_signal: float,
    ) -> np.ndarray:
        """Blend a neighbor's communicated belief into own belief (scalar math, no np.clip overhead)."""
        sig = 0.0 if other_accuracy_signal < 0.0 else (1.0 if other_accuracy_signal > 1.0 else other_accuracy_signal)
        trust = proximity_weight * social_openness * ((1.0 - replication_rigor) + replication_rigor * sig)
        alpha = trust * 0.45
        if alpha <= 0.0:
            return own_belief
        if alpha > 0.6:
            alpha = 0.6
        a32 = np.float32(alpha)
        return (np.float32(1.0) - a32) * own_belief + a32 * other_belief


class EmpiricistEpistemology(Epistemology):
    """Continuously updates distal/macro beliefs proportional to empirical signal quality."""

    name = "empiricist"

    def update_world_model(
        self,
        rng: np.random.Generator,
        macro_belief: np.ndarray,
        true_macro_signal: np.ndarray,
        signal_quality: float,
        learning_rate: float,
        anomaly_load: float,
        crisis_threshold: float,
        paradigm_level: int,
    ) -> Tuple[np.ndarray, float, EpistemicUpdateResult]:
        error_vec = true_macro_signal - macro_belief
        # Scale-invariant RMS error across dimensions so 16D anomaly load stays calibrated
        err = float(np.sqrt(np.mean(error_vec**2)))
        step = learning_rate * 0.55 * np.clip(signal_quality, 0.05, 1.0)
        updated = macro_belief + step * error_vec
        new_anomaly = 0.78 * anomaly_load + 0.28 * err
        new_level = paradigm_level + (1 if err < 0.24 and signal_quality > 0.52 and paradigm_level < 3 else 0)
        return updated, new_anomaly, EpistemicUpdateResult(err, False, new_level)


class KuhnianEpistemology(Epistemology):
    """Normal science puzzle-solving punctuated by anomaly-driven paradigm shifts."""

    name = "kuhnian"

    def update_world_model(
        self,
        rng: np.random.Generator,
        macro_belief: np.ndarray,
        true_macro_signal: np.ndarray,
        signal_quality: float,
        learning_rate: float,
        anomaly_load: float,
        crisis_threshold: float,
        paradigm_level: int,
    ) -> Tuple[np.ndarray, float, EpistemicUpdateResult]:
        error_vec = true_macro_signal - macro_belief
        err = float(np.sqrt(np.mean(error_vec**2)))

        # During normal science, small conservative refinements; anomalies accumulate
        new_anomaly = 0.84 * anomaly_load + 0.36 * err * np.clip(signal_quality, 0.2, 1.0)

        if new_anomaly >= crisis_threshold and signal_quality > 0.28:
            # Scientific revolution! Punctuated leap toward empirical signal
            leap = 0.48 * error_vec + rng.normal(0.0, 0.04, size=macro_belief.shape)
            updated = macro_belief + leap
            return (
                updated,
                new_anomaly * 0.28,
                EpistemicUpdateResult(err, paradigm_shifted=True, new_paradigm_level=paradigm_level + 1),
            )
        else:
            step = learning_rate * 0.22 * np.clip(signal_quality, 0.05, 1.0)
            updated = macro_belief + step * error_vec
            return updated, new_anomaly, EpistemicUpdateResult(err, False, paradigm_level)


class DogmaticBeliefEpistemology(Epistemology):
    """Strong prior anchoring; resists anomalies and relies heavily on social conformity."""

    name = "dogmatic"

    def update_world_model(
        self,
        rng: np.random.Generator,
        macro_belief: np.ndarray,
        true_macro_signal: np.ndarray,
        signal_quality: float,
        learning_rate: float,
        anomaly_load: float,
        crisis_threshold: float,
        paradigm_level: int,
    ) -> Tuple[np.ndarray, float, EpistemicUpdateResult]:
        error_vec = true_macro_signal - macro_belief
        err = float(np.sqrt(np.mean(error_vec**2)))
        # Very slow empirical updating; explains away anomalies
        step = learning_rate * 0.05 * np.clip(signal_quality, 0.05, 1.0)
        updated = macro_belief + step * error_vec
        new_anomaly = 0.90 * anomaly_load + 0.12 * err
        return updated, new_anomaly, EpistemicUpdateResult(err, False, paradigm_level)

    def adopt_social_belief(
        self,
        own_belief: np.ndarray,
        other_belief: np.ndarray,
        proximity_weight: float,
        social_openness: float,
        replication_rigor: float,
        other_accuracy_signal: float,
    ) -> np.ndarray:
        alpha = proximity_weight * social_openness * 0.55
        if alpha <= 0.0:
            return own_belief
        if alpha > 0.65:
            alpha = 0.65
        a32 = np.float32(alpha)
        return (np.float32(1.0) - a32) * own_belief + a32 * other_belief


class PragmaticExploiterEpistemology(Epistemology):
    """Focuses on immediate utility; minimal investment in deep/distal theory."""

    name = "exploiter"

    def update_world_model(
        self,
        rng: np.random.Generator,
        macro_belief: np.ndarray,
        true_macro_signal: np.ndarray,
        signal_quality: float,
        learning_rate: float,
        anomaly_load: float,
        crisis_threshold: float,
        paradigm_level: int,
    ) -> Tuple[np.ndarray, float, EpistemicUpdateResult]:
        error_vec = true_macro_signal - macro_belief
        err = float(np.sqrt(np.mean(error_vec**2)))
        step = learning_rate * 0.15 * np.clip(signal_quality, 0.05, 1.0)
        updated = macro_belief + step * error_vec
        new_anomaly = 0.85 * anomaly_load + 0.15 * err
        return updated, new_anomaly, EpistemicUpdateResult(err, False, paradigm_level)


EPISTEMOLOGY_REGISTRY = {
    "empiricist": EmpiricistEpistemology,
    "kuhnian": KuhnianEpistemology,
    "dogmatic": DogmaticBeliefEpistemology,
    "exploiter": PragmaticExploiterEpistemology,
}


_EPISTEMOLOGY_SINGLETONS = {
    name: cls() for name, cls in EPISTEMOLOGY_REGISTRY.items()
}


def make_epistemology(name: str) -> Epistemology:
    return _EPISTEMOLOGY_SINGLETONS.get(name, _EPISTEMOLOGY_SINGLETONS["empiricist"])
