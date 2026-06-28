"""
cbx_core.py — CBX Analysis Protocol

The mathematical core of CBX: response tensor → identifiability geometry → collapse signature.
Platform-agnostic. No external dependencies beyond numpy.

Usage:
    from cbx_core import CBXAnalyzer
    analyzer = CBXAnalyzer(tau=0.95)
    verdict = analyzer.analyze(response_tensor)
    # verdict.collapse_signature → (stable_scalar, unstable_geometry, ...)
"""

import numpy as np
from dataclasses import dataclass, field
from typing import List, Tuple, Optional


@dataclass
class CollapseSignature:
    stable_scalar: bool
    unstable_geometry: bool
    intervention_dependence: bool
    scalar_variances: np.ndarray
    similarity_matrix_full: np.ndarray
    similarity_matrix_reduced: np.ndarray
    classes_full: List[List[str]]
    classes_reduced: List[List[str]]
    max_matrix_shift: float
    verdict: str


class CBXAnalyzer:
    """
    CBX geometric stability analyzer.

    Takes a response tensor R of shape (n_perturbations, n_metrics)
    and tests whether the metric geometry is invariant under
    intervention removal.
    """

    METRIC_NAMES = ['faithfulness', 'answer_relevancy',
                    'context_precision', 'context_recall']

    def __init__(self, tau: float = 0.95, scalar_threshold: float = 0.005):
        if not 0 < tau < 1:
            raise ValueError(f"tau must be in (0,1), got {tau}")
        self.tau = tau
        self.scalar_threshold = scalar_threshold

    def analyze(self, R: np.ndarray,
                metric_names: Optional[List[str]] = None,
                remove_perturbation: Optional[int] = None) -> CollapseSignature:
        """
        Analyze evaluation stability.

        Args:
            R: Response tensor, shape (n_perturbations, n_metrics).
               Each entry R[p,m] = mean score of metric m under perturbation p.
            metric_names: Optional list of metric names (default: METRIC_NAMES).
            remove_perturbation: Index of perturbation to remove for
                                 structural comparison (default: last).

        Returns:
            CollapseSignature with full analysis results.
        """
        n_perts, n_metrics = R.shape
        names = metric_names or self.METRIC_NAMES[:n_metrics]

        if remove_perturbation is None:
            remove_perturbation = n_perts - 1

        # 1. Scalar stability
        variances = np.var(R, axis=0)
        stable_scalar = bool(np.all(variances < self.scalar_threshold))

        # 2. Full similarity matrix
        G_full = self._compute_similarity(R, names)
        classes_full = self._compute_classes(G_full, names)

        # 3. Reduced similarity matrix (one perturbation removed)
        mask = np.ones(n_perts, dtype=bool)
        mask[remove_perturbation] = False
        R_reduced = R[mask]
        G_reduced = self._compute_similarity(R_reduced, names)
        classes_reduced = self._compute_classes(G_reduced, names)

        # 4. Matrix shift
        max_shift = np.max(np.abs(G_full - G_reduced))

        # 5. Geometry stability
        unstable_geometry = classes_full != classes_reduced
        intervention_dependence = unstable_geometry

        # 6. Verdict
        verdict = self._verdict(stable_scalar, unstable_geometry)

        return CollapseSignature(
            stable_scalar=stable_scalar,
            unstable_geometry=unstable_geometry,
            intervention_dependence=intervention_dependence,
            scalar_variances=variances,
            similarity_matrix_full=G_full,
            similarity_matrix_reduced=G_reduced,
            classes_full=classes_full,
            classes_reduced=classes_reduced,
            max_matrix_shift=float(max_shift),
            verdict=verdict,
        )

    def _compute_similarity(self, R: np.ndarray,
                            names: List[str]) -> np.ndarray:
        """Compute pairwise cosine similarity between centered metric vectors."""
        # Center: remove metric means across perturbations
        centered = R - R.mean(axis=0, keepdims=True)

        # Cosine similarity matrix
        norms = np.linalg.norm(centered, axis=0)
        norms[norms == 0] = 1e-10
        G = (centered.T @ centered) / np.outer(norms, norms)
        return G

    def _compute_classes(self, G: np.ndarray,
                         names: List[str]) -> List[List[str]]:
        """Partition metrics into equivalence classes at threshold tau."""
        n = len(names)
        assigned = set()
        classes = []
        for i in range(n):
            if i in assigned:
                continue
            cls = [names[i]]
            for j in range(i + 1, n):
                if j in assigned:
                    continue
                if G[i, j] >= self.tau:
                    cls.append(names[j])
                    assigned.add(j)
            assigned.add(i)
            classes.append(sorted(cls))
        return classes

    def _verdict(self, stable_scalar: bool,
                 unstable_geometry: bool) -> str:
        if stable_scalar and unstable_geometry:
            return "PROJECTION_ARTIFACT"
        elif stable_scalar and not unstable_geometry:
            return "STABLE_IDENTIFIABLE"
        elif not stable_scalar and unstable_geometry:
            return "UNCLASSIFIED"
        else:
            return "MEASURE_DEPENDENT"

    @staticmethod
    def threshold_robustness(R: np.ndarray,
                             tau_range: Tuple[float, float] = (0.80, 0.99),
                             step: float = 0.01,
                             metric_names: Optional[List[str]] = None
                             ) -> dict:
        """
        Test whether the collapse signature is robust across a range of tau.

        Returns dict with:
          - tau_values: list of thresholds tested
          - collapses: list of bool (True if structure changed at that tau)
          - robust_range: (start, end) of tau where collapse is detectable
          - is_robust: True if the chosen tau (0.95) is within the range
        """
        n_perts = R.shape[0]
        remove_idx = n_perts - 1
        names = metric_names or CBXAnalyzer.METRIC_NAMES[:R.shape[1]]

        tau_values = np.arange(tau_range[0], tau_range[1] + step, step)
        collapses = []

        for tau in tau_values:
            tau = round(tau, 2)
            analyzer = CBXAnalyzer(tau=tau)
            result = analyzer.analyze(R, metric_names=names,
                                     remove_perturbation=remove_idx)
            collapses.append(result.unstable_geometry)

        # Find the continuous range where collapse is detectable
        collapse_indices = [i for i, c in enumerate(collapses) if c]
        if collapse_indices:
            robust_start = float(tau_values[min(collapse_indices)])
            robust_end = float(tau_values[max(collapse_indices)])
        else:
            robust_start = robust_end = None

        return {
            'tau_values': [float(t) for t in tau_values],
            'collapses': collapses,
            'robust_range': (robust_start, robust_end),
            'is_robust': (robust_start is not None
                          and robust_start <= 0.95 <= robust_end),
        }

    @staticmethod
    def effective_rank(R: np.ndarray, tol: float = 0.1) -> int:
        """
        Compute the effective rank of the centered response matrix.
        Useful for production screening with fewer perturbations.
        """
        centered = R - R.mean(axis=0, keepdims=True)
        u, s, vt = np.linalg.svd(centered, full_matrices=False)
        return int(np.sum(s > tol * s[0]))


def demo():
    """Run CBX on a synthetic dataset that produces PROJECTION_ARTIFACT."""
    rng = np.random.RandomState(107)

    # 4 signal perturbations + 1 null
    signals = [
        np.array([0.12, 0.10, 0.01, 0.00]),  # P1: F,A respond
        np.array([0.01, 0.00, 0.12, 0.10]),  # P2: P,R respond
        np.array([0.08, 0.09, 0.00, 0.01]),  # P3: F,A respond
        np.array([0.00, 0.01, 0.08, 0.09]),  # P4: P,R respond
        np.array([0.00, 0.00, 0.00, 0.00]),  # P5: null diluter
    ]
    R = np.array(signals) + rng.randn(5, 4) * 0.02

    print("=" * 68)
    print("CBX v1.0 — Analysis Demo (synthetic data)")
    print("=" * 68)
    print(f"\nResponse tensor R ({R.shape[0]} perturbations × {R.shape[1]} metrics):")
    for i, row in enumerate(R):
        print(f"  P{i+1}: {row}")

    analyzer = CBXAnalyzer(tau=0.95)
    result = analyzer.analyze(R)

    print(f"\nScalar variances: {result.scalar_variances}")
    print(f"Stable scalar: {result.stable_scalar}")
    print(f"\nFull similarity matrix:")
    print(np.round(result.similarity_matrix_full, 3))
    print(f"Classes (all perturbations): {result.classes_full}")
    print(f"\nReduced similarity matrix (P5 removed):")
    print(np.round(result.similarity_matrix_reduced, 3))
    print(f"Classes (P5 removed): {result.classes_reduced}")
    print(f"\nMax matrix shift: {result.max_matrix_shift:.3f}")
    print(f"Collapse signature: ({result.stable_scalar}, "
          f"{result.unstable_geometry}, "
          f"{result.intervention_dependence})")
    print(f"Verdict: {result.verdict}")

    # Threshold robustness
    tr = CBXAnalyzer.threshold_robustness(R, tau_range=(0.80, 0.99))
    print(f"\nThreshold robustness:")
    print(f"  Robust range: {tr['robust_range']}")
    print(f"  Is robust at τ=0.95: {tr['is_robust']}")

    return result


if __name__ == "__main__":
    result = demo()
