"""Team style & performance similarity engine using PCA (SVD) and Cosine Similarity."""

from __future__ import annotations

from typing import Any

import numpy as np


DEFAULT_FEATURE_KEYS: tuple[str, ...] = (
    "home_gf_per_match",
    "home_ga_per_match",
    "away_gf_per_match",
    "away_ga_per_match",
    "gf_per_match",
    "ga_per_match",
    "win_rate",
)


class TeamSimilarityEngine:
    """Projects teams into a deterministic PCA space and computes cosine similarity.

    Accepts Gold `team_metrics` rows directly from `LakehousePipeline.query_team_metrics()`.
    """

    def __init__(self, feature_keys: tuple[str, ...] = DEFAULT_FEATURE_KEYS) -> None:
        self.feature_keys = feature_keys
        self.teams_: list[str] = []
        self.z_matrix_: np.ndarray = np.empty((0, 0), dtype=np.float64)
        self.pca_coords_: np.ndarray = np.empty((0, 0), dtype=np.float64)
        self.explained_variance_ratio_: list[float] = []
        self.cosine_matrix_: np.ndarray = np.empty((0, 0), dtype=np.float64)

    def fit(self, team_rows: list[dict[str, Any]], *, n_components: int = 2) -> TeamSimilarityEngine:
        """Standardize team feature vectors, fit PCA via SVD, and compute cosine similarity."""
        if len(team_rows) < 2:
            raise ValueError("São necessários pelo menos 2 times para análise de similaridade.")

        ordered = sorted(team_rows, key=lambda r: str(r["team"]))
        self.teams_ = [str(r["team"]) for r in ordered]

        raw = np.array(
            [[float(r.get(k) or 0.0) for k in self.feature_keys] for r in ordered],
            dtype=np.float64,
        )
        mean = np.mean(raw, axis=0)
        std = np.std(raw, axis=0)
        std_safe = np.where(std > 1e-9, std, 1.0)
        z = (raw - mean) / std_safe
        self.z_matrix_ = z

        # Deterministic PCA via SVD on centered standardized features
        u, s, _vt = np.linalg.svd(z, full_matrices=False)
        k = max(1, min(n_components, u.shape[1]))
        coords = u[:, :k] * s[:k]
        # Canonical sign convention for reproducibility
        for col in range(k):
            if np.max(np.abs(coords[:, col])) > 0:
                max_idx = int(np.argmax(np.abs(coords[:, col])))
                if coords[max_idx, col] < 0:
                    coords[:, col] *= -1.0
        self.pca_coords_ = coords

        total_var = float(np.sum(s**2))
        self.explained_variance_ratio_ = (
            [round(float((s[i] ** 2) / total_var), 5) for i in range(k)]
            if total_var > 0
            else [0.0] * k
        )

        # Cosine similarity matrix
        norms = np.linalg.norm(z, axis=1, keepdims=True)
        norms_safe = np.where(norms > 1e-9, norms, 1.0)
        unit = z / norms_safe
        self.cosine_matrix_ = np.clip(unit @ unit.T, -1.0, 1.0)
        return self

    def find_similar(self, target_team: str, *, top_k: int = 5) -> list[dict[str, Any]]:
        """Return the top-K most similar teams to `target_team` by cosine similarity."""
        if target_team not in self.teams_:
            raise KeyError(f"Time não encontrado no índice de similaridade: {target_team!r}")

        idx = self.teams_.index(target_team)
        sims = self.cosine_matrix_[idx]
        scored = [
            {
                "team": self.teams_[other_idx],
                "cosine_similarity": round(float(sims[other_idx]), 5),
            }
            for other_idx in range(len(self.teams_))
            if other_idx != idx
        ]
        scored.sort(key=lambda item: (-item["cosine_similarity"], item["team"]))
        return scored[: max(1, int(top_k))]

    def pca_projection(self) -> dict[str, Any]:
        """Return 2D/3D PCA coordinates ready for ECharts scatter visualization."""
        points = []
        for idx, team in enumerate(self.teams_):
            row: dict[str, Any] = {"team": team}
            for comp in range(self.pca_coords_.shape[1]):
                row[f"pc{comp + 1}"] = round(float(self.pca_coords_[idx, comp]), 5)
            points.append(row)
        return {
            "features": list(self.feature_keys),
            "explained_variance_ratio": list(self.explained_variance_ratio_),
            "points": points,
        }
