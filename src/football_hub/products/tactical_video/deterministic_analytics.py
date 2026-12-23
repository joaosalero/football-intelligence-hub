"""Layer 2: Deterministic Python tactical analytics over structured CV or StatsBomb data.

Anti-hallucination boundary: every number surfaced to Layer 3 (LLM) is computed
deterministically here with explicit provenance and zero speculative inference.
"""

from __future__ import annotations

from typing import Any

import numpy as np


PITCH_LENGTH_M = 105.0
PITCH_WIDTH_M = 68.0


def analyze_shot_events(shots: list[dict[str, Any]]) -> dict[str, Any]:
    """Compute deterministic team xG, shot zones, big chances, and event citations."""
    if not shots:
        return {"teams": {}, "total_shots": 0, "top_danger_events": []}

    by_team: dict[str, list[dict[str, Any]]] = {}
    for shot in shots:
        team = str(shot.get("team") or "Unknown")
        by_team.setdefault(team, []).append(shot)

    team_summaries: dict[str, dict[str, Any]] = {}
    for team, team_shots in sorted(by_team.items()):
        xg_vals = np.array([float(s.get("statsbomb_xg") or 0.0) for s in team_shots], dtype=np.float64)
        goals = sum(1 for s in team_shots if bool(s.get("is_goal")))
        big_chances = int(np.sum(xg_vals >= 0.30))
        central_box = sum(
            1
            for s in team_shots
            if float(s.get("x") or 0.0) >= 102.0 and 24.0 <= float(s.get("y") or 0.0) <= 56.0
        )
        outside_box = sum(1 for s in team_shots if float(s.get("x") or 0.0) < 102.0)

        team_summaries[team] = {
            "shots": len(team_shots),
            "goals": goals,
            "total_xg": round(float(np.sum(xg_vals)), 4),
            "xg_per_shot": round(float(np.mean(xg_vals)), 4),
            "finishing_delta": round(goals - float(np.sum(xg_vals)), 4),
            "big_chances_xg_ge_030": big_chances,
            "central_box_shots": central_box,
            "outside_box_shots": outside_box,
        }

    ranked_events = sorted(
        shots,
        key=lambda s: float(s.get("statsbomb_xg") or 0.0),
        reverse=True,
    )[:5]
    top_danger = [
        {
            "event_id": str(ev.get("event_id") or ""),
            "team": str(ev.get("team") or "Unknown"),
            "player": str(ev.get("player") or "Unknown"),
            "minute": int(ev.get("minute") or 0),
            "statsbomb_xg": round(float(ev.get("statsbomb_xg") or 0.0), 4),
            "outcome": str(ev.get("outcome") or "Unknown"),
        }
        for ev in ranked_events
    ]

    return {
        "total_shots": len(shots),
        "teams": team_summaries,
        "top_danger_events": top_danger,
    }


def analyze_cv_tracks(frame_tracks: list[dict[str, Any]]) -> dict[str, Any]:
    """Compute deterministic spatial compactness & line-height descriptors from 2D pitch tracks.

    Expected input per frame:
      {"frame_index": int, "timestamp_s": float,
       "players": [{"track_id": int, "team_cluster": str, "pitch_x": float, "pitch_y": float}]}
    """
    if not frame_tracks:
        return {"frames_analyzed": 0, "teams": {}}

    per_team_metrics: dict[str, dict[str, list[float]]] = {}
    for frame in frame_tracks:
        players = frame.get("players") or []
        grouped: dict[str, list[tuple[float, float]]] = {}
        for p in players:
            cluster = str(p.get("team_cluster") or "unknown")
            px = float(np.clip(float(p.get("pitch_x") or 0.0), 0.0, PITCH_LENGTH_M))
            py = float(np.clip(float(p.get("pitch_y") or 0.0), 0.0, PITCH_WIDTH_M))
            grouped.setdefault(cluster, []).append((px, py))

        for cluster, coords in grouped.items():
            arr = np.asarray(coords, dtype=np.float64)
            bucket = per_team_metrics.setdefault(
                cluster,
                {"centroid_x": [], "centroid_y": [], "length_m": [], "width_m": [], "final_third_ratio": []},
            )
            bucket["centroid_x"].append(float(np.mean(arr[:, 0])))
            bucket["centroid_y"].append(float(np.mean(arr[:, 1])))
            bucket["length_m"].append(float(np.max(arr[:, 0]) - np.min(arr[:, 0])))
            bucket["width_m"].append(float(np.max(arr[:, 1]) - np.min(arr[:, 1])))
            bucket["final_third_ratio"].append(float(np.mean(arr[:, 0] >= (PITCH_LENGTH_M * 2.0 / 3.0))))

    summary: dict[str, dict[str, Any]] = {}
    for cluster, vals in sorted(per_team_metrics.items()):
        summary[cluster] = {
            "frames_observed": len(vals["centroid_x"]),
            "avg_line_height_m": round(float(np.mean(vals["centroid_x"])), 2),
            "avg_lateral_center_m": round(float(np.mean(vals["centroid_y"])), 2),
            "avg_compactness_length_m": round(float(np.mean(vals["length_m"])), 2),
            "avg_compactness_width_m": round(float(np.mean(vals["width_m"])), 2),
            "final_third_presence_pct": round(float(np.mean(vals["final_third_ratio"])) * 100.0, 2),
        }

    return {
        "frames_analyzed": len(frame_tracks),
        "pitch_model_meters": {"length": PITCH_LENGTH_M, "width": PITCH_WIDTH_M},
        "teams": summary,
    }
