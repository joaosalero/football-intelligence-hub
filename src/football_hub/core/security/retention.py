"""Automatic retention and cleanup policy for local media and job artifacts."""

from __future__ import annotations

import shutil
import time
from dataclasses import dataclass
from pathlib import Path

from .validators import valid_job_id, validated_retention_hours


@dataclass(frozen=True)
class RetentionPolicy:
    """Retention windows (in hours) for local temporary uploads and analyses."""

    upload_retention_hours: int = 24
    analysis_retention_hours: int = 168
    job_retention_hours: int = 168

    @classmethod
    def from_raw(
        cls,
        *,
        upload_hours: str | int = 24,
        analysis_hours: str | int = 168,
        job_hours: str | int = 168,
    ) -> RetentionPolicy:
        return cls(
            upload_retention_hours=validated_retention_hours(upload_hours, 24),
            analysis_retention_hours=validated_retention_hours(analysis_hours, 168),
            job_retention_hours=validated_retention_hours(job_hours, 168),
        )


@dataclass(frozen=True)
class RetentionReport:
    """Summary of removed expired artifacts."""

    uploads_removed: int
    analyses_removed: int
    jobs_removed: int

    @property
    def total_removed(self) -> int:
        return self.uploads_removed + self.analyses_removed + self.jobs_removed

    def to_dict(self) -> dict[str, int]:
        return {
            "uploads": self.uploads_removed,
            "analyses": self.analyses_removed,
            "jobs": self.jobs_removed,
            "total": self.total_removed,
        }


def purge_expired_media(
    *,
    upload_root: Path | None = None,
    analysis_root: Path | None = None,
    job_root: Path | None = None,
    policy: RetentionPolicy | None = None,
    active_job_ids: set[str] | frozenset[str] | None = None,
    now: float | None = None,
) -> RetentionReport:
    """Remove expired job directories and metadata files safely.

    Only removes entries whose names match strict 32-hex job IDs and are not active.
    """
    active = active_job_ids or frozenset()
    effective_policy = policy or RetentionPolicy()
    current_time = time.time() if now is None else now

    removed_uploads = _purge_dir_entries(
        upload_root,
        ttl_hours=effective_policy.upload_retention_hours,
        active=active,
        now=current_time,
    )
    removed_analyses = _purge_dir_entries(
        analysis_root,
        ttl_hours=effective_policy.analysis_retention_hours,
        active=active,
        now=current_time,
    )
    removed_jobs = _purge_json_files(
        job_root,
        ttl_hours=effective_policy.job_retention_hours,
        active=active,
        now=current_time,
    )
    return RetentionReport(
        uploads_removed=removed_uploads,
        analyses_removed=removed_analyses,
        jobs_removed=removed_jobs,
    )


def _purge_dir_entries(
    root: Path | None,
    *,
    ttl_hours: int,
    active: set[str] | frozenset[str],
    now: float,
) -> int:
    if root is None or not root.is_dir():
        return 0
    resolved_root = root.resolve()
    cutoff = now - (ttl_hours * 3600)
    removed = 0
    for candidate in resolved_root.iterdir():
        if candidate.is_symlink() or not candidate.is_dir():
            continue
        if not valid_job_id(candidate.name) or candidate.name in active:
            continue
        resolved_candidate = candidate.resolve()
        if not resolved_candidate.is_relative_to(resolved_root):
            continue
        if resolved_candidate.stat().st_mtime < cutoff:
            shutil.rmtree(resolved_candidate)
            removed += 1
    return removed


def _purge_json_files(
    root: Path | None,
    *,
    ttl_hours: int,
    active: set[str] | frozenset[str],
    now: float,
) -> int:
    if root is None or not root.is_dir():
        return 0
    resolved_root = root.resolve()
    cutoff = now - (ttl_hours * 3600)
    removed = 0
    for candidate in resolved_root.glob("*.json"):
        if candidate.is_symlink() or not candidate.is_file():
            continue
        if not valid_job_id(candidate.stem) or candidate.stem in active:
            continue
        resolved_candidate = candidate.resolve()
        if not resolved_candidate.is_relative_to(resolved_root):
            continue
        if resolved_candidate.stat().st_mtime < cutoff:
            resolved_candidate.unlink(missing_ok=True)
            removed += 1
    return removed
