"""Reuse durable artifacts when replaying part of a previous attempt.

A re-run always writes into a fresh ``attempt-<n>`` directory. Narrow scopes
(``assets`` / ``scenes``) still need the narration, captions and, for
``scenes``, the previous visual files. This module copies only those reusable
artifacts and rewrites the audio-track path so the new attempt is
self-contained.

The typed pipeline bag is persisted separately by :mod:`src.pipeline.stages`
(``blueprint.json``, ``trend.json``, ``visuals/assets.json``, ...). Keeping the
file copy rules here makes the CLI flow easy to test without agents or media
tools.
"""

from __future__ import annotations

import json
import shutil
from pathlib import Path

from src.rerun.controller import Scope

__all__ = ["copy_reused_artifacts", "rewrite_audio_track_path"]

#: Directories/files copied for each narrow scope. ``full`` and ``new_topic``
#: reuse no media (they replay from the angle or trend respectively).
_COPY_PATHS: dict[Scope, tuple[str, ...]] = {
    Scope.ASSETS: ("audio", "captions", "blueprint.json"),
    Scope.SCENES: ("audio", "captions", "blueprint.json", "visuals"),
}


def copy_reused_artifacts(previous_dir: Path | str, new_dir: Path | str, scope: Scope) -> list[str]:
    """Copy the artifacts ``scope`` reuses from ``previous_dir`` into ``new_dir``.

    Returns the relative paths that were copied. Missing sources are skipped:
    a partial previous attempt should surface a useful stage error later rather
    than fail the copy step for an artifact that scope did not need.
    """
    previous = Path(previous_dir)
    new = Path(new_dir)
    copied: list[str] = []
    for relative in _COPY_PATHS.get(scope, ()):
        source = previous / relative
        if not source.exists():
            continue
        target = new / relative
        target.parent.mkdir(parents=True, exist_ok=True)
        if source.is_dir():
            shutil.copytree(source, target, dirs_exist_ok=True)
        else:
            shutil.copy2(source, target)
        copied.append(relative)

    if "audio" in copied:
        rewrite_audio_track_path(previous, new)
    return copied


def rewrite_audio_track_path(previous_dir: Path | str, new_dir: Path | str) -> Path | None:
    """Point ``audio/track.json`` at the copied narration in ``new_dir``.

    The persisted track stores the producing attempt's path. After a copy that
    path would still reference the old attempt, so the review bundle could omit
    the audio or a later cleanup could break the new attempt. Returns the
    rewritten metadata path, or ``None`` when there is no track file.
    """
    previous = Path(previous_dir)
    new = Path(new_dir)
    track_file = new / "audio" / "track.json"
    if not track_file.is_file():
        return None

    try:
        data = json.loads(track_file.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError):
        return None
    if not isinstance(data, dict):
        return None

    old_value = data.get("path")
    if not isinstance(old_value, str) or not old_value:
        return track_file
    old_path = Path(old_value)
    target = new / "audio" / old_path.name

    source: Path | None = None
    if old_path.is_file():
        source = old_path
    else:
        for candidate in (previous / "audio" / old_path.name, target):
            if candidate.is_file():
                source = candidate
                break
    if source is not None and source.resolve() != target.resolve():
        target.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(source, target)

    data["path"] = str(target)
    track_file.write_text(json.dumps(data, indent=2), encoding="utf-8")
    return track_file
