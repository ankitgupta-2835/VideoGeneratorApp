"""``videogen`` command-line entrypoint.

Three run modes, selected by flags:

* ``--dry-run`` — a fake, zero-external-call pipeline that exercises the
  engine (placeholder stages only).
* ``--demo`` — a **live**, bounded demo run: real clients from secrets/env,
  English, image-only visuals, dry-run publish, and the blueprint capped to
  ``--max-scenes`` (default 6). Needs secrets and FFmpeg.
* neither — a **live** full run through the real stage wiring.

Live modes build their runtime via :func:`~src.pipeline.live.build_live_runtime`,
which is injectable (``live_builder=...``) so tests never touch the network.
Missing secrets/keys or any provider/config error prints a friendly message and
exits ``1``.
"""

from __future__ import annotations

import argparse
import sys
from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from src.config import Config, load_config
from src.errors import VideoGenError
from src.pipeline.live import LiveRuntime, build_live_runtime
from src.pipeline.orchestrator import (
    Orchestrator,
    RunState,
    build_dry_run_stages,
    new_run_id,
)
from src.pipeline.resume import copy_reused_artifacts
from src.rerun.controller import (
    STAGE_ORDER,
    RerunPlan,
    RerunRequest,
    Scope,
    Stage,
    attempt_dir,
    existing_attempts,
    plan_rerun,
)
from src.secrets import Secrets, load_secrets

__all__ = ["build_parser", "main"]

_FALLBACK_CATEGORIES = ["ai_tech", "finance", "health_fitness", "general_knowledge"]

#: Default number of scenes in a bounded demo run.
_DEFAULT_MAX_SCENES = 6

StageMap = dict[Stage, Callable[..., Any]]


@dataclass(frozen=True)
class _Attempt:
    """Where this invocation writes and what it reuses from the previous one."""

    run_id: str
    attempt_no: int
    work_dir: Path
    base_dir: Path | None
    previous_dir: Path | None
    plan: RerunPlan | None
    reason: str = ""

    @property
    def scope(self) -> str:
        return self.plan.scope.value if self.plan is not None else "full"

    @property
    def resume_from(self) -> Path | None:
        if self.plan is None or self.plan.scope is Scope.NEW_TOPIC:
            return None
        return self.previous_dir

    @property
    def resume_stages(self) -> list[Stage]:
        return list(self.plan.stages_reused) if self.plan is not None else []

    @property
    def scene_indices(self) -> list[int]:
        return list(self.plan.scene_indices) if self.plan is not None else []


def _resolve_attempt(args: argparse.Namespace) -> _Attempt:
    """Resolve the run id, attempt directory and re-run plan (if any).

    A fresh run defaults to ``runs/<run_id>/attempt-1``. For a re-run,
    ``--work-dir`` is the **base** directory (default ``runs``), because the
    previous attempt must be discovered before the next number can be chosen.
    """
    if args.rerun_run_id:
        base_dir = Path(args.work_dir) if args.work_dir else Path("runs")
        previous = existing_attempts(base_dir, args.rerun_run_id)
        if not previous:
            raise VideoGenError(
                f"no attempt directories found for run {args.rerun_run_id!r} under {base_dir}"
            )
        previous_no = max(previous)
        plan = plan_rerun(
            RerunRequest(
                run_id=args.rerun_run_id,
                scope=Scope(args.rerun_scope),
                reason=args.rerun_reason,
                scene_indices=args.scene_indices,
            ),
            previous_attempts=previous_no,
        )
        work_dir = attempt_dir(base_dir, plan.run_id, plan.attempt_no)
        if work_dir.exists():
            raise VideoGenError(f"attempt directory already exists: {work_dir}")
        return _Attempt(
            run_id=plan.run_id,
            attempt_no=plan.attempt_no,
            work_dir=work_dir,
            base_dir=base_dir,
            previous_dir=attempt_dir(base_dir, plan.run_id, previous_no),
            plan=plan,
            reason=args.rerun_reason,
        )

    run_id = new_run_id(args.category)
    base_dir = Path("runs")
    work_dir = Path(args.work_dir) if args.work_dir else attempt_dir(base_dir, run_id, 1)
    return _Attempt(
        run_id=run_id,
        attempt_no=1,
        work_dir=work_dir,
        base_dir=base_dir if args.work_dir is None else None,
        previous_dir=None,
        plan=None,
    )


def _categories() -> list[str]:
    """Return the configured categories, falling back to the known four."""
    try:
        config = load_config()
    except Exception:  # noqa: BLE001 - config may be unavailable at runtime
        return list(_FALLBACK_CATEGORIES)
    return list(config.categories.categories)


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="videogen",
        description="Run the video-generation pipeline (dry-run, demo, or live).",
    )
    parser.add_argument(
        "--category",
        required=True,
        choices=_categories(),
        help="Topic category to run.",
    )
    parser.add_argument(
        "--language",
        choices=["en", "hi"],
        default="en",
        help="Content language (default: en). Forced to 'en' for --demo.",
    )
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument(
        "--dry-run",
        action="store_true",
        help="Run a fake, zero-external-call pipeline to exercise the engine.",
    )
    mode.add_argument(
        "--demo",
        action="store_true",
        help="Bounded live demo: en, image-only, dry-run publish, --max-scenes capped.",
    )
    parser.add_argument(
        "--max-scenes",
        type=int,
        default=_DEFAULT_MAX_SCENES,
        help=f"Scene cap for --demo (default: {_DEFAULT_MAX_SCENES}).",
    )
    parser.add_argument(
        "--work-dir",
        default=None,
        help=(
            "Exact output directory for a fresh run; base directory for a re-run "
            "(default: runs/<run_id>/attempt-1, or runs for a re-run)."
        ),
    )
    parser.add_argument(
        "--rerun-run-id",
        default=None,
        metavar="RUN_ID",
        help="Re-run an existing run id instead of creating a new one.",
    )
    parser.add_argument(
        "--rerun-scope",
        choices=[scope.value for scope in Scope],
        default=None,
        help="How far back a re-run replays (requires --rerun-run-id).",
    )
    parser.add_argument(
        "--scene-index",
        dest="scene_indices",
        action="append",
        type=int,
        default=[],
        metavar="N",
        help="Scene index to regenerate with --rerun-scope scenes (repeatable).",
    )
    parser.add_argument(
        "--rerun-reason",
        default="",
        help="Optional human reason recorded with the attempt.",
    )
    return parser


def _print_artifacts(state: RunState, work_dir: Path) -> None:
    """Print the produced artifact paths (long video, Short, ...)."""
    labels = {
        Stage.ASSEMBLE.value: "long video",
        Stage.SHORT.value: "short",
        Stage.PUBLISH.value: "publish metadata",
    }
    if state.artifacts.get(Stage.ASSEMBLE.value):
        print(f"long video: {state.artifacts[Stage.ASSEMBLE.value]}")
    if state.artifacts.get(Stage.SHORT.value):
        print(f"short: {state.artifacts[Stage.SHORT.value]}")
    for stage in STAGE_ORDER:
        artifact = state.artifacts.get(stage.value)
        if artifact is None or stage.value in labels:
            continue
        print(f"{stage.value}: {artifact}")
    print(f"work_dir: {work_dir}")


def _write_review_page(state: RunState, work_dir: Path) -> Path | None:
    """Render the review page if the helper is available; return its path."""
    try:
        from src.review.build_review_page import Attempt, build_review_page
    except ImportError:  # pragma: no cover - helper is part of the repo
        return None

    video = state.artifacts.get(Stage.ASSEMBLE.value) or state.artifacts.get(Stage.SHORT.value)
    attempt = Attempt(
        run_id=state.run_id,
        attempt_no=state.attempt_no,
        category=state.category,
        title=state.category,
        video_path=video or "",
        short_path=state.artifacts.get(Stage.SHORT.value),
        status=state.status,
        notes="\n".join(state.notes),
    )
    return build_review_page([attempt], work_dir / "review.html")


def _progress(message: str) -> None:
    """Print one progress line immediately so notebooks stream it live."""
    print(message, flush=True)


def _run_live(
    args: argparse.Namespace,
    *,
    live_builder: Callable[..., StageMap | LiveRuntime],
    secrets_loader: Callable[[], Secrets],
    config_loader: Callable[[], Config],
) -> int:
    try:
        attempt = _resolve_attempt(args)
    except VideoGenError as exc:
        print(f"error: {exc}")
        return 1

    run_id = attempt.run_id
    work_dir = attempt.work_dir
    plan = attempt.plan
    language = "en" if args.demo else args.language
    max_scenes = (
        args.max_scenes
        if args.demo and (plan is None or plan.scope in {Scope.NEW_TOPIC, Scope.FULL})
        else None
    )
    notifier: Any = None
    store: Any = None

    try:
        secrets = secrets_loader()
        config = config_loader()
        builder_kwargs: dict[str, Any] = {
            "secrets": secrets,
            "settings": config.settings,
            "out_dir": work_dir,
            "demo": args.demo,
            "max_scenes": max_scenes,
            "categories": config.categories,
            "category": args.category,
        }
        if plan is not None:
            builder_kwargs.update(
                resume_from=attempt.resume_from,
                resume_stages=attempt.resume_stages,
                resume_scope=plan.scope,
                scene_indices=attempt.scene_indices,
            )
        built = live_builder(**builder_kwargs)
        if isinstance(built, LiveRuntime):
            stages = built.stages
            notifier = built.notifier
            store = built.store
        else:
            # Backward-compatible path for injected builders/tests that return
            # only a stage mapping.
            stages = built
            notifier = None
            store = None
    except VideoGenError as exc:
        print(f"error: {exc}")
        return 1

    # A narrow re-run must keep the language the script/audio were produced in.
    if plan is not None and plan.scope in {Scope.ASSETS, Scope.SCENES} and store is not None:
        try:
            existing_run = store.get_run(run_id)
        except Exception:  # noqa: BLE001 - language fallback is best-effort
            existing_run = None
        if existing_run is not None:
            language = str(existing_run.get("language") or language)

    if plan is not None:
        _progress(
            f"rerun {run_id} | attempt {attempt.attempt_no} | "
            f"scope {plan.scope.value} | category {args.category} | language {language}"
        )
        for note in plan.notes:
            _progress(f"plan: {note}")
    else:
        _progress(
            f"run {run_id} | attempt {attempt.attempt_no} | "
            f"category {args.category} | language {language}"
        )

    if plan is not None and attempt.previous_dir is not None:
        try:
            copied = copy_reused_artifacts(attempt.previous_dir, work_dir, plan.scope)
        except Exception as exc:  # noqa: BLE001 - surface a useful copy error
            print(f"error: could not reuse the previous attempt: {exc}")
            return 1
        if copied:
            _progress(f"reused: {', '.join(copied)}")
        if plan.stages_to_run:
            _progress(f"replaying from: {plan.stages_to_run[0].value}")

    if plan is not None:
        allowed = set(plan.stages_to_run)
        stages = {stage: fn for stage, fn in stages.items() if stage in allowed}

    orchestrator = Orchestrator(stages, notifier=notifier, store=store)
    state = orchestrator.run(
        args.category,
        language=language,
        attempt_no=attempt.attempt_no,
        work_dir=work_dir,
        run_id=run_id,
        progress=_progress,
    )

    if store is not None:
        try:
            recorded = store.add_attempt(
                run_id,
                attempt.scope,
                reason=attempt.reason or None,
                output_dir=str(work_dir),
                attempt_no=attempt.attempt_no,
            )
            store.set_attempt_status(run_id, recorded, state.status)
        except Exception as exc:  # noqa: BLE001 - attempt bookkeeping is best-effort
            print(f"warning: could not record attempt: {exc}")

    for stage in STAGE_ORDER:
        print(f"{stage.value}: {state.stages.get(stage.value)}")
    print(f"status: {state.status}")
    # Surface why a stage failed (LLM error, throttled source, ...). Without
    # this a failed run printed only "fail" and hid the cause.
    for note in state.notes:
        print(f"note: {note}")
    print(f"run_id: {state.run_id}")
    print(f"attempt: {state.attempt_no}")
    _print_artifacts(state, work_dir)

    review = _write_review_page(state, work_dir)
    if review is not None:
        print(f"review page: {review}")

    return 0 if state.status == "ok" else 1


def main(
    argv: list[str] | None = None,
    *,
    live_builder: Callable[..., StageMap | LiveRuntime] = build_live_runtime,
    secrets_loader: Callable[[], Secrets] = load_secrets,
    config_loader: Callable[[], Config] = load_config,
) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)

    if args.rerun_run_id and not args.rerun_scope:
        parser.error("--rerun-run-id requires --rerun-scope")
    if args.rerun_scope and not args.rerun_run_id:
        parser.error("--rerun-scope requires --rerun-run-id")
    if args.scene_indices and args.rerun_scope != Scope.SCENES.value:
        parser.error("--scene-index requires --rerun-scope scenes")
    if args.rerun_run_id and args.dry_run:
        parser.error("--dry-run cannot be combined with --rerun-run-id")

    if args.dry_run:
        run_id = new_run_id(args.category)
        work_dir = Path(args.work_dir) if args.work_dir else attempt_dir(Path("runs"), run_id, 1)

        orchestrator = Orchestrator(build_dry_run_stages())
        state = orchestrator.run(
            args.category,
            language=args.language,
            work_dir=work_dir,
            run_id=run_id,
            progress=_progress,
        )

        for stage in STAGE_ORDER:
            print(f"{stage.value}: {state.stages.get(stage.value)}")
        print(f"status: {state.status}")
        print(f"run_id: {state.run_id}")
        print(f"work_dir: {work_dir}")

        return 0 if state.status == "ok" else 1

    return _run_live(
        args,
        live_builder=live_builder,
        secrets_loader=secrets_loader,
        config_loader=config_loader,
    )


if __name__ == "__main__":  # pragma: no cover - exercised via __main__
    sys.exit(main())
