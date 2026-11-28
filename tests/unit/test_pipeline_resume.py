"""Durable artifacts and narrow re-run scopes.

These tests exercise the pipeline without network or FFmpeg: a fake image
client writes opaque files, and only the visual stage is invoked. The point is
the attempt-to-attempt contract: reuse the script/audio, regenerate only the
requested scenes, and keep every new attempt self-contained.
"""

from __future__ import annotations

import json
from pathlib import Path

import pytest

from src.agents.trend_scout import TopicCandidates
from src.agents.visual_director import SceneAsset, SceneAssets
from src.audio.tts import AudioTrack
from src.errors import VideoGenError
from src.pipeline.orchestrator import RunContext
from src.pipeline.resume import copy_reused_artifacts
from src.pipeline.stages import Pipeline
from src.rerun.controller import STAGE_ORDER, Scope, Stage
from src.schema.blueprint import Blueprint


class _ImageClient:
    def __init__(self, out_dir: Path) -> None:
        self.out_dir = out_dir
        self.calls: list[str] = []

    def generate(
        self,
        prompt: str,
        *,
        width: int = 1280,
        height: int = 720,
        seed: int | None = None,
        model: str = "flux",
    ) -> Path:
        self.calls.append(prompt)
        path = self.out_dir / f"img_{len(self.calls)}.jpg"
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_bytes(b"fake-image")
        return path


def _blueprint() -> Blueprint:
    return Blueprint.model_validate(
        {
            "meta": {
                "title": "Resume test",
                "category": "ai_tech",
                "language": "en",
                "target_duration_sec": 30,
            },
            "scenes": [
                {
                    "index": index,
                    "narration": f"Scene {index} narration.",
                    "on_screen_text": f"Scene {index}",
                    "visual": {"kind": "image", "prompt": f"prompt {index}"},
                    "duration_sec": 1.0,
                    "hero": False,
                }
                for index in (1, 2, 3)
            ],
        }
    )


def _audio(tmp_path: Path) -> AudioTrack:
    path = tmp_path / "audio" / "narration.mp3"
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes(b"fake-audio")
    return AudioTrack(
        path=str(path),
        voice="en-US-Test",
        language="en",
        duration_sec=3.0,
    )


def _prefix_through(stage: Stage) -> list[Stage]:
    return STAGE_ORDER[: STAGE_ORDER.index(stage) + 1]


def _write_previous_assets(previous: Path) -> SceneAssets:
    visuals = previous / "visuals"
    visuals.mkdir(parents=True, exist_ok=True)
    assets: list[SceneAsset] = []
    for index in (1, 2, 3):
        path = visuals / f"scene_{index:03d}.jpg"
        path.write_bytes(f"previous-{index}".encode())
        assets.append(SceneAsset(index=index, kind="image", path=str(path), provider="previous"))
    payload = SceneAssets(items=assets)
    (visuals / "assets.json").write_text(payload.model_dump_json(indent=2), encoding="utf-8")
    return payload


def _write_previous(previous: Path, *, visuals: bool = False) -> None:
    previous.mkdir(parents=True, exist_ok=True)
    (previous / "blueprint.json").write_text(
        _blueprint().model_dump_json(indent=2), encoding="utf-8"
    )
    track = _audio(previous)
    (previous / "audio" / "track.json").write_text(
        track.model_dump_json(indent=2), encoding="utf-8"
    )
    captions = previous / "captions"
    captions.mkdir(parents=True, exist_ok=True)
    (captions / "captions.srt").write_text(
        "1\n00:00:00,000 --> 00:00:01,000\nHi\n", encoding="utf-8"
    )
    if visuals:
        _write_previous_assets(previous)


def test_persist_artifact_writes_a_loadable_file(tmp_path: Path) -> None:
    pipeline = Pipeline(llm=None, out_dir=tmp_path, allow_media=False)

    notes = pipeline._persist_artifact(Stage.SCRIPT, _blueprint())

    assert notes == []
    path = tmp_path / "blueprint.json"
    assert path.is_file()
    loaded = Blueprint.model_validate_json(path.read_text(encoding="utf-8"))
    assert loaded.meta.title == "Resume test"


def test_assets_resume_loads_script_and_audio_and_regenerates_all_scenes(
    tmp_path: Path,
) -> None:
    previous = tmp_path / "previous"
    _write_previous(previous)
    new = tmp_path / "new"
    client = _ImageClient(new / "images")
    pipeline = Pipeline(
        llm=None,
        out_dir=new,
        image_client=client,
        resume_from=previous,
        resume_stages=_prefix_through(Stage.CAPTIONS),
        resume_scope=Scope.ASSETS,
        allow_media=False,
    )

    assert pipeline._blueprint().meta.title == "Resume test"
    assert pipeline._bag[Stage.VOICE].path == str(previous / "audio" / "narration.mp3")

    result = pipeline._stage_visuals(RunContext(run_id="r", category="ai_tech", work_dir=new))

    assert result.status == "ok"
    assert len(client.calls) == 3
    assets = SceneAssets.model_validate_json(
        (new / "visuals" / "assets.json").read_text(encoding="utf-8")
    )
    assert [asset.index for asset in assets.items] == [1, 2, 3]
    assert all(asset.provider == "pollinations" for asset in assets.items)


def test_scenes_resume_only_regenerates_selected_scenes(tmp_path: Path) -> None:
    previous = tmp_path / "previous"
    _write_previous(previous, visuals=True)
    new = tmp_path / "new"
    client = _ImageClient(new / "images")
    pipeline = Pipeline(
        llm=None,
        out_dir=new,
        image_client=client,
        resume_from=previous,
        resume_stages=_prefix_through(Stage.VISUALS),
        resume_scope=Scope.SCENES,
        scene_indices=[2],
        allow_media=False,
    )

    result = pipeline._stage_visuals(RunContext(run_id="r", category="ai_tech", work_dir=new))

    assert result.status == "ok"
    assert client.calls == ["prompt 2"]
    assets = SceneAssets.model_validate_json(
        (new / "visuals" / "assets.json").read_text(encoding="utf-8")
    )
    assert [asset.index for asset in assets.items] == [1, 2, 3]
    by_index = {asset.index: asset for asset in assets.items}
    assert by_index[1].provider == "previous"
    assert by_index[2].provider == "pollinations"
    assert by_index[3].provider == "previous"
    # Every scene file is present in the new attempt, not just the regenerated one.
    assert all(Path(asset.path).is_file() for asset in assets.items)


def test_assets_resume_requires_script_and_audio(tmp_path: Path) -> None:
    previous = tmp_path / "empty"
    previous.mkdir()

    with pytest.raises(VideoGenError, match="missing script, voice"):
        Pipeline(
            llm=None,
            out_dir=tmp_path / "new",
            resume_from=previous,
            resume_stages=_prefix_through(Stage.CAPTIONS),
            resume_scope=Scope.ASSETS,
            allow_media=False,
        )


def test_full_resume_requires_the_trend_artifact(tmp_path: Path) -> None:
    previous = tmp_path / "previous"
    previous.mkdir()
    candidates = TopicCandidates.model_validate(
        {
            "category": "ai_tech",
            "items": [
                {
                    "title": "A topic",
                    "url": "https://example.com",
                    "source": "fake",
                    "score": 1.0,
                }
            ],
        }
    )
    (previous / "trend.json").write_text(candidates.model_dump_json(), encoding="utf-8")

    pipeline = Pipeline(
        llm=None,
        out_dir=tmp_path / "new",
        resume_from=previous,
        resume_stages=[Stage.TREND],
        resume_scope=Scope.FULL,
        allow_media=False,
    )
    assert pipeline._bag[Stage.TREND].items[0].title == "A topic"

    empty = tmp_path / "empty"
    empty.mkdir()
    with pytest.raises(VideoGenError, match="missing trend"):
        Pipeline(
            llm=None,
            out_dir=tmp_path / "newer",
            resume_from=empty,
            resume_stages=[Stage.TREND],
            resume_scope=Scope.FULL,
            allow_media=False,
        )


def test_copy_reused_artifacts_rewrites_the_audio_path(tmp_path: Path) -> None:
    previous = tmp_path / "previous"
    _write_previous(previous, visuals=True)
    new = tmp_path / "new"

    copied = copy_reused_artifacts(previous, new, Scope.SCENES)

    assert set(copied) == {"audio", "captions", "blueprint.json", "visuals"}
    track = json.loads((new / "audio" / "track.json").read_text(encoding="utf-8"))
    assert track["path"] == str(new / "audio" / "narration.mp3")
    assert (new / "visuals" / "scene_001.jpg").is_file()
    assert (new / "blueprint.json").is_file()
    assert (new / "captions" / "captions.srt").is_file()


def test_copy_reused_artifacts_for_full_scope_copies_nothing(tmp_path: Path) -> None:
    previous = tmp_path / "previous"
    _write_previous(previous, visuals=True)
    assert copy_reused_artifacts(previous, tmp_path / "new", Scope.FULL) == []
