"""Unit tests for headless Blender previz generator."""

from __future__ import annotations

import subprocess
from pathlib import Path

import pytest

from src.errors import ProviderError
from src.visuals.blender_previz import (
    TEMPLATES,
    build_blender_command,
    generate_blender_scene,
    render,
)


def test_templates_contains_expected_presets():
    assert "dolly_push_in" in TEMPLATES
    assert "orbit" in TEMPLATES
    assert "low_angle_pan" in TEMPLATES
    assert "floating_text" in TEMPLATES


def test_build_blender_command_validates_template(tmp_path: Path):
    script = tmp_path / "blender_previz.py"
    out = tmp_path / "out.mp4"

    with pytest.raises(ValueError, match="unknown template"):
        build_blender_command(script, out, template="invalid_template")


def test_build_blender_command_default_argv(tmp_path: Path):
    script = tmp_path / "blender_previz.py"
    out = tmp_path / "out.mp4"

    cmd = build_blender_command(script, out, template="dolly_push_in", duration_sec=4.0)

    assert cmd[0] == "blender"
    assert cmd[1:4] == ["-b", "-P", str(script)]
    assert cmd[4] == "--"
    assert "--template" in cmd
    assert cmd[cmd.index("--template") + 1] == "dolly_push_in"
    assert "--duration" in cmd
    assert cmd[cmd.index("--duration") + 1] == "4.00"
    assert "--out" in cmd
    assert cmd[cmd.index("--out") + 1] == str(out)
    assert "--text" not in cmd


def test_build_blender_command_with_text(tmp_path: Path):
    script = tmp_path / "blender_previz.py"
    out = tmp_path / "out.mp4"

    cmd = build_blender_command(
        script,
        out,
        template="floating_text",
        text="CYBERSECURITY",
        width=1920,
        height=1080,
        fps=60,
    )

    assert "--text" in cmd
    assert cmd[cmd.index("--text") + 1] == "CYBERSECURITY"
    assert cmd[cmd.index("--width") + 1] == "1920"
    assert cmd[cmd.index("--height") + 1] == "1080"
    assert cmd[cmd.index("--fps") + 1] == "60"


def test_render_raises_when_binary_missing(monkeypatch: pytest.MonkeyPatch):
    monkeypatch.setattr("shutil.which", lambda _bin: None)

    with pytest.raises(ProviderError, match="not installed or not in PATH"):
        render(["blender", "-b"])


def test_render_executes_runner_when_binary_present(monkeypatch: pytest.MonkeyPatch):
    monkeypatch.setattr("shutil.which", lambda _bin: "/usr/bin/blender")
    called = []

    def mock_runner(cmd, **kwargs):
        called.append(cmd)
        return subprocess.CompletedProcess(cmd, returncode=0, stdout="OK", stderr="")

    render(["blender", "-b"], runner=mock_runner)
    assert len(called) == 1
    assert called[0] == ["blender", "-b"]


def test_render_raises_on_nonzero_exit(monkeypatch: pytest.MonkeyPatch):
    monkeypatch.setattr("shutil.which", lambda _bin: "/usr/bin/blender")

    def mock_failing_runner(cmd, **kwargs):
        return subprocess.CompletedProcess(
            cmd, returncode=1, stdout="", stderr="SyntaxError in script"
        )

    with pytest.raises(ProviderError, match="blender render failed"):
        render(["blender", "-b"], runner=mock_failing_runner)


def test_generate_blender_scene_raises_outside_blender(tmp_path: Path):
    # Outside Blender, HAS_BPY is False
    with pytest.raises(ProviderError, match="must be executed within Blender"):
        generate_blender_scene("dolly_push_in", 4.0, out_path=tmp_path / "test.mp4")
