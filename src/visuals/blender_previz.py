"""Headless Blender 3D previz generator for camera motion and depth guidance.

This module provides procedural 3D camera templates executed headlessly
(``blender --background --python ...``) without needing a GUI or manual 3D
modeling. The generated video clips provide 3D perspective, camera motion, and
depth geometry that can be passed as reference videos to AI diffusion models
(ComfyUI / Wan 2.1 / CogVideoX / ControlNet).

Design principles:
- **Zero GUI / Headless**: Runs purely via the Blender Python API (``bpy``).
- **Pure command builder**: :func:`build_blender_command` is a pure function that
  constructs the argv for unit testing on systems where Blender is not installed.
- **Fast Workbench/EEVEE rasterization**: Renders simple proxy geometry and
  camera paths in seconds without heavy compute.
- **Parametric templates**: Supports cinematic moves like ``dolly_push_in``,
  ``orbit``, ``low_angle_pan``, and ``floating_text``.
"""

from __future__ import annotations

import argparse
import math
import shutil
import subprocess
import sys
from collections.abc import Callable
from pathlib import Path
from typing import Any

from src.errors import ProviderError

__all__ = [
    "TEMPLATES",
    "build_blender_command",
    "generate_blender_scene",
    "render",
]

#: Available procedural camera motion templates.
TEMPLATES = ("dolly_push_in", "orbit", "low_angle_pan", "floating_text")

try:
    import bpy

    HAS_BPY = True
except ImportError:
    HAS_BPY = False


def build_blender_command(
    script_path: Path,
    out_path: Path,
    *,
    template: str = "dolly_push_in",
    duration_sec: float = 5.0,
    width: int = 1280,
    height: int = 720,
    fps: int = 30,
    text: str | None = None,
    blender_bin: str = "blender",
) -> list[str]:
    """Build a pure ``blender`` argv to render a previz clip headlessly.

    Arguments passed after ``--`` are parsed by :func:`main` inside Blender.
    """
    if template not in TEMPLATES:
        raise ValueError(f"unknown template {template!r}; expected one of {TEMPLATES}")

    cmd = [
        blender_bin,
        "-b",  # background / headless
        "-P",
        str(script_path),  # run script
        "--",
        "--template",
        template,
        "--duration",
        f"{duration_sec:.2f}",
        "--width",
        str(width),
        "--height",
        str(height),
        "--fps",
        str(fps),
        "--out",
        str(out_path),
    ]
    if text:
        cmd.extend(["--text", text])
    return cmd


def render(
    cmd: list[str],
    *,
    blender_bin: str = "blender",
    runner: Callable[..., subprocess.CompletedProcess[Any]] = subprocess.run,
) -> None:
    """Execute a Blender render command, raising :class:`ProviderError` on failure."""
    if not shutil.which(blender_bin):
        raise ProviderError(f"{blender_bin} is not installed or not in PATH")

    res = runner(cmd, capture_output=True, text=True)
    if res.returncode != 0:
        err = (res.stderr or res.stdout or "").strip()
        raise ProviderError(f"blender render failed ({res.returncode}): {err}")


# --------------------------------------------------------------------------- #
# Blender-internal scene generation (runs only when imported inside Blender)
# --------------------------------------------------------------------------- #
def generate_blender_scene(
    template: str,
    duration_sec: float,
    *,
    out_path: Path,
    width: int = 1280,
    height: int = 720,
    fps: int = 30,
    text: str | None = None,
) -> None:
    """Generate and render the 3D scene inside Blender."""
    if not HAS_BPY:
        raise ProviderError("generate_blender_scene must be executed within Blender (bpy)")

    # Reset to an empty scene
    bpy.ops.wm.read_factory_settings(use_empty=True)
    scene = bpy.context.scene
    scene.render.fps = fps
    total_frames = max(1, round(duration_sec * fps))
    scene.frame_start = 1
    scene.frame_end = total_frames
    scene.render.resolution_x = width
    scene.render.resolution_y = height

    # Choose lightweight render engine (WORKBENCH for speed, fallback to EEVEE)
    if "BLENDER_WORKBENCH" in bpy.types.RenderEngine.bl_rna.properties["engine"].enum_items:
        scene.render.engine = "BLENDER_WORKBENCH"
    elif "BLENDER_EEVEE_NEXT" in bpy.types.RenderEngine.bl_rna.properties["engine"].enum_items:
        scene.render.engine = "BLENDER_EEVEE_NEXT"
    elif "BLENDER_EEVEE" in bpy.types.RenderEngine.bl_rna.properties["engine"].enum_items:
        scene.render.engine = "BLENDER_EEVEE"

    # Setup Camera
    cam_data = bpy.data.cameras.new("Camera")
    cam_data.lens = 35.0  # 35mm cinematic focal length
    cam_obj = bpy.data.objects.new("Camera", cam_data)
    scene.collection.objects.link(cam_obj)
    scene.camera = cam_obj

    # Setup Lighting
    light_data = bpy.data.lights.new(name="KeyLight", type="SUN")
    light_data.energy = 3.0
    light_obj = bpy.data.objects.new(name="KeyLight", object_data=light_data)
    light_obj.location = (5.0, -5.0, 10.0)
    scene.collection.objects.link(light_obj)

    # Animate Camera according to the template
    if template == "dolly_push_in":
        cam_obj.location = (0.0, -9.0, 2.0)
        cam_obj.rotation_euler = (math.radians(78), 0.0, 0.0)
        cam_obj.keyframe_insert(data_path="location", frame=1)

        cam_obj.location = (0.0, -3.5, 1.2)
        cam_obj.keyframe_insert(data_path="location", frame=total_frames)

    elif template == "orbit":
        # Orbit around origin (0, 0, 1)
        radius = 6.0
        z_height = 2.0
        steps = 4
        for step in range(steps + 1):
            frame = max(1, round(1 + step * (total_frames - 1) / steps))
            angle = (step / steps) * 2 * math.pi
            x = radius * math.sin(angle)
            y = -radius * math.cos(angle)
            cam_obj.location = (x, y, z_height)
            cam_obj.rotation_euler = (math.radians(75), 0.0, -angle)
            cam_obj.keyframe_insert(data_path="location", frame=frame)
            cam_obj.keyframe_insert(data_path="rotation_euler", frame=frame)

    elif template == "low_angle_pan":
        cam_obj.location = (-4.0, -5.0, 0.5)
        cam_obj.rotation_euler = (math.radians(65), 0.0, math.radians(-30))
        cam_obj.keyframe_insert(data_path="location", frame=1)
        cam_obj.keyframe_insert(data_path="rotation_euler", frame=1)

        cam_obj.location = (4.0, -4.5, 1.5)
        cam_obj.rotation_euler = (math.radians(72), 0.0, math.radians(25))
        cam_obj.keyframe_insert(data_path="location", frame=total_frames)
        cam_obj.keyframe_insert(data_path="rotation_euler", frame=total_frames)

    elif template == "floating_text":
        cam_obj.location = (0.0, -7.0, 1.5)
        cam_obj.rotation_euler = (math.radians(80), 0.0, 0.0)
        cam_obj.keyframe_insert(data_path="location", frame=1)

        cam_obj.location = (0.0, -5.0, 1.3)
        cam_obj.keyframe_insert(data_path="location", frame=total_frames)

    # Add proxy subject geometry
    if text:
        bpy.ops.object.text_add(location=(-2.0, 0.0, 0.5))
        text_obj = bpy.context.active_object
        text_obj.data.body = text[:50]
        text_obj.data.extrude = 0.15
        text_obj.rotation_euler = (math.radians(90), 0.0, 0.0)
    else:
        # Abstract central proxy shape
        bpy.ops.mesh.primitive_ico_sphere_add(subdivisions=2, radius=1.2, location=(0.0, 0.0, 1.0))
        # Add a floor grid
        bpy.ops.mesh.primitive_plane_add(size=20.0, location=(0.0, 0.0, 0.0))

    # Configure output format
    out_path.parent.mkdir(parents=True, exist_ok=True)
    scene.render.image_settings.file_format = "FFMPEG"
    scene.render.ffmpeg.format = "MPEG4"
    scene.render.ffmpeg.codec = "H264"
    scene.render.filepath = str(out_path)

    # Render animation
    bpy.ops.render.render(animation=True)


def _parse_cli_args(args: list[str]) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Headless Blender Previz Generator")
    parser.add_argument("--template", choices=TEMPLATES, default="dolly_push_in")
    parser.add_argument("--duration", type=float, default=5.0)
    parser.add_argument("--width", type=int, default=1280)
    parser.add_argument("--height", type=int, default=720)
    parser.add_argument("--fps", type=int, default=30)
    parser.add_argument("--text", default=None)
    parser.add_argument("--out", required=True, type=Path)
    return parser.parse_args(args)


def main() -> None:
    """CLI entrypoint executed inside Blender."""
    argv = sys.argv
    cli_args = argv[argv.index("--") + 1 :] if "--" in argv else []
    opts = _parse_cli_args(cli_args)
    generate_blender_scene(
        opts.template,
        opts.duration,
        out_path=opts.out,
        width=opts.width,
        height=opts.height,
        fps=opts.fps,
        text=opts.text,
    )


if __name__ == "__main__" and HAS_BPY:
    main()
