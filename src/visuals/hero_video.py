"""Hero-video client with an ordered provider cascade and image fallback.

A "hero" video is the short, high-attention text-to-video clip that opens a
piece of content. This module keeps that step deliberately resilient:

- Providers are tried in order. Any provider may fail for any reason; failures
  are recorded and the cascade moves on.
- The first provider to return a file wins and the result is reported as
  ``kind="hero"``.
- If **every** provider fails, the client degrades gracefully to a generated
  still image (Pollinations) so the pipeline always produces something usable;
  that result is reported as ``kind="image"``.

Provider calls are wrapped behind :class:`HeroProvider`, a small runtime
checkable protocol, so new backends can be added without touching the cascade.
"""

from __future__ import annotations

import base64
import hashlib
import io
import time
import zipfile
from collections.abc import Callable
from pathlib import Path
from typing import Any, Literal, Protocol, runtime_checkable

from pydantic import BaseModel

from src.errors import ProviderError
from src.http_client import HttpClient
from src.secrets import Secrets

__all__ = [
    "ComfyUIProvider",
    "HeroProvider",
    "HeroResult",
    "HeroVideoClient",
    "KaggleProvider",
    "LumaProvider",
    "build_providers",
]


class HeroResult(BaseModel):
    """Outcome of a hero-asset request."""

    path: str
    kind: Literal["hero", "image"]
    provider: str


@runtime_checkable
class HeroProvider(Protocol):
    """Interface every hero-video backend implements."""

    name: str

    def generate(
        self,
        prompt: str,
        *,
        duration_sec: float,
        out_dir: Path,
        reference_video: Path | None = None,
        reference_image: Path | None = None,
    ) -> Path:
        """Generate a short video for ``prompt`` under ``out_dir`` and return it."""
        ...


class LumaProvider:
    """Real backend for the Luma Dream Machine text-to-video API.

    The flow is the usual asynchronous one: create a generation, poll it until
    it reports ``completed``, then download the produced mp4. Both the poll
    interval and the sleep function are injectable so tests run without delay.
    """

    name = "luma"
    BASE = "https://api.lumalabs.ai/dream-machine/v1"

    def __init__(
        self,
        http: HttpClient,
        api_key: str,
        *,
        poll_interval: float = 2.0,
        max_polls: int = 60,
        sleep: Callable[[float], None] = time.sleep,
    ) -> None:
        self._http = http
        self._api_key = api_key
        self._poll_interval = poll_interval
        self._max_polls = max_polls
        self._sleep = sleep

    @property
    def _headers(self) -> dict[str, str]:
        return {"Authorization": f"Bearer {self._api_key}"}

    def generate(
        self,
        prompt: str,
        *,
        duration_sec: float,
        out_dir: Path,
        reference_video: Path | None = None,
        reference_image: Path | None = None,
    ) -> Path:
        created = self._http.post_json(
            f"{self.BASE}/generations",
            json_body={"prompt": prompt, "duration": duration_sec},
            headers=self._headers,
        )
        generation_id = _extract(created, "id")
        if not generation_id:
            raise ProviderError("luma create response missing generation id")

        for _ in range(self._max_polls):
            state = self._http.get_json(
                f"{self.BASE}/generations/{generation_id}", headers=self._headers
            )
            status = _extract(state, "state")
            if status == "completed":
                video_url = _extract(state, "assets", "video")
                if not video_url:
                    raise ProviderError("luma completed generation has no video asset")
                data = self._http.get_bytes(video_url, headers=self._headers)
                if not data:
                    raise ProviderError("luma returned an empty video body")
                out_dir.mkdir(parents=True, exist_ok=True)
                path = out_dir / f"{generation_id}.mp4"
                path.write_bytes(data)
                return path
            if status in {"failed", "error"}:
                raise ProviderError(f"luma generation {generation_id} failed")
            self._sleep(self._poll_interval)

        raise ProviderError(f"luma generation {generation_id} timed out")


class ComfyUIProvider:
    """Headless ComfyUI provider for AI video (T2V and Vid2Vid with reference videos)."""

    name = "comfyui"

    def __init__(
        self,
        http: HttpClient,
        base_url: str = "http://127.0.0.1:8188",
        *,
        workflow: dict[str, Any] | None = None,
        poll_interval: float = 2.0,
        max_polls: int = 60,
        sleep: Callable[[float], None] = time.sleep,
    ) -> None:
        self._http = http
        self._base = base_url.rstrip("/")
        self._workflow = workflow
        self._poll_interval = poll_interval
        self._max_polls = max_polls
        self._sleep = sleep

    def generate(
        self,
        prompt: str,
        *,
        duration_sec: float = 5.0,
        out_dir: Path,
        reference_video: Path | None = None,
        reference_image: Path | None = None,
    ) -> Path:
        workflow = dict(self._workflow or self._default_workflow(prompt, reference_video))
        payload = {"prompt": workflow}

        res = self._http.post_json(f"{self._base}/prompt", json_body=payload)
        prompt_id = _extract(res, "prompt_id")
        if not prompt_id:
            raise ProviderError("comfyui create response missing prompt_id")

        for _ in range(self._max_polls):
            history = self._http.get_json(f"{self._base}/history/{prompt_id}")
            if history and prompt_id in history:
                outputs = _extract(history, prompt_id, "outputs")
                filename = self._find_video_output(outputs)
                if filename:
                    data = self._http.get_bytes(f"{self._base}/view?filename={filename}")
                    out_dir.mkdir(parents=True, exist_ok=True)
                    dest = out_dir / f"comfyui_{prompt_id}.mp4"
                    dest.write_bytes(data)
                    return dest
            self._sleep(self._poll_interval)

        raise ProviderError(f"comfyui prompt {prompt_id} timed out")

    def _default_workflow(self, prompt: str, reference_video: Path | None) -> dict[str, Any]:
        wf: dict[str, Any] = {
            "3": {
                "class_type": "KSampler",
                "inputs": {
                    "seed": 42,
                    "steps": 20,
                    "cfg": 7.0,
                    "denoise": 0.65 if reference_video else 1.0,
                },
            },
            "6": {
                "class_type": "CLIPTextEncode",
                "inputs": {"text": prompt},
            },
        }
        if reference_video:
            wf["10"] = {
                "class_type": "VHS_LoadVideo",
                "inputs": {"video": str(reference_video)},
            }
        return wf

    def _find_video_output(self, outputs: Any) -> str | None:
        if not isinstance(outputs, dict):
            return None
        for node_out in outputs.values():
            if not isinstance(node_out, dict):
                continue
            for key in ("gifs", "videos", "images"):
                items = node_out.get(key)
                if isinstance(items, list) and items:
                    item = items[0]
                    if isinstance(item, dict) and "filename" in item:
                        return str(item["filename"])
        return None


def _extract(data: Any, *keys: str) -> Any:
    """Walk nested dicts, returning ``None`` on any missing/mismatched level."""
    current = data
    for key in keys:
        if not isinstance(current, dict):
            return None
        current = current.get(key)
    return current


class HeroVideoClient:
    """Try hero providers in order, degrading to a generated still image."""

    def __init__(self, providers: list[HeroProvider], fallback: Any) -> None:
        self._providers = providers
        self._fallback = fallback
        #: Notes from the most recent :meth:`generate` call (for observability).
        self.last_notes: list[str] = []

    def generate(
        self,
        prompt: str,
        *,
        duration_sec: float = 5.0,
        out_dir: Path,
        width: int = 1280,
        height: int = 720,
        reference_video: Path | None = None,
        reference_image: Path | None = None,
    ) -> HeroResult:
        notes: list[str] = []
        for provider in self._providers:
            try:
                try:
                    path = provider.generate(
                        prompt,
                        duration_sec=duration_sec,
                        out_dir=out_dir,
                        reference_video=reference_video,
                        reference_image=reference_image,
                    )
                except TypeError:
                    try:
                        path = provider.generate(
                            prompt,
                            duration_sec=duration_sec,
                            out_dir=out_dir,
                            reference_video=reference_video,
                        )
                    except TypeError:
                        path = provider.generate(prompt, duration_sec=duration_sec, out_dir=out_dir)
            except Exception as exc:  # noqa: BLE001 - any provider failure just moves on
                notes.append(f"{provider.name}: {exc}")
                continue
            self.last_notes = notes
            return HeroResult(path=str(path), kind="hero", provider=provider.name)

        self.last_notes = notes
        if reference_image is not None and reference_image.exists():
            path = reference_image
            provider_name = getattr(self._fallback, "name", "flux")
        else:
            path = self._fallback.generate(prompt, width=width, height=height)
            provider_name = getattr(self._fallback, "name", "pollinations")
        return HeroResult(path=str(path), kind="image", provider=provider_name)


def _build_kaggle_script(
    prompt: str,
    duration_sec: float,
    fps: int = 24,
    reference_image_b64: str = "",
) -> str:
    # Cap generation to 5.0s (65 frames) for fast, reliable render without OOM on 16GB GPU
    render_duration = min(duration_sec, 5.0)
    num_frames = 65
    export_fps = max(12, int(round(num_frames / render_duration)))
    safe_prompt = prompt.replace("\\", "\\\\").replace('"', '\\"').replace("\n", " ")
    return (
        "import os\n"
        "os.environ['PYTORCH_CUDA_ALLOC_CONF'] = 'expandable_segments:True'\n"
        "import gc\n"
        "import subprocess\n"
        "import sys\n"
        "import base64\n\n"
        "subprocess.run(\n"
        "    [sys.executable, '-m', 'pip', 'install', '-q',\n"
        "     'diffusers>=0.31.0', 'transformers>=4.45.0',\n"
        "     'accelerate>=0.34.0', 'sentencepiece'],\n"
        "    check=False\n"
        ")\n\n"
        "import torch\n"
        "from pathlib import Path\n\n"
        "out_dir = Path('/kaggle/working')\n"
        "out_dir.mkdir(parents=True, exist_ok=True)\n"
        "raw_clip = out_dir / 'raw_clip.mp4'\n"
        "out_file = out_dir / 'output.mp4'\n"
        f"ref_img_data = '''{reference_image_b64}'''\n"
        "ref_image_path = None\n"
        "if ref_img_data.strip():\n"
        "    ref_image_path = out_dir / 'ref_image.jpg'\n"
        "    try:\n"
        "        ref_image_path.write_bytes(base64.b64decode(ref_img_data.strip()))\n"
        "    except Exception as e:\n"
        "        print('Failed to decode ref image:', e)\n"
        "        ref_image_path = None\n\n"
        f'prompt = "{safe_prompt}"\n'
        f"target_duration = {duration_sec}\n"
        f"fps = {export_fps}\n"
        f"num_frames = {num_frames}\n\n"
        "if torch.cuda.is_available():\n"
        "    try:\n"
        "        gc.collect()\n"
        "        torch.cuda.empty_cache()\n"
        "        try:\n"
        "            from diffusers import LTXVideoTransformer3DModel as TransformerModel\n"
        "        except Exception:\n"
        "            from diffusers import AutoModel as TransformerModel\n"
        "        from diffusers import LTXPipeline\n"
        "        from diffusers.utils import export_to_video\n"
        "        transformer = TransformerModel.from_pretrained(\n"
        "            'Lightricks/LTX-Video', subfolder='transformer', torch_dtype=torch.bfloat16\n"
        "        )\n"
        "        if hasattr(transformer, 'enable_layerwise_casting'):\n"
        "            transformer.enable_layerwise_casting(\n"
        "                storage_dtype=torch.float8_e4m3fn, compute_dtype=torch.bfloat16\n"
        "            )\n"
        "        is_i2v = False\n"
        "        if ref_image_path and ref_image_path.exists():\n"
        "            try:\n"
        "                from diffusers import LTXImageToVideoPipeline\n"
        "                pipe = LTXImageToVideoPipeline.from_pretrained(\n"
        "                    'Lightricks/LTX-Video',\n"
        "                    transformer=transformer,\n"
        "                    torch_dtype=torch.bfloat16,\n"
        "                )\n"
        "                is_i2v = True\n"
        "            except Exception as exc:\n"
        "                print('LTXImageToVideoPipeline fallback to LTXPipeline:', exc)\n"
        "                pipe = LTXPipeline.from_pretrained(\n"
        "                    'Lightricks/LTX-Video',\n"
        "                    transformer=transformer,\n"
        "                    torch_dtype=torch.bfloat16,\n"
        "                )\n"
        "        else:\n"
        "            pipe = LTXPipeline.from_pretrained(\n"
        "                'Lightricks/LTX-Video',\n"
        "                transformer=transformer,\n"
        "                torch_dtype=torch.bfloat16,\n"
        "            )\n"
        "        pipe.enable_model_cpu_offload()\n"
        "        pipe.vae.enable_tiling()\n"
        "        if hasattr(pipe.vae, 'enable_slicing'):\n"
        "            try:\n"
        "                pipe.vae.enable_slicing()\n"
        "            except Exception:\n"
        "                pass\n"
        "        gc.collect()\n"
        "        torch.cuda.empty_cache()\n"
        "        gen_kwargs = {\n"
        "            'prompt': prompt,\n"
        "            'negative_prompt': 'blurry, low quality, distorted, deformed',\n"
        "            'width': 704,\n"
        "            'height': 480,\n"
        "            'num_frames': num_frames,\n"
        "            'num_inference_steps': 20 if is_i2v else 25,\n"
        "            'guidance_scale': 3.0,\n"
        "        }\n"
        "        if is_i2v and ref_image_path and ref_image_path.exists():\n"
        "            from diffusers.utils import load_image\n"
        "            gen_kwargs['image'] = load_image(str(ref_image_path))\n"
        "        out_gen = pipe(**gen_kwargs)\n"
        "        video = getattr(out_gen, 'frames', getattr(out_gen, 'images', [None]))[0]\n"
        "        export_to_video(video, str(raw_clip), fps=fps)\n"
        "        if raw_clip.exists():\n"
        "            cmd = [\n"
        "                'ffmpeg', '-y', '-i', str(raw_clip),\n"
        "                '-vf', (\n"
        "                    'scale=1280:720:force_original_aspect_ratio=decrease,'\n"
        "                    'pad=1280:720:(ow-iw)/2:(oh-ih)/2'\n"
        "                ),\n"
        "                '-t', str(target_duration),\n"
        "                '-c:v', 'libx264', '-pix_fmt', 'yuv420p', str(out_file)\n"
        "            ]\n"
        "            subprocess.run(cmd, check=False)\n"
        "    except Exception as exc:\n"
        "        print('LTX error:', exc)\n"
        "        import traceback\n"
        "        traceback.print_exc()\n\n"
        "if not out_file.exists():\n"
        "    print('Generation failed: output file not created')\n"
        "    sys.exit(1)\n\n"
        "print('Done:', out_file)\n"
    )


class KaggleProvider:
    """Headless Kaggle GPU batch provider for LTX-Video generation."""

    name = "kaggle"
    BASE = "https://www.kaggle.com/api/v1/kernels"

    def __init__(
        self,
        http: HttpClient,
        username: str,
        key: str,
        *,
        kernel_slug: str = "videogen-ltx-hero",
        poll_interval: float = 6.0,
        max_polls: int = 100,
        sleep: Callable[[float], None] = time.sleep,
    ) -> None:
        self._http = http
        self._username = username
        self._key = key
        self._kernel_slug = kernel_slug
        self._poll_interval = poll_interval
        self._max_polls = max_polls
        self._sleep = sleep

    def _auth_header(self) -> dict[str, str]:
        token = base64.b64encode(f"{self._username}:{self._key}".encode()).decode()
        return {"Authorization": f"Basic {token}"}

    def generate(
        self,
        prompt: str,
        *,
        duration_sec: float,
        out_dir: Path,
        reference_video: Path | None = None,
        reference_image: Path | None = None,
    ) -> Path:
        out_dir.mkdir(parents=True, exist_ok=True)
        ref_b64 = ""
        if reference_image is not None and reference_image.exists():
            try:
                ref_b64 = base64.b64encode(reference_image.read_bytes()).decode("ascii")
            except Exception:
                ref_b64 = ""
        script_text = _build_kaggle_script(prompt, duration_sec, reference_image_b64=ref_b64)
        full_slug = f"{self._username}/{self._kernel_slug}"
        res = self._http.post_json(
            f"{self.BASE}/push",
            json_body={
                "slug": full_slug,
                "newTitle": "VideoGen LTX Hero",
                "text": script_text,
                "language": "python",
                "kernelType": "script",
                "isPrivate": True,
                "enableGpu": True,
                "enableInternet": True,
            },
            headers=self._auth_header(),
        )
        if isinstance(res, dict):
            if res.get("error"):
                raise ProviderError(f"kaggle push error: {res['error']}")
            if res.get("status") == "error":
                msg = res.get("message", "push failed")
                raise ProviderError(f"kaggle push error: {msg}")

        target_slug = self._kernel_slug
        url = res.get("url") if isinstance(res, dict) else None
        if url and "/" in url:
            target_slug = url.rstrip("/").split("/")[-1]

        for _ in range(self._max_polls):
            status_res = self._http.get_json(
                f"{self.BASE}/status/{self._username}/{target_slug}",
                headers=self._auth_header(),
            )
            if isinstance(status_res, dict):
                if status_res.get("error"):
                    raise ProviderError(f"kaggle status error: {status_res['error']}")
                failure_msg = status_res.get("failureMessage")
                status = status_res.get("status")
                if status == "error":
                    msg = failure_msg or "execution failed"
                    raise ProviderError(f"kaggle kernel {self._kernel_slug} {msg}")
                if status == "complete":
                    output_bytes = self._http.get_bytes(
                        f"{self.BASE}/output/{self._username}/{target_slug}",
                        headers=self._auth_header(),
                    )
                    slug_hash = hashlib.sha256(prompt.encode()).hexdigest()[:8]
                    dest = out_dir / f"kaggle_{target_slug}_{slug_hash}.mp4"
                    try:
                        with zipfile.ZipFile(io.BytesIO(output_bytes)) as zf:
                            for name in zf.namelist():
                                if name.endswith(".mp4"):
                                    dest.write_bytes(zf.read(name))
                                    return dest
                    except zipfile.BadZipFile:
                        if output_bytes.startswith(b"\x00\x00\x00") or b"ftyp" in output_bytes[:32]:
                            dest.write_bytes(output_bytes)
                            return dest
                    raise ProviderError(
                        f"kaggle kernel {self._kernel_slug} output missing mp4 video"
                    )
            self._sleep(self._poll_interval)

        raise ProviderError(f"kaggle kernel {self._kernel_slug} timed out")


def build_providers(secrets: Secrets, *, http: HttpClient | None = None) -> list[HeroProvider]:
    """Return hero providers whose API keys are configured."""
    owners: list[tuple[str, str]] = [
        ("luma", "luma_api_key"),
        ("comfyui", "comfyui_base_url"),
        ("kaggle", "kaggle_key"),
    ]
    providers: list[HeroProvider] = []
    for name, field in owners:
        key = getattr(secrets, field, None)
        if key is None:
            continue
        value = key.get_secret_value() if hasattr(key, "get_secret_value") else str(key)
        if not value:
            continue
        client_http = http or HttpClient()
        if name == "luma":
            providers.append(LumaProvider(client_http, value))
        elif name == "comfyui":
            providers.append(ComfyUIProvider(client_http, value))
        elif name == "kaggle":
            user = getattr(secrets, "kaggle_username", None) or "kaggle-user"
            providers.append(KaggleProvider(client_http, user, value))
    return providers
