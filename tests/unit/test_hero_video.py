"""Task 3.7 tests: hero-video client, provider cascade, image fallback."""

from __future__ import annotations

from pathlib import Path

import httpx
import pytest

from src.errors import ProviderError
from src.http_client import HttpClient
from src.secrets import Secrets
from src.visuals.hero_video import (
    HeroProvider,
    HeroResult,
    HeroVideoClient,
    KaggleProvider,
    LumaProvider,
    build_providers,
)

MP4 = b"\x00\x00\x00\x18ftypmp42mock-video-bytes"


class FakeHeroProvider:
    """Deterministic provider used to exercise the cascade."""

    def __init__(self, name: str, *, succeed: bool = True) -> None:
        self.name = name
        self.succeed = succeed
        self.calls = 0

    def generate(self, prompt: str, *, duration_sec: float, out_dir: Path) -> Path:
        self.calls += 1
        if not self.succeed:
            raise ProviderError(f"{self.name} failed")
        out_dir.mkdir(parents=True, exist_ok=True)
        path = out_dir / f"{self.name}.mp4"
        path.write_bytes(MP4)
        return path


class RecordingFallback:
    """Stand-in for :class:`PollinationsImageClient` that records calls."""

    def __init__(self, *, succeed: bool = True) -> None:
        self.succeed = succeed
        self.calls: list[dict[str, object]] = []

    def generate(self, prompt: str, *, width: int, height: int) -> Path:
        self.calls.append({"prompt": prompt, "width": width, "height": height})
        if not self.succeed:
            raise ProviderError("pollinations failed")
        return Path("/cache/image.jpg")


def make_client(providers, fallback) -> HeroVideoClient:
    return HeroVideoClient(providers, fallback)


# --------------------------------------------------------------------------- #
# cascade
# --------------------------------------------------------------------------- #
def test_first_provider_succeeds_without_touching_the_rest(tmp_path: Path):
    first = FakeHeroProvider("first", succeed=True)
    second = FakeHeroProvider("second", succeed=True)
    fallback = RecordingFallback()
    client = make_client([first, second], fallback)

    result = client.generate("a dragon", out_dir=tmp_path)

    assert isinstance(result, HeroResult)
    assert result.kind == "hero"
    assert result.provider == "first"
    assert Path(result.path).exists()
    assert first.calls == 1
    assert second.calls == 0
    assert fallback.calls == []


def test_second_provider_used_when_first_fails(tmp_path: Path):
    first = FakeHeroProvider("first", succeed=False)
    second = FakeHeroProvider("second", succeed=True)
    fallback = RecordingFallback()
    client = make_client([first, second], fallback)

    result = client.generate("a dragon", out_dir=tmp_path)

    assert result.kind == "hero"
    assert result.provider == "second"
    assert first.calls == 1
    assert second.calls == 1
    assert fallback.calls == []


def test_all_providers_fail_falls_back_to_image(tmp_path: Path):
    first = FakeHeroProvider("first", succeed=False)
    second = FakeHeroProvider("second", succeed=False)
    fallback = RecordingFallback()
    client = make_client([first, second], fallback)

    result = client.generate("a dragon", out_dir=tmp_path, width=640, height=360)

    assert result.kind == "image"
    assert result.provider == "pollinations"
    assert result.path == "/cache/image.jpg"
    assert len(fallback.calls) == 1
    assert fallback.calls[0] == {"prompt": "a dragon", "width": 640, "height": 360}


def test_fallback_error_propagates(tmp_path: Path):
    first = FakeHeroProvider("first", succeed=False)
    fallback = RecordingFallback(succeed=False)
    client = make_client([first], fallback)

    with pytest.raises(ProviderError):
        client.generate("a dragon", out_dir=tmp_path)


def test_empty_provider_list_goes_straight_to_fallback(tmp_path: Path):
    fallback = RecordingFallback()
    client = make_client([], fallback)

    result = client.generate("a dragon", out_dir=tmp_path)

    assert result.kind == "image"
    assert result.provider == "pollinations"
    assert len(fallback.calls) == 1


def test_provider_satisfies_protocol():
    assert isinstance(FakeHeroProvider("x"), HeroProvider)
    assert isinstance(LumaProvider(HttpClient(), "key"), HeroProvider)
    assert isinstance(KaggleProvider(HttpClient(), "user", "key"), HeroProvider)


# --------------------------------------------------------------------------- #
# LumaProvider
# --------------------------------------------------------------------------- #
def luma_handler(requests: list[httpx.Request]):
    def handler(request: httpx.Request) -> httpx.Response:
        requests.append(request)
        if request.method == "POST":
            return httpx.Response(200, json={"id": "job1", "state": "queued"})
        if "job1" in str(request.url):
            return httpx.Response(
                200,
                json={
                    "id": "job1",
                    "state": "completed",
                    "assets": {"video": "https://cdn.example/video.mp4"},
                },
            )
        return httpx.Response(200, content=MP4)

    return handler


def test_luma_generate_creates_polls_and_downloads(tmp_path: Path):
    requests: list[httpx.Request] = []
    http = HttpClient(client=httpx.Client(transport=httpx.MockTransport(luma_handler(requests))))
    provider = LumaProvider(http, "secret-key", sleep=lambda _: None)

    path = provider.generate("a dragon", duration_sec=5.0, out_dir=tmp_path)

    assert path.exists()
    assert path.read_bytes() == MP4
    assert path.suffix == ".mp4"

    methods = [r.method for r in requests]
    assert methods == ["POST", "GET", "GET"]
    assert all(r.headers["Authorization"] == "Bearer secret-key" for r in requests)
    assert requests[0].url.path.endswith("/generations")
    assert requests[1].url.path.endswith("/generations/job1")


def test_luma_generate_polls_until_completed(tmp_path: Path):
    requests: list[httpx.Request] = []
    poll_count = {"n": 0}

    def handler(request: httpx.Request) -> httpx.Response:
        requests.append(request)
        if request.method == "POST":
            return httpx.Response(200, json={"id": "job2"})
        if "job2" in str(request.url):
            poll_count["n"] += 1
            if poll_count["n"] < 2:
                return httpx.Response(200, json={"id": "job2", "state": "processing"})
            return httpx.Response(
                200,
                json={"id": "job2", "state": "completed", "assets": {"video": "http://v/2.mp4"}},
            )
        return httpx.Response(200, content=MP4)

    sleeps: list[float] = []
    http = HttpClient(client=httpx.Client(transport=httpx.MockTransport(handler)))
    provider = LumaProvider(http, "k", poll_interval=0.01, sleep=sleeps.append)

    path = provider.generate("a dragon", duration_sec=3.0, out_dir=tmp_path)

    assert path.read_bytes() == MP4
    assert poll_count["n"] == 2
    assert len(sleeps) == 1


def test_luma_generate_raises_on_failed_state(tmp_path: Path):
    def handler(request: httpx.Request) -> httpx.Response:
        if request.method == "POST":
            return httpx.Response(200, json={"id": "job3"})
        return httpx.Response(200, json={"id": "job3", "state": "failed"})

    http = HttpClient(client=httpx.Client(transport=httpx.MockTransport(handler)))
    provider = LumaProvider(http, "k", sleep=lambda _: None)

    with pytest.raises(ProviderError):
        provider.generate("a dragon", duration_sec=5.0, out_dir=tmp_path)


# --------------------------------------------------------------------------- #
# build_providers
# --------------------------------------------------------------------------- #
def test_build_providers_empty_without_keys():
    secrets = Secrets(gemini_api_key="test-key")

    assert build_providers(secrets) == []


def test_build_providers_includes_comfyui_when_configured():
    secrets = Secrets(gemini_api_key="test-key", comfyui_base_url="http://127.0.0.1:8188")
    providers = build_providers(secrets)

    assert len(providers) == 1
    assert providers[0].name == "comfyui"


def test_comfyui_generate_success(tmp_path: Path):
    from src.visuals.hero_video import ComfyUIProvider

    def handler(request: httpx.Request) -> httpx.Response:
        url = str(request.url)
        if url.endswith("/prompt"):
            return httpx.Response(200, json={"prompt_id": "prompt-123"})
        if url.endswith("/history/prompt-123"):
            return httpx.Response(
                200,
                json={"prompt-123": {"outputs": {"9": {"videos": [{"filename": "out_123.mp4"}]}}}},
            )
        if "view?filename=out_123.mp4" in url:
            return httpx.Response(200, content=MP4)
        return httpx.Response(404)

    http = HttpClient(client=httpx.Client(transport=httpx.MockTransport(handler)))
    provider = ComfyUIProvider(http, base_url="http://test:8188", sleep=lambda _: None)

    ref = tmp_path / "previz.mp4"
    ref.write_bytes(MP4)
    out = provider.generate(
        "cyberpunk city", duration_sec=5.0, out_dir=tmp_path, reference_video=ref
    )

    assert out.exists()
    assert out.read_bytes() == MP4


def test_build_providers_includes_kaggle_when_configured():
    secrets = Secrets(
        gemini_api_key="test-key",
        kaggle_username="mykaggleuser",
        kaggle_key="mykagglekey",
    )
    providers = build_providers(secrets)

    assert any(p.name == "kaggle" for p in providers)


def test_kaggle_generate_success(tmp_path: Path):
    requests: list[httpx.Request] = []

    def handler(request: httpx.Request) -> httpx.Response:
        requests.append(request)
        url = str(request.url)
        if "/push" in url:
            return httpx.Response(200, json={"status": "ok"})
        if "/status" in url:
            return httpx.Response(200, json={"status": "complete"})
        if "/output" in url:
            return httpx.Response(200, content=MP4)
        return httpx.Response(404)

    http = HttpClient(client=httpx.Client(transport=httpx.MockTransport(handler)))
    provider = KaggleProvider(http, username="testuser", key="testkey", sleep=lambda _: None)

    out = provider.generate("futuristic neon city", duration_sec=5.0, out_dir=tmp_path)

    assert out.exists()
    assert out.read_bytes() == MP4
    assert len(requests) == 3
    assert requests[0].method == "POST"
    assert "Authorization" in requests[0].headers
    assert "/status/testuser/videogen-ltx-hero" in str(requests[1].url)
    assert "/output/testuser/videogen-ltx-hero" in str(requests[2].url)


def test_kaggle_generate_push_error(tmp_path: Path):
    def handler(request: httpx.Request) -> httpx.Response:
        return httpx.Response(200, json={"status": "error", "message": "unauthorized"})

    http = HttpClient(client=httpx.Client(transport=httpx.MockTransport(handler)))
    provider = KaggleProvider(http, username="testuser", key="testkey", sleep=lambda _: None)

    with pytest.raises(ProviderError, match="kaggle push error"):
        provider.generate("neon city", duration_sec=5.0, out_dir=tmp_path)


def test_kaggle_generate_push_error_field(tmp_path: Path):
    def handler(request: httpx.Request) -> httpx.Response:
        return httpx.Response(200, json={"error": "Phone verification required to use GPU"})

    http = HttpClient(client=httpx.Client(transport=httpx.MockTransport(handler)))
    provider = KaggleProvider(http, username="testuser", key="testkey", sleep=lambda _: None)

    with pytest.raises(ProviderError, match="Phone verification required"):
        provider.generate("neon city", duration_sec=5.0, out_dir=tmp_path)


def test_kaggle_generate_url_slug_resolution(tmp_path: Path):
    requests: list[httpx.Request] = []

    def handler(request: httpx.Request) -> httpx.Response:
        requests.append(request)
        url = str(request.url)
        if "/push" in url:
            return httpx.Response(
                200, json={"url": "https://www.kaggle.com/code/testuser/videogen-ltx-hero-v2"}
            )
        if "/status/testuser/videogen-ltx-hero-v2" in url:
            return httpx.Response(200, json={"status": "complete"})
        if "/output/testuser/videogen-ltx-hero-v2" in url:
            return httpx.Response(200, content=MP4)
        return httpx.Response(404)

    http = HttpClient(client=httpx.Client(transport=httpx.MockTransport(handler)))
    provider = KaggleProvider(http, username="testuser", key="testkey", sleep=lambda _: None)

    out = provider.generate("cyberpunk city", duration_sec=5.0, out_dir=tmp_path)
    assert out.exists()
    assert out.name.startswith("kaggle_videogen-ltx-hero-v2_")
    assert out.name.endswith(".mp4")


def test_kaggle_generate_execution_failed(tmp_path: Path):
    def handler(request: httpx.Request) -> httpx.Response:
        url = str(request.url)
        if "/push" in url:
            return httpx.Response(200, json={"status": "ok"})
        if "/status" in url:
            return httpx.Response(200, json={"status": "error"})
        return httpx.Response(404)

    http = HttpClient(client=httpx.Client(transport=httpx.MockTransport(handler)))
    provider = KaggleProvider(http, username="testuser", key="testkey", sleep=lambda _: None)

    with pytest.raises(ProviderError, match="execution failed"):
        provider.generate("neon city", duration_sec=5.0, out_dir=tmp_path)


def test_kaggle_generate_timeout(tmp_path: Path):
    def handler(request: httpx.Request) -> httpx.Response:
        url = str(request.url)
        if "/push" in url:
            return httpx.Response(200, json={"status": "ok"})
        if "/status" in url:
            return httpx.Response(200, json={"status": "running"})
        return httpx.Response(404)

    http = HttpClient(client=httpx.Client(transport=httpx.MockTransport(handler)))
    provider = KaggleProvider(
        http, username="testuser", key="testkey", max_polls=3, sleep=lambda _: None
    )

    with pytest.raises(ProviderError, match="timed out"):
        provider.generate("neon city", duration_sec=5.0, out_dir=tmp_path)


def test_kaggle_generate_zip_output(tmp_path: Path):
    import io
    import zipfile

    buf = io.BytesIO()
    with zipfile.ZipFile(buf, "w") as zf:
        zf.writestr("output.mp4", MP4)
    zip_bytes = buf.getvalue()

    def handler(request: httpx.Request) -> httpx.Response:
        url = str(request.url)
        if "/push" in url:
            return httpx.Response(200, json={"status": "ok"})
        if "/status" in url:
            return httpx.Response(200, json={"status": "complete"})
        if "/output" in url:
            return httpx.Response(200, content=zip_bytes)
        return httpx.Response(404)

    http = HttpClient(client=httpx.Client(transport=httpx.MockTransport(handler)))
    provider = KaggleProvider(http, username="testuser", key="testkey", sleep=lambda _: None)

    out = provider.generate("cyberpunk city", duration_sec=5.0, out_dir=tmp_path)

    assert out.exists()
    assert out.read_bytes() == MP4


def test_kaggle_script_uses_fast_model_cpu_offload():
    from src.visuals.hero_video import _build_kaggle_script

    script = _build_kaggle_script("futuristic city skyline at dusk", duration_sec=5.0)

    assert "pipe.enable_model_cpu_offload()" in script
    assert "enable_layerwise_casting" in script
    assert "float8_e4m3fn" in script
    assert "pipe.vae.enable_tiling()" in script
    assert "leaf_level" not in script
    assert "scale=1280:720" in script


def test_kaggle_script_includes_reference_image_for_i2v(tmp_path: Path):
    import base64

    from src.visuals.hero_video import _build_kaggle_script

    raw_data = b"fake-jpg-content"
    b64_str = base64.b64encode(raw_data).decode("ascii")
    script = _build_kaggle_script(
        "sunset over ocean", duration_sec=5.0, reference_image_b64=b64_str
    )

    assert b64_str in script
    assert "LTXImageToVideoPipeline" in script
    assert "ref_image_path" in script
    assert "load_image" in script
    assert "num_inference_steps': 20" in script


def test_kaggle_provider_passes_reference_image(tmp_path: Path):
    import json

    requests: list[httpx.Request] = []

    def handler(request: httpx.Request) -> httpx.Response:
        requests.append(request)
        url = str(request.url)
        if "/push" in url:
            return httpx.Response(200, json={"status": "ok"})
        if "/status" in url:
            return httpx.Response(200, json={"status": "complete"})
        if "/output" in url:
            return httpx.Response(200, content=MP4)
        return httpx.Response(404)

    http = HttpClient(client=httpx.Client(transport=httpx.MockTransport(handler)))
    provider = KaggleProvider(http, username="testuser", key="testkey", sleep=lambda _: None)

    ref_img = tmp_path / "reference.jpg"
    ref_img.write_bytes(b"\xff\xd8ref-jpg-bytes")

    out = provider.generate(
        "cyberpunk city", duration_sec=5.0, out_dir=tmp_path, reference_image=ref_img
    )

    assert out.exists()
    assert len(requests) == 3
    body = json.loads(requests[0].content)
    assert "LTXImageToVideoPipeline" in body["text"]
    assert "ref_image.jpg" in body["text"]
