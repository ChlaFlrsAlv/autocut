from pathlib import Path
from types import SimpleNamespace

import pytest

from autocut.ai_analyzer import (
    AIAnalysisError,
    ViralAnalysisResponse,
    ViralMomentItem,
    create_analysis_proxy,
    detect_viral_moments,
)
from autocut.video_info import inspect_video


class _FakeFilesAPI:
    def __init__(self) -> None:
        self.deleted_names: list[str] = []

    def upload(self, file: str) -> SimpleNamespace:
        assert Path(file).exists()
        return SimpleNamespace(name="files/fake_proxy_123", state=SimpleNamespace(name="ACTIVE"))

    def get(self, name: str) -> SimpleNamespace:
        return SimpleNamespace(name=name, state=SimpleNamespace(name="ACTIVE"))

    def delete(self, name: str) -> None:
        self.deleted_names.append(name)


class _FakeModelsAPI:
    def __init__(self, payload_json: str) -> None:
        self._payload_json = payload_json

    def generate_content(self, **kwargs: object) -> SimpleNamespace:
        return SimpleNamespace(text=self._payload_json)


class _FakeGenAIClient:
    def __init__(self, payload_json: str) -> None:
        self.files = _FakeFilesAPI()
        self.models = _FakeModelsAPI(payload_json)


def test_create_analysis_proxy_preserves_duration(
    sample_video_with_audio: Path, tmp_path: Path
) -> None:
    proxy = tmp_path / "proxy.mp4"
    create_analysis_proxy(sample_video_with_audio, proxy)
    assert proxy.exists()
    proxy_meta = inspect_video(proxy)
    assert proxy_meta.duration == pytest.approx(5.0, abs=0.3)


def test_detect_viral_moments_requires_api_key(
    sample_video_with_audio: Path, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.delenv("GEMINI_API_KEY", raising=False)
    monkeypatch.delenv("GOOGLE_API_KEY", raising=False)
    meta = inspect_video(sample_video_with_audio)

    with pytest.raises(AIAnalysisError, match="Falta GEMINI_API_KEY"):
        detect_viral_moments(meta, env_file=tmp_path / "missing.env")


def test_detect_viral_moments_normalizes_and_cleans_up(
    sample_video_with_audio: Path,
) -> None:
    meta = inspect_video(sample_video_with_audio)
    # Simulamos momentos desordenados y uno que excede levemente los 5.0s
    fake_payload = ViralAnalysisResponse(
        moments=[
            ViralMomentItem(
                start=3.2,
                end=5.4,
                label="cierre impactante",
                reason="Conclusión directa",
            ),
            ViralMomentItem(
                start=0.5,
                end=2.2,
                label="hook inicial",
                reason="Pregunta que atrapa atención",
            ),
        ]
    ).model_dump_json()

    fake_client = _FakeGenAIClient(fake_payload)
    plan, moments = detect_viral_moments(meta, max_clips=2, client=fake_client)

    assert len(moments) == 2
    assert plan.mode == "extract"
    assert len(plan.cuts) == 2
    assert plan.cuts[0].start == 0.5
    assert plan.cuts[0].label == "hook_inicial"
    assert plan.cuts[1].end == 5.0
    assert fake_client.files.deleted_names == ["files/fake_proxy_123"]
