import contextlib
import os
import subprocess
import tempfile
import time
from pathlib import Path
from typing import Any

from google import genai
from google.genai import types
from pydantic import BaseModel, Field, ValidationError

from autocut.parser import (
    CutPlan,
    CutSegment,
    TimestampParseError,
    validate_cut_plan,
)
from autocut.video_info import VideoMetadata

DEFAULT_GEMINI_MODEL = "gemini-3.5-flash-lite"


class AIAnalysisError(Exception):
    """Error lanzado cuando falla la detección automática de momentos virales."""


class ViralMomentItem(BaseModel):
    """Segmento candidato detectado por el modelo multimodal."""

    start: float = Field(description="Segundo exacto de inicio del clip (>= 0).")
    end: float = Field(description="Segundo exacto de fin del clip (> start).")
    label: str = Field(
        description="Etiqueta corta en snake_case sin espacios (ej. hook_inicial)."
    )
    reason: str = Field(
        description="Breve justificación del potencial viral o gancho narrativo."
    )


class ViralAnalysisResponse(BaseModel):
    """Respuesta estructurada devuelta por Gemini."""

    moments: list[ViralMomentItem] = Field(min_length=1)


def resolve_gemini_api_key(env_file: Path | None = Path(".env")) -> str | None:
    """Obtiene GEMINI_API_KEY desde variables de entorno o un archivo .env local."""
    direct = os.getenv("GEMINI_API_KEY") or os.getenv("GOOGLE_API_KEY")
    if direct and direct.strip():
        return direct.strip()

    if env_file is not None and env_file.is_file():
        for raw_line in env_file.read_text(encoding="utf-8").splitlines():
            line = raw_line.strip()
            if not line or line.startswith("#") or "=" not in line:
                continue
            key, _, val = line.partition("=")
            if key.strip() in {"GEMINI_API_KEY", "GOOGLE_API_KEY"}:
                cleaned = val.strip().strip("'\"")
                if cleaned:
                    return cleaned
    return None


def create_analysis_proxy(input_path: Path, output_path: Path) -> Path:
    """Genera una copia ligera (360p, 1fps) manteniendo la duración exacta 1:1."""
    output_path.parent.mkdir(parents=True, exist_ok=True)
    cmd = [
        "ffmpeg",
        "-y",
        "-hide_banner",
        "-loglevel",
        "error",
        "-i",
        str(input_path),
        "-vf",
        "scale=-2:360,fps=1",
        "-c:v",
        "libx264",
        "-preset",
        "ultrafast",
        "-crf",
        "32",
        "-c:a",
        "aac",
        "-b:a",
        "64k",
        str(output_path),
    ]
    try:
        subprocess.run(cmd, capture_output=True, text=True, check=True)
    except subprocess.CalledProcessError as exc:
        stderr = exc.stderr.strip() if exc.stderr else "Error generando proxy"
        raise AIAnalysisError(
            f"No se pudo preparar el proxy de análisis: {stderr}"
        ) from exc

    return output_path


def normalize_ai_moments(
    moments: list[ViralMomentItem],
    max_duration: float,
    min_clip_duration: float = 1.0,
) -> CutPlan:
    """Ordena, acota y valida los momentos sugeridos por la IA dentro de un CutPlan."""
    sorted_moments = sorted(moments, key=lambda item: item.start)
    segments: list[CutSegment] = []
    last_end = 0.0

    for item in sorted_moments:
        start = max(last_end, round(item.start, 3))
        end = min(round(max_duration, 3), round(item.end, 3))
        if end - start < min_clip_duration:
            continue

        clean_label = item.label.strip().replace(" ", "_") or None
        segments.append(CutSegment(start=start, end=end, label=clean_label))
        last_end = end

    if not segments:
        raise AIAnalysisError(
            "La IA no encontró segmentos virales válidos dentro de la duración del video."
        )

    try:
        plan = CutPlan(mode="extract", cuts=segments)
        return validate_cut_plan(plan, max_duration=max_duration)
    except (ValidationError, TimestampParseError) as exc:
        raise AIAnalysisError(
            f"Los segmentos sugeridos no son válidos: {exc}"
        ) from exc


def detect_viral_moments(
    metadata: VideoMetadata,
    max_clips: int = 3,
    target_seconds: int = 30,
    model: str = DEFAULT_GEMINI_MODEL,
    client: Any | None = None,
    env_file: Path | None = Path(".env"),
) -> tuple[CutPlan, list[ViralMomentItem]]:
    """Analiza un video con Gemini y devuelve un CutPlan con los mejores ganchos."""
    active_client = client
    if active_client is None:
        api_key = resolve_gemini_api_key(env_file=env_file)
        if not api_key:
            raise AIAnalysisError(
                "Falta GEMINI_API_KEY. Agrégala en .env o expórtala en terminal "
                "antes de usar --auto-viral."
            )
        active_client = genai.Client(api_key=api_key)

    prompt = (
        f"Eres un editor experto en retención y videos cortos virales (Reels/Shorts). "
        f"Analiza este video de {metadata.duration:.2f} segundos y selecciona exactamente "
        f"{max_clips} momentos distintos con mayor potencial viral (ganchos iniciales, "
        f"datos sorprendentes, demostraciones visuales o cierres contundentes), "
        f"distribuidos en distintas partes del video. "
        f"REGLAS OBLIGATORIAS: 1) Ordena los momentos cronológicamente. "
        f"2) Nunca solapes rangos: cada start debe ser estrictamente mayor o igual al end "
        f"anterior (start_2 >= end_1). 3) Cada clip debe durar alrededor de "
        f"{target_seconds} segundos y respetar el rango [0, {metadata.duration:.2f}]."
    )

    with tempfile.TemporaryDirectory(prefix="autocut_ai_") as tmp_dir:
        proxy_path = Path(tmp_dir) / "analysis_proxy.mp4"
        create_analysis_proxy(metadata.path, proxy_path)

        uploaded_file = None
        try:
            uploaded_file = active_client.files.upload(file=str(proxy_path))
            while getattr(getattr(uploaded_file, "state", None), "name", None) == "PROCESSING":
                time.sleep(1.5)
                uploaded_file = active_client.files.get(name=uploaded_file.name)

            if getattr(getattr(uploaded_file, "state", None), "name", None) == "FAILED":
                raise AIAnalysisError("El procesamiento del video falló en Gemini Files API.")

            response = active_client.models.generate_content(
                model=model,
                contents=[uploaded_file, prompt],
                config=types.GenerateContentConfig(
                    response_mime_type="application/json",
                    response_schema=ViralAnalysisResponse,
                    temperature=0.3,
                ),
            )
        except AIAnalysisError:
            raise
        except Exception as exc:
            raise AIAnalysisError(f"Error al consultar Gemini: {exc}") from exc
        finally:
            if uploaded_file is not None and getattr(uploaded_file, "name", None):
                with contextlib.suppress(Exception):
                    active_client.files.delete(name=uploaded_file.name)

    raw_text = getattr(response, "text", None)
    if not raw_text:
        raise AIAnalysisError("Gemini devolvió una respuesta vacía.")

    try:
        parsed = ViralAnalysisResponse.model_validate_json(raw_text)
    except ValidationError as exc:
        raise AIAnalysisError(f"Respuesta JSON inesperada de Gemini: {exc}") from exc

    plan = normalize_ai_moments(parsed.moments, max_duration=metadata.duration)
    return plan, parsed.moments
