import csv
import json
import math
from pathlib import Path
from typing import Any, Literal

from pydantic import BaseModel, Field, ValidationError, field_validator, model_validator

CutMode = Literal["extract", "remove"]


class TimestampParseError(Exception):
    """Error lanzado cuando los timestamps o archivos de cortes son inválidos."""


def parse_timestamp(value: str | float) -> float:
    """Convierte 'HH:MM:SS.ms', 'MM:SS.ms' o segundos numéricos a float."""
    if isinstance(value, bool):
        raise TimestampParseError(f"Timestamp inválido: {value}")

    if isinstance(value, (int, float)):
        seconds = float(value)
        if not math.isfinite(seconds) or seconds < 0:
            raise TimestampParseError(
                f"El timestamp debe ser un número no negativo: {value}"
            )
        return round(seconds, 6)

    if not isinstance(value, str):
        raise TimestampParseError(f"Tipo de timestamp no soportado: {type(value)}")

    raw = value.strip()
    if not raw or raw.startswith("-"):
        raise TimestampParseError(f"Timestamp vacío o negativo: '{value}'")

    if ":" not in raw:
        try:
            seconds = float(raw)
        except ValueError as exc:
            raise TimestampParseError(
                f"Formato de timestamp inválido: '{value}'"
            ) from exc
        if not math.isfinite(seconds) or seconds < 0:
            raise TimestampParseError(f"Timestamp fuera de rango: '{value}'")
        return round(seconds, 6)

    parts = raw.split(":")
    if len(parts) not in (2, 3):
        raise TimestampParseError(
            f"Formato de tiempo inválido (use MM:SS o HH:MM:SS): '{value}'"
        )

    try:
        if len(parts) == 2:
            hours = 0
            minutes = int(parts[0])
            secs = float(parts[1])
        else:
            hours = int(parts[0])
            minutes = int(parts[1])
            secs = float(parts[2])
    except ValueError as exc:
        raise TimestampParseError(
            f"Componentes no numéricos en timestamp: '{value}'"
        ) from exc

    if hours < 0 or minutes < 0 or secs < 0:
        raise TimestampParseError(f"Componentes negativos en timestamp: '{value}'")

    if len(parts) == 3 and minutes >= 60:
        raise TimestampParseError(
            f"Los minutos deben ser menores a 60 en HH:MM:SS: '{value}'"
        )

    if secs >= 60 or not math.isfinite(secs):
        raise TimestampParseError(
            f"Los segundos deben ser menores a 60: '{value}'"
        )

    total = hours * 3600 + minutes * 60 + secs
    return round(total, 6)


class CutSegment(BaseModel):
    """Representa un intervalo válido de corte [start, end] en segundos."""

    start: float
    end: float
    label: str | None = None

    @field_validator("start", "end", mode="before")
    @classmethod
    def _normalize_time(cls, v: Any) -> float:
        try:
            return parse_timestamp(v)
        except TimestampParseError as exc:
            raise ValueError(str(exc)) from exc

    @field_validator("label", mode="before")
    @classmethod
    def _clean_label(cls, v: Any) -> str | None:
        if v is None:
            return None
        cleaned = str(v).strip()
        return cleaned if cleaned else None

    @model_validator(mode="after")
    def _validate_interval(self) -> "CutSegment":
        if self.end <= self.start:
            raise ValueError(
                f"El tiempo final ({self.end}s) debe ser mayor al inicial ({self.start}s)."
            )
        return self


class CutPlan(BaseModel):
    """Plan completo y ordenado de cortes sin duplicados ni solapamientos."""

    mode: CutMode = "extract"
    cuts: list[CutSegment] = Field(min_length=1)

    @model_validator(mode="after")
    def _validate_sequence(self) -> "CutPlan":
        for idx in range(1, len(self.cuts)):
            prev = self.cuts[idx - 1]
            curr = self.cuts[idx]

            if curr.start == prev.start and curr.end == prev.end:
                raise ValueError(
                    f"Segmento duplicado detectado: [{curr.start}s - {curr.end}s]."
                )
            if curr.start < prev.start:
                raise ValueError(
                    f"Los cortes están desordenados: {curr.start}s aparece después de {prev.start}s."
                )
            if curr.start < prev.end:
                raise ValueError(
                    f"Los cortes se solapan: [{prev.start}s - {prev.end}s] y [{curr.start}s - {curr.end}s]."
                )
        return self


def validate_cut_plan(plan: CutPlan, max_duration: float | None = None) -> CutPlan:
    """Verifica que ningún corte exceda la duración real del video."""
    if max_duration is not None:
        for seg in plan.cuts:
            if seg.end > max_duration:
                raise TimestampParseError(
                    f"El corte [{seg.start}s - {seg.end}s] excede la duración del video ({max_duration}s)."
                )
    return plan


def parse_cli_cuts(
    raw_cuts: list[str],
    mode: CutMode = "extract",
    max_duration: float | None = None,
) -> CutPlan:
    """Parsea cortes desde CLI en formato 'INICIO-FIN' o 'INICIO-FIN=ETIQUETA'."""
    if not raw_cuts:
        raise TimestampParseError("Debes proporcionar al menos un rango de corte.")

    items: list[dict[str, Any]] = []
    for entry in raw_cuts:
        text = entry.strip()
        label: str | None = None
        if "=" in text:
            range_part, label = text.split("=", maxsplit=1)
        else:
            range_part = text

        if "-" not in range_part:
            raise TimestampParseError(
                f"Formato de rango inválido '{entry}'. Usa 'INICIO-FIN' (ej. '00:00:02-00:00:08')."
            )

        start_str, end_str = range_part.split("-", maxsplit=1)
        items.append({"start": start_str, "end": end_str, "label": label})

    try:
        plan = CutPlan(mode=mode, cuts=items)  # type: ignore[arg-type]
    except ValidationError as exc:
        raise TimestampParseError(str(exc)) from exc

    return validate_cut_plan(plan, max_duration=max_duration)


def load_cuts_file(
    file_path: str | Path,
    mode_override: CutMode | None = None,
    max_duration: float | None = None,
) -> CutPlan:
    """Carga y valida un plan de cortes desde un archivo .json o .csv."""
    path = Path(file_path)
    if not path.exists() or not path.is_file():
        raise TimestampParseError(f"El archivo de cortes no existe: {path}")

    suffix = path.suffix.lower()
    try:
        if suffix == ".json":
            raw_data = json.loads(path.read_text(encoding="utf-8"))
            if isinstance(raw_data, list):
                payload: dict[str, Any] = {
                    "mode": mode_override or "extract",
                    "cuts": raw_data,
                }
            elif isinstance(raw_data, dict):
                payload = dict(raw_data)
                if mode_override is not None:
                    payload["mode"] = mode_override
            else:
                raise TimestampParseError("Estructura JSON no válida para cortes.")
            plan = CutPlan.model_validate(payload)

        elif suffix == ".csv":
            with path.open(mode="r", encoding="utf-8", newline="") as handle:
                reader = csv.DictReader(handle)
                if not reader.fieldnames or not {"start", "end"}.issubset(
                    set(reader.fieldnames)
                ):
                    raise TimestampParseError(
                        "El archivo CSV debe incluir las columnas 'start' y 'end'."
                    )
                rows = [
                    {
                        "start": row["start"],
                        "end": row["end"],
                        "label": row.get("label"),
                    }
                    for row in reader
                ]
            plan = CutPlan(mode=mode_override or "extract", cuts=rows)  # type: ignore[arg-type]
        else:
            raise TimestampParseError(
                f"Formato de archivo no soportado '{suffix}'. Usa .json o .csv."
            )
    except (json.JSONDecodeError, csv.Error, ValidationError) as exc:
        raise TimestampParseError(f"Error al procesar {path.name}: {exc}") from exc

    return validate_cut_plan(plan, max_duration=max_duration)
