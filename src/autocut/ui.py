import tempfile
from pathlib import Path
from typing import Any

import streamlit as st
from pydantic import ValidationError

from autocut.exporter import ExportError, ExportResult, export_cuts
from autocut.parser import (
    CutMode,
    CutPlan,
    TimestampParseError,
    load_cuts_file,
    validate_cut_plan,
)
from autocut.subtitles import SubtitleError, load_srt, sync_subtitles_for_export
from autocut.video_info import VideoInspectionError, VideoMetadata, inspect_video

VIDEO_EXTENSIONS = {".mp4", ".mov", ".mkv", ".avi"}


def build_plan_from_rows(
    rows: list[dict[str, Any]],
    mode: CutMode,
    max_duration: float,
) -> CutPlan:
    """Convierte filas editables de la tabla visual en un CutPlan validado."""
    cleaned_rows: list[dict[str, Any]] = []
    for row in rows:
        start_val = str(row.get("start") or "").strip()
        end_val = str(row.get("end") or "").strip()
        label_val = str(row.get("label") or "").strip()
        if not start_val and not end_val:
            continue
        cleaned_rows.append(
            {
                "start": start_val,
                "end": end_val,
                "label": label_val or None,
            }
        )

    if not cleaned_rows:
        raise TimestampParseError("Agrega al menos un intervalo válido de inicio y fin.")

    try:
        plan = CutPlan(mode=mode, cuts=cleaned_rows)  # type: ignore[arg-type]
    except ValidationError as exc:
        raise TimestampParseError(str(exc)) from exc

    return validate_cut_plan(plan, max_duration=max_duration)


def _list_local_videos(input_dir: Path) -> list[Path]:
    """Lista los videos disponibles dentro de data/input/."""
    if not input_dir.exists():
        return []
    return sorted(
        p
        for p in input_dir.iterdir()
        if p.is_file() and p.suffix.lower() in VIDEO_EXTENSIONS
    )


def render_app() -> None:
    """Renderiza la interfaz visual local de AutoCut."""
    st.set_page_config(
        page_title="AutoCut — Editor por Timestamps",
        page_icon="🎬",
        layout="wide",
    )

    st.title("🎬 AutoCut")
    st.caption(
        "Automatizador de edición de video y sincronización de subtítulos SRT basado en timestamps."
    )

    input_dir = Path("data/input")
    output_dir = Path("data/output")
    input_dir.mkdir(parents=True, exist_ok=True)
    output_dir.mkdir(parents=True, exist_ok=True)

    with st.sidebar:
        st.header("1. Video de entrada")
        source_type = st.radio(
            "Origen del archivo",
            options=["Carpeta local (data/input)", "Subir video nuevo"],
        )

        selected_video: Path | None = None
        if source_type == "Subir video nuevo":
            uploaded_video = st.file_uploader(
                "Selecciona un video",
                type=["mp4", "mov", "mkv", "avi"],
            )
            if uploaded_video is not None:
                dest_path = input_dir / uploaded_video.name
                dest_path.write_bytes(uploaded_video.getbuffer())
                selected_video = dest_path
        else:
            local_videos = _list_local_videos(input_dir)
            if local_videos:
                selected_video = st.selectbox(
                    "Videos en data/input/",
                    options=local_videos,
                    format_func=lambda p: p.name,
                )
            else:
                st.info("No hay videos en data/input/. Sube uno para comenzar.")

        st.divider()
        st.header("2. Subtítulos opcionales")
        uploaded_srt = st.file_uploader(
            "Archivo .srt para sincronizar",
            type=["srt"],
        )

        st.divider()
        st.header("3. Opciones de motor")
        mode: CutMode = st.selectbox(
            "Modo de edición",
            options=["extract", "remove"],
            format_func=lambda m: (
                "extract — Extraer clips individuales"
                if m == "extract"
                else "remove — Eliminar segmentos y ensamblar"
            ),
        )
        fast_mode = st.checkbox(
            "Modo rápido (--fast / -c copy)",
            value=False,
            help="Copia directa ultra rápida sujeta a keyframes del video original.",
        )

    if selected_video is None:
        st.info(
            "👈 Selecciona o sube un video en el panel izquierdo para inspeccionarlo y definir tus cortes."
        )
        return

    try:
        meta: VideoMetadata = inspect_video(selected_video)
    except VideoInspectionError as exc:
        st.error(f"Error al inspeccionar el video: {exc}")
        return

    col_video, col_meta = st.columns([3, 2])
    with col_video:
        st.subheader(f"Vista previa: {meta.path.name}")
        st.video(str(meta.path))

    with col_meta:
        st.subheader("Metadatos técnicos")
        m1, m2 = st.columns(2)
        m1.metric("Duración", f"{meta.duration:.2f} s")
        m2.metric("FPS", f"{meta.fps} fps")
        m3, m4 = st.columns(2)
        m3.metric("Resolución", f"{meta.width}x{meta.height}")
        m4.metric("Audio", meta.audio_codec if meta.has_audio else "Sin audio")

    st.divider()
    st.subheader("Definición de cortes (Timestamps)")

    cuts_source = st.radio(
        "Cómo ingresar los cortes",
        options=["Tabla interactiva", "Cargar archivo .json o .csv"],
        horizontal=True,
    )

    plan: CutPlan | None = None
    validation_error: str | None = None

    if cuts_source == "Tabla interactiva":
        default_end = min(5.0, round(meta.duration, 3))
        default_rows = [
            {
                "start": "00:00:00.000",
                "end": f"00:00:{default_end:06.3f}",
                "label": "clip_1",
            }
        ]
        edited_rows = st.data_editor(
            default_rows,
            num_rows="dynamic",
            use_container_width=True,
            column_config={
                "start": st.column_config.TextColumn(
                    "Inicio (HH:MM:SS.ms o seg)", required=True
                ),
                "end": st.column_config.TextColumn(
                    "Fin (HH:MM:SS.ms o seg)", required=True
                ),
                "label": st.column_config.TextColumn("Etiqueta (opcional)"),
            },
        )
        try:
            plan = build_plan_from_rows(
                list(edited_rows), mode=mode, max_duration=meta.duration
            )
        except TimestampParseError as exc:
            validation_error = str(exc)
    else:
        cuts_file = st.file_uploader(
            "Sube un archivo de cortes (.json o .csv)",
            type=["json", "csv"],
        )
        if cuts_file is not None:
            with tempfile.TemporaryDirectory(prefix="autocut_ui_cuts_") as tmp_dir:
                tmp_cuts_path = Path(tmp_dir) / cuts_file.name
                tmp_cuts_path.write_bytes(cuts_file.getbuffer())
                try:
                    plan = load_cuts_file(
                        tmp_cuts_path,
                        mode_override=mode,
                        max_duration=meta.duration,
                    )
                except TimestampParseError as exc:
                    validation_error = str(exc)

    if validation_error:
        st.warning(f"Validación de cortes: {validation_error}")

    can_run = plan is not None and validation_error is None
    if st.button("🚀 Ejecutar AutoCut", type="primary", disabled=not can_run):
        assert plan is not None
        try:
            with st.spinner("Procesando video con FFmpeg..."):
                result: ExportResult = export_cuts(
                    metadata=meta,
                    plan=plan,
                    output_dir=output_dir,
                    fast=fast_mode,
                )
                synced_srts: list[Path] = []
                if uploaded_srt is not None:
                    with tempfile.TemporaryDirectory(prefix="autocut_ui_srt_") as s_dir:
                        tmp_srt = Path(s_dir) / uploaded_srt.name
                        tmp_srt.write_bytes(uploaded_srt.getbuffer())
                        load_srt(tmp_srt)
                        synced_srts = sync_subtitles_for_export(tmp_srt, result)

            st.success(
                f"Proceso completado. Archivos guardados en `{output_dir}/`."
            )
            for out_video in result.output_files:
                st.markdown(f"**{out_video.name}**")
                st.video(str(out_video))
                st.download_button(
                    label=f"⬇️ Descargar {out_video.name}",
                    data=out_video.read_bytes(),
                    file_name=out_video.name,
                    mime="video/mp4",
                    key=f"dl_{out_video.name}",
                )

            for out_srt in synced_srts:
                st.download_button(
                    label=f"⬇️ Descargar subtítulos {out_srt.name}",
                    data=out_srt.read_bytes(),
                    file_name=out_srt.name,
                    mime="application/x-subrip",
                    key=f"dl_{out_srt.name}",
                )
        except (ExportError, SubtitleError) as exc:
            st.error(f"Error durante la exportación: {exc}")


if __name__ == "__main__":
    render_app()
