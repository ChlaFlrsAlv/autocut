import html
import io
import tempfile
import zipfile
from pathlib import Path
from typing import Any

import streamlit as st
from google import genai
from pydantic import ValidationError

from autocut.ai_analyzer import (
    AIAnalysisError,
    ViralMomentItem,
    detect_viral_moments,
    resolve_gemini_api_key,
)
from autocut.downloader import DownloadError, download_youtube_video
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

STUDIO_CSS = """
<style>
    .block-container {
        padding-top: 1.5rem;
        padding-bottom: 2.5rem;
        max-width: 1320px;
    }
    .autocut-hero {
        background: linear-gradient(135deg, #111927 0%, #162235 60%, #0E2938 100%);
        border: 1px solid rgba(0, 212, 255, 0.22);
        border-radius: 14px;
        padding: 1.15rem 1.45rem;
        margin-bottom: 1.2rem;
        display: flex;
        justify-content: space-between;
        align-items: center;
        flex-wrap: wrap;
        gap: 0.75rem;
    }
    .autocut-hero-title {
        font-size: 1.6rem;
        font-weight: 700;
        letter-spacing: -0.02em;
        color: #F8FAFC;
        margin: 0;
    }
    .autocut-hero-sub {
        font-size: 0.9rem;
        color: #94A3B8;
        margin: 0.2rem 0 0 0;
    }
    .autocut-badge {
        background: rgba(0, 212, 255, 0.12);
        color: #38BDF8;
        border: 1px solid rgba(0, 212, 255, 0.35);
        border-radius: 999px;
        padding: 0.28rem 0.8rem;
        font-family: monospace;
        font-size: 0.78rem;
        font-weight: 600;
    }
    .spec-grid {
        display: grid;
        grid-template-columns: repeat(2, minmax(0, 1fr));
        gap: 0.7rem;
        margin-top: 0.35rem;
        margin-bottom: 0.75rem;
    }
    .spec-card {
        background: #131A26;
        border: 1px solid rgba(148, 163, 184, 0.14);
        border-radius: 10px;
        padding: 0.8rem 0.95rem;
    }
    .spec-label {
        font-size: 0.72rem;
        text-transform: uppercase;
        letter-spacing: 0.06em;
        color: #94A3B8;
        margin-bottom: 0.22rem;
    }
    .spec-value {
        font-family: monospace;
        font-size: 1.1rem;
        font-weight: 700;
        color: #F1F5F9;
    }
    .timeline-box {
        background: #131A26;
        border: 1px solid rgba(148, 163, 184, 0.16);
        border-radius: 12px;
        padding: 0.85rem 1rem;
        margin-top: 0.75rem;
    }
    .timeline-header {
        display: flex;
        justify-content: space-between;
        font-size: 0.78rem;
        color: #94A3B8;
        margin-bottom: 0.45rem;
        font-family: monospace;
    }
    .timeline-track {
        position: relative;
        height: 24px;
        width: 100%;
        background: #090D14;
        border-radius: 7px;
        overflow: hidden;
        border: 1px solid rgba(148, 163, 184, 0.2);
    }
    .timeline-seg-extract {
        position: absolute;
        top: 2px;
        bottom: 2px;
        background: linear-gradient(90deg, #00B4D8, #00E5FF);
        border-radius: 4px;
        opacity: 0.92;
    }
    .timeline-seg-remove {
        position: absolute;
        top: 2px;
        bottom: 2px;
        background: repeating-linear-gradient(
            45deg,
            rgba(244, 63, 94, 0.82),
            rgba(244, 63, 94, 0.82) 6px,
            rgba(190, 18, 60, 0.82) 6px,
            rgba(190, 18, 60, 0.82) 12px
        );
        border-radius: 4px;
    }
    .ai-hook-card {
        background: rgba(0, 212, 255, 0.06);
        border-left: 3px solid #00D4FF;
        border-radius: 6px;
        padding: 0.5rem 0.85rem;
        margin-bottom: 0.4rem;
        font-size: 0.87rem;
        color: #E2E8F0;
    }
    .reel-card-header {
        background: #131A26;
        border: 1px solid rgba(0, 212, 255, 0.22);
        border-radius: 8px;
        padding: 0.5rem 0.75rem;
        margin-bottom: 0.45rem;
        font-family: monospace;
        font-size: 0.8rem;
        color: #E2E8F0;
        display: flex;
        justify-content: space-between;
        align-items: center;
    }
</style>
"""


def build_reels_zip_bytes(video_files: list[Path]) -> bytes:
    """Empaqueta todos los Reels exportados en un archivo ZIP en memoria."""
    buffer = io.BytesIO()
    with zipfile.ZipFile(buffer, mode="w", compression=zipfile.ZIP_DEFLATED) as zf:
        for file_path in video_files:
            if file_path.is_file():
                zf.write(file_path, arcname=file_path.name)
    return buffer.getvalue()


def build_timeline_html(plan: CutPlan | None, total_duration: float) -> str:
    """Genera una representación visual proporcional de los cortes sobre el video."""
    if total_duration <= 0 or plan is None or not plan.cuts:
        return (
            '<div class="timeline-box">'
            '<div class="timeline-header"><span>LÍNEA DE TIEMPO</span>'
            "<span>Define intervalos válidos para previsualizar el corte</span></div>"
            '<div class="timeline-track"></div></div>'
        )

    cut_seconds = sum(seg.end - seg.start for seg in plan.cuts)
    if plan.mode == "extract":
        summary = f"EXTRACT · {len(plan.cuts)} Reel(s) 9:16 · Salida: {cut_seconds:.2f}s"
        css_class = "timeline-seg-extract"
        track_bg = "#090D14"
    else:
        kept_seconds = max(0.0, total_duration - cut_seconds)
        summary = f"REMOVE · -{cut_seconds:.2f}s · Salida final: {kept_seconds:.2f}s"
        css_class = "timeline-seg-remove"
        track_bg = "rgba(16, 185, 129, 0.25)"

    blocks: list[str] = []
    for idx, seg in enumerate(plan.cuts, start=1):
        left_pct = max(0.0, min(100.0, (seg.start / total_duration) * 100.0))
        width_pct = max(
            1.0,
            min(100.0 - left_pct, ((seg.end - seg.start) / total_duration) * 100.0),
        )
        safe_label = html.escape(seg.label or f"seg_{idx}")
        tooltip = f"{safe_label}: {seg.start:.2f}s - {seg.end:.2f}s"
        blocks.append(
            f'<div class="{css_class}" title="{tooltip}" '
            f'style="left:{left_pct:.2f}%;width:{width_pct:.2f}%;"></div>'
        )

    segments_html = "".join(blocks)
    return (
        f'<div class="timeline-box">'
        f'<div class="timeline-header"><span>00:00.00</span>'
        f"<span>{summary}</span><span>{total_duration:.2f}s</span></div>"
        f'<div class="timeline-track" style="background:{track_bg};">{segments_html}</div>'
        f"</div>"
    )


def moments_to_editor_rows(
    plan: CutPlan,
    moments: list[ViralMomentItem],
) -> tuple[list[dict[str, str]], list[str]]:
    """Sincroniza filas editables y justificaciones 1:1 con los cortes aprobados."""
    reason_by_label = {
        item.label.strip().replace(" ", "_"): item.reason for item in moments
    }
    rows: list[dict[str, str]] = []
    reasons: list[str] = []

    for idx, seg in enumerate(plan.cuts, start=1):
        label = seg.label or f"viral_{idx}"
        rows.append(
            {
                "start": f"{seg.start:.3f}",
                "end": f"{seg.end:.3f}",
                "label": label,
            }
        )
        reason = reason_by_label.get(label)
        if reason is None and idx - 1 < len(moments):
            reason = moments[idx - 1].reason
        if reason:
            reasons.append(f"**{label}**: {reason}")

    return rows, reasons


def run_youtube_viral_reels_pipeline(
    url: str,
    input_dir: Path,
    output_dir: Path,
    max_clips: int = 3,
    target_seconds: int = 30,
    api_key: str | None = None,
) -> tuple[VideoMetadata, CutPlan, list[ViralMomentItem], ExportResult]:
    """Ejecuta el flujo completo: YouTube -> MP4 -> IA Viral -> Reels verticales 9:16."""
    video_path, _ = download_youtube_video(url=url, output_dir=input_dir)
    meta = inspect_video(video_path)
    ai_client = genai.Client(api_key=api_key) if api_key else None
    plan, moments = detect_viral_moments(
        metadata=meta,
        max_clips=max_clips,
        target_seconds=target_seconds,
        client=ai_client,
    )
    result = export_cuts(
        metadata=meta,
        plan=plan,
        output_dir=output_dir,
        vertical=True,
        vertical_style="blur_pad",
    )
    return meta, plan, moments, result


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


def _render_parallel_reels(
    result: ExportResult,
    output_dir: Path,
    synced_srts: list[Path] | None = None,
) -> None:
    """Muestra los Reels exportados en columnas paralelas con descarga individual y ZIP."""
    st.divider()
    header_col, zip_col = st.columns([3, 1], vertical_alignment="center")
    with header_col:
        st.markdown(
            f"#### 📱 Reels verticales 9:16 generados ({len(result.output_files)})"
        )
        st.caption(f"Guardados en `{output_dir}/` · Resolución `1080×1920`")

    with zip_col:
        if len(result.output_files) > 1:
            st.download_button(
                label="📦 Descargar todos (.zip)",
                data=build_reels_zip_bytes(result.output_files),
                file_name="autocut_reels_9_16.zip",
                mime="application/zip",
                key="dl_all_reels_zip",
                width="stretch",
            )

    files = result.output_files
    cols_per_row = min(3, max(1, len(files)))
    for row_start in range(0, len(files), cols_per_row):
        row_files = files[row_start : row_start + cols_per_row]
        cols = st.columns(cols_per_row, gap="medium")
        for offset, out_video in enumerate(row_files):
            clip_idx = row_start + offset + 1
            seg_info = (
                f"{result.kept_segments[clip_idx - 1].end - result.kept_segments[clip_idx - 1].start:.1f}s"
                if clip_idx - 1 < len(result.kept_segments)
                else "9:16"
            )
            with cols[offset]:
                st.markdown(
                    f'<div class="reel-card-header">'
                    f"<span>REEL #{clip_idx}</span><span>{seg_info} · 1080×1920</span>"
                    f"</div>",
                    unsafe_allow_html=True,
                )
                st.video(str(out_video))
                st.download_button(
                    label=f"⬇️ Descargar Reel #{clip_idx}",
                    data=out_video.read_bytes(),
                    file_name=out_video.name,
                    mime="video/mp4",
                    key=f"dl_reel_{clip_idx}_{out_video.name}",
                    width="stretch",
                )

    for idx, out_srt in enumerate(synced_srts or [], start=1):
        st.download_button(
            label=f"⬇️ Descargar subtítulos {out_srt.name}",
            data=out_srt.read_bytes(),
            file_name=out_srt.name,
            mime="application/x-subrip",
            key=f"dl_srt_{idx}_{out_srt.name}",
        )


def render_app() -> None:
    """Renderiza la interfaz visual local de AutoCut."""
    st.set_page_config(
        page_title="AutoCut Studio — YouTube a Reels 9:16 con IA",
        page_icon="🎬",
        layout="wide",
    )
    st.markdown(STUDIO_CSS, unsafe_allow_html=True)

    st.markdown(
        """
        <div class="autocut-hero">
            <div>
                <p class="autocut-hero-title">🎬 AutoCut Studio</p>
                <p class="autocut-hero-sub">
                    Un solo clic de YouTube a Reels verticales 9:16 con detección de momentos virales por IA.
                </p>
            </div>
            <span class="autocut-badge">YOUTUBE MP4 · GEMINI AI · AUTO 9:16 REELS</span>
        </div>
        """,
        unsafe_allow_html=True,
    )

    input_dir = Path("data/input")
    output_dir = Path("data/output")
    input_dir.mkdir(parents=True, exist_ok=True)
    output_dir.mkdir(parents=True, exist_ok=True)

    with st.sidebar:
        st.markdown("### 📁 1. Fuente multimedia")
        source_type = st.radio(
            "Origen del archivo",
            options=[
                "URL de YouTube",
                "Carpeta local (data/input)",
                "Subir video nuevo",
            ],
        )

        st.divider()
        st.markdown("### ✨ 2. Parámetros de Reels IA")
        c_ai1, c_ai2 = st.columns(2)
        ai_max_clips = int(
            c_ai1.number_input("Clips IA", min_value=1, max_value=10, value=3)
        )
        ai_target_seconds = int(
            c_ai2.number_input("Seg/clip", min_value=5, max_value=120, value=25)
        )

        selected_video: Path | None = None
        if source_type == "URL de YouTube":
            st.divider()
            yt_url = st.text_input(
                "Enlace de YouTube",
                placeholder="https://www.youtube.com/watch?v=...",
            )
            if st.button(
                "⚡ Descargar + Virales IA + Reels",
                type="primary",
                width="stretch",
            ):
                effective_key = resolve_gemini_api_key()
                if not effective_key:
                    st.error(
                        "Falta GEMINI_API_KEY en tu archivo .env o variable de entorno."
                    )
                else:
                    try:
                        with st.spinner(
                            "Descargando YouTube, detectando virales con Gemini y creando Reels 9:16..."
                        ):
                            (
                                auto_meta,
                                auto_plan,
                                auto_moments,
                                auto_result,
                            ) = run_youtube_viral_reels_pipeline(
                                url=yt_url,
                                input_dir=input_dir,
                                output_dir=output_dir,
                                max_clips=ai_max_clips,
                                target_seconds=ai_target_seconds,
                                api_key=effective_key,
                            )
                        rows, reasons = moments_to_editor_rows(
                            auto_plan, auto_moments
                        )
                        st.session_state["yt_selected_video"] = str(auto_meta.path)
                        st.session_state[f"ai_rows_{auto_meta.path}"] = rows
                        st.session_state[f"ai_reasons_{auto_meta.path}"] = reasons
                        st.session_state[f"exported_result_{auto_meta.path}"] = (
                            auto_result
                        )
                        st.session_state[f"exported_srts_{auto_meta.path}"] = []
                    except (
                        DownloadError,
                        VideoInspectionError,
                        AIAnalysisError,
                        ExportError,
                    ) as exc:
                        st.error(f"Error en flujo automático: {exc}")

            saved_yt = st.session_state.get("yt_selected_video")
            if saved_yt and Path(saved_yt).is_file():
                selected_video = Path(saved_yt)

        elif source_type == "Subir video nuevo":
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
                st.info("No hay videos en data/input/. Pega un link de YouTube arriba.")

        st.divider()
        st.markdown("### ⚙️ 3. Opciones avanzadas")
        uploaded_srt = st.file_uploader(
            "Subtítulos .srt opcionales",
            type=["srt"],
        )
        mode: CutMode = st.selectbox(
            "Modo de corte",
            options=["extract", "remove"],
            format_func=lambda m: (
                "extract — Extraer Reels individuales (9:16)"
                if m == "extract"
                else "remove — Eliminar segmentos y ensamblar (9:16)"
            ),
        )
        fast_mode = st.checkbox(
            "Codificación rápida (ultrafast)",
            value=False,
            help="Acelera el renderizado manteniendo la salida vertical 1080×1920.",
        )

    if selected_video is None:
        st.info(
            "👈 Pega una URL de YouTube y pulsa **⚡ Descargar + Virales IA + Reels** para generar tus clips verticales automáticamente."
        )
        return

    try:
        meta: VideoMetadata = inspect_video(selected_video)
    except VideoInspectionError as exc:
        st.error(f"Error al inspeccionar el video: {exc}")
        return

    col_video, col_meta = st.columns([3, 2], gap="large")
    with col_video:
        st.markdown(f"#### Video base · `{meta.path.name}`")
        st.video(str(meta.path))
        timeline_slot = st.empty()

    with col_meta:
        st.markdown("#### Especificaciones técnicas")
        audio_label = html.escape(
            meta.audio_codec.upper() if meta.has_audio else "SIN AUDIO"
        )
        codec_label = html.escape(meta.video_codec.upper())
        st.markdown(
            f"""
            <div class="spec-grid">
                <div class="spec-card">
                    <div class="spec-label">Duración total</div>
                    <div class="spec-value">{meta.duration:.2f} s</div>
                </div>
                <div class="spec-card">
                    <div class="spec-label">Cuadros / seg</div>
                    <div class="spec-value">{meta.fps} fps</div>
                </div>
                <div class="spec-card">
                    <div class="spec-label">Resolución origen</div>
                    <div class="spec-value">{meta.width}×{meta.height}</div>
                </div>
                <div class="spec-card">
                    <div class="spec-label">Formato salida</div>
                    <div class="spec-value">1080×1920 (9:16)</div>
                </div>
            </div>
            """,
            unsafe_allow_html=True,
        )
        st.download_button(
            label="⬇️ Descargar video completo (.mp4)",
            data=meta.path.read_bytes(),
            file_name=meta.path.name,
            mime="video/mp4",
            key=f"dl_full_{meta.path.name}",
            width="stretch",
        )
        st.caption(
            f"Códecs: `{codec_label} / {audio_label}` · "
            f"Configuración IA: `{ai_max_clips} clips × ~{ai_target_seconds}s`"
        )

    existing_result = st.session_state.get(f"exported_result_{meta.path}")
    if isinstance(existing_result, ExportResult):
        _render_parallel_reels(
            result=existing_result,
            output_dir=output_dir,
            synced_srts=st.session_state.get(f"exported_srts_{meta.path}", []),
        )

    st.divider()
    st.markdown("#### ✂️ Ajuste fino de cortes (Opcional)")

    cuts_source = st.radio(
        "Fuente de intervalos",
        options=[
            "Momentos virales IA",
            "Tabla manual",
            "Archivo .json o .csv",
        ],
        horizontal=True,
    )

    plan: CutPlan | None = None
    validation_error: str | None = None

    if cuts_source == "Momentos virales IA":
        state_key = f"ai_rows_{meta.path}"
        reasons_key = f"ai_reasons_{meta.path}"

        if st.button(
            f"✨ Analizar con Gemini ({ai_max_clips} clips · ~{ai_target_seconds}s)",
            type="secondary",
        ):
            effective_key = resolve_gemini_api_key()
            if not effective_key:
                st.error("Falta GEMINI_API_KEY en tu archivo .env.")
            else:
                try:
                    with st.spinner("Analizando video con Gemini..."):
                        ai_client = genai.Client(api_key=effective_key)
                        ai_plan, ai_moments = detect_viral_moments(
                            metadata=meta,
                            max_clips=ai_max_clips,
                            target_seconds=ai_target_seconds,
                            client=ai_client,
                        )
                    rows, reasons = moments_to_editor_rows(ai_plan, ai_moments)
                    st.session_state[state_key] = rows
                    st.session_state[reasons_key] = reasons
                except AIAnalysisError as exc:
                    st.error(f"Error en análisis IA: {exc}")

        if state_key in st.session_state:
            for reason_md in st.session_state.get(reasons_key, []):
                clean_reason = html.escape(reason_md.replace("**", ""))
                st.markdown(
                    f'<div class="ai-hook-card">🎯 {clean_reason}</div>',
                    unsafe_allow_html=True,
                )
            edited_ai_rows = st.data_editor(
                st.session_state[state_key],
                num_rows="dynamic",
                width="stretch",
                key=f"editor_{state_key}",
            )
            try:
                plan = build_plan_from_rows(
                    list(edited_ai_rows), mode=mode, max_duration=meta.duration
                )
            except TimestampParseError as exc:
                validation_error = str(exc)
        else:
            st.info(
                "Usa el botón **⚡ Descargar + Virales IA + Reels** en el panel izquierdo o pulsa **✨ Analizar con Gemini** arriba."
            )

    elif cuts_source == "Tabla manual":
        default_end = min(5.0, round(meta.duration, 3))
        default_rows = [
            {
                "start": "00:00:00.000",
                "end": f"00:00:{default_end:06.3f}",
                "label": "reel_1",
            }
        ]
        edited_rows = st.data_editor(
            default_rows,
            num_rows="dynamic",
            width="stretch",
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

    timeline_slot.markdown(
        build_timeline_html(plan, total_duration=meta.duration),
        unsafe_allow_html=True,
    )

    if validation_error:
        st.warning(f"Validación de cortes: {validation_error}")

    can_run = plan is not None and validation_error is None
    export_label = (
        "🔄 Re-exportar Reels con los cambios de tabla"
        if isinstance(existing_result, ExportResult)
        else "🚀 Exportar Reels 9:16 con AutoCut"
    )
    if st.button(export_label, type="secondary", disabled=not can_run):
        if plan is None:
            return
        try:
            with st.spinner("Renderizando Reels verticales 9:16 con FFmpeg..."):
                result: ExportResult = export_cuts(
                    metadata=meta,
                    plan=plan,
                    output_dir=output_dir,
                    fast=fast_mode,
                    vertical=True,
                    vertical_style="blur_pad",
                )
                synced_srts: list[Path] = []
                if uploaded_srt is not None:
                    with tempfile.TemporaryDirectory(prefix="autocut_ui_srt_") as s_dir:
                        tmp_srt = Path(s_dir) / uploaded_srt.name
                        tmp_srt.write_bytes(uploaded_srt.getbuffer())
                        load_srt(tmp_srt)
                        synced_srts = sync_subtitles_for_export(tmp_srt, result)

            st.session_state[f"exported_result_{meta.path}"] = result
            st.session_state[f"exported_srts_{meta.path}"] = synced_srts
            st.rerun()
        except (ExportError, SubtitleError) as exc:
            st.error(f"Error durante la exportación: {exc}")


if __name__ == "__main__":
    render_app()
