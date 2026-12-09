import html
import tempfile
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
        padding-top: 1.6rem;
        padding-bottom: 2.5rem;
        max-width: 1280px;
    }
    .autocut-hero {
        background: linear-gradient(135deg, #111927 0%, #162235 60%, #0E2938 100%);
        border: 1px solid rgba(0, 212, 255, 0.22);
        border-radius: 14px;
        padding: 1.2rem 1.5rem;
        margin-bottom: 1.25rem;
        display: flex;
        justify-content: space-between;
        align-items: center;
        flex-wrap: wrap;
        gap: 0.75rem;
    }
    .autocut-hero-title {
        font-size: 1.65rem;
        font-weight: 700;
        letter-spacing: -0.02em;
        color: #F8FAFC;
        margin: 0;
    }
    .autocut-hero-sub {
        font-size: 0.92rem;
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
        gap: 0.75rem;
        margin-top: 0.4rem;
        margin-bottom: 0.75rem;
    }
    .spec-card {
        background: #131A26;
        border: 1px solid rgba(148, 163, 184, 0.14);
        border-radius: 10px;
        padding: 0.85rem 1rem;
    }
    .spec-label {
        font-size: 0.74rem;
        text-transform: uppercase;
        letter-spacing: 0.06em;
        color: #94A3B8;
        margin-bottom: 0.25rem;
    }
    .spec-value {
        font-family: monospace;
        font-size: 1.15rem;
        font-weight: 700;
        color: #F1F5F9;
    }
    .timeline-box {
        background: #131A26;
        border: 1px solid rgba(148, 163, 184, 0.16);
        border-radius: 12px;
        padding: 0.9rem 1rem;
        margin-top: 0.75rem;
    }
    .timeline-header {
        display: flex;
        justify-content: space-between;
        font-size: 0.8rem;
        color: #94A3B8;
        margin-bottom: 0.5rem;
        font-family: monospace;
    }
    .timeline-track {
        position: relative;
        height: 26px;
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
        padding: 0.55rem 0.85rem;
        margin-bottom: 0.45rem;
        font-size: 0.88rem;
        color: #E2E8F0;
    }
</style>
"""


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


def _render_exported_outputs(
    result: ExportResult,
    output_dir: Path,
    synced_srts: list[Path] | None = None,
    key_prefix: str = "dl",
) -> None:
    """Muestra la vista previa y botones de descarga de los Reels verticales generados."""
    st.success(
        f"Reels verticales 9:16 listos. Guardados en `{output_dir}/`."
    )
    for idx, out_video in enumerate(result.output_files, start=1):
        st.markdown(f"**{out_video.name}** (`1080×1920` · `9:16`)")
        st.video(str(out_video))
        st.download_button(
            label=f"⬇️ Descargar Reel {out_video.name}",
            data=out_video.read_bytes(),
            file_name=out_video.name,
            mime="video/mp4",
            key=f"{key_prefix}_vid_{idx}_{out_video.name}",
        )

    for idx, out_srt in enumerate(synced_srts or [], start=1):
        st.download_button(
            label=f"⬇️ Descargar subtítulos {out_srt.name}",
            data=out_srt.read_bytes(),
            file_name=out_srt.name,
            mime="application/x-subrip",
            key=f"{key_prefix}_srt_{idx}_{out_srt.name}",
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
                    Ingesta desde YouTube, detección de momentos virales con Gemini y exportación automática en 9:16.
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

        selected_video: Path | None = None
        if source_type == "URL de YouTube":
            yt_url = st.text_input(
                "Enlace de YouTube",
                placeholder="https://www.youtube.com/watch?v=...",
            )
            c_yt1, c_yt2 = st.columns(2)
            yt_max_clips = c_yt1.number_input(
                "Clips IA", min_value=1, max_value=10, value=3, key="yt_clips"
            )
            yt_target_sec = c_yt2.number_input(
                "Seg/clip", min_value=5, max_value=120, value=30, key="yt_sec"
            )

            if st.button("📥 Solo descargar MP4", width="stretch"):
                try:
                    with st.spinner("Descargando MP4 desde YouTube..."):
                        dl_path, _ = download_youtube_video(
                            url=yt_url, output_dir=input_dir
                        )
                    st.session_state["yt_selected_video"] = str(dl_path)
                    st.success("MP4 descargado y listo.")
                except DownloadError as exc:
                    st.error(str(exc))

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
                            "Descargando YouTube, analizando con Gemini y exportando Reels 9:16..."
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
                                max_clips=int(yt_max_clips),
                                target_seconds=int(yt_target_sec),
                                api_key=effective_key,
                            )
                        rows, reasons = moments_to_editor_rows(
                            auto_plan, auto_moments
                        )
                        st.session_state["yt_selected_video"] = str(auto_meta.path)
                        st.session_state["preferred_cuts_source"] = (
                            "Detectar momentos virales con IA"
                        )
                        st.session_state[f"ai_rows_{auto_meta.path}"] = rows
                        st.session_state[f"ai_reasons_{auto_meta.path}"] = reasons
                        st.session_state[f"auto_result_{auto_meta.path}"] = (
                            auto_result
                        )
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
                st.info("No hay videos en data/input/. Sube uno o pega un link de YouTube.")

        st.divider()
        st.markdown("### 💬 2. Subtítulos (.srt)")
        uploaded_srt = st.file_uploader(
            "Archivo .srt opcional",
            type=["srt"],
        )

        st.divider()
        st.markdown("### ⚙️ 3. Motor de exportación")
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
            "👈 Pega una URL de YouTube para generar Reels automáticamente, o elige un video local en el panel izquierdo."
        )
        return

    try:
        meta: VideoMetadata = inspect_video(selected_video)
    except VideoInspectionError as exc:
        st.error(f"Error al inspeccionar el video: {exc}")
        return

    col_video, col_meta = st.columns([3, 2], gap="large")
    with col_video:
        st.markdown(f"#### Vista previa · `{meta.path.name}`")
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
                    <div class="spec-label">Salida Reels</div>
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
            f"Códecs origen: `{codec_label} / {audio_label}` · "
            f"Subtítulos SRT: `{'Activo' if uploaded_srt else 'No adjunto'}`"
        )

    st.divider()
    st.markdown("#### ✂️ Definición de cortes (IA Viral, Manual o Archivo)")

    source_options = [
        "Detectar momentos virales con IA",
        "Tabla interactiva",
        "Cargar archivo .json o .csv",
    ]
    default_source = st.session_state.get(
        "preferred_cuts_source", "Detectar momentos virales con IA"
    )
    default_idx = (
        source_options.index(default_source) if default_source in source_options else 0
    )

    cuts_source = st.radio(
        "Método de selección",
        options=source_options,
        index=default_idx,
        horizontal=True,
    )

    plan: CutPlan | None = None
    validation_error: str | None = None

    if cuts_source == "Detectar momentos virales con IA":
        c_ai1, c_ai2, c_ai3 = st.columns([1, 1, 2])
        max_clips = c_ai1.number_input(
            "Máximo de clips", min_value=1, max_value=10, value=3
        )
        target_seconds = c_ai2.number_input(
            "Duración objetivo (s)", min_value=5, max_value=120, value=30
        )
        env_key = resolve_gemini_api_key() or ""
        custom_key = c_ai3.text_input(
            "GEMINI_API_KEY (opcional si ya está en .env)",
            type="password",
            placeholder="Usa GEMINI_API_KEY de .env si se deja vacío",
        )

        state_key = f"ai_rows_{meta.path}"
        reasons_key = f"ai_reasons_{meta.path}"

        if st.button("✨ Detectar momentos virales con Gemini", type="secondary"):
            effective_key = custom_key.strip() or env_key
            if not effective_key:
                st.error(
                    "Ingresa tu GEMINI_API_KEY o agrégala en tu archivo .env."
                )
            else:
                try:
                    with st.spinner("Generando proxy ligero y analizando con Gemini..."):
                        ai_client = genai.Client(api_key=effective_key)
                        ai_plan, ai_moments = detect_viral_moments(
                            metadata=meta,
                            max_clips=int(max_clips),
                            target_seconds=int(target_seconds),
                            client=ai_client,
                        )
                    rows, reasons = moments_to_editor_rows(ai_plan, ai_moments)
                    st.session_state[state_key] = rows
                    st.session_state[reasons_key] = reasons
                    st.session_state.pop(f"auto_result_{meta.path}", None)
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
                "Pulsa **Detectar momentos virales con Gemini** para generar los rangos automáticamente."
            )

    elif cuts_source == "Tabla interactiva":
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
    if st.button(
        "🚀 Exportar Reels 9:16 con AutoCut", type="primary", disabled=not can_run
    ):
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
                )
                synced_srts: list[Path] = []
                if uploaded_srt is not None:
                    with tempfile.TemporaryDirectory(prefix="autocut_ui_srt_") as s_dir:
                        tmp_srt = Path(s_dir) / uploaded_srt.name
                        tmp_srt.write_bytes(uploaded_srt.getbuffer())
                        load_srt(tmp_srt)
                        synced_srts = sync_subtitles_for_export(tmp_srt, result)

            st.session_state.pop(f"auto_result_{meta.path}", None)
            _render_exported_outputs(
                result=result,
                output_dir=output_dir,
                synced_srts=synced_srts,
                key_prefix="manual_dl",
            )
        except (ExportError, SubtitleError) as exc:
            st.error(f"Error durante la exportación: {exc}")

    auto_saved_result = st.session_state.get(f"auto_result_{meta.path}")
    if isinstance(auto_saved_result, ExportResult):
        _render_exported_outputs(
            result=auto_saved_result,
            output_dir=output_dir,
            key_prefix="auto_dl",
        )


if __name__ == "__main__":
    render_app()
