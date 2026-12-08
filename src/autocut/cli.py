import subprocess
import sys
from pathlib import Path
from typing import Annotated, cast

import typer
from rich.console import Console
from rich.panel import Panel
from rich.table import Table

from autocut.ai_analyzer import (
    AIAnalysisError,
    ViralMomentItem,
    detect_viral_moments,
)
from autocut.exporter import ExportError, export_cuts
from autocut.parser import (
    CutMode,
    TimestampParseError,
    load_cuts_file,
    parse_cli_cuts,
)
from autocut.subtitles import SubtitleError, load_srt, sync_subtitles_for_export
from autocut.video_info import VideoInspectionError, inspect_video

app = typer.Typer(
    name="autocut",
    help="AutoCut: automatizador de edición de video basado en timestamps.",
    no_args_is_help=True,
)
console = Console()


@app.command("info")
def video_info_cmd(
    video: Annotated[
        Path,
        typer.Argument(help="Ruta al archivo de video a inspeccionar."),
    ],
) -> None:
    """Muestra los metadatos técnicos de un video mediante ffprobe."""
    try:
        meta = inspect_video(video)
    except VideoInspectionError as exc:
        console.print(f"[bold red]Error:[/bold red] {exc}")
        raise typer.Exit(code=1) from exc

    table = Table(title=f"Metadatos: {meta.path.name}", show_header=True)
    table.add_column("Propiedad", style="cyan", no_wrap=True)
    table.add_column("Valor", style="white")

    audio_desc = (
        f"Sí ({meta.audio_codec})" if meta.has_audio else "No (sin pista de audio)"
    )
    table.add_row("Duración", f"{meta.duration:.3f} s")
    table.add_row("FPS", f"{meta.fps} fps")
    table.add_row("Resolución", f"{meta.width}x{meta.height}")
    table.add_row("Códec de video", meta.video_codec)
    table.add_row("Audio", audio_desc)

    console.print(table)


@app.command("cut")
def cut_video_cmd(
    video: Annotated[
        Path,
        typer.Argument(help="Ruta al video de entrada."),
    ],
    cuts: Annotated[
        list[str] | None,
        typer.Option(
            "--cut",
            "-c",
            help="Rango 'INICIO-FIN' o 'INICIO-FIN=ETIQUETA'. Puede repetirse.",
        ),
    ] = None,
    file: Annotated[
        Path | None,
        typer.Option(
            "--file",
            "-f",
            help="Archivo .json o .csv con los cortes programados.",
        ),
    ] = None,
    auto_viral: Annotated[
        bool,
        typer.Option(
            "--auto-viral",
            help="Detecta automáticamente los mejores momentos virales usando Gemini.",
        ),
    ] = False,
    max_clips: Annotated[
        int,
        typer.Option(
            "--max-clips",
            min=1,
            max=10,
            help="Número máximo de clips virales a detectar con --auto-viral.",
        ),
    ] = 3,
    target_seconds: Annotated[
        int,
        typer.Option(
            "--target-seconds",
            min=5,
            max=180,
            help="Duración objetivo en segundos por clip con --auto-viral.",
        ),
    ] = 30,
    mode: Annotated[
        str | None,
        typer.Option(
            "--mode",
            "-m",
            help="Modo de exportación: 'extract' (clips) o 'remove' (ensamblaje).",
        ),
    ] = None,
    srt: Annotated[
        Path | None,
        typer.Option(
            "--srt",
            "-s",
            help="Archivo de subtítulos .srt opcional para sincronizar con los cortes.",
        ),
    ] = None,
    output_dir: Annotated[
        Path,
        typer.Option(
            "--output",
            "-o",
            help="Directorio de salida para los archivos exportados.",
        ),
    ] = Path("data/output"),
    fast: Annotated[
        bool,
        typer.Option(
            "--fast",
            help="Copia directa (-c copy) ultra rápida, sujeta a keyframes.",
        ),
    ] = False,
) -> None:
    """Recorta o elimina segmentos de un video según timestamps validados o IA."""
    sources_count = sum([bool(cuts), bool(file), auto_viral])
    if sources_count != 1:
        console.print(
            "[bold red]Error:[/bold red] Indica exactamente una fuente de cortes: "
            "[cyan]--cut[/cyan], [cyan]--file[/cyan] o [cyan]--auto-viral[/cyan]."
        )
        raise typer.Exit(code=1)

    parsed_mode: CutMode | None = None
    if mode is not None:
        normalized_mode = mode.strip().lower()
        if normalized_mode not in ("extract", "remove"):
            console.print(
                f"[bold red]Error:[/bold red] Modo inválido '{mode}'. "
                "Usa 'extract' o 'remove'."
            )
            raise typer.Exit(code=1)
        parsed_mode = cast(CutMode, normalized_mode)

    viral_moments: list[ViralMomentItem] = []
    try:
        meta = inspect_video(video)
        if srt is not None:
            load_srt(srt)
        if auto_viral:
            with console.status(
                "[bold magenta]Analizando momentos virales con Gemini...[/bold magenta]"
            ):
                plan, viral_moments = detect_viral_moments(
                    metadata=meta,
                    max_clips=max_clips,
                    target_seconds=target_seconds,
                )
            if parsed_mode is not None:
                plan.mode = parsed_mode
        elif file is not None:
            plan = load_cuts_file(
                file,
                mode_override=parsed_mode,
                max_duration=meta.duration,
            )
        else:
            plan = parse_cli_cuts(
                cuts or [],
                mode=parsed_mode or "extract",
                max_duration=meta.duration,
            )
    except (
        VideoInspectionError,
        TimestampParseError,
        SubtitleError,
        AIAnalysisError,
    ) as exc:
        console.print(f"[bold red]Error de validación:[/bold red] {exc}")
        raise typer.Exit(code=1) from exc

    if viral_moments:
        ai_table = Table(
            title="Ganchos virales detectados por IA", show_header=True
        )
        ai_table.add_column("Etiqueta", style="magenta")
        ai_table.add_column("Justificación", style="white")
        for item in viral_moments:
            ai_table.add_row(item.label, item.reason)
        console.print(ai_table)

    if fast:
        console.print(
            "[yellow]Aviso:[/yellow] Modo rápido (--fast) activo; "
            "los puntos de corte se ajustarán a los keyframes más cercanos."
        )

    summary = Table(title=f"Plan de corte ({plan.mode})", show_header=True)
    summary.add_column("#", style="dim", justify="right")
    summary.add_column("Inicio (s)", style="green")
    summary.add_column("Fin (s)", style="green")
    summary.add_column("Etiqueta", style="cyan")

    for idx, seg in enumerate(plan.cuts, start=1):
        summary.add_row(
            str(idx),
            f"{seg.start:.3f}",
            f"{seg.end:.3f}",
            seg.label or "-",
        )
    console.print(summary)

    try:
        with console.status("[bold cyan]Procesando video con FFmpeg...[/bold cyan]"):
            result = export_cuts(
                metadata=meta,
                plan=plan,
                output_dir=output_dir,
                fast=fast,
            )
            synced_srts = (
                sync_subtitles_for_export(srt, result) if srt is not None else []
            )
    except (ExportError, SubtitleError) as exc:
        console.print(f"[bold red]Error de exportación:[/bold red] {exc}")
        raise typer.Exit(code=1) from exc

    exported_items = [*result.output_files, *synced_srts]
    files_list = "\n".join(f"• {path}" for path in exported_items)
    console.print(
        Panel(
            f"[bold green]Exportación completada[/bold green]\n{files_list}",
            title="AutoCut",
            border_style="green",
        )
    )


@app.command("ui")
def launch_ui_cmd(
    port: Annotated[
        int,
        typer.Option(
            "--port",
            "-p",
            help="Puerto local para el servidor web de Streamlit.",
        ),
    ] = 8501,
) -> None:
    """Inicia la interfaz visual local de AutoCut en el navegador."""
    ui_script = Path(__file__).with_name("ui.py")
    console.print(
        f"[bold cyan]Iniciando interfaz visual de AutoCut en http://localhost:{port}[/bold cyan]"
    )
    cmd = [
        sys.executable,
        "-m",
        "streamlit",
        "run",
        str(ui_script),
        "--server.port",
        str(port),
    ]
    raise typer.Exit(code=subprocess.call(cmd))


if __name__ == "__main__":
    app()
