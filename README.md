# AutoCut

[![CI](https://github.com/ChlaFlrs/autocut/actions/workflows/ci.yml/badge.svg)](https://github.com/ChlaFlrs/autocut/actions/workflows/ci.yml)

Automatizador modular de edición de video y sincronización de subtítulos `.srt` basado en timestamps, impulsado por Python 3.12, FFmpeg, Typer y Streamlit.

## Arquitectura

- `src/autocut/video_info.py`: inspección de metadatos técnicos mediante `ffprobe`.
- `src/autocut/parser.py`: validación estricta de timestamps (`HH:MM:SS.ms`, `MM:SS` o segundos) desde CLI, JSON y CSV.
- `src/autocut/engine.py`: motor de corte FFmpeg en modo preciso (`libx264` CRF 18 + `aac`) y modo rápido (`--fast` / `-c copy`).
- `src/autocut/exporter.py`: extracción de clips individuales (`extract`) y ensamblaje continuo (`remove`).
- `src/autocut/subtitles.py`: recálculo automático de marcas de tiempo de archivos `.srt` sincronizados con los cortes.
- `src/autocut/cli.py`: interfaz de terminal con `Typer` y `Rich`.
- `src/autocut/ui.py`: interfaz visual local en `Streamlit`.
- `src/autocut/ai_analyzer.py`: detección automática de momentos virales con Gemini (`--auto-viral`) mediante video proxy ligero.

## Uso rápido

```bash
# Inspeccionar metadatos de un video
uv run autocut info data/input/demo.mp4

# Extraer clips desde plantilla JSON y sincronizar subtítulos
uv run autocut cut data/input/demo.mp4 --file examples/cuts.example.json --srt subtitulos.srt

# Eliminar segmentos específicos y ensamblar video continuo
uv run autocut cut data/input/demo.mp4 --cut 00:00:05-00:00:10 --mode remove

# Abrir la interfaz visual local en el navegador
uv run autocut ui
```

## Verificación y pruebas

```bash
uv run ruff check .
uv run pytest -v
```
