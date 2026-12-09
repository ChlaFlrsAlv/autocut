# Reglas del Proyecto: AutoCut

## Stack y Entorno
- Lenguaje: Python 3.12 gestionado exclusivamente con `uv` (prohibido usar `pip` o crear `venv` manual).
- CLI y UI de terminal: `typer` + `rich`.
- Validación de datos: `pydantic` v2.
- Calidad y pruebas: formateo y linting con `uv run ruff check .`; pruebas con `uv run pytest`.

## Arquitectura Modular
- `src/autocut/video_info.py`: inspección de metadatos exclusivamente vía `ffprobe -v quiet -print_format json -show_format -show_streams`. Debe detectar duración exacta, FPS, resolución, códecs y presencia de pista de audio.
- `src/autocut/parser.py`: normalización de timestamps (`HH:MM:SS.ms` o segundos) desde CLI, JSON y CSV. Debe rechazar tiempos negativos, iguales (`inicio >= fin`), duplicados, desordenados, solapados entre sí o mayores a la duración real del video.
- `src/autocut/engine.py`: ejecución de comandos `ffmpeg` para extracción precisa, reencuadre vertical automático `9:16` (`1080x1920`) y concatenación de segmentos.
  - Modo preciso (por defecto): recodificación (`libx264 -crf 18 -preset fast`, audio `aac`) para garantizar cortes precisos a nivel de fotograma (frame-accurate) sin depender de keyframes.
  - Modo rápido (`--fast`): copia directa de flujo (`-c copy`) advirtiendo posible imprecisión por keyframes.
- `src/autocut/exporter.py`: separación entre exportación de clips individuales (`extract`) y concatenación de segmentos en un archivo continuo (`remove` / ensamblaje), manejando correctamente videos con y sin pista de audio.
- `src/autocut/subtitles.py`: lectura, validación y recálculo automático de marcas de tiempo de archivos `.srt` según los intervalos conservados (`kept_segments`) en modos `extract` y `remove`.
- `src/autocut/ui.py`: interfaz visual local en Streamlit (`autocut ui`) para previsualizar videos, editar rangos en tabla o archivo, y descargar clips y subtítulos sincronizados.
- `src/autocut/ai_analyzer.py`: detección automática de momentos virales con Gemini (`--auto-viral`) usando video proxy ligero y salida estructurada `CutPlan`.
- `src/autocut/downloader.py`: descarga de videos desde URLs de YouTube en formato `.mp4` compatible con navegador mediante `yt-dlp`.

## Reglas de Repositorio y Pruebas
- Nunca versionar archivos multimedia reales (`*.mp4`, `*.mov`, `*.mkv`, `*.avi`, `*.mp3`, `*.wav`) ni el contenido dentro de `data/input/` o `data/output/` (conservar únicamente `.gitkeep`).
- Mantener `examples/cuts.example.json` y `examples/cuts.example.csv` versionados como referencia.
- Toda prueba de video en `tests/` debe generar archivos sintéticos temporales mediante el filtro `lavfi` de FFmpeg dentro de `tests/conftest.py`.
