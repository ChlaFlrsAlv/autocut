# AutoCut

Automatizador de edición de video en línea de comandos basado en timestamps, impulsado por Python y FFmpeg.

## Modos de corte
- **Modo preciso (por defecto):** Recodifica los segmentos (`libx264` CRF 18 + `aac`) para lograr cortes precisos a nivel de fotograma (*frame-accurate*) sin depender de *keyframes*.
- **Modo rápido (`--fast`):** Usa copia directa de flujo (`-c copy`) para extracción instantánea sujeta a los *keyframes* del archivo original.

## Verificación y pruebas
```bash
uv run pytest
uv run ruff check .
```
