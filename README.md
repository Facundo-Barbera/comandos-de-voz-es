# Comandos de voz en español

Reconocimiento de 20 comandos de voz en español (MSWC) con una CNN sobre log-mel, comparada con variantes que usan un autoencoder de reducción de ruido, evaluadas con ruido de fondo de ESC-50.

El reporte está en [report.pdf](report.pdf).

## Instalación

```
uv sync
```

## Datos

Ejecuta `notebooks/01_data_preparation.ipynb`. Descarga MSWC y ESC-50 en `data/raw/` y deja los splits y el ruido en `data/processed/`.

## Evaluación

Exactitud y F1 macro por condición de ruido de las variantes base, joint, frozen y finetune, y error de reconstrucción del modelo multitarea:

```
uv run python scripts/evaluate.py
```

Evaluar los pesos guardados sin entrenar:

```
uv run python scripts/train.py --skip-training
```

## Dictado en vivo

```
uv run python main.py --model joint
```

`--model` acepta `joint`, `frozen` o `finetune`. Si no se detecta el micrófono, revisa los dispositivos con `uv run python scripts/mic_check.py` y pasa el índice con `--device`.
