# Lab - Respuestas preguntas con XGBoost

Archivos añadidos en `scripts/` que responden cada pregunta del laboratorio.

Requisitos:

- Tener el archivo `data_vino.csv` o `data_vino-1.csv` en la raíz del workspace (donde está este README).
- Un entorno Python con las dependencias listadas en `requirements.txt`.

Instrucciones rápidas (PowerShell):

```powershell
# instalar deps en venv activo
pip install -r requirements.txt

# 1) Particionar (82% train / 18% test)
python scripts/q1_partition.py

# 2) Entrenar XGBoost
python scripts/q2_xgb_train.py

# 3) Filtrar variables por correlación (|corr| <= 0.6)
python scripts/q3_correlation_filter.py

# 4) Evaluar AUC y Accuracy en test
python scripts/q4_metrics.py
```

Salida esperada:

- `output/train.csv`, `output/test.csv` (después de pregunta 1)
- `output/xgb_model.joblib` (después de pregunta 2)
- `output/train_filtered.csv`, `output/test_filtered.csv` (después de pregunta 3)
- Impresiones de métricas en consola (pregunta 4)

Si tus nombres de columna difieren (por ejemplo `class` en lugar de `tipo`), los scripts intentan mapear columnas por nombre ignorando mayúsculas/minúsculas. Si hay problemas, dime los nombres exactos y ajusto el loader.
