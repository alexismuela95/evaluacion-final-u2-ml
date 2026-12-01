# Limpieza de Datos y Prediccion de Fertilidad de Suelos

<p>
  <img alt="Python 3.10+" src="https://img.shields.io/badge/python-3.10%2B-2F4A43">
  <img alt="Pipeline: Limpieza y Regresion" src="https://img.shields.io/badge/pipeline-limpieza%20%2B%20regresi%C3%B3n-5A5650">
  <img alt="Pruebas: pytest" src="https://img.shields.io/badge/pruebas-pytest-007A5A">
  <img alt="Licencia: GPL-3.0" src="https://img.shields.io/badge/licencia-GPL--3.0-5A5650">
</p>

Pipeline reproducible de limpieza de datos fisico-quimicos de suelo y modelado predictivo (regresion regularizada Ridge y Random Forest) para estimar cobertura vegetal y fertilidad a partir de nutrientes minerales y pH.

## El problema

Los registros de muestreo de suelos (`soil_data.xlsx`) presentan valores faltantes, formatos heterogeneos y duplicados. Este proyecto estandariza la ingesta hacia `processed_data_set.csv`, aplica imputacion por mediana y escalamiento sin fuga de datos, y compara modelos de regresion con metricas reproducibles (`R2`, `RMSE`, `MAE`).

## Estructura del repositorio

```text
evaluacion-final-u2-ml/
├── Soil_Fertility_Prediction.ipynb   # Analisis exploratorio y limpieza inicial
├── soil_data.xlsx                    # Datos crudos de muestreo de suelos
├── processed_data_set.csv            # Dataset limpio (408 filas brutas -> 134 muestras unicas, 15 variables)
├── src/
│   └── soil_pipeline.py              # Pipeline reproducible de limpieza y entrenamiento
├── tests/
│   └── test_soil_pipeline.py         # Pruebas unitarias sobre datos reales
└── requirements.txt
```

## Como usarlo

```bash
git clone https://github.com/alexismuela95/evaluacion-final-u2-ml.git
cd evaluacion-final-u2-ml
pip install -r requirements.txt
python -m src.soil_pipeline
```

Ejecutar pruebas unitarias:

```bash
python -m pytest -v
```

<details>
<summary>Variables fisico-quimicas incluidas en el modelo</summary>

- **Objetivo por defecto:** `Vegetation Cover`
- **Macronutrientes y quimica del suelo:** `NO3`, `NH4`, `P`, `K`, `SO4`, `B`, `Organic Matter`, `pH`
- **Micronutrientes y cationes:** `Zn`, `Cu`, `Fe`, `Ca`, `Mg`, `Na`

</details>
