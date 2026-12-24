# rul-turbofan-cmapss

Código del Trabajo Final de Máster *Mantenimiento predictivo: estimación de la vida útil restante de motores turbofán a partir de datos de sensores*, del Máster en Ciencia de Datos de la Universitat Oberta de Catalunya (UOC). Autor: Eduardo Tovar Navarro.

El trabajo estima la vida útil restante (RUL) de motores turbofán con los subconjuntos FD001 y FD003 de NASA C-MAPSS. Compara dos modelos base sencillos (la RUL media y una regla por ciclos), LightGBM y una red GRU con el mismo protocolo, que usa validación cruzada agrupada por motores y reserva el conjunto de prueba para la evaluación. Como referencia, también se prueban Ridge y Random Forest. Por último, traduce las estimaciones a una regla de mantenimiento.

## Estructura

```
rul-turbofan-cmapss/
├── environment.yml        entorno de Miniconda (tfm-pdm)
├── environment.lock.yml   versiones exactas de las librerías
├── data/                  datos de C-MAPSS (no se incluyen, ver más abajo)
├── notebooks/
│   ├── 01_exploracion.ipynb   origen de los datos y análisis exploratorio
│   ├── 02_preparacion.ipynb   limpieza, etiqueta RUL, escalado, folds y clustering
│   ├── 03_modelado.ipynb      búsqueda de hiperparámetros, entrenamiento y LightGBM cuantílico
│   ├── 04_evaluacion.ipynb    evaluación con el conjunto de prueba, asimetría del error, importancia e intervalos cuantílicos
│   ├── 05_impacto.ipynb       impacto de la mejora, regla de mantenimiento, percentil 5, tiempo de preparación y costes
│   ├── 06_analisis_complementarios.ipynb   semillas, bootstrap, límite de la RUL, tamaño de la ventana, ablación y modelos de referencia
│   └── pdm_utils.py           funciones comunes de los notebooks
├── resultados/            resultados intermedios, métricas y modelos entrenados
├── figuras/               figuras generadas por los notebooks
└── html/                  notebooks exportados a HTML
```

## Datos

Se usa NASA C-MAPSS (*Turbofan Engine Degradation Simulation*), publicado en Kaggle con licencia CC0 1.0 Universal:
<https://www.kaggle.com/datasets/behrad3d/nasa-cmaps>.

Los datos no se incluyen en el repositorio. Para ejecutar los notebooks, se descarga el archivo `nasa-cmaps.zip` y se descomprime en `data/`, de modo que quede así:

```
data/nasa-cmaps/CMaps/train_FD001.txt
data/nasa-cmaps/CMaps/test_FD001.txt
data/nasa-cmaps/CMaps/RUL_FD001.txt
...
```

Los datos se describen en Saxena, A., Goebel, K., Simon, D. y Eklund, N. (2008). Damage propagation modeling for aircraft engine run-to-failure simulation. *International Conference on Prognostics and Health Management*.

## Entorno

Los notebooks se ejecutan en CPU con Python 3.12, LightGBM y Keras (TensorFlow para CPU), en un entorno de Miniconda:

```
conda env create -f environment.yml
conda activate tfm-pdm
```

`environment.yml` solo fija la versión de Python. Las versiones exactas usadas en el trabajo están en `environment.lock.yml`, y se pueden instalar con `conda env create -f environment.lock.yml`.

## Orden de ejecución

Los notebooks se ejecutan en orden, desde la carpeta `notebooks/`. Cada uno lee los resultados del anterior desde `resultados/`.

1. `01_exploracion.ipynb`
2. `02_preparacion.ipynb`
3. `03_modelado.ipynb`
4. `04_evaluacion.ipynb`
5. `05_impacto.ipynb`
6. `06_analisis_complementarios.ipynb`

Los modelos entrenados y los resultados de `03_modelado.ipynb` ya están en `resultados/`. Por tanto, para reproducir la evaluación basta con ejecutar `02_preparacion.ipynb` y después `04_evaluacion.ipynb`, `05_impacto.ipynb` y `06_analisis_complementarios.ipynb`.

La ejecución completa tarda unas 4 horas en un portátil con un procesador Intel Core i7-12650H, sin GPU. La mayor parte corresponde a `03_modelado.ipynb` (unas 3 h 10 min) y a `06_analisis_complementarios.ipynb` (unos 35 min).

## Licencia

El código se publica con licencia MIT (ver `LICENSE`). La memoria del trabajo tiene su propia licencia (CC BY-NC-ND 3.0 ES) y no forma parte de este repositorio.
