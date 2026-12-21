"""Funciones comunes de los notebooks: carga de C-MAPSS, etiqueta RUL,
constantes de preparación, escalado, ventanas, métricas, semillas y medición
de tiempo y memoria."""

import random
import time
from contextlib import contextmanager
from pathlib import Path

import numpy as np
import pandas as pd
import psutil

# Rutas, relativas a la raíz del repositorio
ROOT_DIR = Path(__file__).resolve().parent.parent
DATA_DIR = ROOT_DIR / "data" / "nasa-cmaps" / "CMaps"
RESULTS_DIR = ROOT_DIR / "resultados"
FIGURES_DIR = ROOT_DIR / "figuras"

SEED = 42
SUBSETS = ("FD001", "FD003")

# Columnas: motor, ciclo, 3 variables de operación y 21 sensores
SETTING_COLUMNS = [f"setting_{i}" for i in range(1, 4)]
SENSOR_COLUMNS = [f"s{i}" for i in range(1, 22)]
COLUMN_NAMES = ["unit", "cycle"] + SETTING_COLUMNS + SENSOR_COLUMNS

# Preparación: límite de la RUL, folds y variables seleccionadas
MAX_RUL = 125
N_FOLDS = 5
WINDOW = 30
DROPPED_COLUMNS = SETTING_COLUMNS + ["s1", "s5", "s6", "s10", "s16", "s18", "s19"]
SELECTED_SENSORS = [s for s in SENSOR_COLUMNS if s not in DROPPED_COLUMNS]
FEATURE_COLUMNS = ["cycle"] + SELECTED_SENSORS


def load_subset(subset):
    """Carga un subconjunto (por ejemplo, "FD001").

    Devuelve (train, test, rul_test). rul_test es la RUL real en el último
    ciclo de cada motor del conjunto de prueba, indexada por motor.
    """
    if subset not in SUBSETS:
        raise ValueError(f"Subconjunto no previsto: {subset}. Se usan {SUBSETS}.")

    def read(name):
        # Archivos separados por espacios y sin cabecera
        return pd.read_csv(DATA_DIR / f"{name}_{subset}.txt", sep=r"\s+", header=None)

    train = read("train")
    test = read("test")
    train.columns = COLUMN_NAMES
    test.columns = COLUMN_NAMES

    rul_test = read("RUL").iloc[:, 0]
    rul_test.index = np.arange(1, len(rul_test) + 1)  # la fila i es el motor i
    rul_test.index.name = "unit"
    rul_test.name = "rul"
    return train, test, rul_test


def add_rul(df, max_rul=None):
    """Añade la columna "rul" (ciclos hasta el último ciclo del motor).

    Con max_rul, la RUL se limita a ese valor (RUL lineal por tramos).
    """
    df = df.copy()
    last_cycle = df.groupby("unit")["cycle"].transform("max")
    df["rul"] = last_cycle - df["cycle"]
    if max_rul is not None:
        df["rul"] = df["rul"].clip(upper=max_rul)
    return df


def minmax_scale(train, *others, columns=FEATURE_COLUMNS):
    """Escala columns a [0, 1] con min-max.

    El mínimo y el máximo se calculan solo con train, y la misma
    transformación se aplica a others (validación o prueba). Devuelve
    (scaler, train escalado, *others escalados).
    """
    from sklearn.preprocessing import MinMaxScaler

    scaler = MinMaxScaler().fit(train[columns])
    scaled = []
    for df in (train, *others):
        df = df.copy()
        df[columns] = scaler.transform(df[columns])
        scaled.append(df)
    return (scaler, *scaled)


def make_windows(df, window=WINDOW, columns=FEATURE_COLUMNS, last_only=False):
    """Ventanas de window ciclos consecutivos por motor. Devuelve (X, meta).

    X tiene forma (ventanas, window, variables). meta indica el motor, el
    ciclo final de cada ventana y, si df los tiene, la RUL y el fold.
    """
    windows = []
    rows = []
    for unit, engine in df.groupby("unit"):
        engine = engine.sort_values("cycle")
        values = engine[columns].to_numpy()
        n_cycles = len(engine)
        if n_cycles < window:
            raise ValueError(f"El motor {unit} tiene menos de {window} ciclos.")

        # Ciclo final de cada ventana (los ciclos van de 1 a n_cycles)
        if last_only:
            end_cycles = [n_cycles]
        else:
            end_cycles = range(window, n_cycles + 1)

        for end in end_cycles:
            windows.append(values[end - window : end])
            row = {"unit": unit, "end_cycle": end}
            if "rul" in engine.columns:
                row["rul"] = engine["rul"].iloc[end - 1]
            if "fold" in engine.columns:
                row["fold"] = engine["fold"].iloc[end - 1]
            rows.append(row)
    return np.array(windows), pd.DataFrame(rows)


def window_features(X, columns=FEATURE_COLUMNS):
    """Resume cada ventana con la media, la desviación típica, la pendiente y
    el último valor de cada sensor, más el ciclo actual."""
    t = np.arange(X.shape[1])  # posición de cada ciclo dentro de la ventana
    t_centered = t - t.mean()
    features = {}
    for j, col in enumerate(columns):
        x = X[:, :, j]  # una fila por ventana y una columna por ciclo
        if col == "cycle":
            features["cycle"] = x[:, -1]
            continue
        x_mean = x.mean(axis=1)
        x_centered = x - x_mean.reshape(-1, 1)
        features[f"{col}_mean"] = x_mean
        features[f"{col}_std"] = x.std(axis=1)
        # Pendiente de mínimos cuadrados: suma((t - media_t)(x - media_x)) / suma((t - media_t)^2)
        features[f"{col}_slope"] = (x_centered * t_centered).sum(axis=1) / (t_centered**2).sum()
        features[f"{col}_last"] = x[:, -1]
    return pd.DataFrame(features)


def rul_metrics(y_true, y_pred):
    """RMSE, MAE, sesgo, puntuación de PHM08 y N (estimaciones mayores que la
    RUL real, que no anticipan el fallo)."""
    d = np.asarray(y_pred) - np.asarray(y_true)  # error de cada estimación
    phm08 = np.where(d < 0, np.exp(-d / 13) - 1, np.exp(d / 10) - 1).sum()
    return {
        "rmse": np.sqrt(np.mean(d**2)),
        "mae": np.mean(np.abs(d)),
        "bias": np.mean(d),
        "phm08": phm08,
        "n_late": int((d > 0).sum()),
    }


def set_seeds(seed=SEED, use_keras=False):
    """Fija las semillas de Python y NumPy y, con use_keras, las de Keras.

    LightGBM recibe su semilla como parámetro (random_state).
    """
    random.seed(seed)
    np.random.seed(seed)
    if use_keras:
        import keras
        import tensorflow as tf

        keras.utils.set_random_seed(seed)
        tf.config.experimental.enable_op_determinism()


@contextmanager
def measure():
    """Mide el tiempo (s) y el aumento de memoria residente (MB) de un bloque.

    Uso: with measure() as cost: ...; después, cost["time_s"] y cost["memory_mb"].
    """
    process = psutil.Process()
    cost = {}
    memory_before = process.memory_info().rss
    start = time.perf_counter()
    try:
        yield cost
    finally:
        cost["time_s"] = time.perf_counter() - start
        cost["memory_mb"] = (process.memory_info().rss - memory_before) / 1e6
