"""
Utilidades de datos para el proyecto K-Means.

- generar_datos(): conjuntos sintéticos o de juguete (make_* y load_* de scikit-learn,
  permitido por la guía solo para cargar o generar datos).
- estandarizar() y pca_2d(): preprocesamiento escrito con NumPy, sin scikit-learn.
- cargar_clientes() y matriz_clientes(): conjunto real de clientes (RFM) incluido en datos/.
"""

from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.datasets import load_iris, make_blobs, make_circles, make_moons

RAIZ = Path(__file__).resolve().parents[1]
RUTA_CLIENTES = RAIZ / "datos" / "clientes_rfm.csv"

CONJUNTOS = ("blobs", "lunas", "anillos", "iris")


def centros_blobs(centros=4, radio=6.0):
    """Centros de los blobs repartidos en un círculo de radio `radio`.

    Así los grupos siempre quedan bien separados (con desviación 1) y los
    experimentos miden el efecto de la variable estudiada, no un solapamiento
    casual entre grupos generados al azar.
    """
    angulos = 2 * np.pi * np.arange(centros) / centros
    return radio * np.column_stack([np.cos(angulos), np.sin(angulos)])


def generar_datos(nombre, n_muestras=300, semilla=0, ruido=None, centros=4):
    """Devuelve (X, y) para el conjunto pedido. y son las etiquetas reales,
    que K-Means no usa para entrenar: solo sirven para evaluar con ARI.

    nombre  : "blobs" (grupos esféricos), "lunas", "anillos" o "iris".
    ruido   : desviación del ruido; si es None se usa un valor razonable.
    centros : número de grupos (solo para "blobs").
    """
    if nombre == "blobs":
        X, y = make_blobs(n_samples=n_muestras, centers=centros_blobs(centros),
                          cluster_std=1.0 if ruido is None else ruido,
                          random_state=semilla)
    elif nombre == "lunas":
        X, y = make_moons(n_samples=n_muestras,
                          noise=0.06 if ruido is None else ruido,
                          random_state=semilla)
    elif nombre == "anillos":
        X, y = make_circles(n_samples=n_muestras, factor=0.45,
                            noise=0.05 if ruido is None else ruido,
                            random_state=semilla)
    elif nombre == "iris":
        datos = load_iris()
        X, y = datos.data, datos.target  # siempre 150 flores, 4 variables
    else:
        raise ValueError(f"Conjunto desconocido: {nombre}. Opciones: {CONJUNTOS}")
    return X.astype(float), y


def estandarizar(X):
    """Escala cada columna a media 0 y desviación 1: z = (x - media) / desv.
    Las columnas constantes se dejan en 0 para no dividir entre cero."""
    X = np.asarray(X, dtype=float)
    media = X.mean(axis=0)
    desv = X.std(axis=0)
    desv[desv == 0] = 1.0
    return (X - media) / desv


def pca_2d(X):
    """Proyecta X a 2 dimensiones con PCA (análisis de componentes principales).

    1. Se centran los datos (se resta la media de cada columna).
    2. La descomposición SVD, Xc = U S V^T, da en las filas de V^T las
       direcciones de máxima varianza (componentes principales).
    3. Se proyecta sobre las 2 primeras: Z = Xc @ V^T[:2].T

    Devuelve (Z, varianza_explicada) donde varianza_explicada es la fracción
    de varianza que conserva cada una de las 2 componentes.
    """
    X = np.asarray(X, dtype=float)
    Xc = X - X.mean(axis=0)
    _, S, Vt = np.linalg.svd(Xc, full_matrices=False)
    Z = Xc @ Vt[:2].T
    varianza = S ** 2
    return Z, varianza[:2] / varianza.sum()


def cargar_clientes(ruta=RUTA_CLIENTES):
    """Lee el CSV de clientes RFM (origen y columnas: sección «Datos» del README)."""
    return pd.read_csv(ruta)


def matriz_clientes(df):
    """Prepara las variables RFM para K-Means.

    Frecuencia y Monto tienen colas muy largas (pocos clientes compran muchísimo),
    por eso se aplica log(1 + x) y luego se estandariza todo.
    """
    rfm = df[["recencia", "frecuencia", "monto"]].to_numpy(dtype=float)
    rfm[:, 1:] = np.log1p(rfm[:, 1:])
    return estandarizar(rfm)
