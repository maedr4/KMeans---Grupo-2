"""
Elección del número de grupos k (fundamento teórico, C2).

K-Means necesita k antes de empezar. Dos métodos clásicos para elegirlo:

1. Método del codo: entrenar con k = 2, 3, ... y graficar la inercia J.
   J siempre baja al aumentar k (con k = n vale 0), así que no se elige el k
   de menor J, sino el punto donde J deja de bajar mucho (el "codo").

2. Coeficiente de silueta (Rousseeuw, 1987). Para cada punto i:
       a(i) = distancia media de i a los demás puntos de SU grupo
       b(i) = menor distancia media de i a los puntos de OTRO grupo
       s(i) = (b(i) - a(i)) / max(a(i), b(i))          entre -1 y 1
   s(i) cerca de 1: el punto está bien dentro de su grupo.
   s(i) cerca de 0: está en la frontera entre dos grupos.
   s(i) negativo  : estaría mejor en otro grupo.
   La silueta del agrupamiento es la media de s(i). Se elige el k con mayor silueta.
   Si un grupo tiene un solo punto, s(i) = 0 por convención.

Aquí la silueta está escrita desde cero con NumPy; en los notebooks se usa
sklearn.metrics.silhouette_score, y las pruebas comprueban que dan lo mismo.
"""

import numpy as np

from src.modelo_propio import KMeansPropio


def silueta_por_punto(X, etiquetas):
    """Devuelve s(i) para cada punto (arreglo de tamaño n)."""
    X = np.asarray(X, dtype=float)
    etiquetas = np.asarray(etiquetas)
    grupos = np.unique(etiquetas)
    if len(grupos) < 2:
        raise ValueError("La silueta necesita al menos 2 grupos.")

    # Distancias euclidianas entre todos los pares de puntos: matriz (n, n).
    diferencias = X[:, None, :] - X[None, :, :]
    distancias = np.sqrt(np.sum(diferencias ** 2, axis=2))

    n = len(X)
    a = np.zeros(n)
    b = np.full(n, np.inf)
    tamanos = {g: np.sum(etiquetas == g) for g in grupos}
    for g in grupos:
        en_g = etiquetas == g
        suma_a_g = distancias[:, en_g].sum(axis=1)  # suma de distancias de cada punto al grupo g
        # Para los puntos de g: media sin contarse a sí mismos (distancia 0, por eso n_g - 1).
        if tamanos[g] > 1:
            a[en_g] = suma_a_g[en_g] / (tamanos[g] - 1)
        # Para los puntos de otros grupos: media de distancias al grupo g.
        b[~en_g] = np.minimum(b[~en_g], suma_a_g[~en_g] / tamanos[g])

    s = (b - a) / np.maximum(a, b)
    solos = np.array([tamanos[g] == 1 for g in etiquetas])
    s[solos] = 0.0  # convención para grupos de un solo punto
    return s


def silueta(X, etiquetas):
    """Silueta media del agrupamiento (número entre -1 y 1)."""
    return float(np.mean(silueta_por_punto(X, etiquetas)))


def curva_codo(X, valores_k, random_state=0):
    """Inercia final de KMeansPropio para cada k. Devuelve una lista."""
    return [KMeansPropio(n_clusters=k, random_state=random_state).fit(X).inertia_
            for k in valores_k]


def mejor_k_por_silueta(X, valores_k, random_state=0):
    """Entrena con cada k y devuelve (mejor_k, lista_de_siluetas)."""
    siluetas = [silueta(X, KMeansPropio(n_clusters=k, random_state=random_state).fit_predict(X))
                for k in valores_k]
    mejor = list(valores_k)[int(np.argmax(siluetas))]
    return mejor, siluetas
