"""
Herramientas para los experimentos controlados (C5).

Regla de la guía: cambiar una sola variable a la vez, repetir con varias semillas
y reportar media y desviación estándar. Estas funciones hacen justamente eso.
"""

import numpy as np
import pandas as pd

SEMILLAS = list(range(10))  # 10 repeticiones por defecto: semillas 0, 1, ..., 9


def repetir_con_semillas(funcion, valores, semillas=SEMILLAS, nombre_variable="valor"):
    """Ejecuta funcion(valor, semilla) para cada valor de la variable estudiada
    y cada semilla. funcion debe devolver un dict de métricas.

    Devuelve un DataFrame con una fila por corrida:
        nombre_variable | semilla | métrica_1 | métrica_2 | ...
    """
    filas = []
    for valor in valores:
        for semilla in semillas:
            metricas = funcion(valor, semilla)
            filas.append({nombre_variable: valor, "semilla": semilla, **metricas})
    return pd.DataFrame(filas)


def resumir(corridas, nombre_variable="valor", decimales=3):
    """Agrupa las corridas por la variable estudiada y calcula media y desviación.

    Devuelve dos tablas:
    - numerica: columnas <métrica>_media y <métrica>_desv (para graficar)
    - legible : una columna por métrica con el texto "media ± desv" (para el informe)
    """
    metricas = [c for c in corridas.columns if c not in (nombre_variable, "semilla")]
    grupos = corridas.groupby(nombre_variable, sort=False)[metricas]
    media = grupos.mean()
    desv = grupos.std(ddof=1)  # desviación estándar muestral

    numerica = pd.concat(
        [media.add_suffix("_media"), desv.add_suffix("_desv")], axis=1)
    legible = pd.DataFrame(index=media.index)
    for m in metricas:
        legible[m] = [f"{a:.{decimales}f} ± {b:.{decimales}f}"
                      for a, b in zip(media[m], desv[m])]
    return numerica, legible


def anadir_atipicos(X, fraccion, semilla, distancia=4.0):
    """Añade puntos atípicos lejos de los datos.

    Se generan round(fraccion * n) puntos uniformes en una caja que se extiende
    `distancia` veces el rango de los datos alrededor del centro.
    Devuelve (X_con_atipicos, mascara_atipicos).
    """
    rng = np.random.default_rng(semilla)
    n_atipicos = int(round(fraccion * len(X)))
    centro = X.mean(axis=0)
    rango = X.max(axis=0) - X.min(axis=0)
    atipicos = centro + rng.uniform(-distancia, distancia, size=(n_atipicos, X.shape[1])) * rango / 2
    mascara = np.r_[np.zeros(len(X), dtype=bool), np.ones(n_atipicos, dtype=bool)]
    return np.vstack([X, atipicos]), mascara


def guardar_tabla(legible, ruta_base):
    """Guarda la tabla en CSV (GitHub la muestra como tabla)."""
    legible.to_csv(f"{ruta_base}.csv", encoding="utf-8")
