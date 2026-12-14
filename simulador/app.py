"""
Simulador paso a paso de KMeansPropio (C6).

Ejecutar desde la raíz del repositorio:
    streamlit run simulador/app.py

Cómo funciona:
1. Con los controles de la barra lateral se generan los datos y se entrena el modelo.
2. El modelo guarda en historial_ los centroides y etiquetas de cada iteración.
3. Los botones solo cambian qué iteración del historial se dibuja
   (st.session_state["paso"]), así que avanzar y retroceder es instantáneo.
"""

import sys
from pathlib import Path

import matplotlib.pyplot as plt
from matplotlib.ticker import MaxNLocator
import numpy as np
import streamlit as st

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))  # para importar src/

from src.modelo_propio import KMeansPropio  # noqa: E402
from src.utilidades import (cargar_clientes, estandarizar, generar_datos,  # noqa: E402
                            matriz_clientes, pca_2d)

COLORES = plt.cm.tab10.colors
CONJUNTOS = {
    "Blobs (grupos esféricos)": "blobs",
    "Lunas": "lunas",
    "Anillos": "anillos",
    "Iris (4D → PCA)": "iris",
    "Clientes RFM reales (3D → PCA)": "clientes",
}
# k con el que arranca cada conjunto (el número real de grupos, o el de mayor silueta).
K_SUGERIDO = {"blobs": 4, "lunas": 2, "anillos": 2, "iris": 3, "clientes": 3}


# ----------------------------------------------------------------------
# Datos y entrenamiento (en caché: solo se recalculan si cambian los controles)
# ----------------------------------------------------------------------
@st.cache_data
def preparar_datos(conjunto, n_muestras, semilla_datos):
    """Devuelve (X_entrenamiento, X_para_dibujar, nota).
    En iris y clientes se entrena con todas las variables y se dibuja con PCA."""
    if conjunto == "clientes":
        X = matriz_clientes(cargar_clientes())
    elif conjunto == "iris":
        X = estandarizar(generar_datos("iris")[0])
    else:
        X = estandarizar(generar_datos(conjunto, n_muestras=n_muestras, semilla=semilla_datos)[0])

    if X.shape[1] > 2:
        Z, varianza = pca_2d(X)
        return X, Z, f"Proyección PCA: conserva {varianza.sum():.0%} de la varianza."
    return X, X, ""


@st.cache_data
def entrenar(X, k, init, semilla):
    modelo = KMeansPropio(n_clusters=k, init=init, random_state=semilla).fit(X)
    return modelo.historial_


# ----------------------------------------------------------------------
# Interfaz
# ----------------------------------------------------------------------
st.set_page_config(page_title="Simulador K-Means", layout="wide")
st.title("Simulador K-Means paso a paso")
st.caption("Algoritmo de Lloyd con KMeansPropio (implementación desde cero, solo NumPy).")

with st.sidebar:
    st.header("Datos")
    nombre = st.selectbox("Conjunto", list(CONJUNTOS))
    conjunto = CONJUNTOS[nombre]
    fijo = conjunto in ("iris", "clientes")
    n_muestras = st.slider("Número de puntos", 50, 1000, 300, 50, disabled=fijo)
    semilla_datos = st.number_input("Semilla de los datos", 0, 999, 0, disabled=fijo)

    st.header("Modelo")
    k = st.slider("k (número de grupos)", 1, 10, K_SUGERIDO[conjunto])
    init = st.radio("Inicialización", ["random", "k-means++"], horizontal=True)
    semilla = st.number_input("Semilla del modelo", 0, 999, 0)

X, Z, nota = preparar_datos(conjunto, n_muestras, semilla_datos)
historial = entrenar(X, k, init, semilla)
ultimo = len(historial) - 1

# Si cambia la configuración, se vuelve a la iteración 0.
configuracion = (conjunto, n_muestras, semilla_datos, k, init, semilla)
if st.session_state.get("configuracion") != configuracion:
    st.session_state["configuracion"] = configuracion
    st.session_state["paso"] = 0

c1, c2, c3, c4 = st.columns(4)
if c1.button("⟲ Reiniciar", width="stretch"):
    st.session_state["paso"] = 0
if c2.button("◀ Anterior", width="stretch"):
    st.session_state["paso"] = max(0, st.session_state["paso"] - 1)
if c3.button("Siguiente iteración ▶", type="primary", width="stretch"):
    st.session_state["paso"] = min(ultimo, st.session_state["paso"] + 1)
if c4.button("Ir al final ⏭", width="stretch"):
    st.session_state["paso"] = ultimo

paso = st.session_state["paso"]
registro = historial[paso]

if paso == 0:
    st.info("Iteración 0: centroides iniciales y primera asignación de cada punto "
            "al centroide más cercano.")
elif paso == ultimo:
    st.success(f"Convergió en {ultimo} iteraciones: las asignaciones ya no cambian "
               f"(o los centroides se movieron menos que tol). Inercia final J = "
               f"{registro['inercia']:.2f}.")
else:
    cambiaron = int(np.sum(registro["etiquetas"] != historial[paso - 1]["etiquetas"]))
    st.info(f"Iteración {paso}: cada centroide se movió a la media de sus puntos y "
            f"{cambiaron} puntos cambiaron de grupo.")

# ----------------------------------------------------------------------
# Gráficos
# ----------------------------------------------------------------------
izquierda, derecha = st.columns([3, 2])

def centroides_dibujo(reg):
    """Centroides en el plano del dibujo.

    En datos 2D son los mismos centroides. Con PCA se dibuja la media proyectada
    de los puntos de cada grupo (en la iteración 0 es una aproximación).
    """
    if X.shape[1] <= 2:
        return reg["centroides"]
    puntos = []
    for j in range(k):
        del_grupo = Z[reg["etiquetas"] == j]
        puntos.append(del_grupo.mean(axis=0) if len(del_grupo) else [np.nan, np.nan])
    return np.array(puntos)


with izquierda:
    fig, eje = plt.subplots(figsize=(7, 5.5))
    eje.scatter(Z[:, 0], Z[:, 1], c=[COLORES[e % 10] for e in registro["etiquetas"]],
                s=12, alpha=0.75)
    trayectoria = np.array([centroides_dibujo(r) for r in historial[:paso + 1]])
    for j in range(k):
        eje.plot(trayectoria[:, j, 0], trayectoria[:, j, 1], "-o", c="black", ms=3, lw=1)
    actuales = trayectoria[-1]
    eje.scatter(actuales[:, 0], actuales[:, 1], marker="X", s=260,
                c=[COLORES[j % 10] for j in range(k)], edgecolors="black", linewidths=1.5)
    eje.set_title(f"{nombre} · iteración {paso} de {ultimo}")
    eje.grid(alpha=0.3)
    st.pyplot(fig)
    if nota:
        st.caption(nota + " Los centroides se dibujan como la media proyectada de cada grupo.")

with derecha:
    inercias = [r["inercia"] for r in historial]
    fig2, eje2 = plt.subplots(figsize=(5, 3.2))
    eje2.plot(range(len(inercias)), inercias, "-o", c="gray")
    eje2.plot(paso, inercias[paso], "o", ms=12, c="crimson")
    eje2.xaxis.set_major_locator(MaxNLocator(integer=True))
    eje2.set_xlabel("iteración")
    eje2.set_ylabel("inercia J")
    eje2.set_title("La inercia nunca aumenta")
    eje2.grid(alpha=0.3)
    st.pyplot(fig2)

    m1, m2, m3 = st.columns(3)
    m1.metric("Inercia J", f"{registro['inercia']:.1f}")
    m2.metric("Iteración", f"{paso} / {ultimo}")
    m3.metric("Parámetros k×d", k * X.shape[1])

    tamanos = np.bincount(registro["etiquetas"], minlength=k)
    st.write("Puntos por grupo:")
    st.bar_chart({f"G{j + 1}": int(t) for j, t in enumerate(tamanos)}, height=160)
