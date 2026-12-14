"""
Experimento E6 (C5): efecto del desbalance entre grupos.

Pregunta  : ¿qué le pasa a K-Means cuando un grupo tiene muchos más puntos que los otros?
Predicción: K-Means minimiza la suma de distancias al cuadrado, así que un grupo
            grande "pesa" más que uno pequeño. Al crecer el desbalance, conviene
            más partir el grupo grande en dos y juntar los pequeños, y las
            fronteras se corren hacia los grupos pequeños. El ARI debería bajar.
Diseño    : tres grupos con la misma forma (desviación 1) y centros fijos.
            Los dos grupos pequeños tienen 50 puntos cada uno; el grande tiene
            50 * razon puntos. Solo cambia la razón: 1 (balanceado), 3, 6 y 10.
            k = 3, k-means++ y 10 semillas por razón.
Métricas  : ARI con las etiquetas reales y error de centroides (distancia media
            de cada centro real al centroide aprendido más cercano).

Ejecutar desde la raíz del repositorio:
    python -m src.experimento_desbalance
Guarda resultados/e6_desbalance.csv y resultados/e6_desbalance.png.
"""

from pathlib import Path

import numpy as np
from sklearn.datasets import make_blobs
from sklearn.metrics import adjusted_rand_score

from src.experimentos import guardar_tabla, repetir_con_semillas, resumir
from src.modelo_propio import KMeansPropio

RAIZ = Path(__file__).resolve().parent.parent
CENTROS = np.array([[0.0, 0.0], [5.0, 0.0], [2.5, 4.0]])  # el primero es el grupo grande
PUNTOS_GRUPO_PEQUENO = 50
RAZONES = [1, 3, 6, 10]


def generar_desbalanceados(razon, semilla):
    """Tres grupos: el primero con 50 * razon puntos, los otros dos con 50."""
    tamanos = [PUNTOS_GRUPO_PEQUENO * razon, PUNTOS_GRUPO_PEQUENO, PUNTOS_GRUPO_PEQUENO]
    return make_blobs(n_samples=tamanos, centers=CENTROS, cluster_std=1.0,
                      random_state=semilla)


def error_de_centroides(aprendidos):
    """Distancia media de cada centro real a su centroide aprendido más cercano."""
    distancias = np.sqrt(((CENTROS[:, None, :] - aprendidos[None, :, :]) ** 2).sum(axis=2))
    return float(distancias.min(axis=1).mean())


def una_corrida(razon, semilla):
    X, y = generar_desbalanceados(razon, semilla)
    modelo = KMeansPropio(n_clusters=3, random_state=semilla).fit(X)
    return {
        "ARI": adjusted_rand_score(y, modelo.labels_),
        "error_centroides": error_de_centroides(modelo.cluster_centers_),
    }


def main():
    import matplotlib.pyplot as plt

    corridas = repetir_con_semillas(una_corrida, RAZONES, nombre_variable="razon")
    numerica, legible = resumir(corridas, "razon")
    legible.index = [f"{r}:1:1" for r in legible.index]
    legible.index.name = "tamaños (grande:pequeño:pequeño)"
    guardar_tabla(legible, RAIZ / "resultados" / "e6_desbalance")
    print(legible)

    fig, ejes = plt.subplots(1, 3, figsize=(15, 4.2))
    for eje, razon in zip(ejes[:2], [1, 10]):
        X, _ = generar_desbalanceados(razon, semilla=0)
        modelo = KMeansPropio(n_clusters=3, random_state=0).fit(X)
        eje.scatter(X[:, 0], X[:, 1], c=modelo.labels_, cmap="tab10", vmin=0, vmax=9, s=8)
        eje.scatter(*modelo.cluster_centers_.T, c="black", marker="X", s=150, label="centroides")
        eje.scatter(*CENTROS.T, facecolors="none", edgecolors="red", s=250, linewidths=2,
                    label="centros reales")
        eje.set_title(f"Razón {razon}:1:1 (semilla 0)")
        eje.legend(loc="upper right", fontsize=8)
    x = np.arange(len(RAZONES))
    ejes[2].errorbar(x, numerica["ARI_media"], yerr=numerica["ARI_desv"], marker="o", capsize=4)
    ejes[2].set_xticks(x, [f"{r}:1:1" for r in RAZONES])
    ejes[2].set_xlabel("tamaños de los grupos")
    ejes[2].set_ylabel("ARI (media ± desv., 10 semillas)")
    ejes[2].set_ylim(0, 1.05)
    ejes[2].set_title("ARI frente al desbalance")
    fig.tight_layout()
    fig.savefig(RAIZ / "resultados" / "e6_desbalance.png", dpi=150, bbox_inches="tight")
    print("Figura guardada en resultados/e6_desbalance.png")


if __name__ == "__main__":
    main()
