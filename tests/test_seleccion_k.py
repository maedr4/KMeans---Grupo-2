"""
Pruebas de la silueta propia, del codo y de la elección de k (src/seleccion_k.py).
"""

import numpy as np
import pytest
from sklearn.metrics import silhouette_score

from src.modelo_propio import KMeansPropio
from src.seleccion_k import curva_codo, mejor_k_por_silueta, silueta, silueta_por_punto
from src.utilidades import generar_datos


def test_silueta_a_mano():
    """Dos grupos en una recta: A = {0, 1} y B = {5}.
    Punto 0: a = 1, b = 5  -> s = 4/5 = 0.8
    Punto 1: a = 1, b = 4  -> s = 3/4 = 0.75
    Punto 5: grupo de un solo punto -> s = 0
    """
    X = np.array([[0.0], [1.0], [5.0]])
    s = silueta_por_punto(X, [0, 0, 1])
    assert np.allclose(s, [0.8, 0.75, 0.0])


@pytest.mark.parametrize("conjunto,k", [("blobs", 4), ("lunas", 2), ("iris", 3)])
def test_igual_que_scikit_learn(conjunto, k):
    X, _ = generar_datos(conjunto)
    etiquetas = KMeansPropio(n_clusters=k, random_state=0).fit_predict(X)
    assert np.isclose(silueta(X, etiquetas), silhouette_score(X, etiquetas))


def test_silueta_entre_menos_uno_y_uno():
    rng = np.random.default_rng(0)
    X = rng.normal(size=(60, 2))
    etiquetas = rng.integers(0, 3, size=60)  # grupos al azar: silueta mala
    s = silueta_por_punto(X, etiquetas)
    assert np.all((s >= -1) & (s <= 1))


def test_un_solo_grupo_da_error():
    with pytest.raises(ValueError):
        silueta(np.zeros((5, 2)), [0, 0, 0, 0, 0])


def test_codo_la_inercia_baja_al_aumentar_k():
    X, _ = generar_datos("blobs")
    inercias = curva_codo(X, range(1, 7))
    assert len(inercias) == 6
    # De k = 1 a k = 4 (el número real de grupos) la caída es grande...
    assert inercias[3] < 0.2 * inercias[0]
    # ...y después ya baja poco: ese es el codo.
    assert inercias[3] - inercias[5] < inercias[2] - inercias[3]


def test_silueta_elige_cuatro_grupos_en_blobs():
    X, _ = generar_datos("blobs")
    mejor, siluetas = mejor_k_por_silueta(X, range(2, 8))
    assert mejor == 4
    assert len(siluetas) == 6
