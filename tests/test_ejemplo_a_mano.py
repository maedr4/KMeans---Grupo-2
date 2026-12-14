"""
C4 · Reproducción exacta del ejemplo resuelto a mano (C2).

Datos: 6 puntos en 2D, k = 2.
    P1 = (0, 0)   P2 = (1, 0)   P3 = (2, 3)      <- grupo "abajo a la izquierda"
    P4 = (6, 6)   P5 = (8, 6)   P6 = (7, 9)      <- grupo "arriba a la derecha"
Centroides iniciales (mala inicialización a propósito): mu1 = (0, 0), mu2 = (1, 0).

Resultado a mano (ver resultados/ejemplo_a_mano.md):
    Iter 0: mu = (0,0) y (1,0)         -> grupos {P1} y {P2..P6}            J = 273
    Iter 1: mu = (0,0) y (4.8,4.8)     -> grupos {P1,P2} y {P3..P6}         J = 49.12
    Iter 2: mu = (0.5,0) y (5.75,6)    -> grupos {P1,P2,P3} y {P4..P6}      J = 27.4375
    Iter 3: mu = (1,1) y (7,7)         -> mismos grupos (converge)          J = 16
"""

import numpy as np

from src.modelo_propio import KMeansPropio

X = np.array([[0, 0], [1, 0], [2, 3], [6, 6], [8, 6], [7, 9]], dtype=float)
CENTROIDES_INICIALES = np.array([[0, 0], [1, 0]], dtype=float)

ESPERADO = [
    # (centroides, etiquetas, inercia) de cada iteración
    ([[0, 0], [1, 0]],        [0, 1, 1, 1, 1, 1], 273.0),
    ([[0, 0], [4.8, 4.8]],    [0, 0, 1, 1, 1, 1], 49.12),
    ([[0.5, 0], [5.75, 6]],   [0, 0, 0, 1, 1, 1], 27.4375),
    ([[1, 1], [7, 7]],        [0, 0, 0, 1, 1, 1], 16.0),
]


def entrenar():
    return KMeansPropio(n_clusters=2, init=CENTROIDES_INICIALES).fit(X)


def test_numero_de_iteraciones():
    modelo = entrenar()
    assert len(modelo.historial_) == len(ESPERADO)
    assert modelo.n_iter_ == 3


def test_cada_iteracion_coincide_con_el_calculo_a_mano():
    modelo = entrenar()
    for registro, (centroides, etiquetas, inercia) in zip(modelo.historial_, ESPERADO):
        t = registro["iteracion"]
        assert np.allclose(registro["centroides"], centroides), f"centroides, iteración {t}"
        assert np.array_equal(registro["etiquetas"], etiquetas), f"etiquetas, iteración {t}"
        assert np.isclose(registro["inercia"], inercia), f"inercia, iteración {t}"


def test_resultado_final():
    modelo = entrenar()
    assert np.allclose(modelo.cluster_centers_, [[1, 1], [7, 7]])
    assert np.array_equal(modelo.labels_, [0, 0, 0, 1, 1, 1])
    assert np.isclose(modelo.inertia_, 16.0)
    assert modelo.n_parametros_ == 2 * 2  # k * d


def test_no_modifica_los_centroides_iniciales_recibidos():
    entrenar()
    assert np.array_equal(CENTROIDES_INICIALES, [[0, 0], [1, 0]])
