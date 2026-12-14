"""
C4 · Verificación: propiedades que K-Means debe cumplir por su fundamento.

Si se cambian los datos de forma que las distancias relativas no cambian,
los grupos tampoco deben cambiar. Para que la comparación sea justa, en estas
pruebas los centroides iniciales se pasan fijos (init = arreglo); así el azar
de la inicialización no interviene.
"""

import numpy as np
from sklearn.metrics import adjusted_rand_score

from src.modelo_propio import KMeansPropio
from src.utilidades import generar_datos


def datos_y_modelo():
    X, _ = generar_datos("blobs")
    iniciales = X[[0, 50, 100, 150]].copy()
    modelo = KMeansPropio(n_clusters=4, init=iniciales).fit(X)
    return X, iniciales, modelo


def test_cambiar_el_orden_de_las_filas_no_cambia_los_grupos():
    """La media de un grupo no depende del orden de sus puntos."""
    X, iniciales, modelo = datos_y_modelo()
    orden = np.random.default_rng(0).permutation(len(X))
    otro = KMeansPropio(n_clusters=4, init=iniciales).fit(X[orden])
    assert np.array_equal(otro.labels_, modelo.labels_[orden])
    assert np.allclose(otro.cluster_centers_, modelo.cluster_centers_)


def test_trasladar_los_datos_traslada_los_centroides():
    """Sumar un vector a todos los puntos no cambia ninguna distancia."""
    X, iniciales, modelo = datos_y_modelo()
    desplazamiento = np.array([100.0, -40.0])
    otro = KMeansPropio(n_clusters=4, init=iniciales + desplazamiento).fit(X + desplazamiento)
    assert np.array_equal(otro.labels_, modelo.labels_)
    assert np.allclose(otro.cluster_centers_, modelo.cluster_centers_ + desplazamiento)
    assert np.isclose(otro.inertia_, modelo.inertia_)


def test_escalar_todo_por_igual_multiplica_la_inercia_por_c_al_cuadrado():
    """Multiplicar todas las variables por c multiplica las distancias por c
    y la inercia (suma de distancias al cuadrado) por c^2; los grupos no cambian.
    Escalar UNA sola variable sí cambia los grupos: eso se ve en el experimento E4."""
    X, iniciales, modelo = datos_y_modelo()
    c = 10.0
    otro = KMeansPropio(n_clusters=4, init=iniciales * c).fit(X * c)
    assert np.array_equal(otro.labels_, modelo.labels_)
    assert np.isclose(otro.inertia_, modelo.inertia_ * c ** 2)


def test_rotar_los_datos_no_cambia_los_grupos():
    """Una rotación conserva las distancias euclidianas."""
    X, iniciales, modelo = datos_y_modelo()
    angulo = np.pi / 5
    R = np.array([[np.cos(angulo), -np.sin(angulo)],
                  [np.sin(angulo), np.cos(angulo)]])
    otro = KMeansPropio(n_clusters=4, init=iniciales @ R.T).fit(X @ R.T)
    assert adjusted_rand_score(modelo.labels_, otro.labels_) == 1.0
    assert np.isclose(otro.inertia_, modelo.inertia_)


def test_cada_centroide_pertenece_a_su_propio_grupo():
    X, _, modelo = datos_y_modelo()
    assert np.array_equal(modelo.predict(modelo.cluster_centers_), np.arange(4))


def test_cada_centroide_es_la_media_de_sus_puntos():
    """Al converger se cumple el paso de actualización: mu_j = media del grupo j."""
    X, _, modelo = datos_y_modelo()
    for j in range(4):
        assert np.allclose(modelo.cluster_centers_[j], X[modelo.labels_ == j].mean(axis=0))
