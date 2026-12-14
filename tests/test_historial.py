"""
C4/C6 · Coherencia de historial_, que es lo que dibuja el simulador.

Si historial_ estuviera mal, el simulador mostraría algo que el algoritmo
no hizo. Estas pruebas comprueban que cada registro dice la verdad.
"""

import numpy as np
import pytest

from src.modelo_propio import KMeansPropio
from src.utilidades import generar_datos


@pytest.fixture(params=["random", "k-means++"])
def modelo_y_datos(request):
    X, _ = generar_datos("blobs")
    return KMeansPropio(n_clusters=4, init=request.param, random_state=3).fit(X), X


def test_las_iteraciones_van_de_cero_en_adelante(modelo_y_datos):
    modelo, _ = modelo_y_datos
    assert [r["iteracion"] for r in modelo.historial_] == list(range(len(modelo.historial_)))
    assert modelo.n_iter_ == len(modelo.historial_) - 1


def test_las_etiquetas_de_cada_registro_son_las_del_centroide_mas_cercano(modelo_y_datos):
    modelo, X = modelo_y_datos
    for registro in modelo.historial_:
        distancias = ((X[:, None, :] - registro["centroides"][None, :, :]) ** 2).sum(axis=2)
        assert np.array_equal(registro["etiquetas"], distancias.argmin(axis=1))


def test_la_inercia_de_cada_registro_es_correcta(modelo_y_datos):
    modelo, X = modelo_y_datos
    for registro in modelo.historial_:
        esperada = np.sum((X - registro["centroides"][registro["etiquetas"]]) ** 2)
        assert np.isclose(registro["inercia"], esperada)


def test_el_ultimo_registro_es_el_resultado_final(modelo_y_datos):
    modelo, _ = modelo_y_datos
    ultimo = modelo.historial_[-1]
    assert np.allclose(ultimo["centroides"], modelo.cluster_centers_)
    assert np.array_equal(ultimo["etiquetas"], modelo.labels_)
    assert np.isclose(ultimo["inercia"], modelo.inertia_)


def test_los_centroides_nuevos_son_la_media_de_la_asignacion_anterior(modelo_y_datos):
    """Paso de actualización de Lloyd: mu_(t) = media de los puntos asignados en t-1."""
    modelo, X = modelo_y_datos
    for anterior, actual in zip(modelo.historial_, modelo.historial_[1:]):
        for j in range(4):
            puntos = X[anterior["etiquetas"] == j]
            if len(puntos) > 0:
                assert np.allclose(actual["centroides"][j], puntos.mean(axis=0))


def test_max_iter_limita_el_historial():
    X, _ = generar_datos("blobs")
    modelo = KMeansPropio(n_clusters=4, init="random", max_iter=1, random_state=5).fit(X)
    assert len(modelo.historial_) == 2  # centroides iniciales + 1 iteración
    assert modelo.n_iter_ == 1


def test_el_historial_guarda_copias():
    """Cambiar el resultado final no debe modificar lo guardado en el historial."""
    X, _ = generar_datos("blobs")
    modelo = KMeansPropio(n_clusters=4, random_state=0).fit(X)
    guardado = modelo.historial_[-1]["centroides"].copy()
    modelo.cluster_centers_ += 1000
    assert np.allclose(modelo.historial_[-1]["centroides"], guardado)
