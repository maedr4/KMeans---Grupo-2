"""
Pruebas de la compresión de imágenes (src/cuantizacion.py).
Se usan imágenes pequeñas hechas a mano, así se sabe cuál debe ser el resultado.
"""

import numpy as np

from src.cuantizacion import cuantizar_imagen, tasa_de_compresion


def imagen_de_tres_colores():
    """Imagen 6 x 6 con tres franjas de colores puros: rojo, verde y azul."""
    imagen = np.zeros((6, 6, 3))
    imagen[:2] = [255, 0, 0]
    imagen[2:4] = [0, 255, 0]
    imagen[4:] = [0, 0, 255]
    return imagen


def test_con_k_igual_al_numero_de_colores_no_se_pierde_nada():
    imagen = imagen_de_tres_colores()
    cuantizada, paleta, _ = cuantizar_imagen(imagen, k=3)
    assert np.allclose(cuantizada, imagen)
    assert paleta.shape == (3, 3)


def test_la_imagen_conserva_su_forma_y_usa_como_mucho_k_colores():
    rng = np.random.default_rng(0)
    imagen = rng.integers(0, 256, size=(20, 30, 3))
    cuantizada, _, etiquetas = cuantizar_imagen(imagen, k=4)
    assert cuantizada.shape == imagen.shape
    assert etiquetas.shape == (20, 30)
    assert len(np.unique(cuantizada.reshape(-1, 3), axis=0)) <= 4


def test_cada_pixel_toma_el_color_de_la_paleta_mas_cercano():
    rng = np.random.default_rng(1)
    imagen = rng.integers(0, 256, size=(10, 10, 3)).astype(float)
    cuantizada, paleta, etiquetas = cuantizar_imagen(imagen, k=5)
    pixeles = imagen.reshape(-1, 3)
    distancias = ((pixeles[:, None, :] - paleta[None, :, :]) ** 2).sum(axis=2)
    assert np.array_equal(etiquetas.ravel(), distancias.argmin(axis=1))
    assert np.allclose(cuantizada.reshape(-1, 3), paleta[etiquetas.ravel()])


def test_misma_semilla_mismo_resultado():
    rng = np.random.default_rng(2)
    imagen = rng.integers(0, 256, size=(15, 15, 3))
    a, _, _ = cuantizar_imagen(imagen, k=6, random_state=7)
    b, _, _ = cuantizar_imagen(imagen, k=6, random_state=7)
    assert np.array_equal(a, b)


def test_tasa_de_compresion():
    # 100 x 100 píxeles: 240 000 bits originales.
    # k = 16 -> 4 bits por píxel (40 000) + paleta de 16 * 24 = 384 bits.
    assert np.isclose(tasa_de_compresion(100, 100, 16), 240_000 / 40_384)
    # Menos colores -> más compresión.
    assert tasa_de_compresion(100, 100, 2) > tasa_de_compresion(100, 100, 32)
