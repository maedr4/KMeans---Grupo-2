"""
Compresión de imágenes con KMeansPropio (cuantización de color).

Es una de las aplicaciones de K-Means que se describen en el informe (C1):
cada píxel es un punto en el espacio (R, G, B). K-Means agrupa los colores
en k grupos y cada píxel se reemplaza por el centroide de su grupo. Así la
imagen pasa de miles de colores distintos a solo k, y basta guardar:
    - una paleta con los k colores (los centroides), y
    - para cada píxel, el índice de su color en la paleta (log2(k) bits).

Ejecutar desde la raíz del repositorio:
    python -m src.cuantizacion
Genera resultados/cuantizacion_imagen.png con la imagen original
y sus versiones con 2, 8 y 32 colores.
"""

from pathlib import Path

import numpy as np

from src.modelo_propio import KMeansPropio

RAIZ = Path(__file__).resolve().parent.parent
SALIDA = RAIZ / "resultados" / "cuantizacion_imagen.png"


def cuantizar_imagen(imagen, k, muestra=2000, random_state=0):
    """Reduce la imagen a k colores con KMeansPropio.

    Parámetros
    ----------
    imagen : arreglo (alto, ancho, 3) con valores entre 0 y 255
    k : número de colores de la paleta
    muestra : cuántos píxeles al azar se usan para entrenar. Entrenar con
        todos los píxeles es lento; con una muestra los centroides salen casi
        iguales y después se asigna cada píxel con predict.
    random_state : semilla (para la muestra y para el modelo)

    Devuelve (imagen_cuantizada, paleta, etiquetas):
        imagen_cuantizada : misma forma que la imagen, con solo k colores
        paleta            : arreglo (k, 3), los centroides
        etiquetas         : arreglo (alto, ancho) con el índice de color de cada píxel
    """
    imagen = np.asarray(imagen, dtype=float)
    alto, ancho, canales = imagen.shape
    pixeles = imagen.reshape(-1, canales)  # (alto * ancho, 3): un punto por píxel

    rng = np.random.default_rng(random_state)
    n_muestra = min(muestra, len(pixeles))
    indices = rng.choice(len(pixeles), size=n_muestra, replace=False)

    modelo = KMeansPropio(n_clusters=k, random_state=random_state).fit(pixeles[indices])
    etiquetas = modelo.predict(pixeles)          # color más cercano para cada píxel
    paleta = modelo.cluster_centers_
    imagen_cuantizada = paleta[etiquetas].reshape(alto, ancho, canales)
    return imagen_cuantizada, paleta, etiquetas.reshape(alto, ancho)


def tasa_de_compresion(alto, ancho, k, bits_por_canal=8, canales=3):
    """Cuántas veces más pequeña queda la imagen (sin contar compresión extra).

    Original : alto * ancho píxeles * 24 bits (8 bits por canal R, G, B).
    Con k colores: alto * ancho * ceil(log2(k)) bits para los índices
                   + k * 24 bits para la paleta.
    """
    bits_originales = alto * ancho * canales * bits_por_canal
    bits_indice = max(1, int(np.ceil(np.log2(k))))
    bits_cuantizados = alto * ancho * bits_indice + k * canales * bits_por_canal
    return bits_originales / bits_cuantizados


def main():
    import matplotlib.pyplot as plt
    from sklearn.datasets import load_sample_image  # imagen incluida en scikit-learn (sin internet)

    imagen = load_sample_image("china.jpg")
    alto, ancho, _ = imagen.shape
    colores_originales = len(np.unique(imagen.reshape(-1, 3), axis=0))

    fig, ejes = plt.subplots(1, 4, figsize=(16, 3.6))
    ejes[0].imshow(imagen)
    ejes[0].set_title(f"Original ({colores_originales:,} colores)")
    for eje, k in zip(ejes[1:], [2, 8, 32]):
        cuantizada, _, _ = cuantizar_imagen(imagen, k)
        eje.imshow(cuantizada.astype(np.uint8))
        eje.set_title(f"k = {k} colores · {tasa_de_compresion(alto, ancho, k):.1f}× más pequeña")
    for eje in ejes:
        eje.axis("off")
    fig.tight_layout()
    fig.savefig(SALIDA, dpi=120, bbox_inches="tight")
    print(f"Figura guardada en {SALIDA.relative_to(RAIZ)}")


if __name__ == "__main__":
    main()
