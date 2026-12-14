"""
Ejemplo resuelto a mano (C2) ejecutado con KMeansPropio.

Genera la tabla paso a paso del ejemplo resuelto a mano:
    python -m src.ejemplo_a_mano      ->  resultados/ejemplo_a_mano.md
"""

from pathlib import Path

import numpy as np

from src.modelo_propio import KMeansPropio

X = np.array([[0, 0], [1, 0], [2, 3], [6, 6], [8, 6], [7, 9]], dtype=float)
CENTROIDES_INICIALES = np.array([[0, 0], [1, 0]], dtype=float)
NOMBRES = [f"P{i}" for i in range(1, len(X) + 1)]
SALIDA = Path(__file__).resolve().parents[1] / "resultados" / "ejemplo_a_mano.md"


def _num(v):
    """Formato corto: 4.8 en vez de 4.800000."""
    return f"{v:.4f}".rstrip("0").rstrip(".")


def _punto(p):
    return "(" + ", ".join(_num(v) for v in p) + ")"


def tabla_paso_a_paso(modelo):
    """Devuelve el texto Markdown con distancias, asignación e inercia por iteración."""
    lineas = ["# Ejemplo resuelto a mano: 6 puntos, k = 2", "",
              "Puntos: " + ", ".join(f"{n} = {_punto(p)}" for n, p in zip(NOMBRES, X)), "",
              "Centroides iniciales: μ1 = (0, 0), μ2 = (1, 0).", "",
              "En cada iteración t: con los centroides μ(t) se calcula la distancia al "
              "cuadrado de cada punto a cada centroide, el punto va al más cercano y "
              "se suma la inercia J. Luego cada centroide se mueve a la media de sus puntos "
              "para obtener μ(t+1).", ""]
    for registro in modelo.historial_:
        mu = registro["centroides"]
        d2 = KMeansPropio._distancias_cuadradas(X, mu)
        lineas += [f"## Iteración {registro['iteracion']}", "",
                   f"μ1 = {_punto(mu[0])}, μ2 = {_punto(mu[1])}", "",
                   "| Punto | ‖x − μ1‖² | ‖x − μ2‖² | Grupo | Aporte a J |",
                   "|---|---|---|---|---|"]
        for nombre, fila, grupo in zip(NOMBRES, d2, registro["etiquetas"]):
            lineas.append(f"| {nombre} | {_num(fila[0])} | {_num(fila[1])} | "
                          f"{grupo + 1} | {_num(fila[grupo])} |")
        lineas += ["", f"**Inercia J = {_num(registro['inercia'])}**", ""]
    lineas += [f"Converge en {modelo.n_iter_} iteraciones: las asignaciones de la última "
               "iteración son iguales a las de la anterior, así que los centroides ya no cambian.",
               "", f"Parámetros aprendidos: k × d = 2 × 2 = {modelo.n_parametros_}."]
    return "\n".join(lineas) + "\n"


def main():
    modelo = KMeansPropio(n_clusters=2, init=CENTROIDES_INICIALES).fit(X)
    texto = tabla_paso_a_paso(modelo)
    SALIDA.parent.mkdir(parents=True, exist_ok=True)
    SALIDA.write_text(texto, encoding="utf-8")
    print(texto)
    return modelo


if __name__ == "__main__":
    main()
