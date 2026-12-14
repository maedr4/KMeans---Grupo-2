# Ejemplo resuelto a mano: 6 puntos, k = 2

Puntos: P1 = (0, 0), P2 = (1, 0), P3 = (2, 3), P4 = (6, 6), P5 = (8, 6), P6 = (7, 9)

Centroides iniciales: μ1 = (0, 0), μ2 = (1, 0).

En cada iteración t: con los centroides μ(t) se calcula la distancia al cuadrado de cada punto a cada centroide, el punto va al más cercano y se suma la inercia J. Luego cada centroide se mueve a la media de sus puntos para obtener μ(t+1).

## Iteración 0

μ1 = (0, 0), μ2 = (1, 0)

| Punto | ‖x − μ1‖² | ‖x − μ2‖² | Grupo | Aporte a J |
|---|---|---|---|---|
| P1 | 0 | 1 | 1 | 0 |
| P2 | 1 | 0 | 2 | 0 |
| P3 | 13 | 10 | 2 | 10 |
| P4 | 72 | 61 | 2 | 61 |
| P5 | 100 | 85 | 2 | 85 |
| P6 | 130 | 117 | 2 | 117 |

**Inercia J = 273**

## Iteración 1

μ1 = (0, 0), μ2 = (4.8, 4.8)

| Punto | ‖x − μ1‖² | ‖x − μ2‖² | Grupo | Aporte a J |
|---|---|---|---|---|
| P1 | 0 | 46.08 | 1 | 0 |
| P2 | 1 | 37.48 | 1 | 1 |
| P3 | 13 | 11.08 | 2 | 11.08 |
| P4 | 72 | 2.88 | 2 | 2.88 |
| P5 | 100 | 11.68 | 2 | 11.68 |
| P6 | 130 | 22.48 | 2 | 22.48 |

**Inercia J = 49.12**

## Iteración 2

μ1 = (0.5, 0), μ2 = (5.75, 6)

| Punto | ‖x − μ1‖² | ‖x − μ2‖² | Grupo | Aporte a J |
|---|---|---|---|---|
| P1 | 0.25 | 69.0625 | 1 | 0.25 |
| P2 | 0.25 | 58.5625 | 1 | 0.25 |
| P3 | 11.25 | 23.0625 | 1 | 11.25 |
| P4 | 66.25 | 0.0625 | 2 | 0.0625 |
| P5 | 92.25 | 5.0625 | 2 | 5.0625 |
| P6 | 123.25 | 10.5625 | 2 | 10.5625 |

**Inercia J = 27.4375**

## Iteración 3

μ1 = (1, 1), μ2 = (7, 7)

| Punto | ‖x − μ1‖² | ‖x − μ2‖² | Grupo | Aporte a J |
|---|---|---|---|---|
| P1 | 2 | 98 | 1 | 2 |
| P2 | 1 | 85 | 1 | 1 |
| P3 | 5 | 41 | 1 | 5 |
| P4 | 50 | 2 | 2 | 2 |
| P5 | 74 | 2 | 2 | 2 |
| P6 | 100 | 4 | 2 | 4 |

**Inercia J = 16**

Converge en 3 iteraciones: las asignaciones de la última iteración son iguales a las de la anterior, así que los centroides ya no cambian.

Parámetros aprendidos: k × d = 2 × 2 = 4.
