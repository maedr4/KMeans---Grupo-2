# K-Means desde cero · Grupo 2 (aprendizaje no supervisado)

Trabajo grupal de fin de ciclo · Base de Conocimiento

Implementamos **K-Means** desde cero en Python y comprobamos que reproduce un ejemplo resuelto a mano. Además estudiamos su comportamiento con experimentos controlados y mostramos el algoritmo paso a paso en un simulador de Streamlit.

## Miembros del Grupo

| Estudiante | Código |
|---|---|
| Xander Ortiz | 7560 |
| Kevin Nono | |
| Jesús Del Castillo | 7552 |
| Edison Carpio | 7532 |
| José Muñoz | 7543 |
| Steven Pico | 7520 |


## Qué hay en cada carpeta

```
kmeans-propio/
├─ src/            el código Python: el modelo y las funciones que lo usan
├─ tests/          pruebas automáticas (python -m pytest)
├─ notebooks/      experimentos.ipynb (C5) y demo.ipynb (defensa), ya ejecutados
├─ simulador/      app.py, el simulador paso a paso (C6)
├─ datos/          los clientes reales (CSV) y el script que los generó
├─ resultados/     figuras (.png) y tablas (.csv) que producen los notebooks
├─ presentacion/   diapositivas de la defensa
├─ README.md       este archivo
├─ GUIA_DEL_CODIGO.md   explicación del código, para estudiar la defensa
└─ requirements.txt     librerías y versiones
```

| Componente | Ubicación |
|---|---|
| Implementación | [`src/modelo_propio.py`](src/modelo_propio.py) (`KMeansPropio`) |
| Verificación | [`tests/`](tests/) · ejemplo a mano en [`resultados/ejemplo_a_mano.md`](resultados/ejemplo_a_mano.md) |
| Experimentos | [`notebooks/experimentos.ipynb`](notebooks/experimentos.ipynb) y [`src/experimento_desbalance.py`](src/experimento_desbalance.py) |
| Demostración | [`notebooks/demo.ipynb`](notebooks/demo.ipynb) |
| Simulador | [`simulador/app.py`](simulador/app.py) |
| Presentación | [`presentacion/`](presentacion/) |

## Instalación

Requisitos: Python 3.11 y Git. Todo funciona sin internet una vez instaladas las dependencias.

```powershell
git clone https://github.com/maedr4/kmeans-propio.git
cd kmeans-propio
python -m venv .venv
.\.venv\Scripts\Activate.ps1
pip install -r requirements.txt
```

En Linux o macOS la activación es `source .venv/bin/activate`.

## Cómo ejecutar todo

Siempre desde la carpeta `kmeans-propio`, con el entorno activado.

| Qué | Comando |
|---|---|
| Simulador | `streamlit run simulador/app.py` |
| Pruebas | `python -m pytest -q` |
| Demo de la defensa | `jupyter notebook notebooks/demo.ipynb` → *Run All* |
| Experimentos E1–E5 | `jupyter notebook notebooks/experimentos.ipynb` → *Run All* |
| Experimento E6 | `python -m src.experimento_desbalance` |
| Tabla del ejemplo a mano | `python -m src.ejemplo_a_mano` |
| Compresión de imágenes | `python -m src.cuantizacion` |
| Ejecutar un notebook sin abrirlo | `jupyter nbconvert --to notebook --execute --inplace notebooks/demo.ipynb` |

Toda salida se guarda en `resultados/`.

## Reglas que respeta la implementación

- `KMeansPropio` usa solo **NumPy**.
- scikit-learn se usa **fuera del modelo**, y solo para generar o cargar datos (`make_blobs`, `make_moons`, `make_circles`, `load_iris`, `load_sample_image`) y para métricas (`silhouette_score`, `adjusted_rand_score`).
- Interfaz estilo scikit-learn: hiperparámetros en el constructor; `fit`, `predict`, `fit_predict`, `transform` y `score`; atributos aprendidos con guion bajo (`cluster_centers_`, `labels_`, `inertia_`, `n_iter_`); y `random_state`.
- Reproducible: semillas fijas en todos los experimentos, y datos incluidos en el repositorio o generados con código.

## Datos

**Sintéticos** (no se guardan en archivos; `src/utilidades.generar_datos()` los genera con semilla fija):

- `blobs`: grupos esféricos (`make_blobs`) con centros repartidos en un círculo de radio 6.
- `lunas`: `make_moons`, ruido 0,06.
- `anillos`: `make_circles`, factor 0,45, ruido 0,05.
- `iris`: `load_iris` (150 flores, 4 variables, 3 especies).

**Clientes reales** (`datos/clientes_rfm.csv`): 4 338 clientes de una tienda online del Reino Unido, calculados a partir de:

> D. Chen, "Online Retail," UCI Machine Learning Repository, 2015. doi: 10.24432/C5BW33. Licencia CC BY 4.0.

| Columna | Significado |
|---|---|
| `cliente` | Identificador del cliente (CustomerID original) |
| `recencia` | Días desde su última compra hasta el 10/12/2011 |
| `frecuencia` | Número de facturas distintas |
| `monto` | Gasto total en libras esterlinas (cantidad × precio unitario) |
| `pais` | País del cliente (90 % Reino Unido) |

## Repositorio
[https://github.com/maedr4/KMeans---Grupo-2)]
