# K-Means desde cero · Grupo 2 (aprendizaje no supervisado)

Trabajo grupal de fin de ciclo · Base de Conocimiento · Carrera de Software, 7.º semestre · ESPOCH – FIE – EIS.

Implementamos **K-Means** desde cero en Python (solo NumPy) y comprobamos que reproduce un ejemplo resuelto a mano. Además estudiamos su comportamiento con experimentos controlados y mostramos el algoritmo paso a paso en un simulador de Streamlit.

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

| Componente de la guía | Dónde está |
|---|---|
| C3 · Implementación desde cero | [`src/modelo_propio.py`](src/modelo_propio.py) (`KMeansPropio`) |
| C4 · Verificación | [`tests/`](tests/) · ejemplo a mano en [`resultados/ejemplo_a_mano.md`](resultados/ejemplo_a_mano.md) |
| C5 · Experimentos | [`notebooks/experimentos.ipynb`](notebooks/experimentos.ipynb) y [`src/experimento_desbalance.py`](src/experimento_desbalance.py) |
| Demostración para la defensa | [`notebooks/demo.ipynb`](notebooks/demo.ipynb) |
| C6 · Simulador | [`simulador/app.py`](simulador/app.py) |
| Presentación | [`presentacion/`](presentacion/) |

## Integrantes y aporte de cada uno

| Persona | Nombre | Aporte en el código |
|---|---|---|
| 1 | Jesús Del Castillo | Estructura del repositorio, `KMeansPropio`, utilidades (datos, escalado, PCA), notebook de demostración, guía del código y diapositivas |
| 2 | Steven Pico | Conjunto de clientes reales (`datos/`) y compresión de imágenes (`src/cuantizacion.py`) |
| 3 | _(nombre)_ | Ejemplo resuelto a mano (`src/ejemplo_a_mano.py` y su prueba) y silueta y codo desde cero (`src/seleccion_k.py`) |
| 4 | Kevin Frank Nono Yuquilema | Pruebas de propiedades del modelo y métodos `transform` y `score` |
| 5 | _(nombre)_ | Experimentos E1–E5 (`src/experimentos.py`, `notebooks/experimentos.ipynb`) y E6 de desbalance |
| 6 | _(nombre)_ | Simulador Streamlit con sus capturas y pruebas de invariancia y del historial |

`git shortlog -sn` muestra los commits de cada integrante.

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

| Qué | Comando | Tiempo aprox. |
|---|---|---|
| Simulador | `streamlit run simulador/app.py` | se abre en el navegador |
| Pruebas | `python -m pytest -q` | < 10 s |
| Demo de la defensa | `jupyter notebook notebooks/demo.ipynb` → *Run All* | < 10 s |
| Experimentos E1–E5 | `jupyter notebook notebooks/experimentos.ipynb` → *Run All* | < 30 s |
| Experimento E6 | `python -m src.experimento_desbalance` | < 5 s |
| Tabla del ejemplo a mano | `python -m src.ejemplo_a_mano` | < 1 s |
| Compresión de imágenes | `python -m src.cuantizacion` | < 5 s |
| Ejecutar un notebook sin abrirlo | `jupyter nbconvert --to notebook --execute --inplace notebooks/demo.ipynb` | |

Todo lo que se genera (figuras y tablas) se guarda en `resultados/`.

## Reglas que respeta la implementación

- `KMeansPropio` usa solo **NumPy**. No importa scikit-learn ni ninguna otra implementación de K-Means.
- scikit-learn se usa **fuera del modelo**, y solo para generar o cargar datos (`make_blobs`, `make_moons`, `make_circles`, `load_iris`, `load_sample_image`) y para métricas (`silhouette_score`, `adjusted_rand_score`). El escalado y el PCA también están hechos con NumPy (`src/utilidades.py`).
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

El original tiene 541 909 líneas de factura (01/12/2010 – 09/12/2011). `datos/preparar_clientes.py` quita las líneas sin cliente, las facturas canceladas y las cantidades o precios ≤ 0. Quedan 397 884 compras válidas, que se agregan por cliente. Antes de entrenar, `src/utilidades.matriz_clientes()` aplica `log(1 + x)` a frecuencia y monto, porque tienen colas muy largas, y estandariza las tres variables.

Para regenerar el CSV (opcional; necesita internet una vez):

```powershell
New-Item -ItemType Directory -Force datos\crudos
Invoke-WebRequest https://archive.ics.uci.edu/static/public/352/online+retail.zip -OutFile datos\crudos\online_retail.zip
Expand-Archive datos\crudos\online_retail.zip datos\crudos
python datos/preparar_clientes.py
```

## Repositorio

https://github.com/maedr4/kmeans-propio

El repositorio contiene solo código, datos y resultados. El informe LaTeX se trabaja fuera de él.
