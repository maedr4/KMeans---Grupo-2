"""
K-Means implementado desde cero (Grupo 2 · Aprendizaje no supervisado).

Solo usa NumPy. No llama a ninguna implementación existente de K-Means.

Idea del algoritmo (algoritmo de Lloyd):
    1. Elegir k centroides iniciales (aleatoria o k-means++).
    2. Paso de asignación: cada punto va al centroide más cercano.
    3. Paso de actualización: cada centroide pasa a ser la media de sus puntos.
    4. Repetir 2 y 3 hasta que los centroides casi no se muevan.

Función objetivo que se minimiza (inercia):
    J = sum_i || x_i - mu_c(i) ||^2
Cada paso del algoritmo nunca aumenta J, por eso siempre converge,
aunque puede quedarse en un mínimo local que depende de la inicialización.
"""

import numpy as np


class KMeansPropio:
    """Agrupamiento K-Means con la interfaz estándar de scikit-learn.

    Parámetros
    ----------
    n_clusters : int
        Número de grupos k.
    init : {"k-means++", "random"} o arreglo de forma (k, d)
        Cómo elegir los centroides iniciales. Si se pasa un arreglo,
        se usan esos centroides tal cual (sirve para el ejemplo a mano).
    max_iter : int
        Máximo de iteraciones de Lloyd.
    tol : float
        Si el desplazamiento total de los centroides (suma de distancias
        al cuadrado entre centroides viejos y nuevos) es <= tol, se para.
    random_state : int o None
        Semilla para que los resultados se puedan repetir.

    Atributos aprendidos (terminan en guion bajo)
    ---------------------------------------------
    cluster_centers_ : arreglo (k, d)   centroides finales
    labels_          : arreglo (n,)     grupo de cada punto de entrenamiento
    inertia_         : float            inercia J final
    n_iter_          : int              iteraciones de Lloyd realizadas
    n_features_in_   : int              número de variables d
    historial_       : list[dict]       un registro por iteración (ver fit)
    """

    def __init__(self, n_clusters=3, init="k-means++", max_iter=300,
                 tol=1e-4, random_state=None):
        self.n_clusters = n_clusters
        self.init = init
        self.max_iter = max_iter
        self.tol = tol
        self.random_state = random_state

    # ------------------------------------------------------------------
    # Interfaz pública
    # ------------------------------------------------------------------
    def fit(self, X):
        """Entrena el modelo con los datos X (n muestras, d variables).

        Guarda en historial_ un diccionario por iteración:
            {"iteracion": t, "centroides": mu_t, "etiquetas": c_t, "inercia": J_t}
        donde c_t es la asignación de los puntos a los centroides mu_t.
        La entrada 0 corresponde a los centroides iniciales.
        """
        X = self._validar_datos(X)
        rng = np.random.default_rng(self.random_state)

        centroides = self._inicializar(X, rng)
        etiquetas = self._asignar(X, centroides)
        self.historial_ = [self._registro(0, centroides, etiquetas, X)]

        for iteracion in range(1, self.max_iter + 1):
            # Paso de actualización: mover cada centroide a la media de su grupo.
            nuevos_centroides = self._actualizar(X, etiquetas, centroides)
            # Paso de asignación: cada punto al centroide más cercano.
            nuevas_etiquetas = self._asignar(X, nuevos_centroides)

            desplazamiento = np.sum((nuevos_centroides - centroides) ** 2)
            etiquetas_iguales = np.array_equal(nuevas_etiquetas, etiquetas)

            centroides, etiquetas = nuevos_centroides, nuevas_etiquetas
            self.historial_.append(
                self._registro(iteracion, centroides, etiquetas, X))

            if desplazamiento <= self.tol or etiquetas_iguales:
                break

        self.cluster_centers_ = centroides
        self.labels_ = etiquetas
        self.inertia_ = self._inercia(X, etiquetas, centroides)
        self.n_iter_ = len(self.historial_) - 1
        self.n_features_in_ = X.shape[1]
        return self

    def predict(self, X):
        """Asigna cada punto de X al centroide más cercano."""
        if not hasattr(self, "cluster_centers_"):
            raise RuntimeError("El modelo no está entrenado: llama primero a fit(X).")
        X = np.asarray(X, dtype=float)
        if X.ndim != 2 or X.shape[1] != self.n_features_in_:
            raise ValueError(
                f"X debe tener forma (n, {self.n_features_in_}); se recibió {X.shape}.")
        return self._asignar(X, self.cluster_centers_)

    def fit_predict(self, X):
        """Entrena y devuelve las etiquetas de los datos de entrenamiento."""
        return self.fit(X).labels_

    @property
    def n_parametros_(self):
        """Número de parámetros aprendidos: k centroides de d coordenadas = k * d."""
        if not hasattr(self, "cluster_centers_"):
            raise RuntimeError("El modelo no está entrenado: llama primero a fit(X).")
        return self.cluster_centers_.size

    # ------------------------------------------------------------------
    # Inicialización
    # ------------------------------------------------------------------
    def _inicializar(self, X, rng):
        """Elige los k centroides iniciales según self.init."""
        if isinstance(self.init, str):
            if self.init == "random":
                return self._inicializar_aleatoria(X, rng)
            if self.init == "k-means++":
                return self._inicializar_kmeanspp(X, rng)
            raise ValueError("init debe ser 'random', 'k-means++' o un arreglo (k, d).")

        centroides = np.array(self.init, dtype=float)  # copia: no tocar el original
        if centroides.shape != (self.n_clusters, X.shape[1]):
            raise ValueError(
                f"init como arreglo debe tener forma ({self.n_clusters}, {X.shape[1]}).")
        return centroides

    def _inicializar_aleatoria(self, X, rng):
        """Toma k puntos distintos del conjunto, al azar y con igual probabilidad."""
        indices = rng.choice(X.shape[0], size=self.n_clusters, replace=False)
        return X[indices].copy()

    def _inicializar_kmeanspp(self, X, rng):
        """k-means++ (Arthur y Vassilvitskii, 2007).

        1. El primer centroide es un punto al azar.
        2. Cada nuevo centroide se elige con probabilidad proporcional a D(x)^2,
           la distancia al cuadrado de x a su centroide ya elegido más cercano.
           Así los centroides iniciales quedan separados entre sí.
        """
        n = X.shape[0]
        centroides = [X[rng.integers(n)]]
        for _ in range(1, self.n_clusters):
            d2 = self._distancias_cuadradas(X, np.array(centroides)).min(axis=1)
            total = d2.sum()
            if total == 0:  # todos los puntos coinciden con algún centroide
                probabilidades = np.full(n, 1.0 / n)
            else:
                probabilidades = d2 / total
            centroides.append(X[rng.choice(n, p=probabilidades)])
        return np.array(centroides, dtype=float)

    # ------------------------------------------------------------------
    # Pasos del algoritmo de Lloyd
    # ------------------------------------------------------------------
    @staticmethod
    def _distancias_cuadradas(X, centroides):
        """Matriz (n, k) con ||x_i - mu_j||^2 para todo punto i y centroide j.

        X[:, None, :] tiene forma (n, 1, d) y centroides[None, :, :] (1, k, d);
        al restarlos NumPy los "estira" (broadcasting) a (n, k, d).
        """
        diferencias = X[:, None, :] - centroides[None, :, :]
        return np.sum(diferencias ** 2, axis=2)

    def _asignar(self, X, centroides):
        """Paso de asignación: índice del centroide más cercano a cada punto.
        En caso de empate gana el centroide de índice menor (np.argmin)."""
        return np.argmin(self._distancias_cuadradas(X, centroides), axis=1)

    def _actualizar(self, X, etiquetas, centroides):
        """Paso de actualización: cada centroide pasa a ser la media de sus puntos.

        Si un grupo se queda vacío, su centroide se mueve al punto que está
        más lejos de su propio centroide (así se aprovecha ese grupo).
        Si hay varios grupos vacíos, cada uno toma un punto distinto.
        """
        nuevos = centroides.copy()
        lejania = np.sum((X - centroides[etiquetas]) ** 2, axis=1)  # solo para grupos vacíos
        for j in range(self.n_clusters):
            puntos_del_grupo = X[etiquetas == j]
            if len(puntos_del_grupo) > 0:
                nuevos[j] = puntos_del_grupo.mean(axis=0)
            else:
                mas_lejano = np.argmax(lejania)
                nuevos[j] = X[mas_lejano]
                lejania[mas_lejano] = -1.0  # que otro grupo vacío no elija el mismo punto
        return nuevos

    @staticmethod
    def _inercia(X, etiquetas, centroides):
        """J = suma de distancias al cuadrado de cada punto a su centroide."""
        return float(np.sum((X - centroides[etiquetas]) ** 2))

    # ------------------------------------------------------------------
    # Auxiliares
    # ------------------------------------------------------------------
    def _registro(self, iteracion, centroides, etiquetas, X):
        """Una entrada del historial (con copias, para que no cambie después)."""
        return {
            "iteracion": iteracion,
            "centroides": centroides.copy(),
            "etiquetas": etiquetas.copy(),
            "inercia": self._inercia(X, etiquetas, centroides),
        }

    def _validar_datos(self, X):
        X = np.asarray(X, dtype=float)
        if X.ndim != 2:
            raise ValueError(f"X debe ser una matriz (n, d); se recibió forma {X.shape}.")
        if not 1 <= self.n_clusters <= X.shape[0]:
            raise ValueError(
                f"n_clusters={self.n_clusters} debe estar entre 1 y n={X.shape[0]}.")
        if np.isnan(X).any():
            raise ValueError("X contiene valores NaN.")
        return X

    def __repr__(self):
        init = self.init if isinstance(self.init, str) else "arreglo"
        return (f"KMeansPropio(n_clusters={self.n_clusters}, init='{init}', "
                f"max_iter={self.max_iter}, tol={self.tol}, "
                f"random_state={self.random_state})")
