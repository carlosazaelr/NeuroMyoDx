import numpy as np
from sklearn.cluster import KMeans
from sklearn.decomposition import PCA
from sklearn.preprocessing import StandardScaler

from dataset_loader import SUPPORTED_MUSCLES, normalize_muscle_group


class UnsupervisedAnalyzer:
    """
    Evaluación no supervisada y preprocesamiento del espacio de características:
    - En cohortes monomusculares (muscle_aware=False, modo por defecto): estandarización
      StandardScaler y reducción PCA (>= 95% de varianza explicada) sobre las características
      bioeléctricas puras, sin columnas constantes.
    - En cohortes multimusculares (muscle_aware=True): estandarización estratificada por
      músculo según SUPPORTED_MUSCLES ('Biceps Brachii' vs. 'Deltoid') y concatenación
      opcional del indicador muscular tras PCA cuando existen múltiples grupos musculares.
    """

    MUSCLE_TO_CODE = {
        muscle_name: float(idx)
        for idx, muscle_name in enumerate(SUPPORTED_MUSCLES)
    }

    def __init__(self, variance_threshold: float = 0.95, muscle_aware: bool = False):
        self.variance_threshold = variance_threshold
        self.muscle_aware = bool(muscle_aware)
        self.scaler = StandardScaler()
        self.muscle_scalers = {}
        self.pca = None
        self.kmeans = None
        self._append_indicator_active = False
        self.fitted_muscles_ = []

    @staticmethod
    def _validate_matrix(X: np.ndarray) -> np.ndarray:
        X_arr = np.atleast_2d(np.asarray(X, dtype=np.float64))
        if X_arr.size == 0:
            raise ValueError("La matriz de características X está vacía.")
        if not np.all(np.isfinite(X_arr)):
            raise ValueError("La matriz de características X contiene valores NaN o infinitos.")
        return X_arr

    def _normalize_muscles_array(self, muscles, n_samples: int) -> np.ndarray:
        if muscles is None:
            return np.array(["Unknown"] * n_samples, dtype=object)
        if isinstance(muscles, str):
            norm = normalize_muscle_group(muscles)
            return np.array([norm] * n_samples, dtype=object)

        muscles_list = [normalize_muscle_group(str(m)) for m in muscles]
        if len(muscles_list) != n_samples:
            raise ValueError(
                f"Longitud de 'muscles' ({len(muscles_list)}) no coincide con "
                f"el número de muestras ({n_samples})."
            )
        return np.array(muscles_list, dtype=object)

    def _fit_scale_by_muscle(self, X: np.ndarray, muscles_arr: np.ndarray) -> np.ndarray:
        X_scaled = self.scaler.fit_transform(X)
        self.muscle_scalers = {}

        if not self.muscle_aware:
            return X_scaled

        for muscle_name in SUPPORTED_MUSCLES:
            mask = (muscles_arr == muscle_name)
            if np.sum(mask) >= 5:
                sc = StandardScaler()
                X_scaled[mask] = sc.fit_transform(X[mask])
                self.muscle_scalers[muscle_name] = sc

        return X_scaled

    def _transform_scale_by_muscle(self, X: np.ndarray, muscles_arr: np.ndarray) -> np.ndarray:
        X_scaled = self.scaler.transform(X)

        if not self.muscle_aware or not self.muscle_scalers:
            return X_scaled

        for muscle_name, sc in self.muscle_scalers.items():
            mask = (muscles_arr == muscle_name)
            if np.any(mask):
                X_scaled[mask] = sc.transform(X[mask])

        return X_scaled

    def _should_append_indicator(self) -> bool:
        if not self.muscle_aware:
            return False
        # Retrocompatibilidad con instancias antiguas serializadas con joblib
        return getattr(self, "_append_indicator_active", True)

    def _append_muscle_indicator(self, X_pca: np.ndarray, muscles_arr: np.ndarray) -> np.ndarray:
        if not self._should_append_indicator():
            return X_pca

        codes = np.array(
            [[self.MUSCLE_TO_CODE.get(m, 0.5)] for m in muscles_arr],
            dtype=X_pca.dtype,
        )
        return np.hstack([X_pca, codes])

    def fit_kmeans(self, X: np.ndarray, n_clusters: int = 2, muscles=None):
        X_arr = self._validate_matrix(X)
        muscles_arr = self._normalize_muscles_array(muscles, len(X_arr))
        X_scaled = self._fit_scale_by_muscle(X_arr, muscles_arr)
        self.kmeans = KMeans(n_clusters=n_clusters, random_state=42, n_init=10)
        cluster_labels = self.kmeans.fit_predict(X_scaled)
        return cluster_labels, self.kmeans.cluster_centers_

    def fit_transform_pca(self, X: np.ndarray, muscles=None, verbose: bool = True) -> np.ndarray:
        """
        Ajusta la normalización y la proyección PCA. Si muscle_aware=True y existen
        múltiples grupos musculares soportados, aplica estratificación e indicador muscular.
        """
        X_arr = self._validate_matrix(X)
        muscles_arr = self._normalize_muscles_array(muscles, len(X_arr))
        X_scaled = self._fit_scale_by_muscle(X_arr, muscles_arr)

        known_muscles = sorted({m for m in muscles_arr if m in self.MUSCLE_TO_CODE})
        self.fitted_muscles_ = known_muscles
        self._append_indicator_active = bool(self.muscle_aware and len(known_muscles) > 1)

        self.pca = PCA(n_components=self.variance_threshold, random_state=42)
        X_pca = self.pca.fit_transform(X_scaled)
        X_out = self._append_muscle_indicator(X_pca, muscles_arr)

        if verbose:
            explained_var = np.sum(self.pca.explained_variance_ratio_) * 100.0
            extra = " + indicador muscular" if self._append_indicator_active else ""
            muscles_txt = f" | Músculos: {', '.join(known_muscles)}" if known_muscles else ""
            print(
                f"[PCA] Retenidas {self.pca.n_components_} componentes de {X_arr.shape[1]}"
                f"{extra} | Varianza explicada: {explained_var:.2f}%{muscles_txt}"
            )
        return X_out

    def transform_pca(self, X: np.ndarray, muscles=None) -> np.ndarray:
        if self.pca is None:
            raise RuntimeError("El analizador PCA no ha sido ajustado. Ejecute fit_transform_pca primero.")

        X_arr = self._validate_matrix(X)
        muscles_arr = self._normalize_muscles_array(muscles, len(X_arr))
        X_scaled = self._transform_scale_by_muscle(X_arr, muscles_arr)
        X_pca = self.pca.transform(X_scaled)
        return self._append_muscle_indicator(X_pca, muscles_arr)