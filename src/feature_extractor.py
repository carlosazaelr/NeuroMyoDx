import numpy as np
import scipy.signal as signal
import pywt

try:
    from numba import njit
except ImportError:
    def njit(*args, **kwargs):
        def _decorator(func):
            return func
        return _decorator


FEATURE_NAMES = (
    "stft_f_mean",
    "stft_band_power_ratio_50_180hz",
    "dwt_cA4_energy",
    "dwt_cA4_std",
    "dwt_cD4_energy",
    "dwt_cD4_std",
    "dwt_cD3_energy",
    "dwt_cD3_std",
    "dwt_cD2_energy",
    "dwt_cD2_std",
    "dwt_cD1_energy",
    "dwt_cD1_std",
    "sample_entropy",
)


# Algoritmo de Entropía de Muestra compilado Just-In-Time (JIT) a C
@njit(fastmath=True)
def _fast_sampen_kernel(window: np.ndarray, m: int, r: float) -> float:
    N = len(window)
    if N <= m + 1:
        return 0.0

    B = 0
    A = 0

    for i in range(N - m):
        for j in range(i + 1, N - m):
            # Distancia de Chebyshev para longitud m
            dist_m = 0.0
            for k in range(m):
                diff = abs(window[i + k] - window[j + k])
                if diff > dist_m:
                    dist_m = diff

            if dist_m <= r:
                B += 1
                # Evaluar para m + 1
                diff_m1 = abs(window[i + m] - window[j + m])
                if max(dist_m, diff_m1) <= r:
                    A += 1

    if B == 0 or A == 0:
        return 0.0

    return -np.log(A / B)


class MultidomainFeatureExtractor:
    """
    Extractor de características multidominio optimizado mediante Numba
    (STFT + DWT db4 nivel 4 + Entropía de Muestra JIT) compatible con las
    bioseñales estandarizadas por dataset_loader.py.
    """

    def __init__(self, fs: int = 4000, wavelet: str = "db4", dwt_level: int = 4):
        if fs <= 0:
            raise ValueError(f"Frecuencia de muestreo inválida: {fs} Hz.")
        self.fs = int(fs)
        self.wavelet = wavelet
        self.dwt_level = int(dwt_level)

    @staticmethod
    def _prepare_window(window: np.ndarray) -> np.ndarray:
        arr = np.ascontiguousarray(np.asarray(window, dtype=np.float64).ravel())
        if arr.size == 0:
            raise ValueError("La ventana de entrada está vacía.")
        if not np.all(np.isfinite(arr)):
            raise ValueError("La ventana de entrada contiene valores NaN o infinitos.")
        return arr

    def get_feature_names(self) -> tuple:
        if self.wavelet == "db4" and self.dwt_level == 4:
            return FEATURE_NAMES
        names = ["stft_f_mean", "stft_band_power_ratio_50_180hz"]
        names.extend([f"dwt_cA{self.dwt_level}_energy", f"dwt_cA{self.dwt_level}_std"])
        for lvl in range(self.dwt_level, 0, -1):
            names.extend([f"dwt_cD{lvl}_energy", f"dwt_cD{lvl}_std"])
        names.append("sample_entropy")
        return tuple(names)

    def extract_stft_features(self, window: np.ndarray) -> list:
        arr = self._prepare_window(window)
        nperseg = max(16, min(256, len(arr)))
        nperseg = min(nperseg, len(arr))
        noverlap = nperseg // 2

        f, _, Zxx = signal.stft(
            arr,
            fs=self.fs,
            window="hamming",
            nperseg=nperseg,
            noverlap=noverlap,
        )
        psd = np.abs(Zxx) ** 2

        psd_mean = np.mean(psd, axis=1)
        total_power = float(np.sum(psd_mean)) + 1e-12

        f_mean = float(np.sum(f * psd_mean) / total_power)

        idx_band = np.where((f >= 50.0) & (f <= 180.0))[0]
        band_power_ratio = (
            float(np.sum(psd_mean[idx_band]) / total_power) if idx_band.size > 0 else 0.0
        )

        return [f_mean, band_power_ratio]

    def extract_dwt_features(self, window: np.ndarray) -> list:
        arr = self._prepare_window(window)
        coeffs = pywt.wavedec(arr, wavelet=self.wavelet, level=self.dwt_level)
        dwt_features = []
        for c in coeffs:
            energy = float(np.sum(c ** 2) / (len(c) + 1e-12))
            std_dev = float(np.std(c))
            dwt_features.extend([energy, std_dev])

        return dwt_features

    def extract_sample_entropy(self, window: np.ndarray, m: int = 2, r_factor: float = 0.2) -> float:
        arr = self._prepare_window(window)
        if arr.size <= m + 1:
            return 0.0
        std_val = float(np.std(arr))
        r = r_factor * std_val
        if r <= 0.0:
            return 0.0
        return float(_fast_sampen_kernel(arr, m, r))

    def extract_full_vector(self, window: np.ndarray) -> np.ndarray:
        arr = self._prepare_window(window)
        stft_feat = self.extract_stft_features(arr)
        dwt_feat = self.extract_dwt_features(arr)
        samp_en = [self.extract_sample_entropy(arr)]

        vec = np.concatenate([stft_feat, dwt_feat, samp_en]).astype(np.float64)
        return np.nan_to_num(vec, nan=0.0, posinf=0.0, neginf=0.0)