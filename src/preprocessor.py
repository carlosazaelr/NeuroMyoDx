import numpy as np
import scipy.signal as signal


class IEMGPreprocessor:
    """
    Módulo de filtrado y acondicionamiento digital para bioseñales EMG estandarizadas
    por dataset_loader.py (por defecto a target_fs = 4000 Hz).
    Emplea filtrado pasabanda en secciones de segundo orden (SOS, fase cero) y filtro
    muesca IIR opcional (50 Hz para Mendeley/Europa o 60 Hz para PhysioNet/EMGLAB).
    """

    def __init__(
        self,
        fs: int = 4000,
        lowcut: float = 20.0,
        highcut: float = 500.0,
        notch_freq: float = 50.0,
        notch_q: float = 30.0,
        order: int = 4,
    ):
        if fs <= 0:
            raise ValueError(f"Frecuencia de muestreo inválida: {fs} Hz.")

        self.fs = int(fs)
        nyq = 0.5 * self.fs

        self.lowcut = float(lowcut)
        self.highcut = float(min(highcut, 0.95 * nyq))
        if not (0.0 < self.lowcut < self.highcut < nyq):
            raise ValueError(
                f"Banda pasabanda inválida [{self.lowcut}, {self.highcut}] Hz para fs={self.fs} Hz."
            )

        self.order = int(order)
        # Filtro Butterworth pasabanda en formato SOS para máxima estabilidad numérica
        self.sos_band = signal.butter(
            N=self.order,
            Wn=[self.lowcut, self.highcut],
            btype="bandpass",
            fs=self.fs,
            output="sos",
        )
        self._band_min_len = 3 * (2 * self.sos_band.shape[0] + 1) + 1

        # Filtro muesca IIR Notch (50 Hz por defecto; desactivable con notch_freq=None)
        self.notch_freq = notch_freq
        self.notch_q = float(notch_q)
        if notch_freq is not None and 0.0 < float(notch_freq) < nyq:
            self.b_notch, self.a_notch = signal.iirnotch(
                w0=float(notch_freq),
                Q=self.notch_q,
                fs=self.fs,
            )
            self._notch_min_len = 3 * max(len(self.a_notch), len(self.b_notch)) + 1
        else:
            self.b_notch, self.a_notch = None, None
            self._notch_min_len = 0

    def apply_butterworth_bandpass(self, x: np.ndarray) -> np.ndarray:
        """
        Filtro Butterworth SOS de fase cero (sosfiltfilt) para eliminar artefactos
        de baja frecuencia y ruido de alta frecuencia sin distorsión de fase.
        """
        arr = np.asarray(x, dtype=np.float64).ravel()
        if arr.size <= self._band_min_len:
            return arr.copy()
        return signal.sosfiltfilt(self.sos_band, arr)

    def apply_notch_filter(self, x: np.ndarray) -> np.ndarray:
        """
        Filtro Notch IIR de fase cero (filtfilt) para atenuar interferencia de red eléctrica.
        """
        arr = np.asarray(x, dtype=np.float64).ravel()
        if self.b_notch is None or self.a_notch is None or arr.size <= self._notch_min_len:
            return arr.copy()
        return signal.filtfilt(self.b_notch, self.a_notch, arr)

    def preprocess_window(self, raw_window: np.ndarray) -> np.ndarray:
        """
        Cadena completa de acondicionamiento digital sobre la ventana temporal.
        """
        arr = np.asarray(raw_window, dtype=np.float64).ravel()
        if arr.size == 0:
            raise ValueError("La ventana de bioseñal está vacía.")
        if not np.all(np.isfinite(arr)):
            raise ValueError("La ventana de bioseñal contiene valores NaN o infinitos.")

        # 1. Remoción de la componente continua (offset DC)
        detrended = arr - np.mean(arr)
        # 2. Filtrado pasabanda SOS
        bandpassed = self.apply_butterworth_bandpass(detrended)
        # 3. Filtrado muesca (Notch)
        conditioned_signal = self.apply_notch_filter(bandpassed)
        return conditioned_signal

    def preprocess_record(self, record: dict) -> np.ndarray:
        """
        Acondiciona directamente un diccionario de registro generado por
        MendeleyIEMGDatasetLoader.build_structured_dataset().
        """
        rec_fs = int(record.get("target_fs", self.fs))
        if rec_fs != self.fs:
            raise ValueError(
                f"Frecuencia del registro '{record.get('filename', 'desconocido')}' ({rec_fs} Hz) "
                f"no coincide con el preprocesador ({self.fs} Hz)."
            )
        return self.preprocess_window(record["signal"])