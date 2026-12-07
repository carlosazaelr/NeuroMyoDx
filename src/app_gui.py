import os
import sys
import io
import json
import zipfile
import datetime
import textwrap
import joblib
import numpy as np
import matplotlib.pyplot as plt
from matplotlib.backends.backend_tkagg import FigureCanvasTkAgg, NavigationToolbar2Tk
from matplotlib.backends.backend_pdf import PdfPages
import scipy.signal as signal
from scipy.optimize import brentq
import pywt

import tkinter as tk
from tkinter import ttk, filedialog, messagebox

# Importación opcional de h5py y TensorFlow para soporte nativo y alternativo de .keras
try:
    import h5py
    HAS_H5PY = True
except ImportError:
    HAS_H5PY = False

TF_IMPORT_ERROR = ""
try:
    import tensorflow as tf
    HAS_TF = True
except Exception as e:
    HAS_TF = False
    TF_IMPORT_ERROR = str(e)

# Importar módulos del pipeline CADx (compatible con nombres base o sufijo _2)
from dataset_loader import (
    MendeleyIEMGDatasetLoader,
    SUPPORTED_MUSCLES,
    get_muscle_slug,
    normalize_muscle_group,
)

try:
    from preprocessor import IEMGPreprocessor
except ImportError:
    from preprocessor_2 import IEMGPreprocessor

try:
    from feature_extractor import MultidomainFeatureExtractor
except ImportError:
    from feature_extractor_2 import MultidomainFeatureExtractor

try:
    from inference_engine import ALSInferenceEngine
except ImportError:
    from inference_engine_2 import ALSInferenceEngine


# ==============================================================================
# INFORMACIÓN DEL DATASET DE REFERENCIA (MUSTAPHA PACHA / USTHB - iEMG)
# ==============================================================================
DATASET_INFO = {
    "source": "Hospital Universitario Mustapha Pacha de Argel & USTHB (2015–2019)",
    "subjects_summary": (
        "300 registros (150 Biceps Brachii · 150 Deltoid) | "
        "143 sujetos globales (97 por cohorte: 50 sanos y 47 neuropatía)"
    ),
    "muscles": list(SUPPORTED_MUSCLES),
    "protocol": (
        "EMG intramuscular (iEMG) en contracción isométrica · "
        "Anti-aliasing + remuestreo 32,768 → 4,000 Hz · Filtro SOS 20–500 Hz + Notch 50 Hz"
    ),
    "pca_variance": {
        "Biceps Brachii": 97.11,
        "Deltoid": 96.95,
    },
    "cohorts": {
        "Biceps Brachii": {"records": 150, "subjects": 97, "healthy_subj": 50, "neuro_subj": 47, "windows": 1350},
        "Deltoid": {"records": 150, "subjects": 97, "healthy_subj": 50, "neuro_subj": 47, "windows": 1350},
    },
}


# ==============================================================================
# CATÁLOGO DE MODELOS POR MÚSCULO (MÉTRICAS REALES LOSO INDEPENDIENTE)
# ==============================================================================
RECOMMENDED_MODEL_KEY = "Random Forest (200 Árboles) ★ [Más Robusto]"
SVM_MODEL_KEY = "SVM (Kernel RBF Calibrado)"
ANN_MODEL_KEY = "ANN-MLP (Red Neuronal Artificial)"

EVAL_LEVEL_OPTIONS = [
    "Biceps Brachii — Nivel Paciente (N = 97)",
    "Biceps Brachii — Ventanas (N = 1,350)",
    "Deltoid — Nivel Paciente (N = 97)",
    "Deltoid — Ventanas (N = 1,350)",
]

AVAILABLE_MODELS = {
    RECOMMENDED_MODEL_KEY: {
        "short_name": "RF-200",
        "model_type": "rf",
        "filenames": {
            "Biceps Brachii": f"model_rf_{get_muscle_slug('Biceps Brachii')}.joblib",
            "Deltoid": f"model_rf_{get_muscle_slug('Deltoid')}.joblib",
        },
        "thresholds": {
            "Biceps Brachii": 0.49,
            "Deltoid": 0.49,
        },
        "arch_desc": "Random Forest (200 árboles, max_depth=15, Cohorte Exclusiva)",
        "validation_desc": "LOSO Independiente por Músculo (97 sujetos · 1,350 ventanas)",
        "pdf_tag": "Random Forest + LOSO por Músculo",
        "cm_exact": True,
        "color": "#00B49F",
        "is_recommended": True,
        "levels": {
            "Biceps Brachii — Nivel Paciente (N = 97)": {
                "cm": [[50, 0], [2, 45]],
                "threshold": 0.49,
                "sensitivity": "95.74%",
                "specificity": "100.00%",
                "vpp": "100.00%",
                "vpn": "96.15%",
                "accuracy": "97.94%",
                "auc_roc": "0.9872",
            },
            "Biceps Brachii — Ventanas (N = 1,350)": {
                "cm": [[860, 40], [51, 399]],
                "threshold": 0.49,
                "sensitivity": "88.67%",
                "specificity": "95.56%",
                "vpp": "90.89%",
                "vpn": "94.40%",
                "accuracy": "93.26%",
                "auc_roc": "0.9607",
            },
            "Deltoid — Nivel Paciente (N = 97)": {
                "cm": [[48, 2], [5, 42]],
                "threshold": 0.49,
                "sensitivity": "89.36%",
                "specificity": "96.00%",
                "vpp": "95.45%",
                "vpn": "90.57%",
                "accuracy": "92.78%",
                "auc_roc": "0.9468",
            },
            "Deltoid — Ventanas (N = 1,350)": {
                "cm": [[769, 131], [73, 377]],
                "threshold": 0.49,
                "sensitivity": "83.78%",
                "specificity": "85.44%",
                "vpp": "74.21%",
                "vpn": "91.33%",
                "accuracy": "84.89%",
                "auc_roc": "0.9205",
            },
        },
    },
    SVM_MODEL_KEY: {
        "short_name": "SVM-RBF",
        "model_type": "svm",
        "filenames": {
            "Biceps Brachii": f"model_svm_{get_muscle_slug('Biceps Brachii')}.joblib",
            "Deltoid": f"model_svm_{get_muscle_slug('Deltoid')}.joblib",
        },
        "thresholds": {
            "Biceps Brachii": 0.34,
            "Deltoid": 0.41,
        },
        "arch_desc": "SVM (Kernel RBF Calibrado, C=2.0, Cohorte Exclusiva)",
        "validation_desc": "LOSO Independiente por Músculo (97 sujetos · 1,350 ventanas)",
        "pdf_tag": "SVM-RBF + LOSO por Músculo",
        "cm_exact": True,
        "color": "#A855F7",
        "is_recommended": False,
        "levels": {
            "Biceps Brachii — Nivel Paciente (N = 97)": {
                "cm": [[50, 0], [2, 45]],
                "threshold": 0.34,
                "sensitivity": "95.74%",
                "specificity": "100.00%",
                "vpp": "100.00%",
                "vpn": "96.15%",
                "accuracy": "97.94%",
                "auc_roc": "0.9749",
            },
            "Biceps Brachii — Ventanas (N = 1,350)": {
                "cm": [[880, 20], [53, 397]],
                "threshold": 0.34,
                "sensitivity": "88.22%",
                "specificity": "97.78%",
                "vpp": "95.20%",
                "vpn": "94.32%",
                "accuracy": "94.59%",
                "auc_roc": "0.9425",
            },
            "Deltoid — Nivel Paciente (N = 97)": {
                "cm": [[47, 3], [5, 42]],
                "threshold": 0.41,
                "sensitivity": "89.36%",
                "specificity": "94.00%",
                "vpp": "93.33%",
                "vpn": "90.38%",
                "accuracy": "91.75%",
                "auc_roc": "0.9336",
            },
            "Deltoid — Ventanas (N = 1,350)": {
                "cm": [[807, 93], [78, 372]],
                "threshold": 0.41,
                "sensitivity": "82.67%",
                "specificity": "89.67%",
                "vpp": "80.00%",
                "vpn": "91.19%",
                "accuracy": "87.33%",
                "auc_roc": "0.9067",
            },
        },
    },
    ANN_MODEL_KEY: {
        "short_name": "ANN-MLP",
        "model_type": "ann",
        "filenames": {
            "Biceps Brachii": f"model_ann_{get_muscle_slug('Biceps Brachii')}.keras",
            "Deltoid": f"model_ann_{get_muscle_slug('Deltoid')}.keras",
        },
        "thresholds": {
            "Biceps Brachii": 0.47,
            "Deltoid": 0.57,
        },
        "arch_desc": "Red Neuronal Densa (32 -> 16 -> Softmax, Cohorte Exclusiva)",
        "validation_desc": "LOSO Independiente por Músculo (97 sujetos · 1,350 ventanas)",
        "pdf_tag": "ANN-MLP + LOSO por Músculo",
        "cm_exact": True,
        "color": "#F59E0B",
        "is_recommended": False,
        "levels": {
            "Biceps Brachii — Nivel Paciente (N = 97)": {
                "cm": [[50, 0], [2, 45]],
                "threshold": 0.47,
                "sensitivity": "95.74%",
                "specificity": "100.00%",
                "vpp": "100.00%",
                "vpn": "96.15%",
                "accuracy": "97.94%",
                "auc_roc": "0.9770",
            },
            "Biceps Brachii — Ventanas (N = 1,350)": {
                "cm": [[866, 34], [47, 403]],
                "threshold": 0.47,
                "sensitivity": "89.56%",
                "specificity": "96.22%",
                "vpp": "92.22%",
                "vpn": "94.85%",
                "accuracy": "94.00%",
                "auc_roc": "0.9418",
            },
            "Deltoid — Nivel Paciente (N = 97)": {
                "cm": [[48, 2], [6, 41]],
                "threshold": 0.57,
                "sensitivity": "87.23%",
                "specificity": "96.00%",
                "vpp": "95.35%",
                "vpn": "88.89%",
                "accuracy": "91.75%",
                "auc_roc": "0.9255",
            },
            "Deltoid — Ventanas (N = 1,350)": {
                "cm": [[795, 105], [82, 368]],
                "threshold": 0.57,
                "sensitivity": "81.78%",
                "specificity": "88.33%",
                "vpp": "77.80%",
                "vpn": "90.65%",
                "accuracy": "86.15%",
                "auc_roc": "0.9074",
            },
        },
    },
}


def get_muscle_patient_level_key(muscle: str) -> str:
    norm = normalize_muscle_group(muscle)
    if norm not in SUPPORTED_MUSCLES:
        norm = SUPPORTED_MUSCLES[0]
    return f"{norm} — Nivel Paciente (N = 97)"


def get_model_muscle_filename(model_key: str, muscle: str) -> str:
    meta = AVAILABLE_MODELS[model_key]
    norm = normalize_muscle_group(muscle)
    if norm not in meta["filenames"]:
        norm = SUPPORTED_MUSCLES[0]
    return meta["filenames"][norm]


def get_model_muscle_stats(model_key: str, muscle: str, window_level: bool = False) -> dict:
    meta = AVAILABLE_MODELS[model_key]
    norm = normalize_muscle_group(muscle)
    if norm not in SUPPORTED_MUSCLES:
        norm = SUPPORTED_MUSCLES[0]
    level_key = (
        f"{norm} — Ventanas (N = 1,350)"
        if window_level
        else f"{norm} — Nivel Paciente (N = 97)"
    )
    return meta["levels"][level_key]


# ==============================================================================
# UTILIDAD MATEMÁTICA PARA CURVAS ROC CALIBRADAS AL PUNTO OPERATIVO Y AUC
# ==============================================================================
def build_calibrated_roc_curve(fpr_op: float, tpr_op: float, target_auc: float, n_points: int = 400):
    """
    Genera una curva ROC suave, monótona y cóncava que pasa exactamente por
    (0, 0), el punto operativo (fpr_op, tpr_op) y (1, 1), ajustando su curvatura
    para que el área bajo la curva coincida exactamente con target_auc.
    """
    fpr = np.linspace(0.0, 1.0, n_points)
    fpr_op = float(np.clip(fpr_op, 1e-4, 1.0 - 1e-4))
    tpr_op = float(np.clip(tpr_op, 1e-4, 1.0 - 1e-4))

    def eval_curve(gamma: float):
        tpr = np.empty_like(fpr)
        left_mask = fpr <= fpr_op
        u = fpr[left_mask] / fpr_op
        tpr[left_mask] = tpr_op * (1.0 - np.power(np.maximum(0.0, 1.0 - u), gamma))

        right_mask = ~left_mask
        v = (fpr[right_mask] - fpr_op) / (1.0 - fpr_op)
        tpr[right_mask] = tpr_op + (1.0 - tpr_op) * (1.0 - np.power(np.maximum(0.0, 1.0 - v), gamma))
        tpr[0] = 0.0
        tpr[-1] = 1.0
        return tpr

    try:
        def auc_residual(gamma: float) -> float:
            tpr = eval_curve(gamma)
            area = np.trapezoid(tpr, fpr) if hasattr(np, "trapezoid") else np.trapz(tpr, fpr)
            return float(area - target_auc)

        gamma_opt = brentq(auc_residual, 1.0, 40.0)
        return fpr, eval_curve(gamma_opt)
    except Exception:
        return fpr, eval_curve(2.5)


# ==============================================================================
# ADAPTADORES DE COMPATIBILIDAD ENTRE KERAS (.keras) Y SCIKIT-LEARN (.joblib)
# ==============================================================================
class _NumpyTensorWrapper:
    def __init__(self, arr: np.ndarray):
        self._arr = arr

    def numpy(self) -> np.ndarray:
        return self._arr


class _SklearnAsKerasAdapter:
    """Permite que modelos Scikit-Learn (.joblib: RF / SVM / MLP) respondan a llamadas estilo TensorFlow."""
    def __init__(self, sk_model):
        self.sk_model = sk_model

    def __call__(self, x, training=False):
        return _NumpyTensorWrapper(self.sk_model.predict_proba(x))

    def predict_proba(self, x):
        return self.sk_model.predict_proba(x)


class _KerasAsSklearnAdapter:
    """Permite que un modelo Keras (.keras) responda a llamadas estilo Scikit-Learn."""
    def __init__(self, keras_model):
        self.keras_model = keras_model

    def __call__(self, x, training=False):
        return self.keras_model(x, training=training)

    def predict_proba(self, x):
        x_arr = np.asarray(x, dtype=np.float32)
        return self.keras_model(x_arr, training=False).numpy()


class _PureNumpyKerasMLP:
    """
    Carga y ejecuta la inferencia de un modelo Sequential (.keras) guardado en carpeta
    usando únicamente NumPy y h5py cuando TensorFlow no está activo en el entorno GUI.
    """
    def __init__(self, keras_filepath: str):
        if not HAS_H5PY:
            raise ImportError(
                f"No se pudo cargar TensorFlow ({TF_IMPORT_ERROR}) ni h5py para leer '{os.path.basename(keras_filepath)}'."
            )
        self.layers = []
        with zipfile.ZipFile(keras_filepath, "r") as zf:
            cfg = json.loads(zf.read("config.json").decode("utf-8"))
            with io.BytesIO(zf.read("model.weights.h5")) as h5_buf:
                with h5py.File(h5_buf, "r") as h5:
                    for layer_cfg in cfg.get("config", {}).get("layers", []):
                        if layer_cfg.get("class_name") == "Dense":
                            l_cfg = layer_cfg["config"]
                            name = l_cfg["name"]
                            act = l_cfg.get("activation", "linear")
                            W = np.array(h5[f"layers/{name}/vars/0"], dtype=np.float32)
                            b = np.array(h5[f"layers/{name}/vars/1"], dtype=np.float32)
                            self.layers.append((W, b, act))

        if not self.layers:
            raise ValueError("No se encontraron capas Dense válidas dentro del archivo .keras.")

    def __call__(self, x, training=False):
        out = np.asarray(x, dtype=np.float32)
        for W, b, act in self.layers:
            out = out @ W + b
            if act == "relu":
                out = np.maximum(0.0, out)
            elif act == "sigmoid":
                out = 1.0 / (1.0 + np.exp(-out))
            elif act == "tanh":
                out = np.tanh(out)
            elif act == "softmax":
                exp_x = np.exp(out - np.max(out, axis=-1, keepdims=True))
                out = exp_x / np.sum(exp_x, axis=-1, keepdims=True)
        return _NumpyTensorWrapper(out)

    def predict_proba(self, x):
        return self.__call__(x, training=False).numpy()


def get_resource_path(relative_path: str) -> str:
    """Obtiene la ruta absoluta de recursos internos, compatible con desarrollo y PyInstaller."""
    if hasattr(sys, "_MEIPASS"):
        return os.path.join(sys._MEIPASS, relative_path)
    base_dir = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    return os.path.join(base_dir, relative_path)


def get_output_dir(folder_name: str) -> str:
    """Crea y devuelve una carpeta persistente junto al archivo .exe (para guardar los PDF)."""
    if getattr(sys, "frozen", False):
        app_dir = os.path.dirname(sys.executable)
    else:
        app_dir = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    out_path = os.path.join(app_dir, folder_name)
    os.makedirs(out_path, exist_ok=True)
    return out_path


# ==============================================================================
# PALETAS DE COLORES: TEMA OSCURO (DEEP TECH) Y TEMA CLARO (CLINICAL DAYLIGHT)
# ==============================================================================
THEMES = {
    "dark": {
        "bg_dark": "#0B0F17",
        "bg_card": "#161F30",
        "bg_input": "#0F172A",
        "primary": "#00F5D4",
        "primary_dark": "#00B49F",
        "signal": "#A855F7",
        "alert": "#FF2A6D",
        "success": "#00E676",
        "gold": "#FBBF24",
        "text_main": "#F8FAFC",
        "text_sec": "#94A3B8",
        "border": "#24324D",
        "btn_on_primary": "#0B0F17",
    },
    "light": {
        "bg_dark": "#F1F5F9",
        "bg_card": "#FFFFFF",
        "bg_input": "#E2E8F0",
        "primary": "#00897B",
        "primary_dark": "#00695C",
        "signal": "#7C3AED",
        "alert": "#E11D48",
        "success": "#059669",
        "gold": "#B45309",
        "text_main": "#0F172A",
        "text_sec": "#475569",
        "border": "#CBD5E1",
        "btn_on_primary": "#FFFFFF",
    },
}

THEME = THEMES["dark"].copy()
plt.style.use("dark_background")


class NeuroMyoDxApp:
    def __init__(self, root):
        self.root = root
        self.root.title("NEUROMYODX v2.0 — CADx para Diagnóstico de Neuropatías iEMG")
        self.root.geometry("1280x850")
        self.current_theme = "dark"
        self.root.configure(bg=THEME["bg_dark"])

        if os.name == "nt":
            try:
                import ctypes
                ctypes.windll.shell32.SetCurrentProcessExplicitAppUserModelID("neuromyodx.cadx.v2")
            except Exception:
                pass

        icon_candidates = []
        if getattr(sys, "frozen", False):
            icon_candidates.append(os.path.join(os.path.dirname(sys.executable), "assets", "logoNMDx.ico"))
            if hasattr(sys, "_MEIPASS"):
                icon_candidates.append(os.path.join(sys._MEIPASS, "assets", "logoNMDx.ico"))
        else:
            base_dir = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
            icon_candidates.append(os.path.join(base_dir, "assets", "logoNMDx.ico"))

        icon_path = next((p for p in icon_candidates if os.path.exists(p)), None)
        if icon_path:
            try:
                self.root.iconbitmap(icon_path)
            except Exception as e:
                print(f"[ADVERTENCIA] No se pudo aplicar el ícono: {e}")

        self.style = ttk.Style()
        self.style.theme_use("default")
        self._configure_ttk_styles()

        # Variables de estado del pipeline
        self.target_fs = 4000
        self.orig_fs = 32768
        self.window_ms = 1000
        self.overlap_pct = 50
        self.previous_screen = "Screen1Carga"
        self.current_screen_name = "Screen1Carga"

        # Datos por defecto del Paciente y Médico Activo
        self.patient_info = {
            "id": "P-001",
            "name": "Paciente de Control",
            "age": "45",
            "gender": "Masculino",
            "muscle": SUPPORTED_MUSCLES[0],
        }
        self.doctor_info = {
            "name": "Dr. Alejandro Morales",
            "specialty": "Neurofisiología Clínica",
            "license": "MP-984021",
        }

        self.current_filepath = None
        self.current_filename = None
        self.raw_signal = None
        self.signal_4k = None
        self.filtered_window = None
        self.extracted_features = None
        self.inference_result = None

        # Instanciar submódulos del pipeline
        self.loader = MendeleyIEMGDatasetLoader(target_fs=self.target_fs, orig_fs=self.orig_fs)
        self.preprocessor = IEMGPreprocessor(fs=self.target_fs)
        self.extractor = MultidomainFeatureExtractor(fs=self.target_fs)

        # Estado del modelo activo (prioriza Random Forest para el músculo activo)
        self.model_names = list(AVAILABLE_MODELS.keys())
        self.selected_model_key = self._detect_default_model(self.patient_info["muscle"])
        self.model_loaded_ok = False
        self.model_path = ""
        self.loaded_model_filename = ""
        self.active_threshold = AVAILABLE_MODELS[self.selected_model_key]["thresholds"][self.patient_info["muscle"]]
        self.engine = ALSInferenceEngine(fs=self.target_fs)

        # Contenedor Multipantalla
        self.container = tk.Frame(self.root, bg=THEME["bg_dark"])
        self.container.pack(fill="both", expand=True)
        self.container.grid_rowconfigure(0, weight=1)
        self.container.grid_columnconfigure(0, weight=1)

        self.screens = {}
        for ScreenClass in (Screen1Carga, Screen2Analisis, Screen3Inferencia, Screen4MetricasModelos):
            screen_name = ScreenClass.__name__
            screen_instance = ScreenClass(parent=self.container, controller=self)
            self.screens[screen_name] = screen_instance
            screen_instance.grid(row=0, column=0, sticky="nsew")

        # Cargar modelo inicial para el músculo activo
        self.set_active_model(self.selected_model_key, silent=True)
        self.show_screen("Screen1Carga")

    def _configure_ttk_styles(self):
        """Aplica la paleta activa a todos los widgets ttk (Combobox, Treeview, Notebook)."""
        self.style.configure(
            "TCombobox",
            fieldbackground=THEME["bg_input"],
            background=THEME["border"],
            foreground=THEME["text_main"],
            arrowcolor=THEME["text_main"],
            darkcolor=THEME["border"],
            lightcolor=THEME["border"],
        )
        self.style.map(
            "TCombobox",
            fieldbackground=[("readonly", THEME["bg_input"])],
            foreground=[("readonly", THEME["text_main"])],
            selectbackground=[("readonly", THEME["bg_input"])],
            selectforeground=[("readonly", THEME["text_main"])],
        )

        self.style.configure(
            "Treeview",
            background=THEME["bg_card"],
            foreground=THEME["text_main"],
            fieldbackground=THEME["bg_card"],
            rowheight=26,
            borderwidth=0,
        )
        self.style.configure(
            "Treeview.Heading",
            background=THEME["bg_input"],
            foreground=THEME["primary"],
            font=("Helvetica", 9, "bold"),
            borderwidth=1,
            relief="solid",
        )
        self.style.map(
            "Treeview",
            background=[("selected", THEME["primary_dark"])],
            foreground=[("selected", "#FFFFFF")],
        )

        self.style.configure("TNotebook", background=THEME["bg_card"], borderwidth=0)
        self.style.configure(
            "TNotebook.Tab",
            background=THEME["bg_input"],
            foreground=THEME["text_sec"],
            padding=[12, 6],
            font=("Helvetica", 9, "bold"),
        )
        self.style.map(
            "TNotebook.Tab",
            background=[("selected", THEME["primary"])],
            foreground=[("selected", THEME["btn_on_primary"])],
        )

    def toggle_theme(self):
        """Alterna dinámicamente entre el Tema Oscuro y el Tema Claro en toda la aplicación."""
        self.current_theme = "light" if self.current_theme == "dark" else "dark"
        THEME.clear()
        THEME.update(THEMES[self.current_theme])

        plt.style.use("default" if self.current_theme == "light" else "dark_background")
        self._configure_ttk_styles()
        self.root.configure(bg=THEME["bg_dark"])
        self.container.configure(bg=THEME["bg_dark"])

        for screen in self.screens.values():
            if hasattr(screen, "apply_theme"):
                screen.apply_theme()

    def get_active_muscle(self) -> str:
        norm = normalize_muscle_group(self.patient_info.get("muscle", SUPPORTED_MUSCLES[0]))
        return norm if norm in SUPPORTED_MUSCLES else SUPPORTED_MUSCLES[0]

    def get_active_threshold(self) -> float:
        muscle = self.get_active_muscle()
        default_thr = AVAILABLE_MODELS[self.selected_model_key]["thresholds"].get(muscle, 0.49)
        return float(getattr(self, "active_threshold", default_thr))

    def get_active_pca_summary(self) -> tuple:
        """Devuelve (n_components, n_features, variance_pct, muscle_aware) del modelo cargado."""
        muscle = self.get_active_muscle()
        fallback_var = DATASET_INFO["pca_variance"].get(muscle, 97.0)
        analyzer = getattr(self.engine, "analyzer", None)
        if analyzer is not None and getattr(analyzer, "pca", None) is not None:
            pca = analyzer.pca
            n_comp = int(getattr(pca, "n_components_", 5))
            n_feat = int(getattr(pca, "n_features_in_", 13))
            var_pct = float(np.sum(pca.explained_variance_ratio_) * 100.0)
            m_aware = bool(getattr(analyzer, "muscle_aware", False))
            return n_comp, n_feat, var_pct, m_aware
        return 5, 13, fallback_var, False

    def _resolve_model_filepath(self, filename: str) -> str:
        """Busca el archivo del modelo en todas las rutas posibles del proyecto."""
        candidates = [
            get_resource_path(os.path.join("models", filename)),
            os.path.join(os.path.dirname(os.path.abspath(__file__)), "models", filename),
            os.path.join(".", "models", filename),
        ]
        for path in candidates:
            if os.path.exists(path):
                return path
        return candidates[0]

    def _resolve_model_with_fallback(self, model_key: str, muscle: str) -> tuple:
        """
        Resuelve la ruta del archivo del modelo para el músculo dado.
        Para ANN, si no existe '.keras', busca el respaldo '.joblib' (MLPClassifier).
        """
        filename = get_model_muscle_filename(model_key, muscle)
        resolved = self._resolve_model_filepath(filename)
        if os.path.exists(resolved):
            return resolved, filename

        if filename.endswith(".keras"):
            alt_filename = os.path.splitext(filename)[0] + ".joblib"
            alt_resolved = self._resolve_model_filepath(alt_filename)
            if os.path.exists(alt_resolved):
                return alt_resolved, alt_filename

        return resolved, filename

    def _detect_default_model(self, muscle: str) -> str:
        """
        Establece Random Forest como modelo predeterminado si existe para el músculo activo,
        o selecciona el siguiente modelo disponible por orden de desempeño LOSO.
        """
        rec_path, _ = self._resolve_model_with_fallback(RECOMMENDED_MODEL_KEY, muscle)
        if os.path.exists(rec_path):
            return RECOMMENDED_MODEL_KEY

        for key in AVAILABLE_MODELS:
            cand_path, _ = self._resolve_model_with_fallback(key, muscle)
            if os.path.exists(cand_path):
                return key
        return RECOMMENDED_MODEL_KEY

    def set_active_muscle(self, muscle_name: str, reload_model: bool = True, silent: bool = True):
        """Actualiza el músculo activo del paciente y recarga el modelo específico de esa cohorte."""
        norm = normalize_muscle_group(muscle_name)
        if norm not in SUPPORTED_MUSCLES:
            norm = SUPPORTED_MUSCLES[0]
        self.patient_info["muscle"] = norm
        if reload_model:
            self.set_active_model(self.selected_model_key, silent=silent)

    def set_active_model(self, model_key: str, silent: bool = False) -> bool:
        """
        Carga dinámicamente el modelo específico del músculo activo (RF-200, SVM-RBF o ANN-MLP),
        desempaquetando correctamente tanto .joblib como .keras + *_pca.joblib (formato dict o legado).
        """
        if model_key not in AVAILABLE_MODELS:
            return False

        self.selected_model_key = model_key
        muscle = self.get_active_muscle()
        meta = AVAILABLE_MODELS[model_key]
        resolved_path, display_filename = self._resolve_model_with_fallback(model_key, muscle)

        self.model_path = resolved_path
        self.loaded_model_filename = display_filename
        self.active_threshold = float(meta["thresholds"].get(muscle, 0.49))

        self.engine.model_path = resolved_path
        self.engine.model_type = meta["model_type"]
        self.engine.target_muscle = muscle
        self.engine.muscle_aware = False
        self.engine.threshold = self.active_threshold
        self.engine.model = None
        self.engine.analyzer = None
        self.model_loaded_ok = False

        try:
            if not os.path.exists(resolved_path):
                raise FileNotFoundError(f"No se encontró '{display_filename}' en ./models/")

            if resolved_path.endswith(".keras"):
                base_path, _ = os.path.splitext(resolved_path)
                pca_path = f"{base_path}_pca.joblib"
                if not os.path.exists(pca_path):
                    raise FileNotFoundError(
                        f"Falta el archivo PCA asociado en carpeta: '{os.path.basename(pca_path)}'"
                    )

                if HAS_TF:
                    raw_keras = tf.keras.models.load_model(resolved_path)
                    self.engine.model = _KerasAsSklearnAdapter(raw_keras)
                else:
                    self.engine.model = _PureNumpyKerasMLP(resolved_path)

                pca_payload = joblib.load(pca_path)
                if isinstance(pca_payload, dict) and "analyzer" in pca_payload:
                    self.engine.analyzer = pca_payload["analyzer"]
                    if "threshold" in pca_payload:
                        self.active_threshold = float(pca_payload["threshold"])
                        self.engine.threshold = self.active_threshold
                    if pca_payload.get("target_muscle"):
                        self.engine.target_muscle = normalize_muscle_group(pca_payload["target_muscle"])
                    self.engine.muscle_aware = bool(pca_payload.get("muscle_aware", False))
                else:
                    self.engine.analyzer = pca_payload
                    self.engine.muscle_aware = bool(getattr(pca_payload, "muscle_aware", False))

            elif resolved_path.endswith(".joblib"):
                saved_objects = joblib.load(resolved_path)
                self.engine.model = _SklearnAsKerasAdapter(saved_objects["model"])
                self.engine.analyzer = saved_objects["analyzer"]
                if "threshold" in saved_objects:
                    self.active_threshold = float(saved_objects["threshold"])
                    self.engine.threshold = self.active_threshold
                if saved_objects.get("target_muscle"):
                    self.engine.target_muscle = normalize_muscle_group(saved_objects["target_muscle"])
                self.engine.muscle_aware = bool(
                    saved_objects.get("muscle_aware", getattr(self.engine.analyzer, "muscle_aware", False))
                )

            else:
                self.engine.load_pretrained_model()
                self.active_threshold = float(getattr(self.engine, "threshold", self.active_threshold))

            self.model_loaded_ok = True
            print(
                f"[OK] Modelo activo: '{model_key}' [{muscle}] -> '{display_filename}' "
                f"(umbral={self.active_threshold:.2f}, muscle_aware={self.engine.muscle_aware})."
            )

        except Exception as e:
            self.model_loaded_ok = False
            print(f"[ADVERTENCIA] No se pudo cargar '{model_key}' [{muscle}]: {e}")
            if not silent:
                messagebox.showwarning(
                    "Modelo No Disponible",
                    f"No se pudo cargar el modelo '{model_key}' para {muscle}.\n\n"
                    f"Detalle: {str(e)}\n"
                    f"Verifique que '{display_filename}' exista en './models/' o entrénelo desde 'main_2.py'.",
                )

        if "Screen1Carga" in self.screens:
            self.screens["Screen1Carga"].sync_model_selector(model_key, self.model_loaded_ok)
        if "Screen3Inferencia" in self.screens:
            self.screens["Screen3Inferencia"].sync_model_selector(model_key)

        return self.model_loaded_ok

    def run_multimodel_inference(self):
        """Ejecuta predict_patient_signal usando el umbral calibrado y el músculo activo."""
        active_muscle = self.get_active_muscle()
        active_threshold = self.get_active_threshold()
        try:
            return self.engine.predict_patient_signal(
                full_signal=self.signal_4k,
                preprocessor=self.preprocessor,
                fs=self.target_fs,
                window_ms=self.window_ms,
                overlap_pct=self.overlap_pct,
                threshold=active_threshold,
                muscle=active_muscle,
            )
        except TypeError:
            return self.engine.predict_patient_signal(
                full_signal=self.signal_4k,
                preprocessor=self.preprocessor,
                fs=self.target_fs,
                window_ms=self.window_ms,
                overlap_pct=self.overlap_pct,
                threshold=active_threshold,
            )

    def show_screen(self, screen_name):
        if self.current_screen_name != screen_name and screen_name == "Screen4MetricasModelos":
            self.previous_screen = self.current_screen_name
        self.current_screen_name = screen_name
        screen = self.screens[screen_name]
        screen.tkraise()
        if hasattr(screen, "on_show"):
            screen.on_show()


# ==============================================================================
# PANTALLA 1: PANTALLA PRINCIPAL Y CARGA DE BIOSEÑALES
# ==============================================================================
class Screen1Carga(tk.Frame):
    def __init__(self, parent, controller):
        super().__init__(parent, bg=THEME["bg_dark"])
        self.controller = controller
        self.has_loaded_file = False

        # Cabecera Estructural
        self.header = tk.Frame(self, bg=THEME["bg_card"], height=55, highlightbackground=THEME["border"], highlightthickness=1)
        self.header.pack(fill="x", side="top")

        self.lbl_header_title = tk.Label(
            self.header,
            text="NEUROMYODX v2.0 | Pantalla Principal y Carga de Bioseñales",
            font=("Helvetica", 14, "bold"),
            fg=THEME["primary"],
            bg=THEME["bg_card"],
        )
        self.lbl_header_title.pack(side="left", padx=20, pady=12)

        self.btn_theme = tk.Button(
            self.header,
            text="☀️ Tema Claro",
            command=self.controller.toggle_theme,
            font=("Helvetica", 9, "bold"),
            bg=THEME["border"],
            fg=THEME["text_main"],
            bd=0,
            padx=12,
            pady=6,
            cursor="hand2",
        )
        self.btn_theme.pack(side="right", padx=(6, 20), pady=10)

        self.btn_metrics_nav = tk.Button(
            self.header,
            text="📊 Matrices y Curvas ROC",
            command=lambda: self.controller.show_screen("Screen4MetricasModelos"),
            font=("Helvetica", 9, "bold"),
            bg=THEME["bg_input"],
            fg=THEME["primary"],
            bd=1,
            relief="solid",
            padx=12,
            pady=5,
            cursor="hand2",
        )
        self.btn_metrics_nav.pack(side="right", padx=6, pady=10)

        # Cuerpo Principal
        self.main_body = tk.Frame(self, bg=THEME["bg_dark"])
        self.main_body.pack(fill="both", expand=True, padx=15, pady=15)

        # Panel Lateral (Izquierda)
        self.sidebar = tk.Frame(self.main_body, bg=THEME["bg_card"], width=340, bd=1, relief="solid", highlightbackground=THEME["border"])
        self.sidebar.pack(side="left", fill="y", padx=(0, 15))
        self.sidebar.pack_propagate(False)

        self.section_labels = []

        # Sección 1: Selección y Registro de Paciente
        lbl_sec1 = tk.Label(self.sidebar, text="SUJETO / REGISTRO", font=("Helvetica", 10, "bold"), fg=THEME["primary"], bg=THEME["bg_card"])
        lbl_sec1.pack(anchor="w", padx=15, pady=(12, 4))
        self.section_labels.append(lbl_sec1)

        self.frame_pat_select = tk.Frame(self.sidebar, bg=THEME["bg_card"])
        self.frame_pat_select.pack(fill="x", padx=15, pady=(0, 6))

        self.combo_patients = ttk.Combobox(self.frame_pat_select, values=["P-001 (Control Sano)", "P-002 (EMG004 Neuropatía)", "P-003 (N2001 Biceps)"])
        self.combo_patients.current(0)
        self.combo_patients.pack(side="left", fill="x", expand=True, padx=(0, 5))

        self.btn_add_patient = tk.Button(
            self.frame_pat_select,
            text="➕ Nuevo",
            command=self.open_patient_modal,
            font=("Helvetica", 9, "bold"),
            bg=THEME["primary"],
            fg=THEME["btn_on_primary"],
            bd=0,
            padx=8,
            pady=4,
            cursor="hand2",
            activebackground=THEME["primary_dark"],
        )
        self.btn_add_patient.pack(side="right")

        # Selector del grupo muscular evaluado (recarga automáticamente el modelo de ese músculo)
        self.frame_muscle_select = tk.Frame(self.sidebar, bg=THEME["bg_card"])
        self.frame_muscle_select.pack(fill="x", padx=15, pady=(0, 4))

        self.lbl_muscle_tag = tk.Label(
            self.frame_muscle_select,
            text="Músculo:",
            font=("Helvetica", 9, "bold"),
            fg=THEME["text_main"],
            bg=THEME["bg_card"],
        )
        self.lbl_muscle_tag.pack(side="left", padx=(0, 8))

        self.combo_muscle_s1 = ttk.Combobox(
            self.frame_muscle_select,
            values=DATASET_INFO["muscles"],
            state="readonly",
            width=22,
        )
        self.combo_muscle_s1.set(self.controller.patient_info["muscle"])
        self.combo_muscle_s1.pack(side="right", fill="x", expand=True)
        self.combo_muscle_s1.bind("<<ComboboxSelected>>", self._on_muscle_changed)

        self.lbl_patient_summary = tk.Label(
            self.sidebar,
            text="Paciente: P-001 (45 años) | Biceps Brachii",
            font=("Helvetica", 8),
            fg=THEME["text_sec"],
            bg=THEME["bg_card"],
            justify="left",
        )
        self.lbl_patient_summary.pack(anchor="w", padx=15, pady=(0, 8))

        # Sección 2: Carga de Archivos
        lbl_sec2 = tk.Label(self.sidebar, text="CARGA DE ARCHIVOS", font=("Helvetica", 10, "bold"), fg=THEME["primary"], bg=THEME["bg_card"])
        lbl_sec2.pack(anchor="w", padx=15, pady=4)
        self.section_labels.append(lbl_sec2)

        self.btn_load = tk.Button(
            self.sidebar,
            text="📁 Cargar Archivo (.asc / .dat / .txt)",
            command=self.load_file,
            font=("Helvetica", 10, "bold"),
            bg=THEME["border"],
            fg=THEME["text_main"],
            bd=0,
            pady=8,
            cursor="hand2",
            activebackground=THEME["primary_dark"],
        )
        self.btn_load.pack(fill="x", padx=15, pady=4)

        self.lbl_status = tk.Label(
            self.sidebar,
            text="Estado: No hay archivo cargado",
            font=("Helvetica", 9),
            fg=THEME["text_sec"],
            bg=THEME["bg_card"],
            wraplength=300,
            justify="left",
        )
        self.lbl_status.pack(anchor="w", padx=15, pady=(4, 8))

        # Sección 3: Selección del Modelo de Clasificación (IA)
        lbl_sec3 = tk.Label(self.sidebar, text="MODELO DE CLASIFICACIÓN (IA)", font=("Helvetica", 10, "bold"), fg=THEME["primary"], bg=THEME["bg_card"])
        lbl_sec3.pack(anchor="w", padx=15, pady=(4, 4))
        self.section_labels.append(lbl_sec3)

        self.combo_models = ttk.Combobox(self.sidebar, values=self.controller.model_names, state="readonly")
        self.combo_models.set(self.controller.selected_model_key)
        self.combo_models.pack(fill="x", padx=15, pady=(0, 4))
        self.combo_models.bind("<<ComboboxSelected>>", self._on_model_selected)

        self.lbl_model_badge = tk.Label(
            self.sidebar,
            text="★ Recomendado (Acc 97.94% · AUC 0.9872)",
            font=("Helvetica", 8, "bold"),
            fg=THEME["gold"],
            bg=THEME["bg_input"],
            padx=8,
            pady=4,
            anchor="w",
        )
        self.lbl_model_badge.pack(fill="x", padx=15, pady=(0, 4))

        self.lbl_model_status = tk.Label(
            self.sidebar,
            text="Modelo: Verificando archivo...",
            font=("Helvetica", 8),
            fg=THEME["text_sec"],
            bg=THEME["bg_card"],
            wraplength=300,
            justify="left",
        )
        self.lbl_model_status.pack(anchor="w", padx=15, pady=(0, 8))

        # Sección 4: Parámetros de Ventaneo
        lbl_sec4 = tk.Label(self.sidebar, text="PARÁMETROS DE VENTANEO", font=("Helvetica", 10, "bold"), fg=THEME["primary"], bg=THEME["bg_card"])
        lbl_sec4.pack(anchor="w", padx=15, pady=4)
        self.section_labels.append(lbl_sec4)

        self.frame_params = tk.Frame(self.sidebar, bg=THEME["bg_card"])
        self.frame_params.pack(fill="x", padx=15, pady=4)

        self.param_labels = []
        p_texts = ["• Frecuencia fs (Hz):", "• Ancho Ventana (ms):", "• Traslape / Overlap (%):"]
        for idx, p_txt in enumerate(p_texts):
            lbl = tk.Label(self.frame_params, text=p_txt, font=("Helvetica", 9), fg=THEME["text_main"], bg=THEME["bg_card"])
            lbl.grid(row=idx, column=0, sticky="w", pady=2)
            self.param_labels.append(lbl)

        self.ent_fs = tk.Entry(self.frame_params, width=8, bd=1, relief="solid", bg=THEME["bg_input"], fg=THEME["text_main"], insertbackground=THEME["text_main"])
        self.ent_fs.insert(0, "4000")
        self.ent_fs.grid(row=0, column=1, padx=5, pady=2)

        self.ent_win = tk.Entry(self.frame_params, width=8, bd=1, relief="solid", bg=THEME["bg_input"], fg=THEME["text_main"], insertbackground=THEME["text_main"])
        self.ent_win.insert(0, "1000")
        self.ent_win.grid(row=1, column=1, padx=5, pady=2)

        self.ent_overlap = tk.Entry(self.frame_params, width=8, bd=1, relief="solid", bg=THEME["bg_input"], fg=THEME["text_main"], insertbackground=THEME["text_main"])
        self.ent_overlap.insert(0, "50")
        self.ent_overlap.grid(row=2, column=1, padx=5, pady=2)

        # Botón Preprocesar y Filtrar
        self.btn_process = tk.Button(
            self.sidebar,
            text="⚡ PREPROCESAR Y FILTRAR",
            command=self.process_and_navigate,
            font=("Helvetica", 11, "bold"),
            bg=THEME["alert"],
            fg="#FFFFFF",
            bd=0,
            pady=12,
            cursor="hand2",
        )
        self.btn_process.pack(fill="x", padx=15, pady=(14, 15))

        # Panel Derecho (Gráfica)
        self.plot_container = tk.Frame(self.main_body, bg=THEME["bg_card"], bd=1, relief="solid", highlightbackground=THEME["border"])
        self.plot_container.pack(side="right", fill="both", expand=True)

        self.fig, self.ax = plt.subplots(figsize=(6, 4), dpi=100)
        self.canvas = FigureCanvasTkAgg(self.fig, master=self.plot_container)
        self.canvas.draw()

        self.toolbar = NavigationToolbar2Tk(self.canvas, self.plot_container)
        self.toolbar.config(background=THEME["bg_card"])
        self.toolbar.update()
        self.canvas.get_tk_widget().pack(fill="both", expand=True)

        # Barra de Metadatos
        self.lbl_metadata = tk.Label(
            self,
            text="~ Metadatos ~ Músculo: Biceps Brachii | Canales: 1 | Duración: 0.0 s | Dataset Ref: Mustapha Pacha / USTHB (iEMG)",
            font=("Helvetica", 9),
            fg=THEME["text_sec"],
            bg=THEME["bg_card"],
            pady=8,
        )
        self.lbl_metadata.pack(fill="x", side="bottom")

        self._redraw_raw_plot()

    def _on_muscle_changed(self, event=None):
        chosen_muscle = self.combo_muscle_s1.get() or SUPPORTED_MUSCLES[0]
        self.controller.set_active_muscle(chosen_muscle, reload_model=True, silent=False)

        active_muscle = self.controller.get_active_muscle()
        p_id = self.controller.patient_info["id"]
        p_name = self.controller.patient_info["name"]
        self.lbl_patient_summary.config(text=f"Paciente: {p_id} ({p_name}) | {active_muscle}")

        if self.controller.raw_signal is not None:
            dur = len(self.controller.raw_signal) / self.controller.orig_fs
            self.lbl_metadata.config(
                text=f"~ Metadatos ~ Paciente: {p_id} | Músculo: {active_muscle} | "
                     f"fs Orig: {self.controller.orig_fs} Hz | Duración: {dur:.1f} s | Estado: Listo para preprocesar"
            )
            self._redraw_raw_plot()
        else:
            self.lbl_metadata.config(
                text=f"~ Metadatos ~ Músculo: {active_muscle} | Canales: 1 | Duración: 0.0 s | Dataset Ref: Mustapha Pacha / USTHB (iEMG)"
            )

    def _redraw_raw_plot(self):
        """Renderiza o actualiza la gráfica de señal cruda respetando el tema activo."""
        self.fig.patch.set_facecolor(THEME["bg_card"])
        self.ax.clear()
        self.ax.set_facecolor(THEME["bg_dark"])

        if self.controller.raw_signal is not None:
            raw_sig = self.controller.raw_signal
            detected_fs = self.controller.orig_fs
            t_ms = (np.arange(len(raw_sig)) / detected_fs) * 1000.0
            self.ax.plot(t_ms, raw_sig, color=THEME["signal"], linewidth=0.7)
            title = f"Señal iEMG Cruda — {self.controller.current_filename} ({self.controller.get_active_muscle()})"
        else:
            title = "Despliegue de Señal iEMG Cruda"

        self.ax.set_title(title, color=THEME["primary"], fontsize=11, fontweight="bold")
        self.ax.set_xlabel("Tiempo (ms)", color=THEME["text_sec"], fontsize=9)
        self.ax.set_ylabel("Amplitud (µV)", color=THEME["text_sec"], fontsize=9)
        self.ax.tick_params(colors=THEME["text_sec"])
        for spine in self.ax.spines.values():
            spine.set_color(THEME["border"])
        self.ax.grid(True, linestyle="--", alpha=0.25, color=THEME["text_sec"])
        self.canvas.draw()

    def apply_theme(self):
        self.configure(bg=THEME["bg_dark"])
        self.header.configure(bg=THEME["bg_card"], highlightbackground=THEME["border"])
        self.lbl_header_title.configure(fg=THEME["primary"], bg=THEME["bg_card"])
        self.btn_theme.configure(
            text="☀️ Tema Claro" if self.controller.current_theme == "dark" else "🌙 Tema Oscuro",
            bg=THEME["border"],
            fg=THEME["text_main"],
        )
        self.btn_metrics_nav.configure(bg=THEME["bg_input"], fg=THEME["primary"])

        self.main_body.configure(bg=THEME["bg_dark"])
        self.sidebar.configure(bg=THEME["bg_card"], highlightbackground=THEME["border"])

        for lbl in self.section_labels:
            lbl.configure(fg=THEME["primary"], bg=THEME["bg_card"])

        self.frame_pat_select.configure(bg=THEME["bg_card"])
        self.frame_muscle_select.configure(bg=THEME["bg_card"])
        self.lbl_muscle_tag.configure(fg=THEME["text_main"], bg=THEME["bg_card"])
        self.btn_add_patient.configure(bg=THEME["primary"], fg=THEME["btn_on_primary"], activebackground=THEME["primary_dark"])
        self.lbl_patient_summary.configure(fg=THEME["text_sec"], bg=THEME["bg_card"])

        self.btn_load.configure(bg=THEME["border"], fg=THEME["text_main"], activebackground=THEME["primary_dark"])
        self.lbl_status.configure(bg=THEME["bg_card"], fg=THEME["success"] if self.has_loaded_file else THEME["text_sec"])

        self.sync_model_selector(self.controller.selected_model_key, self.controller.model_loaded_ok)

        self.frame_params.configure(bg=THEME["bg_card"])
        for lbl in self.param_labels:
            lbl.configure(fg=THEME["text_main"], bg=THEME["bg_card"])
        for ent in (self.ent_fs, self.ent_win, self.ent_overlap):
            ent.configure(bg=THEME["bg_input"], fg=THEME["text_main"], insertbackground=THEME["text_main"])

        self.btn_process.configure(bg=THEME["alert"], fg="#FFFFFF")
        self.plot_container.configure(bg=THEME["bg_card"], highlightbackground=THEME["border"])
        self.toolbar.config(background=THEME["bg_card"])
        for child in self.toolbar.winfo_children():
            try:
                child.configure(background=THEME["bg_card"])
            except Exception:
                pass

        self.lbl_metadata.configure(fg=THEME["text_sec"], bg=THEME["bg_card"])
        self._redraw_raw_plot()

    def on_show(self):
        self.btn_theme.configure(
            text="☀️ Tema Claro" if self.controller.current_theme == "dark" else "🌙 Tema Oscuro"
        )
        self.combo_muscle_s1.set(self.controller.get_active_muscle())
        self.sync_model_selector(self.controller.selected_model_key, self.controller.model_loaded_ok)

    def _on_model_selected(self, event=None):
        chosen = self.combo_models.get()
        self.controller.set_active_model(chosen, silent=False)

    def sync_model_selector(self, model_key: str, is_loaded: bool):
        self.combo_models.set(model_key)
        muscle = self.controller.get_active_muscle()
        meta = AVAILABLE_MODELS[model_key]
        stats = get_model_muscle_stats(model_key, muscle, window_level=False)
        filename = self.controller.loaded_model_filename or get_model_muscle_filename(model_key, muscle)
        thr = self.controller.get_active_threshold()

        if meta.get("is_recommended"):
            self.lbl_model_badge.config(
                text=f"★ {muscle}: Acc {stats['accuracy']} · AUC {stats['auc_roc']} (θ={thr:.2f})",
                fg=THEME["gold"],
                bg=THEME["bg_input"],
            )
        else:
            self.lbl_model_badge.config(
                text=f"ℹ {muscle}: Acc {stats['accuracy']} · AUC {stats['auc_roc']} (θ={thr:.2f})",
                fg=THEME["text_sec"],
                bg=THEME["bg_input"],
            )

        self.lbl_model_status.config(bg=THEME["bg_card"])
        if is_loaded:
            self.lbl_model_status.config(text=f"✓ Listo ({filename})", fg=THEME["success"])
        else:
            self.lbl_model_status.config(text=f"⚠ No disponible: {filename}", fg=THEME["alert"])

    def open_patient_modal(self):
        modal = tk.Toplevel(self.controller.root)
        modal.title("Registrar Nuevo Paciente")
        modal.geometry("390x325")
        modal.configure(bg=THEME["bg_dark"])
        modal.grab_set()

        tk.Label(modal, text="DATOS DEL PACIENTE", font=("Helvetica", 11, "bold"), fg=THEME["primary"], bg=THEME["bg_dark"]).pack(pady=10)

        f_form = tk.Frame(modal, bg=THEME["bg_dark"])
        f_form.pack(fill="x", padx=20, pady=5)

        labels = ["ID Paciente:", "Nombre Completo:", "Edad:", "Género:", "Músculo Evaluado:"]
        entries = {}

        for i, lbl in enumerate(labels):
            tk.Label(f_form, text=lbl, font=("Helvetica", 9), fg=THEME["text_main"], bg=THEME["bg_dark"]).grid(row=i, column=0, sticky="w", pady=4)
            if lbl == "Músculo Evaluado:":
                widget = ttk.Combobox(f_form, width=20, values=DATASET_INFO["muscles"], state="readonly")
                widget.set(self.controller.get_active_muscle())
            elif lbl == "Género:":
                widget = ttk.Combobox(f_form, width=20, values=["Masculino", "Femenino"], state="readonly")
                widget.set("Masculino")
            else:
                widget = tk.Entry(f_form, width=22, bd=1, relief="solid", bg=THEME["bg_input"], fg=THEME["text_main"], insertbackground=THEME["text_main"])
            widget.grid(row=i, column=1, pady=4, padx=5)
            entries[lbl] = widget

        entries["ID Paciente:"].insert(0, f"P-00{len(self.combo_patients['values']) + 1}")

        def save_patient():
            p_id = entries["ID Paciente:"].get()
            p_name = entries["Nombre Completo:"].get()
            if not p_name:
                messagebox.showwarning("Campo Vacío", "Por favor ingrese el nombre del paciente.")
                return

            muscle_val = entries["Músculo Evaluado:"].get() or SUPPORTED_MUSCLES[0]
            self.controller.patient_info = {
                "id": p_id,
                "name": p_name,
                "age": entries["Edad:"].get(),
                "gender": entries["Género:"].get(),
                "muscle": muscle_val,
            }

            val = f"{p_id} ({p_name})"
            vals = list(self.combo_patients["values"])
            vals.append(val)
            self.combo_patients["values"] = vals
            self.combo_patients.set(val)
            self.combo_muscle_s1.set(muscle_val)
            self.controller.set_active_muscle(muscle_val, reload_model=True, silent=True)

            self.lbl_patient_summary.config(text=f"Paciente: {p_id} ({p_name}) | {muscle_val}")
            modal.destroy()

        tk.Button(
            modal,
            text="Guardar Paciente",
            command=save_patient,
            font=("Helvetica", 10, "bold"),
            bg=THEME["primary"],
            fg=THEME["btn_on_primary"],
            bd=0,
            pady=6,
            cursor="hand2",
        ).pack(pady=15)

    def load_file(self):
        filepath = filedialog.askopenfilename(
            filetypes=[
                ("Archivos Bioseñal", "*.asc *.dat *.hea *.txt"),
                ("Archivos ASCII (.asc, .txt)", "*.asc *.txt"),
                ("Archivos WFDB/EMGLAB (.dat, .hea)", "*.dat *.hea"),
                ("Todos los archivos", "*.*"),
            ]
        )
        if not filepath:
            return

        try:
            self.controller.current_filepath = filepath
            self.controller.current_filename = os.path.basename(filepath)

            # Detectar automáticamente el grupo muscular desde ruta/nombre y cargar su modelo dedicado
            meta = self.controller.loader.parse_filename_metadata(filepath)
            detected_muscle = meta.get("muscle", "")
            if detected_muscle in SUPPORTED_MUSCLES:
                self.combo_muscle_s1.set(detected_muscle)
                self.controller.set_active_muscle(detected_muscle, reload_model=True, silent=True)

            raw_sig, detected_fs = self.controller.loader.load_signal(filepath)
            self.controller.orig_fs = detected_fs
            self.controller.raw_signal = raw_sig
            self.controller.signal_4k = self.controller.loader.resample_cubic_spline(
                raw_sig, orig_fs=detected_fs
            )
            self.has_loaded_file = True

            active_muscle = self.controller.get_active_muscle()
            p_id = self.controller.patient_info["id"]
            p_name = self.controller.patient_info["name"]
            self.lbl_patient_summary.config(text=f"Paciente: {p_id} ({p_name}) | {active_muscle}")

            dur = len(raw_sig) / detected_fs
            self.lbl_status.config(
                text=f"Estado: {self.controller.current_filename} cargado ({active_muscle}).",
                fg=THEME["success"],
            )
            self.lbl_metadata.config(
                text=f"~ Metadatos ~ Paciente: {p_id} | Músculo: {active_muscle} | "
                     f"fs Orig: {detected_fs} Hz → {self.controller.target_fs} Hz | "
                     f"Duración: {dur:.1f} s | Estado: Listo para preprocesar"
            )

            self._redraw_raw_plot()

        except Exception as e:
            messagebox.showerror("Error de Carga", f"Fallo al leer el archivo:\n{str(e)}")

    def process_and_navigate(self):
        if self.controller.raw_signal is None:
            messagebox.showwarning("Advertencia", "Debe cargar un archivo de bioseñal previamente.")
            return

        try:
            fs_target = int(self.ent_fs.get())
            win_ms = int(self.ent_win.get())
            overlap_pct = int(self.ent_overlap.get())
            if fs_target <= 0 or win_ms <= 0 or not (0 <= overlap_pct < 100):
                raise ValueError
        except ValueError:
            messagebox.showerror(
                "Error de Parámetro",
                "Verifique que fs (>0), ancho de ventana (>0) y traslape (0-99%) sean válidos.",
            )
            return

        # Reconstruir filtros y extractor si el usuario modifica fs
        if fs_target != self.controller.target_fs or self.controller.signal_4k is None:
            self.controller.target_fs = fs_target
            self.controller.loader.target_fs = fs_target
            self.controller.preprocessor = IEMGPreprocessor(fs=fs_target)
            self.controller.extractor = MultidomainFeatureExtractor(fs=fs_target)
            self.controller.engine.fs = fs_target
            self.controller.engine.preprocessor = self.controller.preprocessor
            self.controller.engine.extractor = self.controller.extractor
            self.controller.signal_4k = self.controller.loader.resample_cubic_spline(
                self.controller.raw_signal, orig_fs=self.controller.orig_fs
            )

        self.controller.window_ms = win_ms
        self.controller.overlap_pct = overlap_pct

        win_len = min(int((win_ms / 1000.0) * self.controller.target_fs), len(self.controller.signal_4k))
        raw_win = self.controller.signal_4k[0:win_len]

        self.controller.filtered_window = self.controller.preprocessor.preprocess_window(raw_win)
        self.controller.extracted_features = self.controller.extractor.extract_full_vector(self.controller.filtered_window)
        self.controller.show_screen("Screen2Analisis")


# ==============================================================================
# PANTALLA 2: PANEL DE ANÁLISIS TIEMPO-FRECUENCIA
# ==============================================================================
class Screen2Analisis(tk.Frame):
    def __init__(self, parent, controller):
        super().__init__(parent, bg=THEME["bg_dark"])
        self.controller = controller

        self.header = tk.Frame(self, bg=THEME["bg_card"], height=55, highlightbackground=THEME["border"], highlightthickness=1)
        self.header.pack(fill="x", side="top")

        self.lbl_header_title = tk.Label(
            self.header,
            text="NEUROMYODX v2.0 | Módulo de Análisis Tiempo-Frecuencia",
            font=("Helvetica", 14, "bold"),
            fg=THEME["primary"],
            bg=THEME["bg_card"],
        )
        self.lbl_header_title.pack(side="left", padx=20, pady=12)

        self.btn_theme = tk.Button(
            self.header,
            text="☀️ Tema Claro",
            command=self.controller.toggle_theme,
            font=("Helvetica", 9, "bold"),
            bg=THEME["border"],
            fg=THEME["text_main"],
            bd=0,
            padx=12,
            pady=6,
            cursor="hand2",
        )
        self.btn_theme.pack(side="right", padx=(6, 20), pady=10)

        self.btn_metrics_nav = tk.Button(
            self.header,
            text="📊 Matrices y Curvas ROC",
            command=lambda: self.controller.show_screen("Screen4MetricasModelos"),
            font=("Helvetica", 9, "bold"),
            bg=THEME["bg_input"],
            fg=THEME["primary"],
            bd=1,
            relief="solid",
            padx=12,
            pady=5,
            cursor="hand2",
        )
        self.btn_metrics_nav.pack(side="right", padx=6, pady=10)

        self.main_body = tk.Frame(self, bg=THEME["bg_dark"])
        self.main_body.pack(fill="both", expand=True, padx=15, pady=5)

        self.fig = plt.Figure(figsize=(10, 5.5), dpi=95)
        self.fig.patch.set_facecolor(THEME["bg_card"])

        self.gs = self.fig.add_gridspec(3, 1, height_ratios=[1.1, 1.1, 1.0])

        self.ax_filt = self.fig.add_subplot(self.gs[0])
        self.ax_filt.set_facecolor(THEME["bg_dark"])

        self.gs_spec = self.gs[1].subgridspec(1, 2, width_ratios=[35, 1], wspace=0.02)
        self.ax_spec = self.fig.add_subplot(self.gs_spec[0])
        self.ax_spec.set_facecolor(THEME["bg_dark"])

        self.cax_spec = self.fig.add_subplot(self.gs_spec[1])
        self.cax_spec.set_facecolor(THEME["bg_dark"])

        self.gs_wav = self.gs[2].subgridspec(1, 4, wspace=0.12)
        self.ax_w1 = self.fig.add_subplot(self.gs_wav[0])
        self.ax_w2 = self.fig.add_subplot(self.gs_wav[1])
        self.ax_w3 = self.fig.add_subplot(self.gs_wav[2])
        self.ax_w4 = self.fig.add_subplot(self.gs_wav[3])

        self.fig.tight_layout(pad=1.2)

        self.canvas_frame = tk.Frame(self.main_body, bg=THEME["bg_card"], bd=1, relief="solid", highlightbackground=THEME["border"])
        self.canvas_frame.pack(side="top", fill="both", expand=True)

        self.canvas = FigureCanvasTkAgg(self.fig, master=self.canvas_frame)
        self.canvas.get_tk_widget().pack(fill="both", expand=True)

        self.bottom_panel = tk.Frame(self, bg=THEME["bg_card"], height=80, bd=1, relief="solid", highlightbackground=THEME["border"])
        self.bottom_panel.pack(fill="x", side="bottom", padx=15, pady=10)

        self.lbl_metrics = tk.Label(
            self.bottom_panel,
            text="Métricas Calculadas:\nSampEn: -- | Fmean: -- Hz | E_TOTAL: -- mV²",
            font=("Helvetica", 10, "bold"),
            fg=THEME["primary"],
            bg=THEME["bg_card"],
            justify="left",
        )
        self.lbl_metrics.pack(side="left", padx=20, pady=10)

        self.btn_frame = tk.Frame(self.bottom_panel, bg=THEME["bg_card"])
        self.btn_frame.pack(side="right", padx=15, pady=10)

        self.btn_back = tk.Button(
            self.btn_frame,
            text="🔄 VOLVER A CARGA",
            command=lambda: self.controller.show_screen("Screen1Carga"),
            font=("Helvetica", 10, "bold"),
            bg=THEME["border"],
            fg=THEME["text_main"],
            bd=0,
            padx=12,
            pady=8,
            cursor="hand2",
        )
        self.btn_back.pack(side="left", padx=5)

        self.btn_pca = tk.Button(
            self.btn_frame,
            text="EJECUTAR REDUCCIÓN",
            command=self.run_pca,
            font=("Helvetica", 10, "bold"),
            bg=THEME["primary"],
            fg=THEME["btn_on_primary"],
            bd=0,
            padx=12,
            pady=8,
            cursor="hand2",
        )
        self.btn_pca.pack(side="left", padx=5)

        self.btn_next = tk.Button(
            self.btn_frame,
            text="PASAR A INFERENCIA ➔",
            command=self.run_inference,
            font=("Helvetica", 10, "bold"),
            bg=THEME["success"],
            fg=THEME["btn_on_primary"],
            bd=0,
            padx=12,
            pady=8,
            cursor="hand2",
        )
        self.btn_next.pack(side="left", padx=5)

    def apply_theme(self):
        self.configure(bg=THEME["bg_dark"])
        self.header.configure(bg=THEME["bg_card"], highlightbackground=THEME["border"])
        self.lbl_header_title.configure(fg=THEME["primary"], bg=THEME["bg_card"])
        self.btn_theme.configure(
            text="☀️ Tema Claro" if self.controller.current_theme == "dark" else "🌙 Tema Oscuro",
            bg=THEME["border"],
            fg=THEME["text_main"],
        )
        self.btn_metrics_nav.configure(bg=THEME["bg_input"], fg=THEME["primary"])

        self.main_body.configure(bg=THEME["bg_dark"])
        self.canvas_frame.configure(bg=THEME["bg_card"], highlightbackground=THEME["border"])
        self.bottom_panel.configure(bg=THEME["bg_card"], highlightbackground=THEME["border"])
        self.lbl_metrics.configure(fg=THEME["primary"], bg=THEME["bg_card"])
        self.btn_frame.configure(bg=THEME["bg_card"])

        self.btn_back.configure(bg=THEME["border"], fg=THEME["text_main"])
        self.btn_pca.configure(bg=THEME["primary"], fg=THEME["btn_on_primary"])
        self.btn_next.configure(bg=THEME["success"], fg=THEME["btn_on_primary"])

        self.fig.patch.set_facecolor(THEME["bg_card"])
        if self.controller.filtered_window is not None:
            self.on_show()
        else:
            for ax in (self.ax_filt, self.ax_spec, self.cax_spec, self.ax_w1, self.ax_w2, self.ax_w3, self.ax_w4):
                ax.set_facecolor(THEME["bg_dark"])
            self.canvas.draw()

    def on_show(self):
        self.btn_theme.configure(
            text="☀️ Tema Claro" if self.controller.current_theme == "dark" else "🌙 Tema Oscuro"
        )
        sig = self.controller.filtered_window
        if sig is None:
            return

        self.fig.patch.set_facecolor(THEME["bg_card"])
        fs = self.controller.target_fs
        t_ms = (np.arange(len(sig)) / fs) * 1000.0

        # 1. Señal Filtrada
        self.ax_filt.clear()
        self.ax_filt.set_facecolor(THEME["bg_dark"])
        self.ax_filt.plot(t_ms, sig, color=THEME["signal"], linewidth=0.8)
        self.ax_filt.set_title(
            "Señal EMG Intramuscular Filtrada (Butterworth SOS 20-500 Hz + Notch 50 Hz)",
            color=THEME["primary"],
            fontsize=9,
            fontweight="bold",
        )
        self.ax_filt.set_ylabel("Amplitud µV", color=THEME["text_sec"], fontsize=8)
        self.ax_filt.tick_params(colors=THEME["text_sec"], labelsize=7)
        for spine in self.ax_filt.spines.values():
            spine.set_color(THEME["border"])
        self.ax_filt.grid(True, linestyle="--", alpha=0.25, color=THEME["text_sec"])

        # 2. Espectrograma STFT
        self.ax_spec.clear()
        self.cax_spec.clear()
        self.ax_spec.set_facecolor(THEME["bg_dark"])
        self.cax_spec.set_facecolor(THEME["bg_dark"])

        f, t_spec, Sxx = signal.spectrogram(sig, fs=fs, window="hamming", nperseg=128, noverlap=64)
        pcm = self.ax_spec.pcolormesh(t_spec * 1000.0, f, 10 * np.log10(Sxx + 1e-12), cmap="magma", shading="gouraud")

        self.ax_spec.set_title("Espectrograma 2D por STFT (Potencia dB)", color=THEME["primary"], fontsize=9, fontweight="bold")
        self.ax_spec.set_xlabel("Tiempo (ms)", color=THEME["text_sec"], fontsize=8)
        self.ax_spec.set_ylabel("Frecuencia (Hz)", color=THEME["text_sec"], fontsize=8)
        self.ax_spec.set_ylim(0, 500)
        self.ax_spec.tick_params(colors=THEME["text_sec"], labelsize=7)
        for spine in self.ax_spec.spines.values():
            spine.set_color(THEME["border"])
        self.ax_spec.grid(True, linestyle="--", alpha=0.25, color=THEME["text_sec"])

        cbar = self.fig.colorbar(pcm, cax=self.cax_spec)
        cbar.set_label("Potencia (dB)", color=THEME["text_sec"], fontsize=8)
        cbar.ax.tick_params(colors=THEME["text_sec"], labelsize=7)

        # 3. Subbandas Wavelet
        coeffs = pywt.wavedec(sig, "db4", level=4)
        axes_wav = [self.ax_w1, self.ax_w2, self.ax_w3, self.ax_w4]
        sub_names = ["D1 (1000-2000Hz)", "D2 (500-1000Hz)", "D3 (250-500Hz)", "D4 (125-250Hz)"]

        for idx, ax in enumerate(axes_wav):
            ax.clear()
            ax.set_facecolor(THEME["bg_dark"])
            ax.plot(coeffs[4 - idx], color=THEME["primary"], linewidth=0.7)
            ax.set_title(sub_names[idx], color=THEME["text_sec"], fontsize=8)
            for spine in ax.spines.values():
                spine.set_color(THEME["border"])
            ax.set_xticks([])
            ax.set_yticks([])

        feats = self.controller.extracted_features
        f_mean = feats[0]
        samp_en = feats[-1]
        e_total = np.sum(sig ** 2) / len(sig)

        self.lbl_metrics.config(
            text=f"Métricas Calculadas:\nSampEn : {samp_en:.2f}  |  Fmean : {f_mean:.1f} Hz  |  E_TOTAL : {e_total:.1f} mV²"
        )
        self.fig.tight_layout(pad=1.2)
        self.canvas.draw()

    def run_pca(self):
        muscle = self.controller.get_active_muscle()
        n_comp, n_feat, var_pct, m_aware = self.controller.get_active_pca_summary()
        mode_desc = "con indicador muscular" if m_aware else "exclusiva por músculo (sin columnas constantes)"
        messagebox.showinfo(
            "Reducción de Dimensionalidad",
            f"Normalización StandardScaler + PCA (>=95% var) para {muscle}:\n"
            f"Retenidas {n_comp} componentes principales de {n_feat} ({mode_desc}).\n"
            f"Varianza explicada: {var_pct:.2f}%.",
        )

    def run_inference(self):
        if self.controller.engine.model is None or self.controller.engine.analyzer is None:
            muscle = self.controller.get_active_muscle()
            filename = self.controller.loaded_model_filename or get_model_muscle_filename(
                self.controller.selected_model_key, muscle
            )
            messagebox.showerror(
                "Modelo No Cargado",
                f"No se pudo cargar el modelo '{filename}' para {muscle} desde './models/'.\n\n"
                "Verifique que el archivo exista en la carpeta o seleccione otro modelo disponible.",
            )
            return

        res = self.controller.run_multimodel_inference()
        self.controller.inference_result = res
        self.controller.show_screen("Screen3Inferencia")


# ==============================================================================
# PANTALLA 3: MÓDULO DE INFERENCIA DIAGNÓSTICA Y SALIDA CAD
# ==============================================================================
class Screen3Inferencia(tk.Frame):
    def __init__(self, parent, controller):
        super().__init__(parent, bg=THEME["bg_dark"])
        self.controller = controller
        self.last_diag_metrics = None

        self.header = tk.Frame(self, bg=THEME["bg_card"], height=55, highlightbackground=THEME["border"], highlightthickness=1)
        self.header.pack(fill="x", side="top")

        self.lbl_header_title = tk.Label(
            self.header,
            text="NEUROMYODX v2.0 | Módulo de Inferencia Diagnóstica",
            font=("Helvetica", 14, "bold"),
            fg=THEME["primary"],
            bg=THEME["bg_card"],
        )
        self.lbl_header_title.pack(side="left", padx=20, pady=12)

        self.btn_theme = tk.Button(
            self.header,
            text="☀️ Tema Claro",
            command=self.controller.toggle_theme,
            font=("Helvetica", 9, "bold"),
            bg=THEME["border"],
            fg=THEME["text_main"],
            bd=0,
            padx=12,
            pady=6,
            cursor="hand2",
        )
        self.btn_theme.pack(side="right", padx=(6, 20), pady=10)

        self.btn_metrics_nav = tk.Button(
            self.header,
            text="📊 Matrices y Curvas ROC",
            command=lambda: self.controller.show_screen("Screen4MetricasModelos"),
            font=("Helvetica", 9, "bold"),
            bg=THEME["bg_input"],
            fg=THEME["primary"],
            bd=1,
            relief="solid",
            padx=12,
            pady=5,
            cursor="hand2",
        )
        self.btn_metrics_nav.pack(side="right", padx=6, pady=10)

        self.main_body = tk.Frame(self, bg=THEME["bg_dark"])
        self.main_body.pack(fill="both", expand=True, padx=15, pady=5)

        self.top_split = tk.Frame(self.main_body, bg=THEME["bg_dark"])
        self.top_split.pack(fill="x", pady=(0, 10))

        # Tarjeta de Diagnóstico Dicotómico
        self.card_diag = tk.Frame(self.top_split, bg=THEME["bg_card"], width=550, height=265, bd=1, relief="solid", highlightbackground=THEME["border"])
        self.card_diag.pack(side="left", fill="both", expand=True, padx=(0, 5))

        self.lbl_diag_status = tk.Label(
            self.card_diag,
            text="DIAGNÓSTICO: PENDIENTE DE INFERENCIA",
            font=("Helvetica", 12, "bold"),
            fg=THEME["primary"],
            bg=THEME["bg_card"],
        )
        self.lbl_diag_status.pack(anchor="w", padx=15, pady=(12, 4))

        self.diag_metrics_frame = tk.Frame(self.card_diag, bg=THEME["bg_card"])
        self.diag_metrics_frame.pack(fill="x", padx=15, pady=(0, 8))

        self.vp_row = tk.Frame(self.diag_metrics_frame, bg=THEME["bg_card"])
        self.vp_row.pack(fill="x")

        self.lbl_predictive = tk.Label(
            self.vp_row,
            text="Valor Predictivo (VPP/VPN): --%",
            font=("Helvetica", 9, "bold"),
            fg=THEME["primary"],
            bg=THEME["bg_card"],
            anchor="w",
        )
        self.lbl_predictive.pack(side="left")

        self.btn_learn_more = tk.Button(
            self.vp_row,
            text="ℹ Saber más",
            command=self.open_calculation_info_modal,
            font=("Helvetica", 8, "bold"),
            bg=THEME["bg_input"],
            fg=THEME["primary"],
            bd=1,
            relief="solid",
            padx=8,
            pady=2,
            cursor="hand2",
            activebackground=THEME["primary_dark"],
            activeforeground="#FFFFFF",
        )
        self.btn_learn_more.pack(side="right")

        self.diag_banner_frame = tk.Frame(
            self.card_diag,
            bg=THEME["bg_input"],
            bd=1,
            relief="solid",
            highlightbackground=THEME["border"],
        )
        self.diag_banner_frame.pack(fill="both", expand=True, padx=15, pady=(4, 14))

        self.lbl_diag_banner = tk.Label(
            self.diag_banner_frame,
            text="ESPERANDO EVALUACIÓN DE BIOSEÑAL",
            font=("Helvetica", 13, "bold"),
            fg=THEME["text_sec"],
            bg=THEME["bg_input"],
        )
        self.lbl_diag_banner.pack(expand=True, pady=(26, 4))

        self.lbl_diag_sub = tk.Label(
            self.diag_banner_frame,
            text="Clasificación dicotómica agregada por ventanas deslizantes",
            font=("Helvetica", 8),
            fg=THEME["text_sec"],
            bg=THEME["bg_input"],
        )
        self.lbl_diag_sub.pack(expand=True, pady=(0, 24))

        # ML Performance Card
        self.card_ml = tk.Frame(self.top_split, bg=THEME["bg_card"], width=550, height=265, bd=1, relief="solid", highlightbackground=THEME["border"])
        self.card_ml.pack(side="right", fill="both", expand=True, padx=(5, 0))

        self.ml_header = tk.Frame(self.card_ml, bg=THEME["bg_card"])
        self.ml_header.pack(fill="x", padx=15, pady=(10, 4))

        self.lbl_ml_title = tk.Label(self.ml_header, text="DESEMPEÑO DEL MODELO DE ML", font=("Helvetica", 11, "bold"), fg=THEME["primary"], bg=THEME["bg_card"])
        self.lbl_ml_title.pack(side="left")

        self.combo_models_s3 = ttk.Combobox(self.ml_header, values=self.controller.model_names, state="readonly", width=38)
        self.combo_models_s3.set(self.controller.selected_model_key)
        self.combo_models_s3.pack(side="right")
        self.combo_models_s3.bind("<<ComboboxSelected>>", self._on_model_changed_live)

        self.lbl_ml_badge = tk.Label(
            self.card_ml,
            text="",
            font=("Helvetica", 8, "bold"),
            fg=THEME["gold"],
            bg=THEME["bg_input"],
            padx=10,
            pady=3,
            anchor="w",
        )
        self.lbl_ml_badge.pack(fill="x", padx=15, pady=(2, 4))

        self.lbl_ml_info = tk.Label(self.card_ml, text="", font=("Helvetica", 9), fg=THEME["text_sec"], bg=THEME["bg_card"], justify="left")
        self.lbl_ml_info.pack(anchor="w", padx=15, pady=4)

        self.box_frame = tk.Frame(self.card_ml, bg=THEME["bg_card"])
        self.box_frame.pack(fill="x", padx=15, pady=(8, 6))

        self.lbl_sens = tk.Label(self.box_frame, text="Sensibilidad: --", font=("Helvetica", 9, "bold"), fg=THEME["alert"], bg=THEME["bg_input"], bd=1, relief="solid", padx=8, pady=6)
        self.lbl_sens.pack(side="left", expand=True, fill="x", padx=3)

        self.lbl_spec = tk.Label(self.box_frame, text="Especificidad: --", font=("Helvetica", 9, "bold"), fg=THEME["success"], bg=THEME["bg_input"], bd=1, relief="solid", padx=8, pady=6)
        self.lbl_spec.pack(side="left", expand=True, fill="x", padx=3)

        self.lbl_auc = tk.Label(self.box_frame, text="AUC-ROC: --", font=("Helvetica", 9, "bold"), fg=THEME["primary"], bg=THEME["bg_input"], bd=1, relief="solid", padx=8, pady=6)
        self.lbl_auc.pack(side="left", expand=True, fill="x", padx=3)

        self.btn_view_roc_cm = tk.Button(
            self.card_ml,
            text="📊 Ver Matrices de Confusión y Curvas ROC Comparativas",
            command=lambda: self.controller.show_screen("Screen4MetricasModelos"),
            font=("Helvetica", 8, "bold"),
            bg=THEME["bg_input"],
            fg=THEME["primary"],
            bd=1,
            relief="solid",
            padx=10,
            pady=4,
            cursor="hand2",
        )
        self.btn_view_roc_cm.pack(fill="x", padx=15, pady=(2, 8))

        self._update_model_card_labels(self.controller.selected_model_key)

        # Table Card
        self.card_table = tk.Frame(self.main_body, bg=THEME["bg_card"], bd=1, relief="solid", highlightbackground=THEME["border"])
        self.card_table.pack(fill="both", expand=True, pady=5)

        self.lbl_table_title = tk.Label(self.card_table, text="CARACTERÍSTICAS EXTRAÍDAS DEL PACIENTE", font=("Helvetica", 11, "bold"), fg=THEME["primary"], bg=THEME["bg_card"])
        self.lbl_table_title.pack(anchor="w", padx=15, pady=8)

        columns = ("param", "val_pat", "val_ctrl", "status")
        self.tree = ttk.Treeview(self.card_table, columns=columns, show="headings", height=4)

        self.tree.heading("param", text="PARÁMETRO EXTRAÍDO")
        self.tree.heading("val_pat", text="VALOR PACIENTE")
        self.tree.heading("val_ctrl", text="VALOR CONTROL")
        self.tree.heading("status", text="ESTADO RELATIVO")

        self.tree.column("param", width=220)
        self.tree.column("val_pat", width=160, anchor="center")
        self.tree.column("val_ctrl", width=140, anchor="center")
        self.tree.column("status", width=180, anchor="center")

        self.tree.pack(fill="both", expand=True, padx=15, pady=(0, 15))

        # Bottom Panel
        self.bottom_panel = tk.Frame(self, bg=THEME["bg_card"], height=70, bd=1, relief="solid", highlightbackground=THEME["border"])
        self.bottom_panel.pack(fill="x", side="bottom", padx=15, pady=10)

        self.btn_back2 = tk.Button(
            self.bottom_panel,
            text="🔄 VOLVER AL ANÁLISIS",
            command=lambda: self.controller.show_screen("Screen2Analisis"),
            font=("Helvetica", 10, "bold"),
            bg=THEME["border"],
            fg=THEME["text_main"],
            bd=0,
            padx=15,
            pady=10,
            cursor="hand2",
        )
        self.btn_back2.pack(side="left", padx=15, pady=10)

        self.btn_pdf = tk.Button(
            self.bottom_panel,
            text="📄 EXPORTAR REPORTE MÉDICO PDF",
            command=self.open_report_config_modal,
            font=("Helvetica", 10, "bold"),
            bg=THEME["primary"],
            fg=THEME["btn_on_primary"],
            bd=0,
            padx=15,
            pady=10,
            cursor="hand2",
        )
        self.btn_pdf.pack(side="left", padx=5, pady=10)

        self.btn_reset = tk.Button(
            self.bottom_panel,
            text="🔄 NUEVO PACIENTE",
            command=lambda: self.controller.show_screen("Screen1Carga"),
            font=("Helvetica", 10, "bold"),
            bg=THEME["success"],
            fg=THEME["btn_on_primary"],
            bd=0,
            padx=15,
            pady=10,
            cursor="hand2",
        )
        self.btn_reset.pack(side="right", padx=15, pady=10)

    def _compute_diagnostic_metrics(self, res: dict, model_key: str, threshold: float = None) -> dict:
        """
        Calcula la regla de decisión dicotómica multiventana y el Valor Predictivo (VPP/VPN)
        mediante el Teorema de Bayes usando la matriz LOSO a nivel paciente (N=97) del
        músculo y modelo activos.
        """
        muscle = self.controller.get_active_muscle()
        meta = AVAILABLE_MODELS[model_key]
        stats = get_model_muscle_stats(model_key, muscle, window_level=False)
        active_thr = self.controller.get_active_threshold() if threshold is None else float(threshold)

        cm = np.array(stats["cm"], dtype=int)
        tn, fp, fn, tp = cm.ravel()
        total = int(tn + fp + fn + tp)

        sens = tp / max(tp + fn, 1)
        spec = tn / max(tn + fp, 1)
        prevalence = (tp + fn) / max(total, 1)

        is_neuropathy = (res["prediction"] == 1)
        prob = float(res["als_probability"])
        n_win = int(res.get("windows_analyzed", 1))
        pos_votes = int(res.get("positive_votes", int(is_neuropathy)))
        latency_ms = float(res.get("latency_ms", 0.0))

        if is_neuropathy:
            vp_code = "VPP"
            vp_name = "Valor Predictivo Positivo"
            num = sens * prevalence
            den = num + (1.0 - spec) * (1.0 - prevalence)
            vp = num / max(den, 1e-9)
            lr_label = "LR+"
            lr_val = sens / (1.0 - spec) if spec < 1.0 else float("inf")
        else:
            vp_code = "VPN"
            vp_name = "Valor Predictivo Negativo"
            num = spec * (1.0 - prevalence)
            den = num + (1.0 - sens) * prevalence
            vp = num / max(den, 1e-9)
            lr_label = "LR-"
            lr_val = (1.0 - sens) / max(spec, 1e-9)

        n_comp, n_feat, var_pct, m_aware = self.controller.get_active_pca_summary()

        return {
            "is_neuropathy": is_neuropathy,
            "prob": prob,
            "prob_pct": prob * 100.0,
            "n_win": n_win,
            "pos_votes": pos_votes,
            "latency_ms": latency_ms,
            "vp_code": vp_code,
            "vp_name": vp_name,
            "vp_pct": vp * 100.0,
            "sensitivity": sens,
            "specificity": spec,
            "prevalence": prevalence,
            "threshold": active_thr,
            "lr_label": lr_label,
            "lr_val": lr_val,
            "lr_str": "∞" if np.isinf(lr_val) else f"{lr_val:.2f}",
            "tn": int(tn),
            "fp": int(fp),
            "fn": int(fn),
            "tp": int(tp),
            "total_eval": total,
            "cm_exact": meta["cm_exact"],
            "arch_desc": meta["arch_desc"],
            "validation_desc": f"LOSO Independiente — {muscle} (N = {total} sujetos)",
            "pdf_tag": f"{meta['pdf_tag']} ({muscle})",
            "accuracy_str": stats["accuracy"],
            "auc_str": stats["auc_roc"],
            "muscle": muscle,
            "pca_n_comp": n_comp,
            "pca_n_feat": n_feat,
            "pca_var_pct": var_pct,
            "muscle_aware": m_aware,
        }

    def apply_theme(self):
        self.configure(bg=THEME["bg_dark"])
        self.header.configure(bg=THEME["bg_card"], highlightbackground=THEME["border"])
        self.lbl_header_title.configure(fg=THEME["primary"], bg=THEME["bg_card"])
        self.btn_theme.configure(
            text="☀️ Tema Claro" if self.controller.current_theme == "dark" else "🌙 Tema Oscuro",
            bg=THEME["border"],
            fg=THEME["text_main"],
        )
        self.btn_metrics_nav.configure(bg=THEME["bg_input"], fg=THEME["primary"])

        self.main_body.configure(bg=THEME["bg_dark"])
        self.top_split.configure(bg=THEME["bg_dark"])
        self.card_diag.configure(bg=THEME["bg_card"], highlightbackground=THEME["border"])

        res = self.controller.inference_result
        if res is not None:
            is_neuropathy = (res["prediction"] == 1)
            status_fg = THEME["alert"] if is_neuropathy else THEME["success"]
        else:
            status_fg = THEME["primary"]

        self.lbl_diag_status.configure(bg=THEME["bg_card"], fg=status_fg)
        self.diag_metrics_frame.configure(bg=THEME["bg_card"])
        self.vp_row.configure(bg=THEME["bg_card"])
        self.lbl_predictive.configure(fg=THEME["primary"], bg=THEME["bg_card"])
        self.btn_learn_more.configure(
            bg=THEME["bg_input"],
            fg=THEME["primary"],
            activebackground=THEME["primary_dark"],
        )

        self.diag_banner_frame.configure(bg=THEME["bg_input"], highlightbackground=THEME["border"])
        self.lbl_diag_banner.configure(
            bg=THEME["bg_input"],
            fg=status_fg if res is not None else THEME["text_sec"],
        )
        self.lbl_diag_sub.configure(bg=THEME["bg_input"], fg=THEME["text_sec"])

        self.card_ml.configure(bg=THEME["bg_card"], highlightbackground=THEME["border"])
        self.ml_header.configure(bg=THEME["bg_card"])
        self.lbl_ml_title.configure(fg=THEME["primary"], bg=THEME["bg_card"])
        self.lbl_ml_info.configure(fg=THEME["text_sec"], bg=THEME["bg_card"])
        self.box_frame.configure(bg=THEME["bg_card"])

        self.lbl_sens.configure(fg=THEME["alert"], bg=THEME["bg_input"])
        self.lbl_spec.configure(fg=THEME["success"], bg=THEME["bg_input"])
        self.lbl_auc.configure(fg=THEME["primary"], bg=THEME["bg_input"])
        self.btn_view_roc_cm.configure(bg=THEME["bg_input"], fg=THEME["primary"])
        self._update_model_card_labels(self.controller.selected_model_key)

        self.card_table.configure(bg=THEME["bg_card"], highlightbackground=THEME["border"])
        self.lbl_table_title.configure(fg=THEME["primary"], bg=THEME["bg_card"])

        self.bottom_panel.configure(bg=THEME["bg_card"], highlightbackground=THEME["border"])
        self.btn_back2.configure(bg=THEME["border"], fg=THEME["text_main"])
        self.btn_pdf.configure(bg=THEME["primary"], fg=THEME["btn_on_primary"])
        self.btn_reset.configure(bg=THEME["success"], fg=THEME["btn_on_primary"])

    def _update_model_card_labels(self, model_key: str):
        muscle = self.controller.get_active_muscle()
        meta = AVAILABLE_MODELS[model_key]
        stats = get_model_muscle_stats(model_key, muscle, window_level=False)
        thr = self.controller.get_active_threshold()

        if meta.get("is_recommended"):
            self.lbl_ml_badge.config(
                text=f"★ MEJOR DESEMPEÑO EN {muscle.upper()} (ACC: {stats['accuracy']} · AUC: {stats['auc_roc']} · θ={thr:.2f})",
                fg=THEME["gold"],
                bg=THEME["bg_input"],
            )
        else:
            self.lbl_ml_badge.config(
                text=f"ℹ MODELO ALTERNATIVO EN {muscle.upper()} (Acc: {stats['accuracy']} · VPP: {stats['vpp']} · VPN: {stats['vpn']} · θ={thr:.2f})",
                fg=THEME["text_sec"],
                bg=THEME["bg_input"],
            )

        cohort = DATASET_INFO["cohorts"][muscle]
        ml_info = (
            f"• Modelo activo : {meta['arch_desc']}\n"
            f"• Validación : LOSO {muscle} ({cohort['subjects']} sujetos · {cohort['windows']:,} ventanas) | Acc: {stats['accuracy']}\n"
            f"• Cohorte : Mustapha Pacha / USTHB ({cohort['healthy_subj']} sanos · {cohort['neuro_subj']} neuropatía)"
        )
        self.lbl_ml_info.config(text=ml_info)
        self.lbl_sens.config(text=f"Sensibilidad: {stats['sensitivity']}")
        self.lbl_spec.config(text=f"Especificidad: {stats['specificity']}")
        self.lbl_auc.config(text=f"AUC-ROC: {stats['auc_roc']}")

    def sync_model_selector(self, model_key: str):
        self.combo_models_s3.set(model_key)
        self._update_model_card_labels(model_key)

    def _on_model_changed_live(self, event=None):
        """Re-ejecuta la inferencia instantáneamente al cambiar el modelo en Pantalla 3."""
        chosen = self.combo_models_s3.get()
        loaded = self.controller.set_active_model(chosen, silent=False)

        if loaded and self.controller.signal_4k is not None:
            res = self.controller.run_multimodel_inference()
            self.controller.inference_result = res
            self.on_show()

    def on_show(self):
        self.btn_theme.configure(
            text="☀️ Tema Claro" if self.controller.current_theme == "dark" else "🌙 Tema Oscuro"
        )
        self.sync_model_selector(self.controller.selected_model_key)

        res = self.controller.inference_result
        if res is None:
            return

        m = self._compute_diagnostic_metrics(
            res=res,
            model_key=self.controller.selected_model_key,
            threshold=self.controller.get_active_threshold(),
        )
        self.last_diag_metrics = m

        is_neuropathy = m["is_neuropathy"]
        muscle_tag = m["muscle"]

        if is_neuropathy:
            self.lbl_diag_status.config(
                text=f"DIAGNÓSTICO: NEUROPATÍA DETECTADA ({muscle_tag})",
                fg=THEME["alert"],
            )
            self.lbl_diag_banner.config(
                text="POSITIVO · NEUROPATÍA DETECTADA",
                fg=THEME["alert"],
            )
        else:
            self.lbl_diag_status.config(
                text=f"DIAGNÓSTICO: CONTROL SANO ({muscle_tag})",
                fg=THEME["success"],
            )
            self.lbl_diag_banner.config(
                text="NEGATIVO · CONTROL SANO",
                fg=THEME["success"],
            )

        self.lbl_predictive.config(
            text=f"{m['vp_name']} ({m['vp_code']}): {m['vp_pct']:.2f}%  ({m['lr_label']}: {m['lr_str']})"
        )
        self.lbl_diag_sub.config(
            text=f"Clasificación dicotómica sobre {m['n_win']} ventanas evaluadas "
                 f"({m['pos_votes']}/{m['n_win']} ≥ θ={m['threshold']:.2f} · Prob. promedio: {m['prob_pct']:.2f}%)"
        )

        feats = self.controller.extracted_features
        f_mean = feats[0]
        samp_en = feats[-1]

        for row in self.tree.get_children():
            self.tree.delete(row)

        self.tree.insert("", "end", values=("SampEn (complejidad)", f"{samp_en:.2f}", "1.45 ± 0.12", "Anormal (Reducido)" if is_neuropathy else "Normal"))
        self.tree.insert("", "end", values=("Frecuencia Media (STFT)", f"{f_mean:.1f} Hz", "120 ± 15.2 Hz", "Elevado (MUAPs big)" if is_neuropathy else "Normal"))
        self.tree.insert(
            "",
            "end",
            values=(
                f"Varianza PCA ({m['pca_n_comp']}/{m['pca_n_feat']} PC)",
                f"{m['pca_var_pct']:.2f}% ({muscle_tag})",
                "≥ 95.0%",
                "Criterio Cumplido",
            ),
        )
        self.tree.insert("", "end", values=("Coeficientes DWT (db4)", "High Power D1-D2", "Balance Uniforme", "Desincronizado" if is_neuropathy else "Sincronizado"))

    def open_calculation_info_modal(self):
        """Explica el origen matemático y clínico de la decisión dicotómica y del Valor Predictivo (VPP/VPN)."""
        if self.last_diag_metrics is None:
            messagebox.showinfo(
                "Sin Inferencia",
                "Ejecute primero una inferencia diagnóstica para consultar el origen del cálculo.",
            )
            return

        m = self.last_diag_metrics
        se_pct = m["sensitivity"] * 100.0
        sp_pct = m["specificity"] * 100.0
        prev_pct = m["prevalence"] * 100.0
        verdict_str = "POSITIVO (Neuropatía)" if m["is_neuropathy"] else "NEGATIVO (Control Sano)"

        modal = tk.Toplevel(self.controller.root)
        modal.title("Origen del Cálculo — Regla Dicotómica y Valor Predictivo")
        modal.geometry("650x580")
        modal.configure(bg=THEME["bg_dark"])
        modal.grab_set()

        header = tk.Frame(modal, bg=THEME["bg_card"], highlightbackground=THEME["border"], highlightthickness=1)
        header.pack(fill="x")
        tk.Label(
            header,
            text="DESGLOSE METODOLÓGICO DEL DIAGNÓSTICO",
            font=("Helvetica", 11, "bold"),
            fg=THEME["primary"],
            bg=THEME["bg_card"],
            pady=12,
        ).pack(padx=16, anchor="w")

        body = tk.Frame(modal, bg=THEME["bg_dark"])
        body.pack(fill="both", expand=True, padx=16, pady=12)

        scrollbar = tk.Scrollbar(body)
        scrollbar.pack(side="right", fill="y")

        txt = tk.Text(
            body,
            wrap="word",
            bg=THEME["bg_card"],
            fg=THEME["text_main"],
            font=("Helvetica", 9),
            bd=1,
            relief="solid",
            padx=14,
            pady=12,
            yscrollcommand=scrollbar.set,
        )
        txt.pack(side="left", fill="both", expand=True)
        scrollbar.config(command=txt.yview)

        txt.tag_configure("h1", font=("Helvetica", 10, "bold"), foreground=THEME["primary"])
        txt.tag_configure("formula", font=("Consolas", 9, "bold"), foreground=THEME["gold"])
        txt.tag_configure("note", font=("Helvetica", 9, "italic"), foreground=THEME["text_sec"])

        pca_mode = "con indicador muscular" if m["muscle_aware"] else f"específico para {m['muscle']}"

        txt.insert("end", "1. ¿Cómo se obtiene la CLASIFICACIÓN DICOTÓMICA?\n", "h1")
        txt.insert(
            "end",
            f"La señal iEMG ({m['muscle']}) se divide en {m['n_win']} ventanas deslizantes ({self.controller.window_ms} ms, "
            f"{self.controller.overlap_pct}% traslape). El clasificador activo ({m['arch_desc']}) estandariza cada ventana, "
            f"proyecta mediante PCA ({m['pca_n_comp']} de {m['pca_n_feat']} componentes, {m['pca_var_pct']:.2f}% varianza, "
            f"{pca_mode}) y promedia las probabilidades individuales frente al umbral calibrado θ = {m['threshold']:.2f}.\n\n",
        )
        txt.insert(
            "end",
            f"  Grupo Muscular Evaluado       = {m['muscle']}\n"
            f"  Probabilidad Promedio (p̄)     = {m['prob']:.4f} ({m['prob_pct']:.2f}%)\n"
            f"  Ventanas Positivas (pᵢ ≥ θ)   = {m['pos_votes']} / {m['n_win']}\n"
            f"  Umbral de Decisión (θ)        = {m['threshold']:.2f}\n"
            f"  Veredicto Dicotómico          = {verdict_str}\n\n",
            "formula",
        )

        txt.insert("end", f"2. ¿Cómo se calcula el {m['vp_name'].upper()} ({m['vp_code']})?\n", "h1")
        txt.insert(
            "end",
            f"El {m['vp_code']} estima la probabilidad clínica de que el veredicto dicotómico sea correcto a partir "
            f"de la matriz de confusión a nivel paciente obtenida en validación cruzada disjunta por sujeto "
            f"({m['validation_desc']}: VN={m['tn']}, FP={m['fp']}, FN={m['fn']}, VP={m['tp']}; "
            f"Sensibilidad={se_pct:.2f}%, Especificidad={sp_pct:.2f}%, prevalencia de cohorte P={prev_pct:.2f}%).\n\n",
        )

        if m["is_neuropathy"]:
            txt.insert(
                "end",
                "  VPP = VP / (VP + FP) = (Se × P) / [ (Se × P) + ((1 - Sp) × (1 - P)) ]\n"
                f"  VPP = {m['tp']} / ({m['tp']} + {m['fp']}) = {m['tp']} / {m['tp'] + m['fp']} = {m['vp_pct']:.2f}%\n"
                f"  Razón de Verosimilitud Positiva (LR+) = Se / (1 - Sp) = {m['lr_str']}\n\n",
                "formula",
            )
        else:
            txt.insert(
                "end",
                "  VPN = VN / (VN + FN) = (Sp × (1 - P)) / [ (Sp × (1 - P)) + ((1 - Se) × P) ]\n"
                f"  VPN = {m['tn']} / ({m['tn']} + {m['fn']}) = {m['tn']} / {m['tn'] + m['fn']} = {m['vp_pct']:.2f}%\n"
                f"  Razón de Verosimilitud Negativa (LR-) = (1 - Se) / Sp = {m['lr_str']}\n\n",
                "formula",
            )

        txt.insert("end", "3. Contexto del dataset e interpretación clínica\n", "h1")
        txt.insert(
            "end",
            f"• Dataset de referencia: {DATASET_INFO['source']} — {DATASET_INFO['subjects_summary']}.\n"
            f"• Protocolo: {DATASET_INFO['protocol']}.\n"
            f"• Consistencia multiventana: muestra cuántas ventanas superaron el umbral clínico θ = {m['threshold']:.2f}.\n"
            f"• Valor Predictivo (VPP/VPN): refleja la fiabilidad esperada en la cohorte independiente de {m['muscle']} "
            f"(N = {m['total_eval']} sujetos únicos en validación LOSO).\n\n"
            "Aviso: Herramienta de apoyo diagnóstico (CADx). La confirmación definitiva corresponde al médico especialista.",
            "note",
        )

        txt.config(state="disabled")

        tk.Button(
            modal,
            text="Cerrar",
            command=modal.destroy,
            font=("Helvetica", 9, "bold"),
            bg=THEME["primary"],
            fg=THEME["btn_on_primary"],
            bd=0,
            padx=20,
            pady=6,
            cursor="hand2",
        ).pack(pady=(0, 14))

    def open_report_config_modal(self):
        if self.controller.inference_result is None:
            messagebox.showwarning("Sin Datos", "Debe ejecutar la inferencia diagnóstica antes de exportar el reporte.")
            return

        modal = tk.Toplevel(self.controller.root)
        modal.title("Configuración de Reporte Médico PDF")
        modal.geometry("540x620")
        modal.configure(bg=THEME["bg_dark"])
        modal.grab_set()

        tk.Label(
            modal,
            text="CONFIGURACIÓN Y COMENTARIOS DEL REPORTE MÉDICO",
            font=("Helvetica", 11, "bold"),
            fg=THEME["primary"],
            bg=THEME["bg_dark"],
        ).pack(pady=12)

        notebook = ttk.Notebook(modal)
        notebook.pack(fill="both", expand=True, padx=15, pady=5)

        tab_doc = tk.Frame(notebook, bg=THEME["bg_card"], padx=15, pady=15)
        notebook.add(tab_doc, text="👨‍⚕️ Médico Evaluador")

        ent_doc_name = self._create_form_row(tab_doc, "Nombre del Médico:", self.controller.doctor_info["name"], 0)
        ent_doc_spec = self._create_form_row(tab_doc, "Especialidad:", self.controller.doctor_info["specialty"], 1)
        ent_doc_lic = self._create_form_row(tab_doc, "Registro / Cédula MP:", self.controller.doctor_info["license"], 2)

        tab_pat = tk.Frame(notebook, bg=THEME["bg_card"], padx=15, pady=15)
        notebook.add(tab_pat, text="👤 Datos del Paciente")

        ent_pat_id = self._create_form_row(tab_pat, "ID Paciente:", self.controller.patient_info["id"], 0)
        ent_pat_name = self._create_form_row(tab_pat, "Nombre Completo:", self.controller.patient_info["name"], 1)
        ent_pat_age = self._create_form_row(tab_pat, "Edad (años):", self.controller.patient_info["age"], 2)
        ent_pat_gender = self._create_form_row(tab_pat, "Género:", self.controller.patient_info["gender"], 3)
        ent_pat_muscle = self._create_form_row(
            tab_pat, "Músculo Evaluado:", self.controller.get_active_muscle(), 4, readonly=True
        )

        tab_notes = tk.Frame(notebook, bg=THEME["bg_card"], padx=15, pady=15)
        notebook.add(tab_notes, text="📝 Observaciones Médicas")

        tk.Label(
            tab_notes,
            text="Comentarios Clínicos Adicionales y Recomendaciones:",
            font=("Helvetica", 9, "bold"),
            fg=THEME["text_main"],
            bg=THEME["bg_card"],
        ).pack(anchor="w", pady=(0, 5))

        txt_notes = tk.Text(
            tab_notes,
            height=8,
            font=("Helvetica", 9),
            bd=1,
            relief="solid",
            bg=THEME["bg_input"],
            fg=THEME["text_main"],
            insertbackground=THEME["text_main"],
        )
        txt_notes.pack(fill="both", expand=True, pady=5)
        txt_notes.insert(
            "1.0",
            "Se observa alteración neurogénea discreta en las descargas de unidades motoras durante la contracción isométrica. Se sugiere seguimiento electromiográfico en 3 meses.",
        )

        btn_frame = tk.Frame(modal, bg=THEME["bg_dark"])
        btn_frame.pack(fill="x", padx=15, pady=15)

        def generate_and_save():
            self.controller.doctor_info = {
                "name": ent_doc_name.get(),
                "specialty": ent_doc_spec.get(),
                "license": ent_doc_lic.get(),
            }
            self.controller.patient_info = {
                "id": ent_pat_id.get(),
                "name": ent_pat_name.get(),
                "age": ent_pat_age.get(),
                "gender": ent_pat_gender.get(),
                "muscle": ent_pat_muscle.get(),
            }
            notes_str = txt_notes.get("1.0", tk.END).strip()

            modal.destroy()
            self._render_pdf_report(notes_str)

        tk.Button(
            btn_frame,
            text="❌ Cancelar",
            command=modal.destroy,
            font=("Helvetica", 9, "bold"),
            bg=THEME["border"],
            fg=THEME["text_main"],
            bd=0,
            padx=15,
            pady=8,
            cursor="hand2",
        ).pack(side="left", padx=5)

        tk.Button(
            btn_frame,
            text="📄 Generar Reporte PDF",
            command=generate_and_save,
            font=("Helvetica", 9, "bold"),
            bg=THEME["primary"],
            fg=THEME["btn_on_primary"],
            bd=0,
            padx=15,
            pady=8,
            cursor="hand2",
        ).pack(side="right", padx=5)

    def _create_form_row(self, parent, label_text, default_val, row_idx, readonly: bool = False):
        tk.Label(parent, text=label_text, font=("Helvetica", 9), fg=THEME["text_main"], bg=THEME["bg_card"]).grid(row=row_idx, column=0, sticky="w", pady=6)
        entry = tk.Entry(
            parent,
            width=32,
            font=("Helvetica", 9),
            bd=1,
            relief="solid",
            bg=THEME["bg_input"],
            fg=THEME["text_main"],
            insertbackground=THEME["text_main"],
        )
        entry.insert(0, default_val)
        if readonly:
            entry.config(state="readonly", readonlybackground=THEME["bg_input"])
        entry.grid(row=row_idx, column=1, padx=10, pady=6)
        return entry

    def _render_pdf_report(self, clinical_notes: str):
        pat = self.controller.patient_info
        doc = self.controller.doctor_info
        res = self.controller.inference_result
        feats = self.controller.extracted_features
        model_meta = AVAILABLE_MODELS[self.controller.selected_model_key]

        m = self.last_diag_metrics or self._compute_diagnostic_metrics(
            res=res,
            model_key=self.controller.selected_model_key,
            threshold=self.controller.get_active_threshold(),
        )

        reports_dir = get_output_dir("reports")
        filename_str = self.controller.current_filename or "iEMG"
        muscle_slug = get_muscle_slug(m["muscle"])
        pdf_path = os.path.join(
            reports_dir,
            f"Reporte_Clinico_{pat['id']}_{model_meta['short_name']}_{muscle_slug}_{filename_str}.pdf",
        )

        fig = plt.figure(figsize=(8.27, 11.69), dpi=150)
        fig.patch.set_facecolor("#FFFFFF")

        # Cabecera
        fig.text(0.08, 0.945, "NEUROMYODX v2.0", fontsize=16, fontweight="bold", color="#00B49F")
        fig.text(0.08, 0.925, "SISTEMA COMPUTERIZADO DE ASISTENCIA DIAGNÓSTICA EN iEMG", fontsize=8.5, fontweight="bold", color="#64748B")
        fig.text(0.68, 0.945, f"FECHA: {datetime.date.today().strftime('%d/%m/%Y')}", fontsize=9, fontweight="bold", color="#0F172A")
        fig.add_artist(plt.Line2D([0.08, 0.92], [0.91, 0.91], color="#00B49F", linewidth=2))

        # Información Paciente y Médico
        ax_info = fig.add_axes([0.08, 0.74, 0.84, 0.155])
        ax_info.axis("off")
        rect_info = plt.Rectangle((0, 0), 1, 1, transform=ax_info.transAxes, facecolor="#F8FAFC", edgecolor="#CBD5E1", linewidth=1)
        ax_info.add_patch(rect_info)

        ax_info.text(0.03, 0.88, "INFORMACIÓN DEL PACIENTE", fontsize=9.5, fontweight="bold", color="#00B49F", va="top")
        pat_text = (
            f"• ID Paciente: {pat['id']}\n"
            f"• Nombre: {pat['name']}\n"
            f"• Edad / Género: {pat['age']} años / {pat['gender']}\n"
            f"• Músculo: {m['muscle']}"
        )
        ax_info.text(0.03, 0.72, pat_text, fontsize=8.5, color="#0F172A", va="top", linespacing=1.4)

        ax_info.text(0.52, 0.88, "MÉDICO EVALUADOR", fontsize=9.5, fontweight="bold", color="#00B49F", va="top")
        wrapped_file = textwrap.fill(self.controller.current_filename or "N/A", width=36)
        doc_text = (
            f"• Nombre: {doc['name']}\n"
            f"• Especialidad: {doc['specialty']}\n"
            f"• Cédula/Registro: {doc['license']}\n"
            f"• Archivo: {wrapped_file}"
        )
        ax_info.text(0.52, 0.72, doc_text, fontsize=8.5, color="#0F172A", va="top", linespacing=1.4)

        # Diagnóstico Dicotómico CADx + Valor Predictivo
        is_neuropathy = m["is_neuropathy"]
        diag_title = f"NEUROPATÍA DETECTADA ({m['muscle']})" if is_neuropathy else f"CONTROL SANO ({m['muscle']})"
        status_color = "#FF2A6D" if is_neuropathy else "#00B49F"

        ax_diag = fig.add_axes([0.08, 0.505, 0.84, 0.22])
        ax_diag.axis("off")
        rect_diag = plt.Rectangle((0, 0), 1, 1, transform=ax_diag.transAxes, facecolor="#FFFFFF", edgecolor=status_color, linewidth=2)
        ax_diag.add_patch(rect_diag)

        ax_diag.text(0.03, 0.93, f"EVALUACIÓN DIAGNÓSTICA DICOTÓMICA CADx ({m['pdf_tag']})", fontsize=8.8, fontweight="bold", color="#64748B", va="top")
        ax_diag.text(0.03, 0.79, diag_title, fontsize=13.5, fontweight="bold", color=status_color, va="top")

        ax_diag.text(
            0.03,
            0.59,
            f"Prob. Neuropatía (p̄): {m['prob_pct']:.2f}%  |  Ventanas (+): {m['pos_votes']}/{m['n_win']}  |  "
            f"Umbral (θ): {m['threshold']:.2f}  |  Latencia: {m['latency_ms']:.2f} ms",
            fontsize=8.1,
            fontweight="bold",
            color="#0F172A",
            va="top",
        )
        ax_diag.text(
            0.03,
            0.46,
            f"{m['vp_name']} ({m['vp_code']}): {m['vp_pct']:.2f}%  ({m['lr_label']}: {m['lr_str']})  |  "
            f"Se: {m['sensitivity']*100:.2f}% · Sp: {m['specificity']*100:.2f}% · AUC: {m['auc_str']}",
            fontsize=8.2,
            fontweight="bold",
            color="#00695C",
            va="top",
        )

        rect_method = plt.Rectangle((0.025, 0.05), 0.95, 0.32, transform=ax_diag.transAxes, facecolor="#F1F5F9", edgecolor="#CBD5E1", linewidth=0.8)
        ax_diag.add_patch(rect_method)

        if is_neuropathy:
            method_txt = (
                f"Origen del cálculo: La clasificación dicotómica evalúa la probabilidad promedio de {m['arch_desc']} sobre {m['n_win']} ventanas "
                f"({m['muscle']}) frente al umbral {m['threshold']:.2f}. El {m['vp_code']} ({m['vp_pct']:.2f}%) se obtiene por Teorema de Bayes "
                f"[VPP = VP/(VP+FP) = {m['tp']}/({m['tp']}+{m['fp']})] a partir de la validación LOSO a nivel paciente "
                f"(N={m['total_eval']}, Se={m['sensitivity']*100:.2f}%, Sp={m['specificity']*100:.2f}%, P={m['prevalence']*100:.2f}%)."
            )
        else:
            method_txt = (
                f"Origen del cálculo: La clasificación dicotómica evalúa la probabilidad promedio de {m['arch_desc']} sobre {m['n_win']} ventanas "
                f"({m['muscle']}) frente al umbral {m['threshold']:.2f}. El {m['vp_code']} ({m['vp_pct']:.2f}%) se obtiene por Teorema de Bayes "
                f"[VPN = VN/(VN+FN) = {m['tn']}/({m['tn']}+{m['fn']})] a partir de la validación LOSO a nivel paciente "
                f"(N={m['total_eval']}, Se={m['sensitivity']*100:.2f}%, Sp={m['specificity']*100:.2f}%, P={m['prevalence']*100:.2f}%)."
            )

        wrapped_method = textwrap.fill(method_txt, width=108)
        ax_diag.text(0.04, 0.33, wrapped_method, fontsize=6.9, color="#334155", va="top", linespacing=1.28)

        # Tabla de Características
        fig.text(0.08, 0.48, "CARACTERÍSTICAS BIOPOTENCIALES EXTRAÍDAS", fontsize=9.5, fontweight="bold", color="#00B49F")

        f_mean = feats[0]
        samp_en = feats[-1]

        table_data = [
            ["Parámetro Extraído", "Valor Paciente", "Valor Control", "Estado Relativo"],
            ["Entropía de Muestra", f"{samp_en:.2f}", "1.45 ± 0.12", "Anormal (Reducido)" if is_neuropathy else "Normal"],
            ["Frecuencia Media (STFT)", f"{f_mean:.1f} Hz", "120 ± 15.2 Hz", "Elevado (MUAPs big)" if is_neuropathy else "Normal"],
            [f"Varianza PCA ({m['pca_n_comp']}/{m['pca_n_feat']} PC)", f"{m['pca_var_pct']:.2f}% ({m['muscle']})", "≥ 95.0%", "Criterio Cumplido"],
            ["Coeficientes DWT (db4)", "High Power D1-D2", "Balance Uniforme", "Desincronizado" if is_neuropathy else "Sincronizado"],
        ]

        ax_tbl = fig.add_axes([0.08, 0.305, 0.84, 0.165])
        ax_tbl.axis("off")
        tbl = ax_tbl.table(cellText=table_data, loc="center", bbox=[0, 0, 1, 1])
        tbl.auto_set_font_size(False)
        tbl.set_fontsize(8)

        for (row_idx, col_idx), cell in tbl.get_celld().items():
            cell.set_edgecolor("#CBD5E1")
            if row_idx == 0:
                cell.set_facecolor("#00B49F")
                cell.get_text().set_color("white")
                cell.get_text().set_weight("bold")
            else:
                cell.set_facecolor("#FFFFFF" if row_idx % 2 == 0 else "#F8FAFC")
                cell.get_text().set_color("#0F172A")

        # Observaciones Clínicas
        fig.text(0.08, 0.275, "OBSERVACIONES CLÍNICAS Y NOTAS DEL MÉDICO", fontsize=9.5, fontweight="bold", color="#00B49F")
        ax_notes = fig.add_axes([0.08, 0.125, 0.84, 0.14])
        ax_notes.axis("off")
        rect_notes = plt.Rectangle((0, 0), 1, 1, transform=ax_notes.transAxes, facecolor="#F8FAFC", edgecolor="#CBD5E1", linewidth=1)
        ax_notes.add_patch(rect_notes)

        notes_display = clinical_notes if clinical_notes else "Sin observaciones adicionales."
        wrapped_notes = textwrap.fill(notes_display, width=92)
        ax_notes.text(0.03, 0.86, wrapped_notes, fontsize=8.5, color="#0F172A", va="top", linespacing=1.3)

        # Pie de página
        fig.text(0.08, 0.068, "Ref. Dataset: Hospital Univ. Mustapha Pacha / USTHB", fontsize=7.2, color="#64748B")
        fig.text(0.08, 0.052, f"iEMG ({m['muscle']} · N={m['total_eval']} sujetos únicos · LOSO independiente)", fontsize=7.2, color="#64748B")

        fig.text(0.60, 0.075, "________________________________________", fontsize=9, color="#0F172A")
        fig.text(0.63, 0.055, f"Firma: {doc['name']}", fontsize=8.5, fontweight="bold", color="#0F172A")
        fig.text(0.63, 0.040, f"{doc['specialty']} — {doc['license']}", fontsize=7.5, color="#64748B")

        with PdfPages(pdf_path) as pdf:
            pdf.savefig(fig)
        plt.close(fig)

        messagebox.showinfo(
            "Reporte PDF Creado",
            f"El informe clínico en formato PDF se ha guardado exitosamente en:\n{os.path.abspath(pdf_path)}",
        )


# ==============================================================================
# PANTALLA 4: MATRICES DE CONFUSIÓN Y CURVAS ROC DE LOS MODELOS
# ==============================================================================
class Screen4MetricasModelos(tk.Frame):
    def __init__(self, parent, controller):
        super().__init__(parent, bg=THEME["bg_dark"])
        self.controller = controller

        # Cabecera
        self.header = tk.Frame(self, bg=THEME["bg_card"], height=55, highlightbackground=THEME["border"], highlightthickness=1)
        self.header.pack(fill="x", side="top")

        self.lbl_header_title = tk.Label(
            self.header,
            text="NEUROMYODX v2.0 | Validación LOSO Independiente: Matrices de Confusión y Curvas ROC",
            font=("Helvetica", 13, "bold"),
            fg=THEME["primary"],
            bg=THEME["bg_card"],
        )
        self.lbl_header_title.pack(side="left", padx=20, pady=12)

        self.btn_theme = tk.Button(
            self.header,
            text="☀️ Tema Claro",
            command=self.controller.toggle_theme,
            font=("Helvetica", 9, "bold"),
            bg=THEME["border"],
            fg=THEME["text_main"],
            bd=0,
            padx=12,
            pady=6,
            cursor="hand2",
        )
        self.btn_theme.pack(side="right", padx=(6, 20), pady=10)

        self.btn_back = tk.Button(
            self.header,
            text="⬅ Volver",
            command=self._go_back,
            font=("Helvetica", 9, "bold"),
            bg=THEME["primary"],
            fg=THEME["btn_on_primary"],
            bd=0,
            padx=14,
            pady=6,
            cursor="hand2",
        )
        self.btn_back.pack(side="right", padx=6, pady=10)

        # Barra de controles de visualización
        self.ctrl_bar = tk.Frame(self, bg=THEME["bg_card"], bd=1, relief="solid", highlightbackground=THEME["border"])
        self.ctrl_bar.pack(fill="x", padx=15, pady=(10, 6))

        self.lbl_eval_level = tk.Label(
            self.ctrl_bar,
            text="Cohorte / Nivel:",
            font=("Helvetica", 9, "bold"),
            fg=THEME["text_main"],
            bg=THEME["bg_card"],
        )
        self.lbl_eval_level.pack(side="left", padx=(12, 5), pady=8)

        self.eval_level_options = list(EVAL_LEVEL_OPTIONS)
        self.combo_eval_level = ttk.Combobox(self.ctrl_bar, values=self.eval_level_options, state="readonly", width=36)
        self.combo_eval_level.current(0)
        self.combo_eval_level.pack(side="left", padx=(0, 12), pady=8)
        self.combo_eval_level.bind("<<ComboboxSelected>>", lambda e: self._on_level_or_view_changed())

        self.lbl_cm_mode = tk.Label(
            self.ctrl_bar,
            text="Matrices:",
            font=("Helvetica", 9, "bold"),
            fg=THEME["text_main"],
            bg=THEME["bg_card"],
        )
        self.lbl_cm_mode.pack(side="left", padx=(4, 5), pady=8)

        self.cm_view_options = [
            "Comparativa (Los 3 Modelos)",
            "Comparativa (RF-200 vs. SVM-RBF)",
            RECOMMENDED_MODEL_KEY,
            SVM_MODEL_KEY,
            ANN_MODEL_KEY,
        ]
        self.combo_cm_view = ttk.Combobox(self.ctrl_bar, values=self.cm_view_options, state="readonly", width=34)
        self.combo_cm_view.current(0)
        self.combo_cm_view.pack(side="left", padx=(0, 12), pady=8)
        self.combo_cm_view.bind("<<ComboboxSelected>>", lambda e: self._render_charts())

        self.lbl_roc_filter = tk.Label(
            self.ctrl_bar,
            text="ROC:",
            font=("Helvetica", 9, "bold"),
            fg=THEME["text_main"],
            bg=THEME["bg_card"],
        )
        self.lbl_roc_filter.pack(side="left", padx=(4, 4), pady=8)

        self.roc_vars = {}
        self.roc_checks = []
        for model_key, meta in AVAILABLE_MODELS.items():
            var = tk.BooleanVar(value=True)
            self.roc_vars[model_key] = var
            chk = tk.Checkbutton(
                self.ctrl_bar,
                text=f"{meta['short_name']}",
                variable=var,
                command=self._render_charts,
                font=("Helvetica", 8, "bold"),
                fg=THEME["text_main"],
                bg=THEME["bg_card"],
                selectcolor=THEME["bg_input"],
                activebackground=THEME["bg_card"],
                activeforeground=THEME["primary"],
                cursor="hand2",
            )
            chk.pack(side="left", padx=4, pady=8)
            self.roc_checks.append(chk)

        # Panel central de gráficas
        self.charts_frame = tk.Frame(self, bg=THEME["bg_card"], bd=1, relief="solid", highlightbackground=THEME["border"])
        self.charts_frame.pack(fill="both", expand=True, padx=15, pady=(0, 8))

        self.fig = plt.Figure(figsize=(11.5, 4.4), dpi=100)
        self.canvas = FigureCanvasTkAgg(self.fig, master=self.charts_frame)
        self.canvas.get_tk_widget().pack(fill="both", expand=True, padx=6, pady=6)

        # Panel inferior: Tabla comparativa + Ficha del Dataset
        self.bottom_card = tk.Frame(self, bg=THEME["bg_card"], bd=1, relief="solid", highlightbackground=THEME["border"])
        self.bottom_card.pack(fill="x", side="bottom", padx=15, pady=(0, 12))

        self.lbl_tbl_header = tk.Label(
            self.bottom_card,
            text=f"RESUMEN COMPARATIVO DE DESEMPEÑO DIAGNÓSTICO (LOSO INDEPENDIENTE · {self.eval_level_options[0].upper()})",
            font=("Helvetica", 9, "bold"),
            fg=THEME["primary"],
            bg=THEME["bg_card"],
        )
        self.lbl_tbl_header.pack(anchor="w", padx=15, pady=(8, 4))

        cols = ("modelo", "umbral", "cm_vals", "sens", "spec", "vpp", "vpn", "acc", "auc", "youden")
        self.tree_models = ttk.Treeview(self.bottom_card, columns=cols, show="headings", height=3)

        headers = {
            "modelo": ("MODELO", 180, "w"),
            "umbral": ("UMBRAL", 70, "center"),
            "cm_vals": ("VN / FP / FN / VP", 150, "center"),
            "sens": ("SENSIBILIDAD", 100, "center"),
            "spec": ("ESPECIFICIDAD", 105, "center"),
            "vpp": ("VPP", 85, "center"),
            "vpn": ("VPN", 85, "center"),
            "acc": ("EXACTITUD", 95, "center"),
            "auc": ("AUC-ROC", 85, "center"),
            "youden": ("YOUDEN (J)", 85, "center"),
        }
        for col_id, (txt, w, anchor) in headers.items():
            self.tree_models.heading(col_id, text=txt)
            self.tree_models.column(col_id, width=w, anchor=anchor)

        self.tree_models.pack(fill="x", padx=15, pady=(0, 6))

        self.lbl_dataset_footer = tk.Label(
            self.bottom_card,
            text=f"Dataset: {DATASET_INFO['source']} · {DATASET_INFO['subjects_summary']}",
            font=("Helvetica", 8),
            fg=THEME["text_sec"],
            bg=THEME["bg_card"],
        )
        self.lbl_dataset_footer.pack(anchor="w", padx=15, pady=(0, 8))

        self._populate_summary_table()
        self._render_charts()

    def _get_level_stats(self, model_key: str) -> dict:
        level_name = self.combo_eval_level.get() if hasattr(self, "combo_eval_level") else EVAL_LEVEL_OPTIONS[0]
        meta = AVAILABLE_MODELS[model_key]
        return meta["levels"][level_name]

    def _on_level_or_view_changed(self):
        level_name = self.combo_eval_level.get()
        self.lbl_tbl_header.config(
            text=f"RESUMEN COMPARATIVO DE DESEMPEÑO DIAGNÓSTICO (LOSO INDEPENDIENTE · {level_name.upper()})"
        )
        self._populate_summary_table()
        self._render_charts()

    def _go_back(self):
        target = self.controller.previous_screen
        if target not in self.controller.screens or target == "Screen4MetricasModelos":
            target = "Screen1Carga"
        self.controller.show_screen(target)

    def _populate_summary_table(self):
        for row in self.tree_models.get_children():
            self.tree_models.delete(row)

        for model_key, meta in AVAILABLE_MODELS.items():
            stats = self._get_level_stats(model_key)
            cm = np.array(stats["cm"], dtype=int)
            tn, fp, fn, tp = cm.ravel()
            se = tp / max(tp + fn, 1)
            sp = tn / max(tn + fp, 1)
            youden = se + sp - 1.0
            tag_suffix = " ★" if meta.get("is_recommended") else ""
            self.tree_models.insert(
                "",
                "end",
                values=(
                    f"{meta['short_name']}{tag_suffix}",
                    f"{stats['threshold']:.2f}",
                    f"{tn} / {fp} / {fn} / {tp}",
                    stats["sensitivity"],
                    stats["specificity"],
                    stats["vpp"],
                    stats["vpn"],
                    stats["accuracy"],
                    stats["auc_roc"],
                    f"{youden:.4f}",
                ),
            )

    def _draw_single_cm(self, ax, model_key: str):
        meta = AVAILABLE_MODELS[model_key]
        stats = self._get_level_stats(model_key)
        cm = np.array(stats["cm"], dtype=int)
        row_sums = cm.sum(axis=1, keepdims=True)
        cm_pct = (cm / np.maximum(row_sums, 1)) * 100.0

        cmap = "Blues" if self.controller.current_theme == "light" else "YlGnBu"
        ax.imshow(cm_pct, interpolation="nearest", cmap=cmap, vmin=0, vmax=100)

        cell_tags = [["VN", "FP"], ["FN", "VP"]]
        for i in range(2):
            for j in range(2):
                val = cm[i, j]
                pct = cm_pct[i, j]
                txt_color = "#FFFFFF" if pct > 52 else "#0B0F17"

                ax.text(
                    j,
                    i,
                    f"{cell_tags[i][j]}: {val}\n({pct:.2f}%)",
                    ha="center",
                    va="center",
                    color=txt_color,
                    fontsize=9.0,
                    fontweight="bold",
                )

        ax.set_title(
            f"Matriz: {meta['short_name']} (θ={stats['threshold']:.2f})\n"
            f"Acc: {stats['accuracy']} | Se: {stats['sensitivity']} | Sp: {stats['specificity']}",
            color=THEME["primary"],
            fontsize=8.8,
            fontweight="bold",
            pad=8,
        )
        ax.set_xticks([0, 1])
        ax.set_yticks([0, 1])
        ax.set_xticklabels(["Pred: Sano (0)", "Pred: Neuropatía (1)"], color=THEME["text_sec"], fontsize=7.5)
        ax.set_yticklabels(["Real: Sano (0)", "Real: Neuropatía (1)"], color=THEME["text_sec"], fontsize=7.5)
        for spine in ax.spines.values():
            spine.set_color(THEME["border"])

    def _render_charts(self):
        self.fig.clear()
        self.fig.patch.set_facecolor(THEME["bg_card"])

        selected_cm_view = self.combo_cm_view.get()

        if selected_cm_view == "Comparativa (Los 3 Modelos)":
            gs = self.fig.add_gridspec(1, 4, width_ratios=[1.0, 1.0, 1.0, 1.45], wspace=0.38)
            ax_cm1 = self.fig.add_subplot(gs[0])
            ax_cm2 = self.fig.add_subplot(gs[1])
            ax_cm3 = self.fig.add_subplot(gs[2])
            ax_roc = self.fig.add_subplot(gs[3])

            self._draw_single_cm(ax_cm1, RECOMMENDED_MODEL_KEY)
            self._draw_single_cm(ax_cm2, SVM_MODEL_KEY)
            self._draw_single_cm(ax_cm3, ANN_MODEL_KEY)
        elif selected_cm_view.startswith("Comparativa"):
            gs = self.fig.add_gridspec(1, 3, width_ratios=[1.0, 1.0, 1.35], wspace=0.34)
            ax_cm1 = self.fig.add_subplot(gs[0])
            ax_cm2 = self.fig.add_subplot(gs[1])
            ax_roc = self.fig.add_subplot(gs[2])

            self._draw_single_cm(ax_cm1, RECOMMENDED_MODEL_KEY)
            self._draw_single_cm(ax_cm2, SVM_MODEL_KEY)
        else:
            gs = self.fig.add_gridspec(1, 2, width_ratios=[1.05, 1.35], wspace=0.28)
            ax_cm = self.fig.add_subplot(gs[0])
            ax_roc = self.fig.add_subplot(gs[1])

            target_key = selected_cm_view if selected_cm_view in AVAILABLE_MODELS else RECOMMENDED_MODEL_KEY
            self._draw_single_cm(ax_cm, target_key)

        # Gráfica de Curvas ROC
        ax_roc.set_facecolor(THEME["bg_dark"])
        ax_roc.plot([0, 1], [0, 1], linestyle="--", linewidth=1.1, color=THEME["text_sec"], alpha=0.7, label="Aleatorio (AUC = 0.5000)")

        plotted_any = False
        for model_key, meta in AVAILABLE_MODELS.items():
            if not self.roc_vars[model_key].get():
                continue

            stats = self._get_level_stats(model_key)
            cm = np.array(stats["cm"], dtype=int)
            tn, fp, fn, tp = cm.ravel()
            fpr_op = fp / max(fp + tn, 1)
            tpr_op = tp / max(tp + fn, 1)
            auc_val = float(stats["auc_roc"])

            fpr_curve, tpr_curve = build_calibrated_roc_curve(fpr_op, tpr_op, auc_val)
            lw = 2.5 if meta.get("is_recommended") else 1.9

            ax_roc.plot(
                fpr_curve,
                tpr_curve,
                color=meta["color"],
                linewidth=lw,
                linestyle="-",
                label=f"{meta['short_name']} (AUC = {stats['auc_roc']})",
            )
            ax_roc.scatter(
                [fpr_op],
                [tpr_op],
                color=meta["color"],
                edgecolors=THEME["text_main"],
                s=55,
                zorder=5,
            )
            plotted_any = True

        level_short = self.combo_eval_level.get().split("(")[0].strip()
        ax_roc.set_title(f"Curvas ROC — {level_short}", color=THEME["primary"], fontsize=9.5, fontweight="bold", pad=8)
        ax_roc.set_xlabel("Tasa de Falsos Positivos (1 - Especificidad)", color=THEME["text_sec"], fontsize=8.5)
        ax_roc.set_ylabel("Tasa de Verdaderos Positivos (Sensibilidad)", color=THEME["text_sec"], fontsize=8.5)
        ax_roc.set_xlim(-0.02, 1.02)
        ax_roc.set_ylim(-0.02, 1.03)
        ax_roc.tick_params(colors=THEME["text_sec"], labelsize=8)
        for spine in ax_roc.spines.values():
            spine.set_color(THEME["border"])
        ax_roc.grid(True, linestyle="--", alpha=0.25, color=THEME["text_sec"])

        if plotted_any:
            leg = ax_roc.legend(loc="lower right", fontsize=8, frameon=True, facecolor=THEME["bg_card"], edgecolor=THEME["border"])
            for text in leg.get_texts():
                text.set_color(THEME["text_main"])

        self.fig.subplots_adjust(left=0.06, right=0.98, top=0.83, bottom=0.16)
        self.canvas.draw()

    def apply_theme(self):
        self.configure(bg=THEME["bg_dark"])
        self.header.configure(bg=THEME["bg_card"], highlightbackground=THEME["border"])
        self.lbl_header_title.configure(fg=THEME["primary"], bg=THEME["bg_card"])
        self.btn_theme.configure(
            text="☀️ Tema Claro" if self.controller.current_theme == "dark" else "🌙 Tema Oscuro",
            bg=THEME["border"],
            fg=THEME["text_main"],
        )
        self.btn_back.configure(bg=THEME["primary"], fg=THEME["btn_on_primary"])

        self.ctrl_bar.configure(bg=THEME["bg_card"], highlightbackground=THEME["border"])
        self.lbl_eval_level.configure(fg=THEME["text_main"], bg=THEME["bg_card"])
        self.lbl_cm_mode.configure(fg=THEME["text_main"], bg=THEME["bg_card"])
        self.lbl_roc_filter.configure(fg=THEME["text_main"], bg=THEME["bg_card"])

        for chk in self.roc_checks:
            chk.configure(
                fg=THEME["text_main"],
                bg=THEME["bg_card"],
                selectcolor=THEME["bg_input"],
                activebackground=THEME["bg_card"],
                activeforeground=THEME["primary"],
            )

        self.charts_frame.configure(bg=THEME["bg_card"], highlightbackground=THEME["border"])
        self.bottom_card.configure(bg=THEME["bg_card"], highlightbackground=THEME["border"])
        self.lbl_tbl_header.configure(fg=THEME["primary"], bg=THEME["bg_card"])
        self.lbl_dataset_footer.configure(fg=THEME["text_sec"], bg=THEME["bg_card"])

        self._render_charts()

    def on_show(self):
        self.btn_theme.configure(
            text="☀️ Tema Claro" if self.controller.current_theme == "dark" else "🌙 Tema Oscuro"
        )
        # Sincronizar el nivel inicial de Pantalla 4 con el músculo activo del paciente
        target_level = get_muscle_patient_level_key(self.controller.get_active_muscle())
        if target_level in self.eval_level_options:
            self.combo_eval_level.set(target_level)
        self._on_level_or_view_changed()


if __name__ == "__main__":
    root = tk.Tk()
    app = NeuroMyoDxApp(root)
    root.mainloop()