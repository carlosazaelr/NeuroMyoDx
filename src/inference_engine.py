import os
import time
import inspect
from collections import defaultdict
import numpy as np
import joblib

from sklearn.svm import SVC
from sklearn.calibration import CalibratedClassifierCV
from sklearn.ensemble import RandomForestClassifier
from sklearn.neural_network import MLPClassifier
from sklearn.model_selection import LeaveOneGroupOut
from sklearn.utils.class_weight import compute_class_weight
from sklearn.metrics import confusion_matrix, roc_auc_score, accuracy_score

from dataset_loader import SUPPORTED_MUSCLES, get_muscle_slug, normalize_muscle_group

try:
    from preprocessor import IEMGPreprocessor
except ImportError:
    from preprocessor_2 import IEMGPreprocessor

try:
    from feature_extractor import MultidomainFeatureExtractor
except ImportError:
    from feature_extractor_2 import MultidomainFeatureExtractor

try:
    from clustering import UnsupervisedAnalyzer
except ImportError:
    from clustering_2 import UnsupervisedAnalyzer

try:
    import tensorflow as tf
    HAS_TF = True
except Exception:
    HAS_TF = False


class _KerasProbaWrapper:
    """Envuelve un modelo Keras para exponer .predict_proba(X) de forma uniforme."""

    def __init__(self, keras_model):
        self.keras_model = keras_model

    def __call__(self, x, training=False):
        return self.keras_model(x, training=training)

    def predict_proba(self, x: np.ndarray) -> np.ndarray:
        x_arr = np.asarray(x, dtype=np.float32)
        return self.keras_model(x_arr, training=False).numpy()


class ALSInferenceEngine:
    """
    Motor principal: entrenamiento offline con validación LOSO, exportación del modelo
    e inferencia calibrada para SVM-RBF, ANN-MLP y Random Forest.
    Integrado con los metadatos de dataset_loader.py (subject_id con namespace clínico,
    grupo muscular normalizado en SUPPORTED_MUSCLES y target_fs por registro).
    """

    def __init__(
        self,
        model_path: str = "./models/model_svm_biceps.joblib",
        model_type: str = None,
        target_muscle: str = None,
        threshold: float = 0.40,
        svm_c: float = 2.0,
        svm_gamma: str = "scale",
        rf_estimators: int = 200,
        ann_epochs: int = 35,
        muscle_aware: bool = None,
        fs: int = 4000,
        notch_freq: float = 50.0,
    ):
        self.model_type = self._infer_model_type(model_type, model_path)
        self.model_path = self._resolve_model_path(model_path, self.model_type)
        self.target_muscle = self._infer_target_muscle(target_muscle, self.model_path)
        self.threshold = float(threshold)
        self.svm_c = svm_c
        self.svm_gamma = svm_gamma
        self.rf_estimators = rf_estimators
        self.ann_epochs = ann_epochs
        self.muscle_aware = muscle_aware  # None => auto según número de músculos en entrenamiento
        self.fs = int(fs)
        self.notch_freq = notch_freq

        self.preprocessor = IEMGPreprocessor(fs=self.fs, notch_freq=self.notch_freq)
        self.extractor = MultidomainFeatureExtractor(fs=self.fs)
        self.analyzer = None
        self.model = None

    @staticmethod
    def _resolve_model_path(model_path: str, model_type: str) -> str:
        """
        Si se solicita ANN con extensión .keras pero TensorFlow no está instalado,
        redirige limpiamente a .joblib (MLPClassifier) para evitar fallos al recargar.
        """
        if model_type == "ann" and not HAS_TF and model_path.endswith(".keras"):
            base, _ = os.path.splitext(model_path)
            fallback_path = f"{base}.joblib"
            print(
                f"[AVISO] TensorFlow no disponible; el modelo ANN usará MLPClassifier "
                f"serializado en '{fallback_path}'."
            )
            return fallback_path
        return model_path

    @staticmethod
    def _infer_model_type(model_type: str, model_path: str) -> str:
        if model_type:
            m = model_type.strip().lower()
            if m in ("svm", "ann", "rf"):
                return m
        fname = os.path.basename(model_path).lower()
        if fname.endswith(".keras") or "ann" in fname:
            return "ann"
        if "rf" in fname or "forest" in fname:
            return "rf"
        return "svm"

    @staticmethod
    def _infer_target_muscle(target_muscle: str, model_path: str):
        if target_muscle:
            normalized = normalize_muscle_group(muscle_raw=str(target_muscle))
            if normalized != "Unknown":
                return normalized
            cleaned = str(target_muscle).strip()
            return cleaned if cleaned and cleaned.lower() != "unknown" else None

        if model_path:
            normalized_path = normalize_muscle_group(filepath=model_path)
            if normalized_path in SUPPORTED_MUSCLES:
                return normalized_path

            fname = os.path.basename(model_path).lower()
            for m_name in SUPPORTED_MUSCLES:
                if get_muscle_slug(m_name) in fname:
                    return m_name

        return None

    def build_feature_matrix_from_dataset(
        self,
        dataset: list,
        window_len_ms: int = 1000,
        overlap_ms: int = 500,
        binary_only: bool = True,
        filter_target_muscle: bool = False,
    ):
        if window_len_ms <= 0 or not (0 <= overlap_ms < window_len_ms):
            raise ValueError(
                f"Parámetros de ventaneo inválidos: window_len_ms={window_len_ms}, overlap_ms={overlap_ms}."
            )

        X_list, y_list, groups_list, muscles_list = [], [], [], []
        win_samples = int((window_len_ms / 1000.0) * self.fs)
        step_samples = max(1, int(((window_len_ms - overlap_ms) / 1000.0) * self.fs))

        skipped_fs = 0
        skipped_non_binary = 0
        skipped_short = 0
        skipped_muscle = 0

        print(f"[INFO] Extrayendo características por ventanas temporales (fs={self.fs} Hz)...")
        for sample in dataset:
            rec_fs = int(sample.get("target_fs", self.fs))
            if rec_fs != self.fs:
                skipped_fs += 1
                continue

            label = int(sample["label"])
            if binary_only and label not in (0, 1):
                skipped_non_binary += 1
                continue

            muscle = normalize_muscle_group(
                muscle_raw=str(sample.get("muscle", "Unknown")),
                filepath=str(sample.get("filename", "")),
            )
            if filter_target_muscle and self.target_muscle and muscle != self.target_muscle:
                skipped_muscle += 1
                continue

            sig = np.asarray(sample["signal"], dtype=np.float64).ravel()
            subj = str(sample["subject_id"])

            if len(sig) < win_samples:
                skipped_short += 1
                continue

            num_wins = (len(sig) - win_samples) // step_samples + 1
            for i in range(num_wins):
                start = i * step_samples
                raw_win = sig[start: start + win_samples]

                proc_win = self.preprocessor.preprocess_window(raw_win)
                feat_vec = self.extractor.extract_full_vector(proc_win)

                X_list.append(feat_vec)
                y_list.append(label)
                groups_list.append(subj)
                muscles_list.append(muscle)

        if skipped_fs:
            print(f"[ADVERTENCIA] Se omitieron {skipped_fs} registros con target_fs != {self.fs} Hz.")
        if skipped_non_binary:
            print(f"[ADVERTENCIA] Se omitieron {skipped_non_binary} registros no binarios (ej. Miopatía label=2).")
        if skipped_muscle:
            print(f"[INFO] Se filtraron {skipped_muscle} registros fuera del músculo objetivo '{self.target_muscle}'.")
        if skipped_short:
            print(f"[ADVERTENCIA] Se omitieron {skipped_short} registros más cortos que {win_samples} muestras.")

        if not X_list:
            return (
                np.empty((0, 0), dtype=np.float64),
                np.empty((0,), dtype=int),
                np.empty((0,), dtype=object),
                np.empty((0,), dtype=object),
            )

        return (
            np.asarray(X_list, dtype=np.float64),
            np.asarray(y_list, dtype=int),
            np.asarray(groups_list, dtype=object),
            np.asarray(muscles_list, dtype=object),
        )

    def _create_classifier(self, input_dim: int = None, cv_splits: int = 3):
        """Construye el clasificador correspondiente al tipo activo ('svm', 'ann' o 'rf')."""
        if self.model_type == "svm":
            base_svc = SVC(
                C=self.svm_c,
                kernel="rbf",
                gamma=self.svm_gamma,
                class_weight="balanced",
                random_state=42,
            )
            cv_val = max(2, int(cv_splits))
            sig_params = inspect.signature(CalibratedClassifierCV.__init__).parameters
            if "ensemble" in sig_params:
                return CalibratedClassifierCV(estimator=base_svc, cv=cv_val, method="sigmoid", ensemble=False)
            elif "estimator" in sig_params:
                return CalibratedClassifierCV(estimator=base_svc, cv=cv_val, method="sigmoid")
            else:
                return CalibratedClassifierCV(base_estimator=base_svc, cv=cv_val, method="sigmoid")

        if self.model_type == "rf":
            return RandomForestClassifier(
                n_estimators=self.rf_estimators,
                max_depth=15,
                min_samples_leaf=2,
                class_weight="balanced",
                random_state=42,
                n_jobs=-1,
            )

        if self.model_type == "ann":
            if HAS_TF:
                tf.keras.backend.clear_session()
                tf.random.set_seed(42)
                model = tf.keras.Sequential([
                    tf.keras.layers.Input(shape=(input_dim,)),
                    tf.keras.layers.Dense(32, activation="relu", name="dense_1"),
                    tf.keras.layers.Dense(16, activation="relu", name="dense_2"),
                    tf.keras.layers.Dense(2, activation="softmax", name="dense_out"),
                ])
                model.compile(
                    optimizer=tf.keras.optimizers.Adam(learning_rate=1e-3),
                    loss="sparse_categorical_crossentropy",
                    metrics=["accuracy"],
                )
                return model
            return MLPClassifier(
                hidden_layer_sizes=(32, 16),
                activation="relu",
                solver="adam",
                max_iter=300,
                early_stopping=True,
                random_state=42,
            )

        raise ValueError(f"Tipo de modelo no soportado: '{self.model_type}'")

    def _fit_classifier(self, clf, X_train: np.ndarray, y_train: np.ndarray):
        if self.model_type == "ann" and HAS_TF and isinstance(clf, tf.keras.Model):
            classes = np.array([0, 1])
            weights = compute_class_weight(class_weight="balanced", classes=classes, y=y_train)
            class_weight_dict = {0: float(weights[0]), 1: float(weights[1])}
            clf.fit(
                X_train.astype(np.float32),
                y_train.astype(np.int32),
                epochs=self.ann_epochs,
                batch_size=64,
                class_weight=class_weight_dict,
                verbose=0,
            )
        else:
            clf.fit(X_train, y_train)
        return clf

    def _predict_proba_positive(self, clf, X_test: np.ndarray) -> np.ndarray:
        if self.model_type == "ann" and HAS_TF and isinstance(clf, tf.keras.Model):
            return clf(X_test.astype(np.float32), training=False).numpy()[:, 1]
        return clf.predict_proba(X_test)[:, 1]

    @staticmethod
    def _compute_metrics_dict(y_true: np.ndarray, y_pred: np.ndarray, y_prob: np.ndarray) -> dict:
        cm = confusion_matrix(y_true, y_pred, labels=[0, 1])
        TN, FP, FN, TP = cm.ravel()

        sens = TP / (TP + FN) if (TP + FN) > 0 else 0.0
        spec = TN / (TN + FP) if (TN + FP) > 0 else 0.0
        vpp = TP / (TP + FP) if (TP + FP) > 0 else 0.0
        vpn = TN / (TN + FN) if (TN + FN) > 0 else 0.0
        acc = accuracy_score(y_true, y_pred)
        auc = roc_auc_score(y_true, y_prob) if len(np.unique(y_true)) > 1 else float("nan")

        return {
            "cm": cm,
            "tn": int(TN),
            "fp": int(FP),
            "fn": int(FN),
            "tp": int(TP),
            "se": float(sens),
            "sp": float(spec),
            "vpp": float(vpp),
            "vpn": float(vpn),
            "acc": float(acc),
            "auc": float(auc),
        }

    def _print_diagnostic_report(self, title: str, y_true: np.ndarray, y_pred: np.ndarray, y_prob: np.ndarray) -> dict:
        m = self._compute_metrics_dict(y_true, y_pred, y_prob)
        print(f"\n================ {title} ================")
        print(f"Matriz de Confusión:\n{m['cm']}")
        print(f"Sensibilidad (Se):       {m['se']*100:.2f}%")
        print(f"Especificidad (Sp):      {m['sp']*100:.2f}%")
        print(f"Valor Predictivo Pos.:  {m['vpp']*100:.2f}%")
        print(f"Valor Predictivo Neg.:  {m['vpn']*100:.2f}%")
        print(f"Precisión Global (Acc): {m['acc']*100:.2f}%")
        print(f"Área Bajo la Curva ROC: {m['auc']:.4f}")
        print("=" * (34 + len(title)))
        return m

    def evaluate_patient_level(
        self,
        subject_ids,
        y_true_windows,
        y_prob_windows,
        threshold: float = None,
        title: str = None,
        return_arrays: bool = False,
    ):
        active_thr = self.threshold if threshold is None else float(threshold)
        patient_probs = defaultdict(list)
        patient_labels = {}
        label_conflicts = set()

        for subj, y_t, y_p in zip(subject_ids, y_true_windows, y_prob_windows):
            subj_key = str(subj)
            label_int = int(y_t)
            if subj_key in patient_labels and patient_labels[subj_key] != label_int:
                label_conflicts.add(subj_key)
            patient_probs[subj_key].append(float(y_p))
            patient_labels[subj_key] = label_int

        if label_conflicts:
            print(
                f"[ADVERTENCIA] Conflicto de etiquetas clínicas en subject_id: {sorted(label_conflicts)}. "
                f"Verifique 'namespace_subject_by_label=True' en dataset_loader.py."
            )

        ordered_ids = sorted(patient_probs.keys())
        y_true_pat, y_prob_pat, y_pred_pat = [], [], []
        for subj in ordered_ids:
            mean_p = float(np.mean(patient_probs[subj]))
            y_true_pat.append(patient_labels[subj])
            y_prob_pat.append(mean_p)
            y_pred_pat.append(1 if mean_p >= active_thr else 0)

        y_true_arr = np.asarray(y_true_pat, dtype=int)
        y_prob_arr = np.asarray(y_prob_pat, dtype=float)
        y_pred_arr = np.asarray(y_pred_pat, dtype=int)

        m = self._compute_metrics_dict(y_true_arr, y_pred_arr, y_prob_arr)
        m["n_patients"] = len(ordered_ids)

        header = title or f"RESULTADOS A NIVEL PACIENTE (AGREGACIÓN MULTIVENTANA - {self.model_type.upper()})"
        print(f"\n=== {header} (N={len(ordered_ids)} sujetos) ===")
        print(f"Matriz de Confusión:\n[[{m['tn']}  {m['fp']}]\n [{m['fn']}  {m['tp']}]]")
        print(f"Sensibilidad (Se): {m['se']*100:.2f}% | Especificidad (Sp): {m['sp']*100:.2f}%")
        print(f"VPP:               {m['vpp']*100:.2f}% | VPN:               {m['vpn']*100:.2f}%")
        print(f"Precisión (Acc):   {m['acc']*100:.2f}% | AUC-ROC:           {m['auc']:.4f}")

        if return_arrays:
            return m, np.asarray(ordered_ids, dtype=object), y_true_arr, y_prob_arr, y_pred_arr
        return m

    def train_and_validate_loso(self, dataset: list = None, precomputed_features: tuple = None) -> dict:
        if precomputed_features is not None:
            X, y, groups, muscles = precomputed_features
        elif dataset is not None:
            X, y, groups, muscles = self.build_feature_matrix_from_dataset(dataset)
        else:
            raise ValueError("Debe proporcionar 'dataset' o 'precomputed_features'.")

        if len(y) == 0:
            raise ValueError("La matriz de características está vacía; no es posible entrenar el modelo.")

        X = np.asarray(X, dtype=np.float64)
        y_true_arr = np.asarray(y, dtype=int)
        groups = np.asarray(groups, dtype=object)
        muscles = np.array([normalize_muscle_group(str(m)) for m in muscles], dtype=object)

        unique_classes = np.unique(y_true_arr)
        if len(unique_classes) < 2:
            raise ValueError(
                f"Se requieren ambas clases (0 y 1) para entrenar/validar LOSO; encontradas: {unique_classes.tolist()}."
            )

        unique_groups = np.unique(groups)
        total_folds = len(unique_groups)
        if total_folds < 2:
            raise ValueError(f"Se requieren al menos 2 sujetos únicos para LOSO; encontrados: {total_folds}.")

        np.random.seed(42)
        logo = LeaveOneGroupOut()

        label_map = {"svm": "SVM-RBF", "ann": "ANN-MLP", "rf": "Random Forest"}
        model_label = label_map.get(self.model_type, self.model_type.upper())

        unique_muscles = sorted({str(m) for m in muscles})
        is_single_muscle = (len(unique_muscles) == 1)

        if is_single_muscle:
            self.target_muscle = unique_muscles[0]
            use_muscle_aware = False if self.muscle_aware is None else bool(self.muscle_aware)
        else:
            use_muscle_aware = True if self.muscle_aware is None else bool(self.muscle_aware)

        self.muscle_aware = use_muscle_aware

        # Arreglos Out-of-Fold alineados exactamente con los índices originales
        y_pred_oof = np.empty(len(y_true_arr), dtype=int)
        y_prob_oof = np.empty(len(y_true_arr), dtype=float)

        t_loso_start = time.time()

        scope_label = (
            f"Cohorte Exclusiva: {self.target_muscle}"
            if is_single_muscle
            else "Cohorte Multimuscular + Ajuste Muscular"
        )
        print(f"\n--- Ejecutando Validación LOSO ({model_label} | {scope_label}) sobre {total_folds} Sujetos ---")

        for fold_idx, (train_idx, test_idx) in enumerate(logo.split(X, y_true_arr, groups=groups), start=1):
            X_train, X_test = X[train_idx], X[test_idx]
            y_train = y_true_arr[train_idx]
            m_train = muscles[train_idx] if use_muscle_aware else None
            m_test = muscles[test_idx] if use_muscle_aware else None

            # Estandarización + PCA ajustados estrictamente sobre entrenamiento (sin fuga de datos)
            analyzer_fold = UnsupervisedAnalyzer(variance_threshold=0.95, muscle_aware=use_muscle_aware)
            X_train_pca = analyzer_fold.fit_transform_pca(X_train, muscles=m_train, verbose=False)
            X_test_pca = analyzer_fold.transform_pca(X_test, muscles=m_test)

            _, class_counts = np.unique(y_train, return_counts=True)
            cv_splits = int(min(3, np.min(class_counts)))
            clf_fold = self._create_classifier(input_dim=X_train_pca.shape[1], cv_splits=cv_splits)
            self._fit_classifier(clf_fold, X_train_pca, y_train)

            probs = self._predict_proba_positive(clf_fold, X_test_pca)
            preds = (probs >= self.threshold).astype(int)

            y_pred_oof[test_idx] = preds
            y_prob_oof[test_idx] = probs

            if fold_idx % 50 == 0 or fold_idx == total_folds:
                elapsed = time.time() - t_loso_start
                print(f"[LOSO - {model_label}] Sujeto {fold_idx}/{total_folds} completado | Tiempo: {elapsed:.1f}s")

        loso_elapsed = time.time() - t_loso_start

        if is_single_muscle:
            report_title = f"RESULTADOS LOSO — {self.target_muscle.upper()} ({model_label})"
        else:
            report_title = f"RESULTADOS PRUEBA DIAGNÓSTICA GLOBAL (LOSO - {model_label})"

        window_metrics = self._print_diagnostic_report(
            report_title,
            y_true_arr,
            y_pred_oof,
            y_prob_oof,
        )

        # Desglose por músculo solo si la cohorte contiene múltiples músculos
        muscle_metrics = {}
        if is_single_muscle:
            muscle_metrics[self.target_muscle] = window_metrics
        else:
            for m_name in SUPPORTED_MUSCLES:
                m_mask = (muscles == m_name)
                if np.any(m_mask):
                    muscle_metrics[m_name] = self._print_diagnostic_report(
                        f"DESGLOSE POR MÚSCULO ({model_label}): {m_name.upper()}",
                        y_true_arr[m_mask],
                        y_pred_oof[m_mask],
                        y_prob_oof[m_mask],
                    )

        # Evaluación agregada por paciente (expone vectores OOF para optimización de umbral)
        pat_suffix = f"{self.target_muscle.upper()} - {model_label}" if is_single_muscle else model_label
        patient_metrics, patient_ids, patient_y_true, patient_y_prob, patient_y_pred = (
            self.evaluate_patient_level(
                groups,
                y_true_arr,
                y_prob_oof,
                threshold=self.threshold,
                title=f"RESULTADOS A NIVEL PACIENTE (AGREGACIÓN MULTIVENTANA - {pat_suffix})",
                return_arrays=True,
            )
        )

        # Entrenamiento final con la totalidad de la cohorte y serialización
        print(f"\n[INFO] Entrenando modelo final {model_label} ({scope_label})...")
        self.analyzer = UnsupervisedAnalyzer(variance_threshold=0.95, muscle_aware=use_muscle_aware)
        X_pca_final = self.analyzer.fit_transform_pca(
            X,
            muscles=muscles if use_muscle_aware else None,
            verbose=True,
        )

        _, final_counts = np.unique(y_true_arr, return_counts=True)
        final_cv_splits = int(min(3, np.min(final_counts)))
        raw_final_model = self._create_classifier(input_dim=X_pca_final.shape[1], cv_splits=final_cv_splits)
        self._fit_classifier(raw_final_model, X_pca_final, y_true_arr)

        model_dir = os.path.dirname(self.model_path)
        if model_dir:
            os.makedirs(model_dir, exist_ok=True)

        metadata_payload = {
            "analyzer": self.analyzer,
            "threshold": self.threshold,
            "model_type": model_label,
            "target_muscle": self.target_muscle,
            "muscle_aware": use_muscle_aware,
            "fs": self.fs,
            "notch_freq": self.notch_freq,
        }

        if self.model_type == "ann" and HAS_TF and isinstance(raw_final_model, tf.keras.Model):
            raw_final_model.save(self.model_path)
            base_path, _ = os.path.splitext(self.model_path)
            pca_path = f"{base_path}_pca.joblib"
            joblib.dump(metadata_payload, pca_path)
            self.model = _KerasProbaWrapper(raw_final_model)
            print(
                f"[OK] Modelo {model_label} ({self.target_muscle or 'Mixto'}) serializado en "
                f"'{self.model_path}' y PCA en '{pca_path}'."
            )
        else:
            self.model = raw_final_model
            joblib.dump({"model": self.model, **metadata_payload}, self.model_path)
            print(
                f"[OK] Modelo {model_label} ({self.target_muscle or 'Mixto'}) serializado "
                f"con éxito en '{self.model_path}'."
            )

        return {
            "model_type": self.model_type,
            "model_label": model_label,
            "model_path": self.model_path,
            "target_muscle": self.target_muscle,
            "muscle_aware": use_muscle_aware,
            "threshold": self.threshold,
            "fs": self.fs,
            "elapsed_s": loso_elapsed,
            "window_metrics": window_metrics,
            "muscle_metrics": muscle_metrics,
            "patient_metrics": patient_metrics,
            "patient_ids": patient_ids,
            "patient_y_true": patient_y_true,
            "patient_y_prob": patient_y_prob,
            "patient_y_pred": patient_y_pred,
            "groups": groups,
            "y_true": y_true_arr,
            "y_pred": y_pred_oof,
            "y_prob": y_prob_oof,
            "muscles": muscles,
        }

    def _sync_signal_pipeline(self, fs: int, notch_freq):
        fs_int = int(fs)
        if fs_int != self.fs or notch_freq != self.notch_freq:
            self.fs = fs_int
            self.notch_freq = notch_freq
            self.preprocessor = IEMGPreprocessor(fs=self.fs, notch_freq=self.notch_freq)
            self.extractor = MultidomainFeatureExtractor(fs=self.fs)

    def load_pretrained_model(self):
        if not os.path.exists(self.model_path):
            raise FileNotFoundError(f"No se encontró el modelo en '{self.model_path}'.")

        if self.model_path.endswith(".keras"):
            if not HAS_TF:
                raise ImportError("TensorFlow no está disponible para cargar archivos '.keras'.")
            base_path, _ = os.path.splitext(self.model_path)
            pca_path = f"{base_path}_pca.joblib"
            if not os.path.exists(pca_path):
                raise FileNotFoundError(f"No se encontró el analizador PCA asociado en '{pca_path}'.")

            raw_keras = tf.keras.models.load_model(self.model_path)
            self.model = _KerasProbaWrapper(raw_keras)
            self.model_type = "ann"

            pca_payload = joblib.load(pca_path)
            if isinstance(pca_payload, dict) and "analyzer" in pca_payload:
                self.analyzer = pca_payload["analyzer"]
                if "threshold" in pca_payload:
                    self.threshold = float(pca_payload["threshold"])
                if pca_payload.get("target_muscle"):
                    self.target_muscle = normalize_muscle_group(pca_payload["target_muscle"])
                self.muscle_aware = bool(pca_payload.get("muscle_aware", False))
                self._sync_signal_pipeline(
                    pca_payload.get("fs", self.fs),
                    pca_payload.get("notch_freq", self.notch_freq),
                )
            else:
                self.analyzer = pca_payload
                self.muscle_aware = bool(getattr(self.analyzer, "muscle_aware", False))

            muscle_tag = self.target_muscle or "Mixto"
            print(
                f"[OK] Modelo ANN-MLP (.keras) [{muscle_tag}] cargado desde '{self.model_path}' "
                f"(umbral={self.threshold:.2f}, fs={self.fs} Hz, muscle_aware={self.muscle_aware})."
            )
        else:
            saved_objects = joblib.load(self.model_path)
            self.model = saved_objects["model"]
            self.analyzer = saved_objects["analyzer"]
            if "threshold" in saved_objects:
                self.threshold = float(saved_objects["threshold"])
            if saved_objects.get("target_muscle"):
                self.target_muscle = normalize_muscle_group(saved_objects["target_muscle"])
            self.muscle_aware = bool(
                saved_objects.get("muscle_aware", getattr(self.analyzer, "muscle_aware", False))
            )
            self._sync_signal_pipeline(
                saved_objects.get("fs", self.fs),
                saved_objects.get("notch_freq", self.notch_freq),
            )

            muscle_tag = self.target_muscle or "Mixto"
            print(
                f"[OK] Modelo pre-entrenado [{muscle_tag}] cargado desde '{self.model_path}' "
                f"(umbral={self.threshold:.2f}, fs={self.fs} Hz, muscle_aware={self.muscle_aware})."
            )

    def _warn_if_muscle_mismatch(self, muscle: str):
        if self.target_muscle and muscle:
            norm_input = normalize_muscle_group(str(muscle))
            if norm_input != "Unknown" and norm_input != self.target_muscle:
                print(
                    f"[ADVERTENCIA] Inferencia solicitada para '{muscle}' ({norm_input}), "
                    f"pero el modelo cargado ('{os.path.basename(self.model_path)}') fue "
                    f"entrenado exclusivamente para '{self.target_muscle}'."
                )

    def predict_window(self, raw_window: np.ndarray, muscle: str = None, already_preprocessed: bool = False):
        if self.model is None or self.analyzer is None:
            raise RuntimeError("El modelo no está cargado. Ejecute load_pretrained_model() o entrene primero.")

        t_start = time.perf_counter()
        norm_muscle = normalize_muscle_group(str(muscle)) if muscle else None
        self._warn_if_muscle_mismatch(norm_muscle)

        proc_win = raw_window if already_preprocessed else self.preprocessor.preprocess_window(raw_window)
        feat_vec = self.extractor.extract_full_vector(proc_win).reshape(1, -1)
        feat_pca = self.analyzer.transform_pca(
            feat_vec,
            muscles=norm_muscle if self.muscle_aware else None,
        )

        probs = self.model.predict_proba(feat_pca)[0]
        prob_als = float(probs[1])
        prediction_label = int(prob_als >= self.threshold)

        confidence = prob_als if prediction_label == 1 else (1.0 - prob_als)
        elapsed_ms = (time.perf_counter() - t_start) * 1000.0

        return {
            "als_probability": prob_als,
            "prediction": prediction_label,
            "class_name": "NEUROPATÍA DETECTADA" if prediction_label == 1 else "CONTROL SANO",
            "confidence": confidence,
            "latency_ms": elapsed_ms,
            "target_muscle": self.target_muscle,
        }

    def predict_patient_signal(
        self,
        full_signal: np.ndarray,
        preprocessor=None,
        fs: int = None,
        window_ms: int = 1000,
        overlap_pct: int = 50,
        threshold: float = None,
        max_windows: int = 15,
        muscle: str = None,
    ) -> dict:
        """
        Evalúa múltiples ventanas solapadas de un mismo paciente y agrega sus probabilidades.
        """
        t_start = time.perf_counter()
        active_threshold = self.threshold if threshold is None else float(threshold)
        active_preprocessor = self.preprocessor if preprocessor is None else preprocessor
        active_fs = self.fs if fs is None else int(fs)

        signal_arr = np.asarray(full_signal, dtype=np.float64).ravel()
        if signal_arr.size == 0:
            raise ValueError("La señal del paciente está vacía.")

        norm_muscle = normalize_muscle_group(str(muscle)) if muscle else None
        self._warn_if_muscle_mismatch(norm_muscle)

        win_len = int((window_ms / 1000.0) * active_fs)
        overlap_pct = max(0, min(overlap_pct, 90))
        step = max(1, int(win_len * (1.0 - overlap_pct / 100.0)))

        if len(signal_arr) <= win_len:
            start_indices = [0]
        else:
            start_indices = list(range(0, len(signal_arr) - win_len + 1, step))

        if len(start_indices) > max_windows:
            sampled_pos = np.linspace(0, len(start_indices) - 1, max_windows, dtype=int)
            start_indices = [start_indices[i] for i in sampled_pos]

        window_probs = []
        for start in start_indices:
            end = min(start + win_len, len(signal_arr))
            raw_win = signal_arr[start:end]

            if len(raw_win) < win_len:
                raw_win = np.pad(raw_win, (0, win_len - len(raw_win)), mode="constant")

            filt_win = active_preprocessor.preprocess_window(raw_win)
            res_win = self.predict_window(
                filt_win,
                muscle=norm_muscle if self.muscle_aware else None,
                already_preprocessed=True,
            )
            window_probs.append(res_win["als_probability"])

        window_probs = np.asarray(window_probs, dtype=float)

        mean_prob = float(np.mean(window_probs))
        positive_votes = int(np.sum(window_probs >= active_threshold))
        total_windows = len(window_probs)
        vote_ratio = positive_votes / total_windows

        prediction = 1 if mean_prob >= active_threshold else 0
        confidence = mean_prob if prediction == 1 else (1.0 - mean_prob)
        latency_ms = (time.perf_counter() - t_start) * 1000.0

        return {
            "prediction": prediction,
            "class_name": "NEUROPATÍA DETECTADA" if prediction == 1 else "CONTROL SANO",
            "als_probability": mean_prob,
            "confidence": float(confidence),
            "latency_ms": float(latency_ms),
            "windows_analyzed": total_windows,
            "positive_votes": positive_votes,
            "vote_ratio": float(vote_ratio),
            "target_muscle": self.target_muscle,
        }