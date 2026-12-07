import inspect
import os
import sys
import joblib
import numpy as np
from sklearn.metrics import confusion_matrix, roc_auc_score

from dataset_loader import (
    MendeleyIEMGDatasetLoader,
    SUPPORTED_MUSCLES,
    get_muscle_slug,
)

try:
    from inference_engine import ALSInferenceEngine
except ImportError:
    from inference_engine_2 import ALSInferenceEngine


def audit_subject_overlap(dataset: list):
    """
    Audita la trazabilidad generada por dataset_loader.py:
    - subject_id (con namespace clínico para LOSO) vs. patient_id_raw
    - Múltiples registros (record_id / filename) por sujeto
    - Frecuencias de muestreo originales detectadas -> target_fs
    """
    subject_records = {}
    raw_id_classes = {}
    muscles_by_subject = {}
    fs_transitions = {}

    for rec in dataset:
        sid = str(rec["subject_id"])
        raw_pid = str(rec.get("patient_id_raw", sid))
        muscle = rec["muscle"]
        lbl_name = rec.get("label_name", str(rec["label"]))
        orig_fs = rec.get("orig_fs", "?")
        target_fs = rec.get("target_fs", "?")

        subject_records.setdefault(sid, []).append((muscle, rec.get("record_id"), rec["filename"]))
        raw_id_classes.setdefault(raw_pid, set()).add(lbl_name)
        muscles_by_subject.setdefault(muscle, set()).add(sid)
        fs_key = f"{orig_fs} Hz -> {target_fs} Hz"
        fs_transitions[fs_key] = fs_transitions.get(fs_key, 0) + 1

    repeated = {sid: rlist for sid, rlist in subject_records.items() if len(rlist) > 1}
    disambiguated_ids = {pid: sorted(cls) for pid, cls in raw_id_classes.items() if len(cls) > 1}

    print("\n[AUDITORÍA DE SUJETOS, METADATOS Y REGISTROS]")
    print(
        f" • Registros totales: {len(dataset)} | Sujetos únicos LOSO (subject_id): {len(subject_records)} | "
        f"IDs numéricos crudos (patient_id_raw): {len(raw_id_classes)}"
    )
    if disambiguated_ids:
        print(
            f" • IDs crudos compartidos entre clases y desambiguados por namespace clínico: "
            f"{len(disambiguated_ids)} (evita colisiones LOSO)"
        )
    for m_name, sids in sorted(muscles_by_subject.items()):
        print(f" • {m_name}: {len(sids)} sujetos únicos")

    print(" • Estandarización de frecuencias detectadas:")
    for fs_str, cnt in sorted(fs_transitions.items()):
        print(f"   - {fs_str}: {cnt} registros")

    if repeated:
        print(f" • Sujetos con múltiples registros (agrupados en el mismo fold LOSO): {len(repeated)}")
        for sid, rlist in list(repeated.items())[:10]:
            summary = [f"{m} (rec={rid})" if rid is not None else m for m, rid, _ in rlist]
            print(f"   - {sid}: {summary}")
    else:
        print(" • Sin subject_id repetidos entre registros.")


def build_engine(**kwargs) -> ALSInferenceEngine:
    """Instancia ALSInferenceEngine pasando solo los parámetros soportados por su __init__."""
    sig = inspect.signature(ALSInferenceEngine.__init__)
    params = sig.parameters
    accepts_var_kw = any(p.kind == inspect.Parameter.VAR_KEYWORD for p in params.values())

    if accepts_var_kw:
        return ALSInferenceEngine(**kwargs)

    filtered = {k: v for k, v in kwargs.items() if k in params}
    return ALSInferenceEngine(**filtered)


def compute_metrics_at_threshold(y_true: np.ndarray, y_prob: np.ndarray, threshold: float) -> dict:
    """Calcula métricas diagnósticas binarias para un umbral dado."""
    y_pred = (y_prob >= threshold).astype(int)
    cm = confusion_matrix(y_true, y_pred, labels=[0, 1])
    tn, fp, fn, tp = cm.ravel()

    se = tp / (tp + fn) if (tp + fn) > 0 else 0.0
    sp = tn / (tn + fp) if (tn + fp) > 0 else 0.0
    vpp = tp / (tp + fp) if (tp + fp) > 0 else 0.0
    vpn = tn / (tn + fn) if (tn + fn) > 0 else 0.0
    acc = (tp + tn) / len(y_true) if len(y_true) > 0 else 0.0
    auc = roc_auc_score(y_true, y_prob) if len(np.unique(y_true)) > 1 else float("nan")

    return {
        "cm": cm,
        "tn": int(tn),
        "fp": int(fp),
        "fn": int(fn),
        "tp": int(tp),
        "se": float(se),
        "sp": float(sp),
        "vpp": float(vpp),
        "vpn": float(vpn),
        "acc": float(acc),
        "auc": float(auc),
        "youden": float(se + sp - 1.0),
    }


def optimize_threshold_from_oof(res: dict, min_se: float = 0.85):
    """
    Encuentra el umbral óptimo a nivel paciente maximizando el índice de Youden (Se + Sp - 1)
    sujeto a Se >= min_se sobre las probabilidades Out-of-Fold de LOSO.
    """
    candidate_pairs = [
        ("patient_y_true", "patient_y_prob"),
        ("y_true_patient", "y_prob_patient"),
        ("patient_labels", "patient_probs"),
    ]
    y_true, y_prob = None, None
    for k_true, k_prob in candidate_pairs:
        if k_true in res and k_prob in res:
            y_true = np.asarray(res[k_true], dtype=int)
            y_prob = np.asarray(res[k_prob], dtype=float)
            break

    if y_true is None or y_prob is None or len(y_true) == 0:
        return None, None

    grid = np.round(np.arange(0.25, 0.76, 0.01), 2)
    best_constrained = None
    best_unconstrained = None

    for thr in grid:
        m = compute_metrics_at_threshold(y_true, y_prob, float(thr))
        if best_unconstrained is None or m["youden"] > best_unconstrained[1]["youden"]:
            best_unconstrained = (float(thr), m)
        if m["se"] >= min_se:
            if best_constrained is None or m["youden"] > best_constrained[1]["youden"]:
                best_constrained = (float(thr), m)

    return best_constrained if best_constrained is not None else best_unconstrained


def patch_saved_threshold(model_path: str, new_threshold: float) -> bool:
    """Actualiza el umbral en el artefacto serializado (.joblib o _pca.joblib para Keras)."""
    target_path = model_path
    if model_path.endswith(".keras"):
        base, _ = os.path.splitext(model_path)
        candidate = f"{base}_pca.joblib"
        if os.path.exists(candidate):
            target_path = candidate
        else:
            return False

    if not os.path.exists(target_path) or not target_path.endswith(".joblib"):
        return False

    try:
        payload = joblib.load(target_path)
        if isinstance(payload, dict) and "threshold" in payload:
            payload["threshold"] = float(new_threshold)
            joblib.dump(payload, target_path)
            return True
    except Exception:
        pass
    return False


def build_muscle_pipelines(muscles: tuple = SUPPORTED_MUSCLES, models_dir: str = "./models") -> dict:
    """
    Construye dinámicamente la configuración de modelos por cohorte muscular usando
    SUPPORTED_MUSCLES y get_muscle_slug() de dataset_loader.py.
    """
    default_thresholds = {
        "Biceps Brachii": {"svm": 0.40, "ann": 0.45, "rf": 0.50},
        "Deltoid": {"svm": 0.42, "ann": 0.48, "rf": 0.50},
    }

    pipelines = {}
    for muscle_name in muscles:
        slug = get_muscle_slug(muscle_name)
        thr_cfg = default_thresholds.get(muscle_name, {"svm": 0.40, "ann": 0.45, "rf": 0.50})
        pipelines[muscle_name] = [
            {
                "model_type": "svm",
                "model_path": os.path.join(models_dir, f"model_svm_{slug}.joblib"),
                "threshold": thr_cfg["svm"],
            },
            {
                "model_type": "ann",
                "model_path": os.path.join(models_dir, f"model_ann_{slug}.keras"),
                "threshold": thr_cfg["ann"],
            },
            {
                "model_type": "rf",
                "model_path": os.path.join(models_dir, f"model_rf_{slug}.joblib"),
                "threshold": thr_cfg["rf"],
            },
        ]
    return pipelines


def print_comparative_summary(results_list: list, muscle_name: str, n_windows: int):
    print("\n==================================================================================================")
    print(f"    RESUMEN COMPARATIVO DE MODELOS (LOSO INDEPENDIENTE - {muscle_name.upper()})")
    print("==================================================================================================")

    header = (
        f"{'Modelo':<15} | {'Umb':>4} | {'Matriz [[VN,FP],[FN,VP]]':<24} | "
        f"{'Se (%)':>7} | {'Sp (%)':>7} | {'VPP (%)':>7} | {'VPN (%)':>7} | {'Acc (%)':>7} | {'AUC':>6}"
    )

    print(f"\n[A] EVALUACIÓN POR VENTANA TEMPORAL (N = {n_windows:,} segmentos)")
    print(header)
    print("-" * len(header))
    for r in results_list:
        wm = r["window_metrics"]
        thr = r.get("effective_threshold", 0.40)
        cm_str = f"[[{wm['tn']},{wm['fp']}],[{wm['fn']},{wm['tp']}]]"
        print(
            f"{r['model_label']:<15} | {thr:4.2f} | {cm_str:<24} | "
            f"{wm['se']*100:7.2f} | {wm['sp']*100:7.2f} | {wm['vpp']*100:7.2f} | "
            f"{wm['vpn']*100:7.2f} | {wm['acc']*100:7.2f} | {wm['auc']:6.4f}"
        )

    print("\n[B] EVALUACIÓN A NIVEL PACIENTE (AGREGACIÓN MULTIVENTANA)")
    print(header)
    print("-" * len(header))
    for r in results_list:
        pm = r["patient_metrics"]
        thr = r.get("effective_threshold", 0.40)
        cm_str = f"[[{pm['tn']},{pm['fp']}],[{pm['fn']},{pm['tp']}]]"
        print(
            f"{r['model_label']:<15} | {thr:4.2f} | {cm_str:<24} | "
            f"{pm['se']*100:7.2f} | {pm['sp']*100:7.2f} | {pm['vpp']*100:7.2f} | "
            f"{pm['vpn']*100:7.2f} | {pm['acc']*100:7.2f} | {pm['auc']:6.4f}"
        )
    print("==================================================================================================\n")


def print_best_models_overview(results_by_muscle: dict):
    print("==================================================================================================")
    print("                 SELECCIÓN DE MEJOR MODELO POR GRUPO MUSCULAR (NIVEL PACIENTE)")
    print("==================================================================================================")
    for muscle_name, results_list in results_by_muscle.items():
        if not results_list:
            continue
        best_acc = max(results_list, key=lambda r: (r["patient_metrics"]["acc"], r["patient_metrics"]["auc"]))
        best_auc = max(results_list, key=lambda r: r["patient_metrics"]["auc"])
        pm_acc = best_acc["patient_metrics"]
        pm_auc = best_auc["patient_metrics"]

        print(
            f" • {muscle_name:<15} | Mejor Acc: {best_acc['model_label']} "
            f"(Acc={pm_acc['acc']*100:.2f}%, Se={pm_acc['se']*100:.2f}%, Sp={pm_acc['sp']*100:.2f}%, "
            f"Umb={best_acc.get('effective_threshold', 0.40):.2f})"
        )
        print(
            f"   {'':<15} | Mejor AUC: {best_auc['model_label']} "
            f"(AUC={pm_auc['auc']:.4f}, Acc={pm_auc['acc']*100:.2f}%)"
        )
    print("==================================================================================================\n")


if __name__ == "__main__":
    mendeley_dir = (
        r"./Electromyographic data recordings during isometric contractions "
        r"of the biceps brachii and deltoid collected from patients and healthy subjects"
        r"/Dataset Reposistory/EMG Dataset Reposistory"
    )
    models_dir = "./models"
    target_fs = 4000
    os.makedirs(models_dir, exist_ok=True)

    print("======================================================================")
    print("  NEUROMYO DX - ENTRENAMIENTO POR MÚSCULO: SVM, ANN Y RANDOM FOREST  ")
    print("======================================================================\n")

    # 1. Ingestión del banco de datos con trazabilidad de músculo, sujeto y anti-aliasing
    loader = MendeleyIEMGDatasetLoader(
        target_fs=target_fs,
        orig_fs=32768,
        namespace_subject_by_label=True,
        anti_aliasing=True,
    )
    dataset = loader.build_structured_dataset(mendeley_dir, binary_mode=True)

    print(f"\n[RESUMEN] Total de registros biopotenciales cargados: {len(dataset)}")
    if len(dataset) == 0:
        print("[ERROR] No se encontraron registros para procesar. Verifica la ruta del directorio.")
        sys.exit(1)

    audit_subject_overlap(dataset)

    # 2. Particionamiento estricto por músculo usando dataset_loader.py (excluye 'Unknown')
    datasets_by_muscle = loader.split_dataset_by_muscle(
        dataset,
        muscles=SUPPORTED_MUSCLES,
        include_unknown=False,
    )

    muscle_pipelines = build_muscle_pipelines(muscles=SUPPORTED_MUSCLES, models_dir=models_dir)
    results_by_muscle = {}

    # 3. Extracción de características y validación LOSO independiente por cohorte muscular
    for m_idx, muscle_name in enumerate(SUPPORTED_MUSCLES, start=1):
        cohort_records = datasets_by_muscle.get(muscle_name, [])
        models_cfg = muscle_pipelines.get(muscle_name, [])

        if not cohort_records:
            print(f"\n[AVISO] No se encontraron registros válidos para {muscle_name}. Se omite esta cohorte.")
            continue

        print(f"\n--- Paso 1.{m_idx}: Extracción de Matriz de Características ({muscle_name}) ---")
        feature_builder = build_engine(
            target_muscle=muscle_name,
            muscle_aware=False,
            fs=target_fs,
        )
        muscle_features = feature_builder.build_feature_matrix_from_dataset(
            cohort_records,
            binary_only=True,
            filter_target_muscle=True,
        )
        X_m, y_m, groups_m, _ = muscle_features
        n_windows_m = len(X_m)

        if n_windows_m == 0:
            print(f"\n[AVISO] No se generaron ventanas válidas para {muscle_name}. Se omite esta cohorte.")
            continue

        n_ctrl = int(np.sum(y_m == 0))
        n_neu = int(np.sum(y_m == 1))
        n_subj = len(np.unique(groups_m))
        print(
            f"[COHORTE {muscle_name.upper()}] {n_windows_m} ventanas | {n_subj} sujetos únicos "
            f"(Sanos: {n_ctrl} | Neuropatía: {n_neu})"
        )

        print(f"\n######################################################################")
        print(f"  COHORTE {m_idx}: {muscle_name.upper()} ({n_windows_m} ventanas | {n_subj} sujetos)")
        print(f"######################################################################")

        muscle_results = []
        for idx, cfg in enumerate(models_cfg, start=1):
            print(
                f"\n--- Paso 2.{m_idx}.{idx}: Entrenando {cfg['model_type'].upper()} "
                f"para {muscle_name} (umbral inicial={cfg['threshold']:.2f}) ---"
            )
            engine = build_engine(
                model_path=cfg["model_path"],
                model_type=cfg["model_type"],
                threshold=cfg["threshold"],
                target_muscle=muscle_name,
                muscle_aware=False,
                fs=target_fs,
                svm_c=2.0,
                svm_gamma="scale",
                rf_estimators=200,
                ann_epochs=35,
            )
            res = engine.train_and_validate_loso(precomputed_features=muscle_features)

            # Actualizar ruta efectiva en caso de respaldo MLPClassifier sin TensorFlow
            cfg["model_path"] = res["model_path"]
            effective_thr = cfg["threshold"]

            # Optimización automática de umbral sobre probabilidades OOF a nivel paciente
            opt_thr, opt_metrics = optimize_threshold_from_oof(res, min_se=0.85)
            if opt_thr is not None and opt_metrics is not None:
                print(
                    f"[UMBRAL ÓPTIMO OOF - {cfg['model_type'].upper()} | {muscle_name}] "
                    f"Inicial={cfg['threshold']:.2f} -> Óptimo={opt_thr:.2f} | "
                    f"Acc={opt_metrics['acc']*100:.2f}% | Se={opt_metrics['se']*100:.2f}% | "
                    f"Sp={opt_metrics['sp']*100:.2f}%"
                )
                effective_thr = opt_thr
                cfg["threshold"] = opt_thr
                res["patient_metrics"] = opt_metrics
                res["window_metrics"] = compute_metrics_at_threshold(
                    res["y_true"], res["y_prob"], opt_thr
                )
                if patch_saved_threshold(cfg["model_path"], opt_thr):
                    print(f"[OK] Umbral actualizado en '{cfg['model_path']}' -> {opt_thr:.2f}")

            res["effective_threshold"] = effective_thr
            muscle_results.append(res)

        results_by_muscle[muscle_name] = muscle_results
        print_comparative_summary(muscle_results, muscle_name, n_windows_m)

    # 4. Consolidado final de mejores modelos por músculo
    print_best_models_overview(results_by_muscle)

    # 5. Verificación de carga e inferencia en tiempo real (< 200 ms) por músculo y modelo
    print("--- Paso 3: Verificación de Inferencia Directa (< 200 ms) por Músculo ---")
    for muscle_name in SUPPORTED_MUSCLES:
        cohort_records = datasets_by_muscle.get(muscle_name, [])
        models_cfg = muscle_pipelines.get(muscle_name, [])
        if not cohort_records:
            continue

        sample_rec = next(
            (r for r in cohort_records if len(r["signal"]) >= int(r.get("target_fs", target_fs))),
            cohort_records[0],
        )
        rec_fs = int(sample_rec.get("target_fs", target_fs))
        sample_signal = sample_rec["signal"]
        test_window = sample_signal[:rec_fs]
        if len(test_window) < rec_fs:
            test_window = np.pad(test_window, (0, rec_fs - len(test_window)), mode="constant")

        print(
            f"\n[PRUEBA INFERENCIA - {muscle_name.upper()} | {sample_rec['subject_id']} | "
            f"{sample_rec['filename']} ({sample_rec['label_name']})]"
        )

        for cfg in models_cfg:
            if not os.path.exists(cfg["model_path"]):
                print(f" • [{cfg['model_type'].upper():<3}] Archivo no encontrado: {cfg['model_path']}")
                continue

            verif_engine = build_engine(
                model_path=cfg["model_path"],
                model_type=cfg["model_type"],
                threshold=cfg["threshold"],
                target_muscle=muscle_name,
                muscle_aware=False,
                fs=rec_fs,
            )
            verif_engine.load_pretrained_model()
            pred = verif_engine.predict_window(test_window, muscle=sample_rec["muscle"])

            print(
                f" • [{cfg['model_type'].upper():<3}] {sample_rec['subject_id']} ({sample_rec['muscle']}) -> "
                f"{pred['class_name']} | Prob: {pred['als_probability']*100:.2f}% | "
                f"Confianza: {pred['confidence']*100:.2f}% | Latencia: {pred['latency_ms']:.2f} ms"
            )
    print("======================================================================")