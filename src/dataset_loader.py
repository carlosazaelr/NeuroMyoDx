import os
import glob
import re
import numpy as np
import scipy.interpolate as interpolate
import scipy.signal as sp_signal

# Intento de importación opcional de wfdb para registros de PhysioNet
try:
    import wfdb
    HAS_WFDB = True
except ImportError:
    HAS_WFDB = False


SUPPORTED_MUSCLES = ("Biceps Brachii", "Deltoid")

MUSCLE_SLUGS = {
    "Biceps Brachii": "biceps",
    "Deltoid": "deltoid",
}

LABEL_PREFIXES = {
    0: "HEA",
    1: "NEU",
    2: "MYO",
}


def get_muscle_slug(muscle_name: str) -> str:
    """Devuelve un identificador seguro para nombres de archivo por grupo muscular."""
    if muscle_name in MUSCLE_SLUGS:
        return MUSCLE_SLUGS[muscle_name]
    normalized = normalize_muscle_group(muscle_name)
    if normalized in MUSCLE_SLUGS:
        return MUSCLE_SLUGS[normalized]
    slug = re.sub(r'[^a-z0-9]+', '_', str(muscle_name).strip().lower()).strip('_')
    return slug or "unknown"


def normalize_muscle_group(muscle_raw: str = "", filepath: str = "") -> str:
    """
    Estandariza el identificador del músculo evaluado hacia 'Biceps Brachii' o 'Deltoid'.
    Prioriza subcarpetas padre no ambiguas (fuente autoritativa en Mendeley) y utiliza
    los tokens del nombre de archivo como respaldo o verificación.
    """
    # En nomenclatura clínica francesa (YY_EMG_*): DB = Droit Biceps, GB = Gauche Biceps
    biceps_tokens = {"B", "BB", "LB", "RB", "GB", "DB", "BIC", "BICEP", "BICEPS", "BICEPSBRACHII"}
    deltoid_tokens = {"D", "LD", "RD", "GD", "DD", "DEL", "DELT", "DELTOID", "DELTOIDS", "DELTOIDES"}

    def _match_tokens(text: str):
        upper = text.upper()
        compact = re.sub(r'[\s_\-\.]+', '', upper)
        if compact in biceps_tokens:
            return "Biceps Brachii"
        if compact in deltoid_tokens:
            return "Deltoid"

        tokens = [t for t in re.split(r'[_\-\s\.]+', upper) if t]
        alpha_prefixes = [
            m.group(1)
            for t in tokens
            for m in (re.match(r'^([A-Z]+)\d+$', t),)
            if m
        ]
        for tok in tokens + alpha_prefixes:
            if tok in biceps_tokens:
                return "Biceps Brachii"
            if tok in deltoid_tokens:
                return "Deltoid"
        return None

    # 1. Subcarpetas padre de adentro hacia afuera, ignorando carpetas que mencionen ambos músculos
    folder_muscle = None
    if filepath:
        dir_path = os.path.normpath(os.path.dirname(filepath))
        folders = [p.upper() for p in dir_path.split(os.sep) if p and p not in (".", "..")]
        for folder in reversed(folders):
            has_bicep = "BICEP" in folder
            has_deltoid = "DELTOID" in folder
            if has_bicep and has_deltoid:
                continue
            if has_bicep:
                folder_muscle = "Biceps Brachii"
                break
            if has_deltoid:
                folder_muscle = "Deltoid"
                break

    # 2. Tokens del nombre del archivo y del token crudo extraído explícitamente
    token_muscle = None
    if filepath:
        stem = os.path.splitext(os.path.basename(filepath))[0]
        token_muscle = _match_tokens(stem)
    if token_muscle is None and muscle_raw:
        token_muscle = _match_tokens(str(muscle_raw).strip())

    if folder_muscle and token_muscle and folder_muscle != token_muscle:
        print(
            f"[ADVERTENCIA] Conflicto de músculo en '{os.path.basename(filepath)}': "
            f"carpeta='{folder_muscle}' vs nombre='{token_muscle}'. Se prioriza carpeta."
        )

    if folder_muscle:
        return folder_muscle
    if token_muscle:
        return token_muscle

    return muscle_raw if (muscle_raw and muscle_raw.lower() != "unknown") else "Unknown"


class MendeleyIEMGDatasetLoader:
    """
    Cargador especializado para el dataset de EMG de Mendeley Data (543xpjycj9.1),
    PhysioNet emgdb y EMGLAB N2001. Soporta formatos .asc, .txt, .dat y .hea.
    Estandariza las bioseñales a 4,000 Hz con filtrado anti-aliasing previo al
    submuestreo, manteniendo trazabilidad de paciente y músculo para LOSO.
    """
    def __init__(
        self,
        target_fs: int = 4000,
        orig_fs: int = 32768,
        namespace_subject_by_label: bool = True,
        anti_aliasing: bool = True,
    ):
        self.target_fs = target_fs
        self.orig_fs = orig_fs
        self.namespace_subject_by_label = namespace_subject_by_label
        self.anti_aliasing = anti_aliasing

    def _infer_label_from_folders(self, filepath: str):
        """
        Inspecciona carpetas padre de adentro hacia afuera ignorando carpetas raíz
        descriptivas que mencionen tanto sujetos sanos como pacientes/patologías.
        """
        dir_path = os.path.normpath(os.path.dirname(filepath))
        folders = [p.lower() for p in dir_path.split(os.sep) if p and p not in (".", "..")]

        for folder in reversed(folders):
            has_healthy = bool(re.search(
                r'(?:^|[_\-\s\.])(hea|healthy|ctrl|control|normal|norm|sano|sanos)(?:$|[_\-\s\.\d])',
                folder,
            ))
            has_neuro = bool(re.search(
                r'(?:^|[_\-\s\.])(neu|neuro|neuropathy|neuropatia)(?:$|[_\-\s\.\d])',
                folder,
            ))
            has_myo = bool(re.search(
                r'(?:^|[_\-\s\.])(myo|myopathy|miopatia)(?:$|[_\-\s\.\d])',
                folder,
            ))
            has_patient = bool(re.search(
                r'(?:^|[_\-\s\.])(patient|patients|pathological|patologico|paciente|pacientes)(?:$|[_\-\s\.\d])',
                folder,
            ))

            # Ignorar carpetas ambiguas (ej. "collected from patients and healthy subjects")
            if has_healthy and (has_neuro or has_myo or has_patient):
                continue
            if has_neuro and has_myo:
                continue

            if has_healthy:
                return 0, "Control Sano"
            if has_neuro:
                return 1, "Neuropatía"
            if has_myo:
                return 2, "Miopatía"
            if has_patient:
                return 1, "Patológico"

        return None, None

    def parse_filename_metadata(self, filepath: str):
        """
        Extrae el ID real del sujeto (evitando usar el índice correlativo del archivo),
        grupo muscular estandarizado y etiqueta clínica de forma robusta para LOSO.
        """
        filename = os.path.basename(filepath)
        name_no_ext = os.path.splitext(filename)[0].strip()
        parts = [p.strip() for p in name_no_ext.split('_') if p.strip()]
        all_tokens = [t for t in re.split(r'[_\-\s\.]+', name_no_ext) if t]

        reserved_tokens = {
            "EMG", "IEMG", "SEMG", "SIG", "DATA", "REC", "RECORD",
            "L", "R", "LEFT", "RIGHT",
            "B", "BB", "LB", "RB", "GB", "DB", "BIC", "BICEP", "BICEPS", "BICEPSBRACHII",
            "D", "LD", "RD", "GD", "DD", "DEL", "DELT", "DELTOID", "DELTOIDS", "DELTOIDES",
            "HEA", "HEALTHY", "NEU", "NEURO", "NEUROPATHY", "MYO", "MYOPATHY",
            "CTRL", "CONTROL", "PAT", "PATIENT", "SUB", "SUBJ", "SUBJECT", "NORMAL", "NORM",
        }

        # 1. Extracción separada de record_id (correlativo), patient_id real y músculo crudo
        record_id = None
        patient_id = None
        raw_muscle = "unknown"
        standard_match = False

        # Formato Mendeley estándar: EMG _<record_id> _<subject_id>_ <muscle>_<label>.asc
        if (
            len(parts) >= 4
            and re.fullmatch(r'\d+', parts[1])
            and re.fullmatch(r'\d+', parts[2])
        ):
            record_id = parts[1]
            patient_id = parts[2]
            raw_muscle = parts[3]
            standard_match = True
        # Formato compacto con un solo ID numérico: EMG_<subject_id>_<muscle>_<label>
        elif len(parts) >= 2 and re.fullmatch(r'\d+', parts[1]):
            patient_id = parts[1]
            raw_muscle = parts[2] if len(parts) >= 3 else "unknown"
            standard_match = True

        if patient_id is None:
            for tok in all_tokens:
                if re.fullmatch(r'\d+', tok):
                    patient_id = tok
                    break

        if patient_id is None:
            for tok in all_tokens:
                if tok.upper() not in reserved_tokens and re.search(r'\d', tok):
                    patient_id = tok
                    break

        if patient_id is None:
            parent_dir = os.path.basename(os.path.dirname(filepath)).strip()
            parent_match = re.fullmatch(
                r'(?:patient|pat|subj|subject|s|p)?[_\-\s]*(\d+)',
                parent_dir,
                re.IGNORECASE,
            )
            if parent_match:
                patient_id = parent_match.group(1)
            else:
                patient_id = re.sub(r'[^A-Za-z0-9]+', '_', name_no_ext).strip('_') or "unk"

        # Normalizar ceros a la izquierda en IDs puramente numéricos (ej. "1" y "01" -> "001")
        patient_id_clean = patient_id.strip()
        if re.fullmatch(r'\d+', patient_id_clean):
            patient_id_clean = f"{int(patient_id_clean):03d}"

        if not standard_match:
            rel_parent = os.path.basename(os.path.dirname(filepath))
            print(
                f"[INFO-PARSER] Nombre atípico resuelto: '{filename}' "
                f"(carpeta='{rel_parent}') -> ID={patient_id_clean}"
            )

        # 2. Grupo muscular
        muscle = normalize_muscle_group(raw_muscle, filepath=filepath)

        # 3. Etiqueta clínica (primero el nombre del archivo; luego subcarpetas no ambiguas)
        search_text = name_no_ext.lower()
        if re.search(r'(?:^|[_\-\s\.])(hea|healthy|ctrl|control|normal|norm)(?:$|[_\-\s\.\d])', search_text) or "healthy" in search_text:
            label, label_name = 0, "Control Sano"
        elif re.search(r'(?:^|[_\-\s\.])(neu|neuro|neuropathy)(?:$|[_\-\s\.\d])', search_text) or "neuropathy" in search_text:
            label, label_name = 1, "Neuropatía"
        elif re.search(r'(?:^|[_\-\s\.])(myo|myopathy)(?:$|[_\-\s\.\d])', search_text) or "myopathy" in search_text:
            label, label_name = 2, "Miopatía"
        else:
            folder_label, folder_label_name = self._infer_label_from_folders(filepath)
            if folder_label is not None:
                label, label_name = folder_label, folder_label_name
            else:
                label, label_name = 1, "Patológico"
                print(f"[ADVERTENCIA] Etiqueta no reconocida en '{filename}'; asignada por defecto a Patológico (1).")

        # Evitar colisiones LOSO si sanos y pacientes comparten numeración (ej. HEA_001 vs NEU_001)
        if self.namespace_subject_by_label:
            cohort_prefix = LABEL_PREFIXES.get(label, "PAT")
            subject_id = f"{cohort_prefix}_Patient_{patient_id_clean}"
        else:
            subject_id = f"Patient_{patient_id_clean}"

        return {
            'subject_id': subject_id,
            'patient_id_raw': patient_id_clean,
            'record_id': record_id,
            'muscle': muscle,
            'muscle_raw': raw_muscle,
            'label': label,
            'label_name': label_name,
            'filename': filename,
        }

    @staticmethod
    def _detect_text_encoding(filepath: str) -> str:
        """Detecta BOM UTF-16 o aplica UTF-8-SIG para limpiar BOM UTF-8 automáticamente."""
        with open(filepath, 'rb') as fb:
            head = fb.read(4)
        if head.startswith((b'\xff\xfe', b'\xfe\xff')):
            return 'utf-16'
        return 'utf-8-sig'

    @staticmethod
    def _detect_two_col_time_signal(arr_2d: np.ndarray):
        """
        Detecta si una matriz (N, 2) corresponde a [tiempo, amplitud] verificando
        que la columna 0 sea estrictamente creciente con paso temporal uniforme.
        """
        rows, cols = arr_2d.shape
        if cols != 2 or rows < 10:
            return None, None
        t = arr_2d[:, 0]
        dt = np.diff(t)
        if not np.all(dt > 0):
            return None, None
        med_dt = float(np.median(dt))
        if med_dt <= 0:
            return None, None
        if np.max(np.abs(dt - med_dt)) / med_dt < 0.05:
            inferred_fs = int(round(1.0 / med_dt))
            if inferred_fs > 0:
                return arr_2d[:, 1].astype(float), inferred_fs
        return None, None

    @staticmethod
    def _parse_numeric_tokens(tokens: list):
        """
        Convierte tokens numéricos a float recuperando desbordamientos de ancho fijo
        (ej. '-9820.3000-10012.5000' o '9820.3000100012.5000' en formato %11.4f sin espacio)
        sin afectar cabeceras de texto ni notación científica.
        """
        vals = []
        for tok in tokens:
            try:
                vals.append(float(tok))
            except ValueError:
                if '.' not in tok:
                    raise
                sub_tokens = re.sub(r'(?<=[\d\.])(?=[+-])', ' ', tok).split()
                parsed_sub = []
                for st in sub_tokens:
                    try:
                        parsed_sub.append(float(st))
                    except ValueError:
                        if st.count('.') > 1 and re.fullmatch(r'(?:[+-]?\d+\.\d{4})+', st):
                            parsed_sub.extend(
                                float(m) for m in re.findall(r'[+-]?\d+\.\d{4}', st)
                            )
                        else:
                            raise
                if len(parsed_sub) > 1:
                    vals.extend(parsed_sub)
                else:
                    raise
        return vals

    def _load_text_signal(self, filepath: str):
        """
        Lee bioseñales ASCII (.asc, .txt o .dat de texto) preservando todas las muestras:
        - Soporta BOM UTF-8 / UTF-16, comas decimales y desbordamiento de ancho fijo (%11.4f).
        - Una sola línea horizontal con valores separados por espacios.
        - Bloques tabulares de múltiples muestras por fila (incluso con última fila más corta).
        - Archivos de 2 columnas [tiempo, amplitud] con inferencia automática de fs.
        - Archivos con cabeceras de texto/metadatos al inicio.
        """
        encoding = self._detect_text_encoding(filepath)

        arr = None
        try:
            with open(filepath, 'r', encoding=encoding) as f:
                arr = np.loadtxt(f, dtype=float)
        except Exception:
            arr = None

        if arr is not None and arr.size > 0:
            if arr.ndim == 0:
                return np.array([float(arr)], dtype=float), self.orig_fs
            if arr.ndim == 1:
                return arr.astype(float), self.orig_fs
            if arr.ndim == 2:
                sig_2col, fs_2col = self._detect_two_col_time_signal(arr)
                if sig_2col is not None:
                    return sig_2col, fs_2col
                # Matriz de muestras consecutivas en filas: aplanar en orden temporal
                return arr.ravel().astype(float), self.orig_fs

        # Respaldo línea por línea: soporta cabeceras, comas decimales y valores pegados
        decimal_comma_re = re.compile(r'^[+-]?\d+,\d+(?:[eE][+-]?\d+)?$')
        int_or_comma_num_re = re.compile(r'^[+-]?\d+(?:,\d+)?(?:[eE][+-]?\d+)?$')

        numeric_rows = []
        with open(filepath, 'r', encoding=encoding, errors='ignore') as f:
            for line in f:
                line = line.strip()
                if not line:
                    continue

                if ',' in line:
                    raw_tokens = [tok for tok in re.split(r'[\s;]+', line) if tok]
                    if not raw_tokens:
                        continue
                    if any(decimal_comma_re.match(tok) for tok in raw_tokens) and all(
                        int_or_comma_num_re.match(tok) for tok in raw_tokens
                    ):
                        tokens = [tok.replace(',', '.') for tok in raw_tokens]
                    else:
                        tokens = [tok for tok in re.split(r'[\s,;]+', line) if tok]
                else:
                    tokens = [tok for tok in re.split(r'[\s;]+', line) if tok]

                if not tokens:
                    continue

                try:
                    vals = self._parse_numeric_tokens(tokens)
                except ValueError:
                    # Omite líneas de cabecera/comentarios para no contaminar la señal
                    continue
                numeric_rows.append(vals)

        if not numeric_rows:
            file_size = os.path.getsize(filepath)
            raise IOError(
                f"No se encontraron datos numéricos válidos en '{filepath}' (tamaño={file_size} bytes)."
            )

        if len(numeric_rows) >= 10 and all(len(r) == 2 for r in numeric_rows):
            arr_2d = np.asarray(numeric_rows, dtype=float)
            sig_2col, fs_2col = self._detect_two_col_time_signal(arr_2d)
            if sig_2col is not None:
                return sig_2col, fs_2col

        flat_data = [val for row in numeric_rows for val in row]
        return np.asarray(flat_data, dtype=float), self.orig_fs

    def load_signal(self, filepath: str):
        """
        Carga unificada de bioseñales reconociendo automáticamente la extensión:
        - .asc / .txt: Archivos de texto plano con valores de amplitud.
        - .dat / .hea: Registros binarios/cabeceras PhysioNet WFDB (o .dat ASCII).
        """
        ext = os.path.splitext(filepath)[1].lower()
        record_path = os.path.splitext(filepath)[0]

        if ext in ['.dat', '.hea']:
            if HAS_WFDB:
                try:
                    record = wfdb.rdrecord(record_path)
                    signal = record.p_signal[:, 0] if record.p_signal.ndim > 1 else record.p_signal.flatten()
                    detected_fs = int(round(record.fs))
                    return np.asarray(signal, dtype=float), detected_fs
                except Exception as wfdb_err:
                    if ext == '.hea':
                        raise IOError(
                            f"Falló la lectura WFDB del registro '{record_path}': {wfdb_err}"
                        ) from wfdb_err
            else:
                if ext == '.hea':
                    raise IOError(
                        f"El archivo '{filepath}' es una cabecera WFDB (.hea) y requiere instalar 'wfdb'."
                    )

            # Evitar leer archivos binarios .dat como si fueran texto UTF-8
            with open(filepath, 'rb') as fb:
                sample_bytes = fb.read(2048)
            if b'\x00' in sample_bytes:
                raise IOError(
                    f"El archivo '{filepath}' parece un registro binario WFDB (.dat) y requiere instalar 'wfdb'."
                )

        signal, detected_fs = self._load_text_signal(filepath)
        if signal is None or len(signal) == 0:
            raise IOError(f"Error al leer la bioseñal desde {filepath}: No se encontraron datos numéricos válidos.")

        return signal, detected_fs

    def load_asc_signal(self, filepath: str) -> np.ndarray:
        signal, _ = self.load_signal(filepath)
        return signal

    def resample_cubic_spline(self, signal: np.ndarray, orig_fs: int = None) -> np.ndarray:
        fs_in = orig_fs if orig_fs is not None else self.orig_fs
        signal = np.asarray(signal, dtype=float).ravel()

        if fs_in <= 0:
            raise ValueError(f"Frecuencia de muestreo de entrada inválida: {fs_in} Hz.")
        if signal.size == 0:
            raise ValueError("La bioseñal está vacía.")
        if not np.all(np.isfinite(signal)):
            raise ValueError("La bioseñal contiene valores NaN o infinitos.")
        if fs_in == self.target_fs:
            return signal.copy()
        if signal.size < 4:
            raise ValueError(f"Señal demasiado corta ({signal.size} muestras) para interpolación cúbica.")

        work_signal = signal

        # Filtro anti-aliasing fase cero antes de submuestrear (fs_in > target_fs)
        if self.anti_aliasing and fs_in > self.target_fs:
            nyq_in = 0.5 * fs_in
            cutoff_hz = 0.45 * self.target_fs  # 90% de la nueva frecuencia de Nyquist
            norm_cutoff = cutoff_hz / nyq_in
            if 0.0 < norm_cutoff < 1.0:
                sos = sp_signal.butter(8, norm_cutoff, btype='low', output='sos')
                min_len = 3 * (2 * sos.shape[0] + 1) + 1
                if work_signal.size > min_len:
                    work_signal = sp_signal.sosfiltfilt(sos, work_signal)

        t_orig = np.arange(work_signal.size, dtype=float) / float(fs_in)
        duration = work_signal.size / float(fs_in)
        num_target_samples = max(1, int(np.floor(duration * self.target_fs)))
        t_target = np.arange(num_target_samples, dtype=float) / float(self.target_fs)
        t_target = t_target[t_target <= t_orig[-1]]

        cs = interpolate.CubicSpline(t_orig, work_signal)
        return cs(t_target)

    def build_structured_dataset(
        self,
        data_root_dir: str,
        binary_mode: bool = True,
        target_muscle: str = None,
        include_txt: bool = False,
    ):
        """
        Construye el banco de registros estructurados.
        Si se especifica 'target_muscle' ('Biceps Brachii' o 'Deltoid'),
        carga únicamente los registros pertenecientes a ese grupo muscular.
        """
        dataset = []
        normalized_target = normalize_muscle_group(target_muscle) if target_muscle else None

        all_files = sorted(glob.glob(os.path.join(data_root_dir, "**", "*.*"), recursive=True))

        valid_files = []
        seen_records = set()
        ignored_txt_names = {"readme", "license", "info", "notes", "description", "metadata"}

        for f in all_files:
            ext = os.path.splitext(f)[1].lower()
            base = os.path.splitext(f)[0]
            stem_lower = os.path.basename(base).lower()

            if ext == '.asc':
                valid_files.append(f)
            elif include_txt and ext == '.txt' and stem_lower not in ignored_txt_names:
                valid_files.append(f)
            elif ext in ['.dat', '.hea']:
                if base not in seen_records:
                    seen_records.add(base)
                    target_f = base + '.hea' if os.path.exists(base + '.hea') else base + '.dat'
                    valid_files.append(target_f)

        if not valid_files:
            print(f"[ADVERTENCIA] No se encontraron archivos de bioseñal en {data_root_dir}")
            return dataset

        scope_txt = f" (filtro: {normalized_target})" if normalized_target else ""
        print(f"[INFO] Procesando {len(valid_files)} registros de bioseñal desde {data_root_dir}{scope_txt}...")

        for filepath in valid_files:
            try:
                meta = self.parse_filename_metadata(filepath)

                if binary_mode and meta['label'] == 2:
                    continue

                if normalized_target and meta['muscle'] != normalized_target:
                    continue

                raw_signal, detected_fs = self.load_signal(filepath)
                signal_4000hz = self.resample_cubic_spline(raw_signal, orig_fs=detected_fs)

                dataset.append({
                    'subject_id': meta['subject_id'],
                    'patient_id_raw': meta['patient_id_raw'],
                    'record_id': meta['record_id'],
                    'muscle': meta['muscle'],
                    'muscle_raw': meta['muscle_raw'],
                    'label': meta['label'],
                    'label_name': meta['label_name'],
                    'filename': meta['filename'],
                    'orig_fs': detected_fs,
                    'target_fs': self.target_fs,
                    'signal': signal_4000hz,
                })
                print(
                    f"[OK] {meta['filename']} | {meta['subject_id']} | {meta['muscle']} ({meta['label_name']}) | "
                    f"{len(raw_signal)} mstr ({detected_fs} Hz) -> {len(signal_4000hz)} mstr ({self.target_fs} Hz)"
                )
            except Exception as e:
                print(f"[ERROR] Falló en {filepath}: {str(e)}")

        # Verificación de distribución por grupo muscular
        muscle_counts = {}
        unknown_examples = []
        for item in dataset:
            m = item['muscle']
            muscle_counts[m] = muscle_counts.get(m, 0) + 1
            if m not in SUPPORTED_MUSCLES and len(unknown_examples) < 3:
                unknown_examples.append(item['filename'])

        print("\n[DISTRIBUCIÓN DE REGISTROS POR GRUPO MUSCULAR]")
        for m_name, count in muscle_counts.items():
            print(f" • {m_name}: {count} registros")
        if unknown_examples:
            print(f"[ADVERTENCIA] Ejemplos de archivos sin grupo muscular identificado: {unknown_examples}")

        return dataset

    def split_dataset_by_muscle(
        self,
        dataset: list,
        muscles: tuple = SUPPORTED_MUSCLES,
        include_unknown: bool = False,
    ) -> dict:
        """
        Particiona estrictamente el dataset en cohortes independientes por músculo
        para garantizar entrenamiento, PCA y validación LOSO sin mezcla inter-muscular.
        """
        grouped = {m: [] for m in muscles}
        unknown_records = []

        for item in dataset:
            m = item.get('muscle', 'Unknown')
            if m in grouped:
                grouped[m].append(item)
            else:
                unknown_records.append(item)

        if include_unknown and unknown_records:
            grouped["Unknown"] = unknown_records

        print("\n[PARTICIONAMIENTO ESTRICTO POR GRUPO MUSCULAR]")
        subject_sets = {}
        subject_labels_global = {}

        for m_name, records in grouped.items():
            unique_subjects = {r['subject_id'] for r in records}
            subject_sets[m_name] = unique_subjects
            n_ctrl = sum(1 for r in records if r['label'] == 0)
            n_neu = sum(1 for r in records if r['label'] == 1)
            n_myo = sum(1 for r in records if r['label'] == 2)
            subj_ctrl = len({r['subject_id'] for r in records if r['label'] == 0})
            subj_neu = len({r['subject_id'] for r in records if r['label'] == 1})
            subj_myo = len({r['subject_id'] for r in records if r['label'] == 2})

            myo_rec_str = f", Miopatía: {n_myo:>3}" if n_myo else ""
            myo_sub_str = f", Miopatía: {subj_myo:>3}" if subj_myo else ""
            print(
                f" • {m_name:<15} | Registros: {len(records):>3} (Sanos: {n_ctrl:>3}, Neuropatía: {n_neu:>3}{myo_rec_str}) | "
                f"Sujetos únicos: {len(unique_subjects):>3} (Sanos: {subj_ctrl:>3}, Neuropatía: {subj_neu:>3}{myo_sub_str})"
            )

            by_subj = {}
            for r in records:
                by_subj.setdefault(r['subject_id'], []).append(r['filename'])
                subject_labels_global.setdefault(r['subject_id'], set()).add(r['label'])

            multi = {sid: len(fns) for sid, fns in by_subj.items() if len(fns) > 1}
            if multi:
                print(
                    f"   [INFO] Sujetos con múltiples registros en {m_name}: "
                    f"{len(multi)} (agrupados en el mismo fold LOSO)"
                )

        label_conflicts = {
            sid: sorted(lbls) for sid, lbls in subject_labels_global.items() if len(lbls) > 1
        }
        if label_conflicts:
            print(f"[ADVERTENCIA] Conflicto de etiquetas clínicas en los mismos sujetos: {label_conflicts}")

        if len(muscles) >= 2 and muscles[0] in subject_sets and muscles[1] in subject_sets:
            overlap = subject_sets[muscles[0]].intersection(subject_sets[muscles[1]])
            print(f" • Sujetos con registro en ambos músculos: {len(overlap)}")

        if unknown_records and not include_unknown:
            sample_names = [r['filename'] for r in unknown_records[:5]]
            print(
                f"[ADVERTENCIA] Se excluyeron {len(unknown_records)} registros sin músculo válido "
                f"(ejemplos: {sample_names})."
            )

        return grouped


# Test de verificación local
if __name__ == "__main__":
    mendeley_dir = r"./Electromyographic data recordings during isometric contractions of the biceps brachii and deltoid collected from patients and healthy subjects/Dataset Reposistory/EMG Dataset Reposistory"

    loader = MendeleyIEMGDatasetLoader(target_fs=4000, orig_fs=32768)
    dataset = loader.build_structured_dataset(mendeley_dir, binary_mode=True)
    datasets_by_muscle = loader.split_dataset_by_muscle(dataset)

    print("\n--- Resumen del Banco de Datos Separado ---")
    print(f"Total de registros cargados: {len(dataset)}")
    for m_name, m_records in datasets_by_muscle.items():
        print(f" • Cohorte {m_name}: {len(m_records)} registros")
        
