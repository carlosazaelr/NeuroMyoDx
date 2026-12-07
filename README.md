# NeuroMyoDx v2.0 — Sistema CADx para Tamizaje de Neuropatías mediante iEMG

![Python](https://img.shields.io/badge/Python-3.10%2B-blue?logo=python&logoColor=white)
![Scikit-Learn](https://img.shields.io/badge/Scikit--Learn-RF%20%7C%20SVM%20%7C%20ANN%20%7C%20PCA-orange?logo=scikit-learn&logoColor=white)
![Signal Processing](https://img.shields.io/badge/DSP-DWT%20%7C%20STFT%20%7C%20SampEn-teal)
![Platform](https://img.shields.io/badge/Platform-Windows%2064--bit-lightgrey?logo=windows)
![Status](https://img.shields.io/badge/Version-2.0-brightgreen)

**NeuroMyoDx v2.0** es una plataforma computacional de diagnóstico asistido por computadora (*Computer-Aided Diagnosis*, CADx) desarrollada en Python para el apoyo objetivo y automatizado al tamizaje de **neuropatías** (control sano frente a patrón neuropático) a partir de señales de **electromiografía intramuscular (iEMG)** registradas en los músculos *Biceps Brachii* y *Deltoid*.

El sistema transforma registros bioeléctricos complejos en biomarcadores cuantitativos y reproducibles mediante procesamiento digital de señales (DSP), extracción multidominio de características y modelos de aprendizaje automático supervisado **independientes por grupo muscular**, reduciendo la subjetividad y variabilidad interobservador propias de la inspección visual clínica tradicional.

---

## Características Principales

* **Ingestión Multiformato Unificada:** Soporte nativo para archivos electrofisiológicos `.asc` y registros en formato WFDB/EMGLAB (`.dat`/`.hea`), con detección automática de metadatos y frecuencia de muestreo original.
* **Preprocesamiento Determinista y Estandarización:** Filtrado *anti-aliasing* **Butterworth de 8.º orden con fase cero** ($f_c = 1{,}800\text{ Hz}$), remuestreo uniforme a $f_s = 4{,}000\text{ Hz}$ mediante interpolación por *splines* cúbicos y segmentación en ventanas deslizantes de $1{,}000\text{ ms}$ con traslape (*overlap*) del $50\%$.
* **Extracción Multidominio e Interpretabilidad Clínica (13 descriptores):**
  * Descomposición multirresolución mediante **Transformada Wavelet Discreta (DWT `db4`, nivel 4)**, incluyendo distribución de energía en bandas de detalle de alta frecuencia (`D1`–`D2`).
  * Análisis tiempo-frecuencia mediante **STFT** y cálculo de **frecuencia media** ($f_{\text{mean}}$).
  * Cuantificación de complejidad no lineal mediante **Entropía de Muestra (`SampEn`)** acelerada JIT con Numba.
* **Modelado Anatómico Independiente y Proyección PCA:** Reducción de los 13 descriptores a un espacio ortogonal compacto de **5 componentes principales** reteniendo $>95\%$ de la varianza acumulada ($97.11\%$ en *Biceps Brachii* y $96.95\%$ en *Deltoid*), con artefactos serializados dedicados por músculo para evitar interferencia entre distribuciones electrofisiológicas distintas.
* **Inferencia Probabilística Multiventana en CPU:** Evaluación comparativa con **Random Forest** (clasificador principal calibrado en $\theta = 0.49$), **SVM-RBF** y **ANN-MLP** (con soporte nativo en TensorFlow/Keras y respaldo portable en NumPy puro), consolidando las probabilidades de un estudio de $5.0\text{ s}$ (9 ventanas) en **$< 74\text{ ms}$** en CPU convencional (sin requerir GPU).
* **Interfaz Gráfica y Reportes Clínicos PDF:** Aplicación de escritorio desarrollada en `Tkinter` con selección dinámica de músculo y clasificador, visualización interactiva de señales, espectrogramas, subbandas Wavelet, biomarcadores cuantitativos y exportación automatizada de reportes clínicos en **PDF tamaño A4 a 300 DPI**.

---

## Estructura del Repositorio

```text
NeuroMyoDx/
├── assets/
│   └── icono.ico                       # Identidad gráfica multi-resolución de la aplicación
├── models/                             # Artefactos serializados por grupo muscular
│   ├── model_rf_biceps.joblib          # Random Forest ★ + PCA (Biceps Brachii, θ=0.49)
│   ├── model_svm_biceps.joblib         # SVM-RBF + PCA (Biceps Brachii, θ=0.34)
│   ├── model_ann_biceps.keras          # ANN-MLP (Biceps Brachii, θ=0.47)
│   ├── model_ann_biceps_pca.joblib     # Proyector PCA y metadatos para ANN-MLP (Biceps Brachii)
│   ├── model_rf_deltoid.joblib         # Random Forest ★ + PCA (Deltoid, θ=0.49)
│   ├── model_svm_deltoid.joblib        # SVM-RBF + PCA (Deltoid, θ=0.41)
│   ├── model_ann_deltoid.keras         # ANN-MLP (Deltoid, θ=0.57)
│   └── model_ann_deltoid_pca.joblib    # Proyector PCA y metadatos para ANN-MLP (Deltoid)
├── reports/                            # Directorio de salida para informes clínicos PDF (A4, 300 DPI)
├── src/
│   ├── app_gui.py                      # Interfaz gráfica de usuario (GUI), visualización y exportación PDF
│   ├── dataset_loader.py               # Cargador unificado de registros iEMG (.asc y WFDB/EMGLAB .dat/.hea)
│   ├── preprocessor.py                 # Filtro Butterworth 8.º orden (1800 Hz), splines a 4000 Hz y ventaneo
│   ├── feature_extractor.py            # Extracción de 13 descriptores multidominio (DWT db4, STFT, SampEn)
│   └── inference_engine.py             # Motor de inferencia por músculo, umbrales calibrados y agregación por sujeto
└── README.md
```

---

## Flujo de Procesamiento (*Pipeline* CADx)

1. **Carga y Estandarización Temporal:** Lectura de registros `.asc` o WFDB/EMGLAB (`.dat`/`.hea`), filtrado *anti-aliasing* Butterworth de 8.º orden con fase cero ($1{,}800\text{ Hz}$), remuestreo a $4{,}000\text{ Hz}$ por *splines* cúbicos y segmentación en ventanas de $1{,}000\text{ ms}$ con $50\%$ de traslape.
2. **Extracción de Características y PCA:** Cálculo de los 13 descriptores multidominio (incluyendo `SampEn`, $f_{\text{mean}}$ y energías en subbandas DWT `db4`), estandarización y proyección mediante PCA de 5 componentes por grupo muscular.
3. **Clasificación Jerárquica (Ventana $\rightarrow$ Paciente):** Estimación probabilística por ventana mediante el modelo específico del músculo seleccionado (*Biceps Brachii* o *Deltoid*) y consolidación mediante agregación multiventana para emitir el dictamen integral por sujeto.
4. **Reporte Clínico:** Despliegue visual de biomarcadores y probabilidad diagnóstica en la interfaz, con generación automatizada de reporte PDF en formato A4 a $300\text{ DPI}$.

---

## Validación y Desempeño Diagnóstico

### Protocolo Experimental y Control de Fuga de Datos

A partir de la auditoría de identificadores sobre los $300$ registros biopotenciales del conjunto clínico, se desambiguaron $50$ identificadores numéricos compartidos entre controles y pacientes y se agruparon $57$ sujetos con registros múltiples, identificando **$143$ sujetos únicos**.

El entrenamiento y la evaluación se realizaron bajo un particionamiento anatómico estricto y validación cruzada **Leave-One-Subject-Out (LOSO)** a nivel de identidad real, garantizando cero fuga de datos intra-sujeto en ambas cohortes independientes:

* ***Biceps Brachii*:** $N = 97$ sujetos únicos ($50$ controles sanos, $47$ pacientes con neuropatía) y $K = 1{,}350$ ventanas ($97.11\%$ de varianza retenida en PCA de 5 componentes).
* ***Deltoid*:** $N = 97$ sujetos únicos ($50$ controles sanos, $47$ pacientes con neuropatía) y $K = 1{,}350$ ventanas ($96.95\%$ de varianza retenida en PCA de 5 componentes).

### Resultados a Nivel Paciente (Agregación Multiventana, $N = 97$ por músculo)

En la escala de ventanas individuales, **SVM-RBF** registró la mayor exactitud global tanto en *Biceps Brachii* ($94.59\%$) como en *Deltoid* ($87.33\%$). Al integrar las predicciones por paciente, la atenuación de fluctuaciones transitorias consolidó a **Random Forest ($\theta = 0.49$)** como el clasificador con mayor capacidad discriminativa en ambos músculos:

#### *Biceps Brachii* ($N = 97$: 50 controles, 47 neuropatías)

| Clasificador | Umbral ($\theta$) | Exactitud ($Acc$) | Sensibilidad ($Se$) | Especificidad ($Sp$) | AUC-ROC |
| :--- | :---: | :---: | :---: | :---: | :---: |
| **Random Forest** ⭐ | $0.49$ | **$97.94\%$** | **$95.74\%$** (45/47) | **$100.00\%$** (50/50) | **$0.9872$** |
| **ANN-MLP** | $0.47$ | $97.94\%$ | $95.74\%$ (45/47) | $100.00\%$ (50/50) | $0.9770$ |
| **SVM-RBF** | $0.34$ | $97.94\%$ | $95.74\%$ (45/47) | $100.00\%$ (50/50) | $0.9749$ |

#### *Deltoid* ($N = 97$: 50 controles, 47 neuropatías)

| Clasificador | Umbral ($\theta$) | Exactitud ($Acc$) | Sensibilidad ($Se$) | Especificidad ($Sp$) | AUC-ROC | LR+ |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| **Random Forest** ⭐ | $0.49$ | **$92.78\%$** | **$89.36\%$** (42/47) | **$96.00\%$** (48/50) | **$0.9468$** | **$22.34$** |
| **SVM-RBF** | $0.41$ | $91.75\%$ | $89.36\%$ (42/47) | $94.00\%$ (47/50) | $0.9336$ | $14.89$ |
| **ANN-MLP** | $0.57$ | $91.75\%$ | $87.23\%$ (41/47) | $96.00\%$ (48/50) | $0.9255$ | $21.81$ |

### Desempeño Operativo (Inferencia en CPU)

Latencia medida en CPU convencional para un estudio estándar de **$5.0\text{ s}$ (9 ventanas deslizantes)** frente al umbral operativo de $200\text{ ms}$:

| Clasificador | Latencia de Inferencia (9 ventanas) | Estado vs. Umbral ($< 200\text{ ms}$) |
| :--- | :---: | :---: |
| **Random Forest** | $66.90\text{ ms} \text{ – } 73.75\text{ ms}$ | Cumple |
| **SVM-RBF** | $22.02\text{ ms} \text{ – } 23.05\text{ ms}$ | Cumple |
| **ANN-MLP** | $24.07\text{ ms} \text{ – } 27.96\text{ ms}$ | Cumple |

---

## Instalación y Ejecución

### 1. Clonar el repositorio
```bash
git clone https://github.com/carlosazaelr/NeuroMyoDx.git
cd NeuroMyoDx
```

### 2. Crear entorno virtual e instalar dependencias
```bash
python -m venv venv
# En Windows:
venv\Scripts\activate
# En Linux/macOS:
source venv/bin/activate

pip install numpy scipy scikit-learn PyWavelets numba joblib matplotlib fpdf2
```

### 3. Ejecutar la aplicación desde el código fuente
```bash
python src/app_gui.py
```

### 4. Compilar ejecutable independiente para Windows (Opcional)
Para generar el paquete binario autónomo (`NeuroMyoDx_v2.exe`) mediante `PyInstaller`:

```bash
pyinstaller --clean --noconfirm --onedir --windowed --name "NeuroMyoDx_v2" ^
  --icon="assets\icono.ico" ^
  --paths "src" ^
  --add-data "models;models" ^
  --add-data "assets;assets" ^
  --exclude-module PyQt5 --exclude-module PyQt6 ^
  --exclude-module PySide2 --exclude-module PySide6 ^
  --collect-submodules sklearn --collect-submodules joblib ^
  --hidden-import="scipy.special._cdflib" ^
  --hidden-import="pywt._extensions._cwt" ^
  --hidden-import="matplotlib.backends.backend_tkagg" ^
  src/app_gui.py
```

---

## Conjunto de Datos Utilizado

El entrenamiento y validación experimental se realizaron con registros clínicos de electromiografía intramuscular de contracciones isométricas en *Biceps Brachii* y *Deltoid* (Hospital Mustapha Pacha / USTHB) procedentes del repositorio público:

> Messekher, A., Mekaoui, S., Kedir-Talha, M., Kediha, M. I., & Mostefaoui, F. (2023). *Electromyographic data recordings during isometric contractions of the biceps brachii and deltoid collected from patients and healthy subjects* (Version 1) [Data set]. Mendeley Data. https://doi.org/10.17632/543xpjycj9.1

---

## Citación

Si utilizas este código o metodología en tu investigación, por favor cítalo como:

```bibtex
@software{NeuroMyoDx_2026,
  author       = {Ramírez, Carlos Azael},
  title        = {NeuroMyoDx v2.0: Sistema CADx para Tamizaje de Neuropatías mediante Electromiografía Intramuscular},
  year         = {2026},
  url          = {https://github.com/carlosazaelr/NeuroMyoDx}
}
```

---

## Aviso Clínico (*Disclaimer*)

**NeuroMyoDx v2.0** es un prototipo de investigación y desarrollo tecnológico diseñado estrictamente como **herramienta de apoyo a la decisión clínica (segunda opinión en tamizaje)**. Los resultados probabilísticos generados por el sistema no constituyen un diagnóstico médico definitivo y deben ser interpretados exclusivamente por un médico especialista en neurofisiología clínica en conjunto con la valoración integral del paciente.
