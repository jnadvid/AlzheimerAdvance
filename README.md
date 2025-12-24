# Alzheimer Deep Pseudobulk Lab (AD C2S Plug&Play)

Pipeline **end-to-end** para análisis **snRNA-seq** orientado a Alzheimer usando **pseudobulk por donante×celltype**, modelos **por celltype**, **calibración de probabilidades**, **DE con GLM Negative Binomial** y **simulación in-silico**. Genera un **reporte HTML extenso** + **CSVs** listos para inspección y priorización de *targets*.

> ⚠️ **Aviso científico y ético**  
> Esta herramienta **no encuentra una “cura”**. Su objetivo es **generar hipótesis** (genes/rutas/targets) y **priorizar experimentos**. Cualquier conclusión debe validarse en **cohortes externas** y **modelos experimentales** (iPSC, organoides, co-cultivos, etc.). No usar para decisiones clínicas.

---

## ✨ Qué hace

1. **Carga** un AnnData preprocesado (`adata_pp.h5ad`).
2. **Mapea etiquetas** AD vs Control a partir de una columna (por defecto `Pathology`) usando tokens configurables.
3. **Construye pseudobulk** por **donante×celltype** (suma por grupo).
4. **Representación**:
   - `CPM + log1p` (recomendado)
   - `TF-IDF` (opcional, a veces mejora separabilidad)
5. **Modelos por celltype**:
   - Logistic Regression (elastic-net) con **validación repetida**
   - Reporta **AUC** y **IC95%** (bootstrap)
6. **Calibración de probabilidades**:
   - `CalibratedClassifierCV` (`sigmoid` o `isotonic`)
7. **DE (Diferencial) serio**:
   - **NB-GLM** por gen con `statsmodels`
   - Offset por tamaño de librería + **confusores** + **FDR (BH)**
8. **Convergencia de evidencia**:
   - intersección **Top genes del modelo ∩ genes DE significativos**
9. **Simulación in-silico**:
   - escenarios de intervención (down/up targets) y cambio esperado en probabilidad
10. Exporta **CSVs** + **reporte HTML**.

---

## 📦 Estructura del repo (sugerida)

```
ad_c2s_plugplay/
├─ tun13.py
├─ requirements.txt
├─ ad_c2s_out/
│  ├─ data_processed/
│  │  └─ adata_pp.h5ad
│  └─ reports_tun13/
│     ├─ informe_alzheimer_tun13.html
│     ├─ auc_por_celltype.csv
│     ├─ top_genes_model_<CELLTYPE>.csv
│     ├─ de_nbglm_<CELLTYPE>.csv
│     ├─ convergencia_modelo_DE_<CELLTYPE>.csv
│     ├─ simulacion_in_silico_<CELLTYPE>.csv
│     ├─ probabilidades_calibradas_<CELLTYPE>.csv
│     └─ modelo_calibrado_<CELLTYPE>.joblib
└─ README.md
```

---

## ✅ Requisitos

- Python **3.10+** (recomendado)
- RAM: depende del tamaño del `adata_pp.h5ad` (si ya está submuestreado suele ir bien).
- Paquetes principales: `scanpy`, `anndata`, `scipy`, `numpy`, `pandas`, `scikit-learn`, `statsmodels`, `tqdm`, `matplotlib`, `joblib`.

### Instalación

```bash
python -m venv .venv
# Windows:
.\.venv\Scripts\Activate.ps1
# Linux/Mac:
# source .venv/bin/activate

pip install -U pip
pip install -r requirements.txt
```

Ejemplo de `requirements.txt` mínimo:

```txt
numpy
pandas
scipy
scanpy
anndata
scikit-learn
statsmodels
tqdm
matplotlib
joblib
```

---

## 🚀 Uso rápido

### 1) Asegúrate de tener el AnnData preprocesado

Por defecto el script lee:

```
ad_c2s_out/data_processed/adata_pp.h5ad
```

Si tu archivo está en otra ruta, usa:

**PowerShell (Windows):**
```powershell
$env:AD_C2S_ADATA="C:\ruta\al\adata_pp.h5ad"
```

**CMD (Windows):**
```bat
set AD_C2S_ADATA=C:\ruta\al\adata_pp.h5ad
```

### 2) Ejecuta el pipeline

```bash
python tun13.py
```

### 3) Abre el reporte

- `ad_c2s_out/reports_tun13/informe_alzheimer_tun13.html`

---

## ⚙️ Variables de entorno (config)

Puedes ajustar el comportamiento sin tocar el código:

### Rutas
- `AD_C2S_ADATA` → ruta a `adata_pp.h5ad`
- `AD_C2S_OUTDIR` → carpeta base de salida (default: `ad_c2s_out`)
- `AD_C2S_REPORT_DIR` → subcarpeta reportes (default: `reports_tun13`)

### Columnas (si autodetección falla)
- `AD_C2S_LABEL_COL` → columna label (ej: `Pathology`, `diagnosis`, `Dx`, `cogdx`, etc.)
- `AD_C2S_DONOR_COL` → columna donante (ej: `ROSMAP_IndividualID`)
- `AD_C2S_CELLTYPE_COL` → columna celltype (ej: `RNA.Class`)

### Etiquetado AD vs Control (MUY IMPORTANTE)
- `AD_C2S_POS_SET` → tokens positivos (AD), separados por coma  
  default: `ad,alz,alzheimer,earlyad,latead`
- `AD_C2S_NEG_SET` → tokens negativos (Control), separados por coma  
  default: `control,ctl,healthy,no_ad,noad,nonad,normal,nci,cognitively normal`

Ejemplo (PowerShell):

```powershell
$env:AD_C2S_NEG_SET="control,ctl,normal,nci,cognitively normal,noad"
python tun13.py
```

### Entrenamiento y robustez
- `AD_C2S_MIN_DONORS_CT` → mínimo donantes **por clase** dentro de un celltype (default: `8`)
- `AD_C2S_REPEATS` → repeticiones de evaluación (default: `10`)
- `AD_C2S_TEST_SIZE` → tamaño test para cada split (default: `0.25`)
- `AD_C2S_BOOTSTRAP` → bootstraps para IC95% AUC (default: `300`)

### Representación
- `AD_C2S_REPR` → `cpm_log1p` (default) o `tfidf`

### Calibración
- `AD_C2S_CALIBRATION` → `sigmoid` (default) o `isotonic`

### DE (Diferencial)
- `AD_C2S_DE_MAX_GENES` → nº genes a analizar (default: `3000`, baja si tarda)
- `AD_C2S_FDR_Q` → umbral q (default: `0.10`)

---

## 🧪 Qué mirar en el reporte (guía práctica)

### 1) Diagnóstico de etiquetado
- **Top valores en label**: comprueba que existan controles reales.
- Si sale monoclase o hay pocos controles:
  - ajusta `AD_C2S_NEG_SET`
  - o cambia `AD_CS_LABEL_COL` a una columna mejor (`diagnosis`, `Dx`, `cogdx`, etc.)

### 2) AUC por celltype
- El *celltype* ganador suele ser el más “informativo”.
- Si AUC ~0.55–0.65: señal débil/medio (normal en datos biológicos ruidosos). Útil como generador de hipótesis.

### 3) Top genes del modelo
- Genes con coef grande (|coef| alto) son candidatos.
- No implica causalidad: úsalo como **priorización**.

### 4) DE (NB-GLM)
- Prioriza genes con q bajo y efecto coherente (fold-change/logFC).

### 5) Convergencia
- **Modelo ∩ DE** = targets con evidencia convergente (mejor apuesta).

### 6) Simulación in-silico
- Útil para ver qué genes “mueven” el score del modelo si los modulas.
- Es un proxy matemático → validación experimental obligatoria.

---

## 📄 Licencia

Elige la que prefieras (MIT / Apache-2.0 / GPL-3.0).  
Si lo vas a usar para investigación abierta, **MIT** suele ser cómoda.

---

## 📬 Contacto

- Autor: Isra NV (@miramiweb)  
- Organización: OCS-Ciberseguridad
