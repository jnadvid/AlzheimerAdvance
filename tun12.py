#!/usr/bin/env python3
# -*- coding: utf-8 -*-

"""
tun12.py — Pipeline avanzado Alzheimer (pseudobulk donor×celltype)
- Diagnóstico robusto de etiquetas (evita monoclase "fantasma")
- Pseudobulk CPM+log1p
- Modelos por celltype con CV fuerte por donante (RepeatedStratifiedGroupKFold)
- Calibración de probabilidades (sigmoid / isotonic)
- Confusores como covariables (si existen)
- DE con GLM Poisson + offset(log(library_size)) + FDR (BH)
- Evidencia convergente: modelo ∩ DE
- Simulación in silico simple (escenarios de intervención)
- Reporte HTML extenso + CSVs

Requiere: scanpy, anndata, numpy, pandas, scipy, scikit-learn, statsmodels, tqdm
"""

import os
import sys
import json
import time
import math
import warnings
from dataclasses import dataclass
from datetime import datetime
from typing import Dict, List, Tuple, Optional

import numpy as np
import pandas as pd

warnings.filterwarnings("ignore", category=FutureWarning)

def die(msg: str, code: int = 1):
    print(f"\n[ERROR] {msg}\n", file=sys.stderr)
    sys.exit(code)

def info(msg: str):
    print(msg, flush=True)

def ensure_dir(p: str):
    os.makedirs(p, exist_ok=True)

# ---------- Imports tardíos para mensajes más limpios ----------
def import_deps():
    try:
        import scanpy as sc
        from scipy import sparse
        from tqdm import tqdm
        from sklearn.pipeline import Pipeline
        from sklearn.preprocessing import StandardScaler
        from sklearn.linear_model import LogisticRegression
        from sklearn.metrics import roc_auc_score, brier_score_loss
        from sklearn.model_selection import StratifiedKFold
        from sklearn.calibration import CalibratedClassifierCV
        # Group CV
        try:
            from sklearn.model_selection import RepeatedStratifiedGroupKFold
            HAS_RSGKF = True
        except Exception:
            from sklearn.model_selection import StratifiedGroupKFold
            HAS_RSGKF = False

        import statsmodels.api as sm
        return sc, sparse, tqdm, Pipeline, StandardScaler, LogisticRegression, roc_auc_score, brier_score_loss, StratifiedKFold, CalibratedClassifierCV, HAS_RSGKF, sm
    except Exception as e:
        die(f"Faltan dependencias: {e}\nInstala: pip install scanpy statsmodels tqdm scikit-learn scipy pandas numpy")

sc, sparse, tqdm, Pipeline, StandardScaler, LogisticRegression, roc_auc_score, brier_score_loss, StratifiedKFold, CalibratedClassifierCV, HAS_RSGKF, sm = import_deps()

# ---------- Config vía ENV ----------
IN_H5AD = os.environ.get("AD_C2S_IN_H5AD", r"ad_c2s_out\data_processed\adata_pp.h5ad")
OUTDIR = os.environ.get("AD_C2S_OUTDIR_TUN12", r"ad_c2s_out\reports_advanced_tun12")

LABEL_COL = os.environ.get("AD_C2S_LABEL_COL", "Pathology")
DONOR_COL = os.environ.get("AD_C2S_DONOR_COL", "ROSMAP_IndividualID")
CELLTYPE_COL = os.environ.get("AD_C2S_CELLTYPE_COL", "RNA.Class")

# Tokens positivos / negativos (ajusta si hace falta)
POS_SET = [s.strip().lower() for s in os.environ.get(
    "AD_C2S_POS_SET",
    "ad,alz,alzheimer,earlyad,latead"
).split(",") if s.strip()]

NEG_SET = [s.strip().lower() for s in os.environ.get(
    "AD_C2S_NEG_SET",
    "control,ctl,healthy,no_ad,noad,nonad,normal,nci,cognitively normal"
).split(",") if s.strip()]

# Elegibilidad por celltype
MIN_DONORS_PER_CLASS = int(os.environ.get("AD_C2S_MIN_DONORS_PER_CLASS", "3"))
MIN_DONORS_TOTAL = int(os.environ.get("AD_C2S_MIN_DONORS_TOTAL", "10"))

# CV fuerte
N_SPLITS = int(os.environ.get("AD_C2S_CV_SPLITS", "5"))
N_REPEATS = int(os.environ.get("AD_C2S_CV_REPEATS", "4"))
SEED = int(os.environ.get("AD_C2S_SEED", "13"))

# Calibración
CALIB_METHOD = os.environ.get("AD_C2S_CALIB_METHOD", "sigmoid").strip().lower()  # sigmoid o isotonic
if CALIB_METHOD not in ("sigmoid", "isotonic"):
    CALIB_METHOD = "sigmoid"

# DE
TOPN_DE = int(os.environ.get("AD_C2S_TOPN_DE", "50"))
TOPN_MODEL_GENES = int(os.environ.get("AD_C2S_TOPN_MODEL", "50"))

# Confusores detectables típicos
CONF_CANDIDATES = [
    "age", "Age", "age_death", "AgeAtDeath",
    "sex", "Sex", "gender", "Gender",
    "pmi", "PMI",
    "rin", "RIN",
    "batch", "Batch",
    "BrainRegion", "brain_region", "region", "Region",
]

# ---------- Utilidades ----------
def normalize_text(x) -> str:
    if pd.isna(x):
        return ""
    return str(x).strip().lower()

def map_label_to_binary(series: pd.Series) -> Tuple[np.ndarray, Dict[str, int], pd.DataFrame]:
    """
    Mapea strings a {0,1} por tokens (POS_SET/NEG_SET).
    Devuelve y_bin (int), mapping usado y tabla diagnóstico top valores.
    """
    s = series.astype(str).fillna("").map(normalize_text)

    # tabla diagnóstico
    diag = s.value_counts().head(30).reset_index()
    diag.columns = ["valor", "conteo"]

    y = np.full(len(s), -1, dtype=int)

    # estrategia: si contiene token positivo => 1; si contiene token negativo => 0
    # si contiene ambos, gana NEG (por seguridad para evitar contaminar AD)
    for i, v in enumerate(s.values):
        has_pos = any(tok in v for tok in POS_SET)
        has_neg = any(tok in v for tok in NEG_SET)
        if has_neg and not has_pos:
            y[i] = 0
        elif has_pos and not has_neg:
            y[i] = 1
        elif has_pos and has_neg:
            y[i] = 0
        else:
            y[i] = -1

    mapping = {"control_like": 0, "ad_like": 1}
    return y, mapping, diag

def detect_confounds(obs: pd.DataFrame) -> List[str]:
    cols = []
    lower_map = {c.lower(): c for c in obs.columns}
    for c in CONF_CANDIDATES:
        if c in obs.columns:
            cols.append(c)
        elif c.lower() in lower_map:
            cols.append(lower_map[c.lower()])
    # únicos preservando orden
    seen = set()
    out = []
    for c in cols:
        if c not in seen:
            seen.add(c)
            out.append(c)
    return out

def safe_to_numeric(s: pd.Series) -> pd.Series:
    # convierte a numérico cuando se pueda
    return pd.to_numeric(s, errors="coerce")

def one_hot(df: pd.DataFrame, cols: List[str]) -> pd.DataFrame:
    if not cols:
        return df
    return pd.get_dummies(df, columns=cols, drop_first=True)

def benjamini_hochberg(p: np.ndarray) -> np.ndarray:
    p = np.asarray(p, dtype=float)
    n = len(p)
    order = np.argsort(p)
    ranked = p[order]
    q = np.empty(n, dtype=float)
    prev = 1.0
    for i in range(n - 1, -1, -1):
        rank = i + 1
        val = ranked[i] * n / rank
        prev = min(prev, val)
        q[i] = prev
    out = np.empty(n, dtype=float)
    out[order] = q
    return np.clip(out, 0, 1)

# ---------- Pseudobulk ----------
def build_pseudobulk(adata, y_cell: np.ndarray, donor_col: str, celltype_col: str, conf_cols: List[str]) -> Tuple[pd.DataFrame, "sparse.csr_matrix", np.ndarray]:
    """
    Crea pseudobulk por donor×celltype:
      - X_counts: suma de counts por gen (si X es log, igual sirve como "abundancia"; lo reportamos)
      - meta: donor, celltype, y (a nivel donor), libsize, confounds agregados
    """
    obs = adata.obs.copy()

    # Validos: y definido + donor + celltype definidos
    valid = (y_cell >= 0)
    valid &= obs[donor_col].notna().values
    valid &= obs[celltype_col].notna().values

    if valid.sum() < 10:
        die("Muy pocas células con etiqueta válida/donor/celltype. Revisa columnas.")

    donors = obs.loc[valid, donor_col].astype(str).values
    cts = obs.loc[valid, celltype_col].astype(str).values
    yv = y_cell[valid].astype(int)

    # OJO: adata.X puede ser sparse; indexación con máscara debe ser np.array bool
    vmask = np.asarray(valid, dtype=bool)
    X = adata.X[vmask]
    if not sparse.issparse(X):
        X = sparse.csr_matrix(X)

    genes = np.array(adata.var_names)

    # label por donor (mayoría)
    df_lab = pd.DataFrame({"donor": donors, "y": yv})
    donor_y = df_lab.groupby("donor")["y"].agg(lambda x: int(np.round(x.mean()))).to_dict()

    # agregación por grupo donor×celltype
    groups = pd.DataFrame({"donor": donors, "celltype": cts})
    group_keys = list(zip(groups["donor"].values, groups["celltype"].values))
    uniq, inv = np.unique(group_keys, return_inverse=True, axis=0)

    # sumas por grupo (sparse)
    # construimos una matriz de asignación G (n_groups x n_cells) para sumar: G * X
    n_groups = uniq.shape[0]
    n_cells = X.shape[0]
    row = inv
    col = np.arange(n_cells, dtype=int)
    data = np.ones(n_cells, dtype=np.float32)
    G = sparse.csr_matrix((data, (row, col)), shape=(n_groups, n_cells))
    Xg = G @ X  # (groups x genes)
    Xg = Xg.tocsr()

    meta = pd.DataFrame({
        "donor": uniq[:, 0],
        "celltype": uniq[:, 1],
    })
    meta["y"] = meta["donor"].map(donor_y).astype(int)

    # library size por pseudobulk
    libsize = np.asarray(Xg.sum(axis=1)).ravel()
    meta["libsize"] = libsize

    # confounders: agregación por donor×celltype (media para numéricos, moda para categóricos)
    conf_df = obs.loc[vmask, conf_cols].copy() if conf_cols else pd.DataFrame(index=np.arange(n_cells))
    if conf_cols:
        # añadimos claves para agrupar
        conf_df["donor"] = donors
        conf_df["celltype"] = cts

        agg_rows = []
        for (d, ct), sub in conf_df.groupby(["donor", "celltype"], sort=False):
            rowd = {"donor": d, "celltype": ct}
            for c in conf_cols:
                colv = sub[c]
                # numérico si se puede
                num = safe_to_numeric(colv)
                if num.notna().sum() >= max(3, int(0.3 * len(num))):
                    rowd[c] = float(num.mean(skipna=True))
                else:
                    # categórico: moda
                    vv = colv.dropna().astype(str)
                    rowd[c] = vv.mode().iloc[0] if len(vv) else ""
            agg_rows.append(rowd)
        conf_agg = pd.DataFrame(agg_rows)
        meta = meta.merge(conf_agg, on=["donor", "celltype"], how="left")

    return meta, Xg, genes

def cpm_log1p(X_counts, libsize: np.ndarray, scale: float = 1e6):
    lib = np.maximum(libsize, 1.0)
    # X / libsize * 1e6
    inv = sparse.diags(scale / lib)
    X_cpm = inv @ X_counts
    # log1p
    X_log = X_cpm.copy()
    X_log.data = np.log1p(X_log.data)
    return X_log

# ---------- CV por donante ----------
def repeated_stratified_group_splits(X: "sparse.csr_matrix", y: np.ndarray, groups: np.ndarray, n_splits: int, n_repeats: int, seed: int):
    """
    Genera splits train/test repetidos asegurando:
    - Estratificación por clase en el conjunto de donantes
    - No leakage: un donante no aparece en train y test a la vez (groups)
    """
    rng = np.random.RandomState(seed)

    # como aquí groups suelen ser únicos (pseudobulk donor×ct -> donor único por ct),
    # hacemos estratificación al nivel de samples, pero garantizando que groups no se mezclen.
    # Si hubiera duplicados de donor (no debería), se respeta.

    unique_groups = pd.Series(groups).astype(str)
    # mapeo group -> clase (si hay duplicados, mayoría)
    df = pd.DataFrame({"g": unique_groups.values, "y": y})
    g2y = df.groupby("g")["y"].agg(lambda x: int(np.round(x.mean())))

    g_list = g2y.index.values
    y_g = g2y.values.astype(int)

    for rep in range(n_repeats):
        skf = StratifiedKFold(n_splits=n_splits, shuffle=True, random_state=int(rng.randint(0, 10**9)))
        for tr_g_idx, te_g_idx in skf.split(g_list, y_g):
            tr_groups = set(g_list[tr_g_idx])
            te_groups = set(g_list[te_g_idx])
            tr_idx = np.where(np.isin(unique_groups.values, list(tr_groups)))[0]
            te_idx = np.where(np.isin(unique_groups.values, list(te_groups)))[0]
            yield tr_idx, te_idx

# ---------- Modelado + calibración ----------
@dataclass
class CVResult:
    auc_mean: Optional[float]
    auc_ci95: Tuple[Optional[float], Optional[float]]
    brier_mean: Optional[float]
    n_samples: int
    n_donors: int
    n_class0: int
    n_class1: int
    model_name: str

def fit_eval_calibrated_logreg(
    X, y, groups,
    method: str,
    n_splits: int,
    n_repeats: int,
    seed: int
) -> Tuple[CVResult, Optional[CalibratedClassifierCV], Optional[np.ndarray], Optional[np.ndarray]]:
    """
    Entrena LogisticRegression + calibración con CV fuerte por donante.
    Reporta AUC + IC95% y Brier.
    Devuelve también un modelo calibrado final entrenado en todo el dataset.
    """

    # Modelo base: sin penalty explícito (evita warning), solver estable
    base = LogisticRegression(
        solver="lbfgs",
        max_iter=5000,
        class_weight="balanced",
        C=1.0,
        random_state=seed
    )

    # Escalado solo para covariables densas; como X puede ser sparse, StandardScaler(with_mean=False)
    pipe = Pipeline([
        ("scaler", StandardScaler(with_mean=False)),
        ("clf", base)
    ])

    # Calibración “proper”: se calibra sobre el estimador
    # Usamos cv='prefit' en un esquema manual fold a fold -> aquí hacemos calibración fold-internal:
    # Para simplificar y ser robustos, entrenamos y calibramos por fold con CalibratedClassifierCV(cv=3) sobre train.
    aucs = []
    briers = []

    splits = list(repeated_stratified_group_splits(X, y, groups, n_splits, n_repeats, seed))
    if len(np.unique(y)) < 2:
        return CVResult(None, (None, None), None, int(X.shape[0]), int(len(np.unique(groups))), int((y==0).sum()), int((y==1).sum()), "LogReg+Calib"), None, None, None

    for (tr, te) in splits:
        Xtr, Xte = X[tr], X[te]
        ytr, yte = y[tr], y[te]

        if len(np.unique(ytr)) < 2 or len(np.unique(yte)) < 2:
            continue

        # calibración interna en el train
        calib = CalibratedClassifierCV(pipe, method=method, cv=3)
        calib.fit(Xtr, ytr)

        proba = calib.predict_proba(Xte)[:, 1]
        auc = roc_auc_score(yte, proba)
        aucs.append(auc)

        # brier (calidad de probas)
        try:
            briers.append(brier_score_loss(yte, proba))
        except Exception:
            pass

    if len(aucs) == 0:
        return CVResult(None, (None, None), None, int(X.shape[0]), int(len(np.unique(groups))), int((y==0).sum()), int((y==1).sum()), "LogReg+Calib"), None, None, None

    auc_mean = float(np.mean(aucs))
    # IC95% aprox normal
    se = float(np.std(aucs, ddof=1) / math.sqrt(len(aucs))) if len(aucs) > 1 else 0.0
    ci = (max(0.0, auc_mean - 1.96*se), min(1.0, auc_mean + 1.96*se))
    brier_mean = float(np.mean(briers)) if briers else None

    # Entrena modelo calibrado final con todos los datos
    final_calib = CalibratedClassifierCV(pipe, method=method, cv=5)
    final_calib.fit(X, y)
    proba_all = final_calib.predict_proba(X)[:, 1]

    res = CVResult(
        auc_mean=auc_mean,
        auc_ci95=(ci[0], ci[1]),
        brier_mean=brier_mean,
        n_samples=int(X.shape[0]),
        n_donors=int(len(np.unique(groups))),
        n_class0=int((y==0).sum()),
        n_class1=int((y==1).sum()),
        model_name=f"LogReg+Calibrated({method})"
    )
    return res, final_calib, proba_all, np.array(aucs, dtype=float)

def top_genes_from_logreg_calibrated(calib_model: CalibratedClassifierCV, genes: np.ndarray, topn: int = 50) -> pd.DataFrame:
    """
    Extrae pesos del LogisticRegression interno (aprox) desde el pipeline.
    Nota: CalibratedClassifierCV envuelve varios calibradores; tomamos el primero.
    """
    try:
        # calib_model.calibrated_classifiers_[0].estimator -> pipeline
        est = calib_model.calibrated_classifiers_[0].estimator
        lr = est.named_steps["clf"]
        coef = lr.coef_.ravel()
        df = pd.DataFrame({"gene": genes, "coef": coef})
        df["abscoef"] = df["coef"].abs()
        df = df.sort_values("abscoef", ascending=False).head(topn).drop(columns=["abscoef"])
        return df
    except Exception:
        return pd.DataFrame(columns=["gene", "coef"])

# ---------- DE con GLM Poisson ----------
def de_glm_poisson(
    X_counts: "sparse.csr_matrix",
    meta: pd.DataFrame,
    genes: np.ndarray,
    conf_cols: List[str],
    topn: int = 50
) -> pd.DataFrame:
    """
    Ajusta GLM Poisson por gen:
      count ~ AD + conf + offset(log(libsize))
    Devuelve tabla con coef_AD, pval, qval, logFC (aprox)
    """
    if len(np.unique(meta["y"].values)) < 2:
        return pd.DataFrame()

    # design matrix
    df = meta.copy()
    df["AD"] = df["y"].astype(int)

    # Selección confusores: numéricos o categóricos
    use_conf = []
    for c in conf_cols:
        if c in df.columns:
            use_conf.append(c)

    # preprocesar confusores
    design = pd.DataFrame({"AD": df["AD"].values})
    cat_cols = []
    for c in use_conf:
        s = df[c]
        num = safe_to_numeric(s)
        if num.notna().sum() >= max(5, int(0.3 * len(num))):
            design[c] = num.fillna(num.median())
        else:
            # categórico
            design[c] = s.fillna("").astype(str)
            cat_cols.append(c)

    design = one_hot(design, cat_cols)
    design = sm.add_constant(design, has_constant="add")

    offset = np.log(np.maximum(df["libsize"].values.astype(float), 1.0))

    # Para speed: evaluamos solo genes con var > 0
    # X_counts puede ser log; aún así sirve como “abundancia”; lo reportamos
    # Convertimos cada gen a vector denso (pseudobulk samples son 100s, OK)
    n_genes = X_counts.shape[1]
    pvals = np.ones(n_genes, dtype=float)
    betas = np.zeros(n_genes, dtype=float)

    # bucle genes con barra
    for j in tqdm(range(n_genes), desc="[DE] GLM Poisson por gen", unit="gen"):
        yj = np.asarray(X_counts[:, j].todense()).ravel()
        if np.allclose(yj, yj[0]):
            pvals[j] = 1.0
            betas[j] = 0.0
            continue
        try:
            model = sm.GLM(yj, design, family=sm.families.Poisson(), offset=offset)
            fit = model.fit(maxiter=100, disp=0)
            if "AD" in fit.params.index:
                betas[j] = float(fit.params["AD"])
                pvals[j] = float(fit.pvalues["AD"])
            else:
                pvals[j] = 1.0
                betas[j] = 0.0
        except Exception:
            pvals[j] = 1.0
            betas[j] = 0.0

    qvals = benjamini_hochberg(pvals)
    df_out = pd.DataFrame({
        "gene": genes,
        "beta_AD": betas,
        "pval": pvals,
        "qval": qvals,
    })
    # “logFC” aproximado para interpretación (beta en Poisson ~ log rate ratio)
    df_out["log_rate_ratio"] = df_out["beta_AD"]
    df_out = df_out.sort_values(["qval", "pval"], ascending=[True, True])
    return df_out.head(max(200, topn))

# ---------- Simulación in silico (simple) ----------
def simulate_interventions(top_model: pd.DataFrame, top_de: pd.DataFrame, k: int = 25) -> pd.DataFrame:
    """
    Genera escenarios simples:
      - inhibir genes pro-AD (coef>0)
      - activar genes pro-control (coef<0)
    Priorización por evidencia convergente (aparece en DE y en modelo)
    """
    if top_model.empty:
        return pd.DataFrame()

    model = top_model.copy()
    model["direction"] = np.where(model["coef"] >= 0, "pro_AD", "pro_Control")

    if top_de is None or top_de.empty:
        model["has_DE"] = False
        model["qval_DE"] = np.nan
    else:
        de_map = top_de.set_index("gene")[["qval", "beta_AD"]].to_dict(orient="index")
        model["has_DE"] = model["gene"].map(lambda g: g in de_map)
        model["qval_DE"] = model["gene"].map(lambda g: de_map.get(g, {}).get("qval", np.nan))
        model["beta_AD_DE"] = model["gene"].map(lambda g: de_map.get(g, {}).get("beta_AD", np.nan))

    # score convergente: abs(coef) + bonus si DE significativo
    model["score"] = model["coef"].abs() + model["has_DE"].astype(int) * 0.5 + (1.0 - np.minimum(model["qval_DE"].fillna(1.0), 1.0)) * 0.5
    model = model.sort_values("score", ascending=False)

    actions = []
    for _, r in model.head(max(80, k)).iterrows():
        g = r["gene"]
        if r["direction"] == "pro_AD":
            actions.append({"gene": g, "accion": "inhibir (CRISPRi / siRNA / inhibidor)", "rationale": "coef modelo > 0 (pro-AD)"})
        else:
            actions.append({"gene": g, "accion": "activar (CRISPRa / agonista / sobreexpresión)", "rationale": "coef modelo < 0 (pro-control)"})

    return pd.DataFrame(actions).head(k)

# ---------- Reporte HTML ----------
def df_to_html(df: pd.DataFrame, max_rows: int = 30) -> str:
    if df is None or df.empty:
        return "<p><i>Sin datos.</i></p>"
    return df.head(max_rows).to_html(index=False, escape=True)

def write_report(
    out_html: str,
    meta_summary: Dict,
    diag_label: pd.DataFrame,
    diag_ct: pd.DataFrame,
    auc_table: pd.DataFrame,
    best_ct: Optional[str],
    best_res: Optional[CVResult],
    top_model: pd.DataFrame,
    top_de: pd.DataFrame,
    converg: pd.DataFrame,
    interventions: pd.DataFrame,
    notes: List[str]
):
    style = """
    <style>
    body { font-family: Arial, sans-serif; margin: 24px; }
    h1,h2,h3 { margin-top: 1.2em; }
    code, pre { background:#f6f6f6; padding:2px 6px; border-radius:6px; }
    table { border-collapse: collapse; width: 100%; margin: 12px 0; }
    th, td { border: 1px solid #ddd; padding: 8px; font-size: 13px; }
    th { background: #f0f0f0; }
    .small { color:#555; font-size: 13px; }
    .box { border:1px solid #ddd; border-radius:10px; padding:12px; margin:12px 0; }
    .ok { color: #0b7; font-weight: bold; }
    .warn { color: #c70; font-weight: bold; }
    .bad { color: #c00; font-weight: bold; }
    </style>
    """

    def fmt(x, nd=4):
        if x is None or (isinstance(x, float) and (np.isnan(x) or np.isinf(x))):
            return "N/A"
        try:
            return f"{float(x):.{nd}f}"
        except Exception:
            return "N/A"

    best_ct_disp = best_ct if best_ct else "N/A"
    auc_disp = fmt(best_res.auc_mean) if best_res else "N/A"
    ci_disp = f"[{fmt(best_res.auc_ci95[0])}, {fmt(best_res.auc_ci95[1])}]" if best_res else "[N/A, N/A]"
    brier_disp = fmt(best_res.brier_mean) if best_res else "N/A"
    model_disp = best_res.model_name if best_res else "N/A"

    html = f"""<!doctype html>
<html lang="es">
<head>
<meta charset="utf-8"/>
<title>Informe Alzheimer — tun12</title>
{style}
</head>
<body>
<h1>Informe Alzheimer (tun12) — pseudobulk + celltype + calibración + CV por donante + DE GLM</h1>

<div class="box">
<h2>Resumen ejecutivo</h2>
<ul>
<li><b>Entrada</b>: <code>{meta_summary.get("in_h5ad","")}</code></li>
<li><b>Label</b>: <code>{meta_summary.get("label_col","")}</code> | <b>Donor</b>: <code>{meta_summary.get("donor_col","")}</code> | <b>Celltype</b>: <code>{meta_summary.get("celltype_col","")}</code></li>
<li><b>Tokens positivos</b>: {", ".join(meta_summary.get("pos_set", []))}</li>
<li><b>Tokens negativos</b>: {", ".join(meta_summary.get("neg_set", []))}</li>
<li><b>Confusores usados</b>: {", ".join(meta_summary.get("confounds", [])) if meta_summary.get("confounds") else "Ninguno detectado"}</li>
<li><b>Pseudobulk</b>: CPM+log1p = Sí</li>
<li><b>CV fuerte</b>: {meta_summary.get("cv_desc","")}</li>
<li><b>Calibración</b>: {meta_summary.get("calib_method","")}</li>
</ul>
<p class="small">
<b>Rigor científico:</b> Un AUC ~0.58–0.65 es un clasificador modesto. Lo valioso es convertirlo en:
(i) firma biológica (genes/rutas), (ii) validación experimental, (iii) intervención priorizada.
</p>
</div>

<h2>1) Diagnóstico de etiquetas (label)</h2>
<p>Top valores observados en <code>{meta_summary.get("label_col","")}</code>:</p>
{df_to_html(diag_label, 30)}

<h2>2) Diagnóstico por celltype (donantes por clase)</h2>
<p>Donantes Control(0) y AD(1) dentro de cada celltype (se calcula desde pseudobulk):</p>
{df_to_html(diag_ct, 80)}

<h2>3) AUC por celltype (validación fuerte por donante)</h2>
<p>Se reporta media e IC95% del AUC y Brier (calidad de probabilidades) para el modelo calibrado.</p>
{df_to_html(auc_table, 80)}

<div class="box">
<h2>4) Mejor candidato</h2>
<ul>
<li><b>Mejor celltype</b>: {best_ct_disp}</li>
<li><b>Modelo</b>: {model_disp}</li>
<li><b>AUC medio</b>: {auc_disp} | <b>IC95%</b>: {ci_disp}</li>
<li><b>Brier (↓ mejor)</b>: {brier_disp}</li>
</ul>
</div>

<h2>5) Top genes del modelo (mejor celltype)</h2>
{df_to_html(top_model, 60)}

<h2>6) DE por GLM (Poisson) — pseudobulk del mejor celltype</h2>
<p>Modelo: <code>count ~ AD + confusores + offset(log(library_size))</code> y FDR (BH).</p>
{df_to_html(top_de, 60)}

<h2>7) Evidencia convergente (modelo ∩ DE)</h2>
<p>Targets priorizados por convergencia (aparece en top del modelo y también en DE significativo).</p>
{df_to_html(converg, 80)}

<h2>8) Simulación in silico (escenarios)</h2>
<p>Acciones orientativas para diseñar intervención (hipótesis): inhibir genes pro-AD / activar genes pro-Control.</p>
{df_to_html(interventions, 80)}

<div class="box">
<h2>9) Lista para experimentación (guía práctica)</h2>
<ol>
<li><b>Verificar etiqueta</b>: si falta la clase 0 o 1, ajusta <code>AD_C2S_NEG_SET</code>/<code>AD_C2S_POS_SET</code> o prueba otra columna (<code>AD_C2S_LABEL_COL</code>).</li>
<li><b>Validación cruzada fuerte</b>: ya incluida. Reporta media + IC95%. Evita leakage (splits por donante).</li>
<li><b>Convergencia</b>: prioriza genes que aparecen como relevantes tanto en modelo como en DE (sección 7).</li>
<li><b>Validación externa</b>: replica en otro dataset snRNA. Solo lo reproducible es “accionable”.</li>
<li><b>Experimentos sugeridos</b>:
  <ul>
    <li>iPSC-astrocytes/microglia: CRISPRi/a de targets convergentes.</li>
    <li>Organoides/co-cultivos: medir rescate fenotípico.</li>
    <li>Proteómica / inmuno: validar rutas (inflamación / sinapsis / estrés ER / mielina).</li>
  </ul>
</li>
<li><b>Reposicionamiento</b>: cruzar targets/rutas con compuestos (DrugBank/ChEMBL) y priorizar moduladores conocidos.</li>
</ol>
</div>

<h2>Notas y avisos</h2>
<ul>
{''.join([f"<li>{n}</li>" for n in notes])}
</ul>

<p class="small">Generado por tun12.py | {datetime.now().strftime("%Y-%m-%d %H:%M:%S")}</p>
</body>
</html>
"""
    with open(out_html, "w", encoding="utf-8") as f:
        f.write(html)

# ---------- MAIN ----------
def main():
    ensure_dir(OUTDIR)
    ensure_dir(os.path.join(OUTDIR, "csv"))

    info(f"[carga] Cargando: {IN_H5AD}")
    if not os.path.exists(IN_H5AD):
        die(f"No existe el archivo: {IN_H5AD}")

    adata = sc.read_h5ad(IN_H5AD)

    # Verificación columnas
    for col in (LABEL_COL, DONOR_COL, CELLTYPE_COL):
        if col not in adata.obs.columns:
            die(f"Falta columna en adata.obs: {col}. Columnas disponibles: {list(adata.obs.columns)[:30]} ...")

    conf_cols = detect_confounds(adata.obs)
    info(f"[meta] label: {LABEL_COL} | donor: {DONOR_COL} | celltype: {CELLTYPE_COL}")
    info(f"[meta] confusores detectados: {conf_cols if conf_cols else 'ninguno'}")

    # Etiquetas por célula
    y_cell, mapping, diag_label = map_label_to_binary(adata.obs[LABEL_COL])
    valid_cells = (y_cell >= 0)
    info(f"[label] Etiquetas válidas: {valid_cells.sum()}/{len(y_cell)} | mapping={mapping}")

    # Guarda diagnóstico label
    diag_label_csv = os.path.join(OUTDIR, "csv", "diagnostico_top_valores_label.csv")
    diag_label.to_csv(diag_label_csv, index=False, encoding="utf-8")
    info(f"[diag] {diag_label_csv}")

    # Si monoclase a nivel célula -> abortar con pistas
    if len(np.unique(y_cell[valid_cells])) < 2:
        die("Dataset monoclase tras el mapeo de tokens. Ajusta AD_C2S_NEG_SET/AD_C2S_POS_SET o usa otra columna label (AD_C2S_LABEL_COL).")

    # Pseudobulk donor×celltype
    info(f"[pseudobulk] Agregando por donante×celltype ...")
    meta, X_counts, genes = build_pseudobulk(adata, y_cell, DONOR_COL, CELLTYPE_COL, conf_cols)

    # Normalización CPM+log1p
    X = cpm_log1p(X_counts, meta["libsize"].values)

    # Diagnóstico donantes por clase por celltype (CORRECTO, desde pseudobulk)
    diag_ct = meta.groupby("celltype")["y"].value_counts().unstack(fill_value=0).reset_index()
    if 0 not in diag_ct.columns:
        diag_ct[0] = 0
    if 1 not in diag_ct.columns:
        diag_ct[1] = 0
    diag_ct = diag_ct.rename(columns={0: "donors_class0", 1: "donors_class1"})
    diag_ct["donors_total"] = diag_ct["donors_class0"] + diag_ct["donors_class1"]
    diag_ct = diag_ct.sort_values(["donors_total", "donors_class1"], ascending=False)

    diag_ct_csv = os.path.join(OUTDIR, "csv", "diagnostico_donantes_por_celltype.csv")
    diag_ct.to_csv(diag_ct_csv, index=False, encoding="utf-8")
    info(f"[diag] {diag_ct_csv}")

    # Elegibilidad real por celltype
    eligible = diag_ct[
        (diag_ct["donors_total"] >= MIN_DONORS_TOTAL) &
        (diag_ct["donors_class0"] >= MIN_DONORS_PER_CLASS) &
        (diag_ct["donors_class1"] >= MIN_DONORS_PER_CLASS)
    ]["celltype"].tolist()

    notes = []
    if not eligible:
        notes.append(f"<b>AVISO:</b> No hay celltypes elegibles con ambas clases usando MIN_DONORS_TOTAL={MIN_DONORS_TOTAL} y MIN_DONORS_PER_CLASS={MIN_DONORS_PER_CLASS}.")
        notes.append("Se hará fallback a GLOBAL por donante (sin separar por celltype).")
        info(f"[celltypes] Elegibles: 0 -> fallback GLOBAL")

        # Fallback GLOBAL por donante: agregamos pseudobulk solo por donor
        # (suma todas las celltypes)
        meta_g = meta.copy()
        # agrupación por donor
        df = pd.DataFrame({"donor": meta_g["donor"].values, "y": meta_g["y"].values, "libsize": meta_g["libsize"].values})
        # sum X por donor
        donors = meta_g["donor"].astype(str).values
        uniq_d, inv = np.unique(donors, return_inverse=True)
        G = sparse.csr_matrix((np.ones(len(inv)), (inv, np.arange(len(inv)))), shape=(len(uniq_d), len(inv)))
        Xg_counts = G @ X_counts
        lib = np.asarray(Xg_counts.sum(axis=1)).ravel()
        Xg = cpm_log1p(Xg_counts, lib)
        y_g = df.groupby("donor")["y"].agg(lambda x: int(np.round(x.mean()))).reindex(uniq_d).values.astype(int)
        groups_g = uniq_d.astype(str)

        # confusores por donor (media/moda desde meta original)
        conf_used = []
        if conf_cols:
            tmp = meta_g[["donor"] + conf_cols].copy()
            agg_rows = []
            for d, sub in tmp.groupby("donor", sort=False):
                rowd = {"donor": d}
                for c in conf_cols:
                    colv = sub[c]
                    num = safe_to_numeric(colv)
                    if num.notna().sum() >= max(3, int(0.3 * len(num))):
                        rowd[c] = float(num.mean(skipna=True))
                    else:
                        vv = colv.dropna().astype(str)
                        rowd[c] = vv.mode().iloc[0] if len(vv) else ""
                agg_rows.append(rowd)
            conf_g = pd.DataFrame(agg_rows).set_index("donor").reindex(uniq_d).reset_index()

            # añadimos confusores como columnas densas pegándolas a X
            # convertimos conf a dummies y la convertimos a sparse y la hstackeamos
            cg = conf_g.copy()
            cat_cols = []
            for c in conf_cols:
                if c not in cg.columns:
                    continue
                num = safe_to_numeric(cg[c])
                if num.notna().sum() >= max(5, int(0.3*len(num))):
                    cg[c] = num.fillna(num.median())
                else:
                    cg[c] = cg[c].fillna("").astype(str)
                    cat_cols.append(c)
                conf_used.append(c)
            cg = one_hot(cg.drop(columns=["donor"]), cat_cols)
            C = sparse.csr_matrix(cg.values.astype(np.float32))
            Xg_all = sparse.hstack([Xg, C], format="csr")
            genes_all = np.concatenate([genes, np.array([f"CONF::{c}" for c in cg.columns])])
        else:
            Xg_all = Xg
            genes_all = genes

        # chequeo clases
        if len(np.unique(y_g)) < 2:
            die("Fallback GLOBAL sigue monoclase a nivel donante. Ajusta tokens o etiqueta.")

        # CV + calibración
        res, model, proba_all, aucs = fit_eval_calibrated_logreg(
            Xg_all, y_g, groups_g, CALIB_METHOD, N_SPLITS, N_REPEATS, SEED
        )

        auc_table = pd.DataFrame([{
            "celltype": "GLOBAL_DONOR",
            "auc_mean": res.auc_mean,
            "auc_ci95_low": res.auc_ci95[0],
            "auc_ci95_high": res.auc_ci95[1],
            "brier_mean": res.brier_mean,
            "n_samples": res.n_samples,
            "n_donors": res.n_donors,
            "n_class0": res.n_class0,
            "n_class1": res.n_class1,
            "model": res.model_name
        }])

        auc_csv = os.path.join(OUTDIR, "csv", "auc_por_celltype.csv")
        auc_table.to_csv(auc_csv, index=False, encoding="utf-8")
        info(f"[guardado] {auc_csv}")

        # Top genes (modelo)
        top_model = top_genes_from_logreg_calibrated(model, genes_all, TOPN_MODEL_GENES)
        top_model_csv = os.path.join(OUTDIR, "csv", "top_genes_model_GLOBAL.csv")
        top_model.to_csv(top_model_csv, index=False, encoding="utf-8")

        # DE global por donor (GLM)
        top_de = de_glm_poisson(Xg_counts, pd.DataFrame({"y": y_g, "libsize": lib}), genes, [], TOPN_DE)
        top_de_csv = os.path.join(OUTDIR, "csv", "de_glm_poisson_GLOBAL.csv")
        if not top_de.empty:
            top_de.to_csv(top_de_csv, index=False, encoding="utf-8")

        # Convergencia: intersección
        if not top_de.empty and not top_model.empty:
            de_sig = top_de[top_de["qval"] <= 0.10].copy()
            conv = top_model.merge(de_sig, left_on="gene", right_on="gene", how="inner")
            conv = conv.sort_values(["qval", "pval"], ascending=True)
        else:
            conv = pd.DataFrame()

        conv_csv = os.path.join(OUTDIR, "csv", "targets_convergentes_GLOBAL.csv")
        if not conv.empty:
            conv.to_csv(conv_csv, index=False, encoding="utf-8")

        interventions = simulate_interventions(top_model, top_de, k=25)
        inter_csv = os.path.join(OUTDIR, "csv", "intervenciones_in_silico_GLOBAL.csv")
        if not interventions.empty:
            interventions.to_csv(inter_csv, index=False, encoding="utf-8")

        # Reporte HTML
        out_html = os.path.join(OUTDIR, "informe_alzheimer_tun12.html")
        meta_summary = {
            "in_h5ad": IN_H5AD,
            "label_col": LABEL_COL,
            "donor_col": DONOR_COL,
            "celltype_col": CELLTYPE_COL,
            "pos_set": POS_SET,
            "neg_set": NEG_SET,
            "confounds": conf_cols,
            "calib_method": CALIB_METHOD,
            "cv_desc": f"Repeated Stratified (por donante) — splits={N_SPLITS} repeats={N_REPEATS}"
        }
        write_report(
            out_html=out_html,
            meta_summary=meta_summary,
            diag_label=diag_label,
            diag_ct=diag_ct,
            auc_table=auc_table,
            best_ct="GLOBAL_DONOR",
            best_res=res,
            top_model=top_model,
            top_de=top_de,
            converg=conv,
            interventions=interventions,
            notes=notes
        )
        info(f"\n✅ Completado (fallback GLOBAL). Abre:\n   {out_html}\n")
        return

    info(f"[celltypes] Elegibles: {len(eligible)} -> {eligible[:12]}{'...' if len(eligible)>12 else ''}")

    # Entrenar por celltype
    auc_rows = []
    best_ct = None
    best_res = None
    best_model = None
    best_meta_ct = None
    best_X_ct = None
    best_genes_ct = None

    for ct in tqdm(eligible, desc="[train] Modelos por celltype", unit="ct"):
        idx = (meta["celltype"].astype(str).values == str(ct))
        meta_ct = meta.loc[idx].reset_index(drop=True)
        X_ct = X[idx]  # CPM+log1p
        y_ct = meta_ct["y"].values.astype(int)
        groups_ct = meta_ct["donor"].astype(str).values

        # confusores como covariables
        conf_used = [c for c in conf_cols if c in meta_ct.columns]
        if conf_used:
            conf_df = meta_ct[conf_used].copy()
            cat_cols = []
            for c in conf_used:
                num = safe_to_numeric(conf_df[c])
                if num.notna().sum() >= max(5, int(0.3*len(num))):
                    conf_df[c] = num.fillna(num.median())
                else:
                    conf_df[c] = conf_df[c].fillna("").astype(str)
                    cat_cols.append(c)
            conf_df = one_hot(conf_df, cat_cols)
            C = sparse.csr_matrix(conf_df.values.astype(np.float32))
            X_all = sparse.hstack([X_ct, C], format="csr")
            genes_all = np.concatenate([genes, np.array([f"CONF::{c}" for c in conf_df.columns])])
        else:
            X_all = X_ct
            genes_all = genes

        if len(np.unique(y_ct)) < 2:
            # no entrenable
            auc_rows.append({
                "celltype": ct, "auc_mean": None, "auc_ci95_low": None, "auc_ci95_high": None,
                "brier_mean": None, "n_samples": int(X_ct.shape[0]),
                "n_donors": int(len(np.unique(groups_ct))), "n_class0": int((y_ct==0).sum()),
                "n_class1": int((y_ct==1).sum()), "model": "N/A (monoclase)"
            })
            continue

        res, model, proba_all, aucs = fit_eval_calibrated_logreg(
            X_all, y_ct, groups_ct, CALIB_METHOD, N_SPLITS, N_REPEATS, SEED
        )

        auc_rows.append({
            "celltype": ct,
            "auc_mean": res.auc_mean, "auc_ci95_low": res.auc_ci95[0], "auc_ci95_high": res.auc_ci95[1],
            "brier_mean": res.brier_mean,
            "n_samples": res.n_samples, "n_donors": res.n_donors,
            "n_class0": res.n_class0, "n_class1": res.n_class1,
            "model": res.model_name
        })

        if res.auc_mean is not None and (best_res is None or res.auc_mean > best_res.auc_mean):
            best_ct = ct
            best_res = res
            best_model = model
            best_meta_ct = meta_ct
            best_X_ct = X_all
            best_genes_ct = genes_all

    auc_table = pd.DataFrame(auc_rows).sort_values("auc_mean", ascending=False, na_position="last")
    auc_csv = os.path.join(OUTDIR, "csv", "auc_por_celltype.csv")
    auc_table.to_csv(auc_csv, index=False, encoding="utf-8")
    info(f"[guardado] {auc_csv}")

    if best_ct is None or best_model is None:
        die("No se pudo entrenar ningún celltype (todo monoclase o insuficiente). Revisa el diagnóstico de etiquetas/celltypes.")

    info(f"[best] Mejor celltype: {best_ct} (AUC={best_res.auc_mean:.4f} | IC95%=[{best_res.auc_ci95[0]:.4f},{best_res.auc_ci95[1]:.4f}])")

    # Top genes modelo
    top_model = top_genes_from_logreg_calibrated(best_model, best_genes_ct, TOPN_MODEL_GENES)
    top_model_csv = os.path.join(OUTDIR, "csv", f"top_genes_model_{best_ct}.csv")
    top_model.to_csv(top_model_csv, index=False, encoding="utf-8")
    info(f"[guardado] {top_model_csv}")

    # DE GLM Poisson (solo genes reales, sin confounds) usando counts del mejor ct (no CPM)
    # reconstruimos counts del ct desde X_counts original
    idx_ct = (meta["celltype"].astype(str).values == str(best_ct))
    meta_ct_counts = meta.loc[idx_ct].reset_index(drop=True)
    X_ct_counts = X_counts[idx_ct]

    top_de = de_glm_poisson(X_ct_counts, meta_ct_counts, genes, [c for c in conf_cols if c in meta_ct_counts.columns], TOPN_DE)
    top_de_csv = os.path.join(OUTDIR, "csv", f"de_glm_poisson_{best_ct}.csv")
    if not top_de.empty:
        top_de.to_csv(top_de_csv, index=False, encoding="utf-8")
        info(f"[guardado] {top_de_csv}")
    else:
        notes.append("DE GLM no pudo ejecutarse (monoclase o problema de ajuste).")

    # Evidencia convergente
    if not top_de.empty and not top_model.empty:
        de_sig = top_de[top_de["qval"] <= 0.10].copy()
        converg = top_model.merge(de_sig, on="gene", how="inner")
        converg = converg.sort_values(["qval", "pval"], ascending=True)
    else:
        converg = pd.DataFrame()

    conv_csv = os.path.join(OUTDIR, "csv", f"targets_convergentes_{best_ct}.csv")
    if not converg.empty:
        converg.to_csv(conv_csv, index=False, encoding="utf-8")
        info(f"[guardado] {conv_csv}")
    else:
        notes.append("No hubo intersección significativa entre top genes del modelo y DE (con q<=0.10).")

    # Simulación in silico
    interventions = simulate_interventions(top_model, top_de, k=25)
    inter_csv = os.path.join(OUTDIR, "csv", f"intervenciones_in_silico_{best_ct}.csv")
    if not interventions.empty:
        interventions.to_csv(inter_csv, index=False, encoding="utf-8")
        info(f"[guardado] {inter_csv}")

    # Reporte HTML
    out_html = os.path.join(OUTDIR, "informe_alzheimer_tun12.html")
    meta_summary = {
        "in_h5ad": IN_H5AD,
        "label_col": LABEL_COL,
        "donor_col": DONOR_COL,
        "celltype_col": CELLTYPE_COL,
        "pos_set": POS_SET,
        "neg_set": NEG_SET,
        "confounds": conf_cols,
        "calib_method": CALIB_METHOD,
        "cv_desc": f"Repeated Stratified (por donante) — splits={N_SPLITS} repeats={N_REPEATS}"
    }

    write_report(
        out_html=out_html,
        meta_summary=meta_summary,
        diag_label=diag_label,
        diag_ct=diag_ct,
        auc_table=auc_table,
        best_ct=str(best_ct),
        best_res=best_res,
        top_model=top_model,
        top_de=top_de,
        converg=converg,
        interventions=interventions,
        notes=notes
    )

    info(f"\n✅ Pipeline completado. Abre el informe:\n   {out_html}\n")
    info(f"📁 CSVs en:\n   {os.path.join(OUTDIR, 'csv')}\n")

if __name__ == "__main__":
    main()
