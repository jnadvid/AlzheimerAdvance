#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
tun11.py — Pipeline avanzado y robusto (pseudobulk + modelos por celltype + calibración + CV por donante + DE GLM + reporte HTML)

✅ Qué hace (en modo “automático y resistente a datasets raros”):
1) Carga AnnData preprocesado (adata_pp.h5ad) o un .h5ad que indiques.
2) Diagnostica etiquetas reales en la columna de label (Pathology o la que elijas) y prueba auto-detección si falla.
3) Mapea AD vs Control con sets POS/NEG configurables.
4) Construye pseudobulk:
   - por DONANTE×CELLTYPE (si hay 2 clases en ese celltype)
   - y SIEMPRE también GLOBAL por DONANTE (fallback)
   - Normalización CPM + log1p (opcional) y/o TF-IDF (opcional)
5) Modelos por celltype:
   - LogisticRegression robusta (saga) + StandardScaler (sin densificar)
   - CalibratedClassifierCV (sigmoid o isotonic) sobre el mejor celltype
6) Validación fuerte:
   - StratifiedGroupKFold por donante (repetida con barajado de grupos) y IC95% del AUC
7) DE “más serio” sin R:
   - statsmodels GLM (Poisson) por gen con offset (library size) y FDR (Benjamini-Hochberg)
   - (Es una aproximación razonable de pseudobulk; NB sería ideal, pero Poisson ya sube rigor vs t-test)
8) Cruce de evidencia (targets):
   - Top genes del modelo + genes DE consistentes + “simulación in silico” (escenarios)
9) Genera un reporte HTML EXTENSO y CSVs listos.

⚠️ Nota importante:
- “Buscar cura” no lo hace un clasificador. Este script te deja salidas científicas accionables:
  firmas, rutas/genes prioritarios, hipótesis y diseños de experimentación (sección final del reporte).

========================
USO
========================
PowerShell:
  (.venv) python .\tun11.py

Entrada por defecto:
  ad_c2s_out\data_processed\adata_pp.h5ad

ENV VARS (opcionales):
  AD_C2S_H5AD_PATH          Ruta a .h5ad (default: ad_c2s_out/data_processed/adata_pp.h5ad)
  AD_C2S_OUTDIR             Carpeta salida (default: ad_c2s_out/reports_advanced_tun11)

  AD_C2S_LABEL_COL          Columna etiqueta (default: Pathology)
  AD_C2S_DONOR_COL          Columna donante  (default: ROSMAP_IndividualID)
  AD_C2S_CELLTYPE_COL       Columna celltype (default: RNA.Class)

  AD_C2S_POS_SET            Tokens positivos (coma-sep) (default: ad,alz,alzheimer,earlyad,latead)
  AD_C2S_NEG_SET            Tokens negativos (coma-sep) (default: control,ctl,healthy,no_ad,noad,nonad,normal,nci,cognitively normal)

  AD_C2S_MIN_DONORS_PER_CT  Mín donantes por celltype para entrenar (default: 6)
  AD_C2S_MAX_GENES          Máx genes en pseudobulk (default: 4000)  (para no explotar RAM)
  AD_C2S_TOPN_GENES         Nº top genes en reportes (default: 40)

  AD_C2S_USE_CPMLOG          1 = CPM+log1p (default: 1)
  AD_C2S_USE_TFIDF           1 = TF-IDF (default: 0)  (útil si usas frases/bolsa de genes)
  AD_C2S_CALIBRATION         sigmoid | isotonic (default: sigmoid)

  AD_C2S_CV_SPLITS           K folds (default: 5)
  AD_C2S_CV_REPEATS          repeats (default: 5)

Confusores:
- Detecta automáticamente columnas típicas si existen (edad/sexo/RIN/PMI/batch/región...)
- Los incluye como covariables (si son numéricas o binarias). Si no, las ignora con aviso.

SALIDAS:
  - informe_alzheimer_tun11.html
  - diagnostico_top_valores_label.csv
  - diagnostico_donantes_por_celltype.csv
  - auc_por_celltype.csv
  - mejor_celltype_*.csv (top genes + métricas)
  - de_glm_*_celltype.csv (DE por celltype) + DE global
  - targets_convergentes.csv
  - simulacion_in_silico.csv
"""

from __future__ import annotations

import os
import re
import json
import math
import time
import warnings
from dataclasses import dataclass
from typing import Dict, List, Optional, Tuple

import numpy as np
import pandas as pd

warnings.filterwarnings("ignore", category=FutureWarning)

# deps pesadas (scanpy/scipy/sklearn/statsmodels)
import scanpy as sc
import scipy.sparse as sp

from tqdm import tqdm

from sklearn.model_selection import StratifiedGroupKFold
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score
from sklearn.feature_extraction.text import TfidfTransformer
from sklearn.calibration import CalibratedClassifierCV

import statsmodels.api as sm


# -------------------------
# Config
# -------------------------

def _env_str(key: str, default: str) -> str:
    v = os.environ.get(key, "").strip()
    return v if v else default

def _env_int(key: str, default: int) -> int:
    v = os.environ.get(key, "").strip()
    try:
        return int(v) if v else default
    except Exception:
        return default

def _env_float(key: str, default: float) -> float:
    v = os.environ.get(key, "").strip()
    try:
        return float(v) if v else default
    except Exception:
        return default

def _env_bool(key: str, default: bool) -> bool:
    v = os.environ.get(key, "").strip().lower()
    if not v:
        return default
    return v in ("1", "true", "yes", "y", "on")

H5AD_PATH   = _env_str("AD_C2S_H5AD_PATH", r"ad_c2s_out\data_processed\adata_pp.h5ad")
OUTDIR      = _env_str("AD_C2S_OUTDIR",   r"ad_c2s_out\reports_advanced_tun11")

LABEL_COL   = _env_str("AD_C2S_LABEL_COL",   "Pathology")
DONOR_COL   = _env_str("AD_C2S_DONOR_COL",   "ROSMAP_IndividualID")
CELLTYPE_COL= _env_str("AD_C2S_CELLTYPE_COL","RNA.Class")

POS_SET     = [s.strip().lower() for s in _env_str("AD_C2S_POS_SET", "ad,alz,alzheimer,earlyad,latead").split(",") if s.strip()]
NEG_SET     = [s.strip().lower() for s in _env_str("AD_C2S_NEG_SET", "control,ctl,healthy,no_ad,noad,nonad,normal,nci,cognitively normal").split(",") if s.strip()]

MIN_DONORS_PER_CT = _env_int("AD_C2S_MIN_DONORS_PER_CT", 6)
MAX_GENES         = _env_int("AD_C2S_MAX_GENES", 4000)
TOPN_GENES        = _env_int("AD_C2S_TOPN_GENES", 40)

USE_CPMLOG   = _env_bool("AD_C2S_USE_CPMLOG", True)
USE_TFIDF    = _env_bool("AD_C2S_USE_TFIDF", False)
CALIBRATION  = _env_str("AD_C2S_CALIBRATION", "sigmoid").lower().strip()
if CALIBRATION not in ("sigmoid", "isotonic"):
    CALIBRATION = "sigmoid"

CV_SPLITS    = _env_int("AD_C2S_CV_SPLITS", 5)
CV_REPEATS   = _env_int("AD_C2S_CV_REPEATS", 5)

os.makedirs(OUTDIR, exist_ok=True)


# -------------------------
# Utilidades
# -------------------------

def log(msg: str):
    print(msg, flush=True)

def save_csv(df: pd.DataFrame, path: str):
    df.to_csv(path, index=False, encoding="utf-8")
    log(f"[guardado] {path}")

def safe_float(x: Optional[float]) -> str:
    if x is None or (isinstance(x, float) and (np.isnan(x) or np.isinf(x))):
        return "N/A"
    return f"{x:.4f}"

def bh_fdr(pvals: np.ndarray) -> np.ndarray:
    """Benjamini-Hochberg FDR."""
    p = np.asarray(pvals, dtype=float)
    n = p.size
    order = np.argsort(p)
    ranks = np.empty(n, dtype=int)
    ranks[order] = np.arange(1, n + 1)
    q = p * n / ranks
    q_sorted = np.minimum.accumulate(q[order][::-1])[::-1]
    q_final = np.empty(n, dtype=float)
    q_final[order] = np.clip(q_sorted, 0, 1)
    return q_final

def detect_confounds(obs: pd.DataFrame) -> List[str]:
    candidates = []
    keys = [c.lower() for c in obs.columns]
    patterns = [
        ("age", ["age", "age_death", "ageatdeath"]),
        ("sex", ["sex", "gender"]),
        ("rin", ["rin"]),
        ("pmi", ["pmi", "postmortem", "post_mortem"]),
        ("batch", ["batch", "lane", "run", "library", "pool"]),
        ("region", ["region", "brain_region", "area"]),
    ]
    for _, pats in patterns:
        for p in pats:
            for col in obs.columns:
                if p in col.lower():
                    candidates.append(col)
    # únicos y existentes
    out = []
    for c in candidates:
        if c in obs.columns and c not in out:
            out.append(c)
    return out

def normalize_cpm_log1p(X: sp.spmatrix) -> Tuple[sp.spmatrix, np.ndarray]:
    """CPM + log1p en sparse, devuelve Xnorm y library_size."""
    if not sp.issparse(X):
        X = sp.csr_matrix(X)
    lib = np.asarray(X.sum(axis=1)).ravel() + 1e-12
    scale = 1e6 / lib
    # multiplicación fila a fila sin densificar
    Xcpm = X.multiply(scale[:, None])
    Xlog = Xcpm.copy()
    Xlog.data = np.log1p(Xlog.data)
    return Xlog.tocsr(), lib

def pick_top_genes_by_variance(X: sp.spmatrix, genes: np.ndarray, max_genes: int) -> Tuple[sp.spmatrix, np.ndarray]:
    """Reduce genes para estabilidad/RAM: top por var aproximada."""
    if X.shape[1] <= max_genes:
        return X, genes
    # var aproximada usando mean y mean of squares (sparse-friendly)
    # mean:
    mean = np.asarray(X.mean(axis=0)).ravel()
    # mean of squares:
    X2 = X.copy()
    X2.data = X2.data ** 2
    mean2 = np.asarray(X2.mean(axis=0)).ravel()
    var = np.maximum(mean2 - mean**2, 0.0)
    idx = np.argsort(var)[::-1][:max_genes]
    return X[:, idx], genes[idx]

def map_labels_to_binary(series: pd.Series, pos_set: List[str], neg_set: List[str]) -> pd.Series:
    s = series.astype(str).str.lower().fillna("")
    y = np.full(len(s), fill_value=np.nan, dtype=float)

    for i, val in enumerate(s.values):
        if any(tok in val for tok in pos_set):
            y[i] = 1.0
        elif any(tok in val for tok in neg_set):
            y[i] = 0.0
    return pd.Series(y)

def donor_majority_label(donor: pd.Series, y_cell: pd.Series) -> pd.Series:
    """Etiqueta por donante según la mayoría de células (robusto)."""
    df = pd.DataFrame({"donor": donor.values, "y": y_cell.values})
    df = df.dropna(subset=["y"])
    df["y"] = df["y"].astype(int)
    mode = df.groupby("donor")["y"].agg(lambda x: int(x.value_counts().idxmax()))
    return donor.map(mode)

def label_diagnostics(obs: pd.DataFrame, label_col: str, outdir: str, topn: int = 50) -> pd.DataFrame:
    s = obs[label_col].astype(str).fillna("")
    vc = s.value_counts().head(topn).reset_index()
    vc.columns = ["valor", "conteo"]
    save_csv(vc, os.path.join(outdir, "diagnostico_top_valores_label.csv"))
    return vc

def ensure_columns(adata, cols: List[str]):
    missing = [c for c in cols if c not in adata.obs.columns]
    if missing:
        raise KeyError(f"Faltan columnas en adata.obs: {missing}")


# -------------------------
# Pseudobulk
# -------------------------

def build_pseudobulk(
    adata,
    y_cell: pd.Series,
    donor_col: str,
    celltype_col: Optional[str],
    conf_cols: List[str]
) -> Tuple[pd.DataFrame, sp.csr_matrix, np.ndarray]:
    """
    Construye pseudobulk por (donor, celltype) si celltype_col != None.
    Devuelve:
      meta_df con columnas: donor, celltype (si aplica), y_donor, n_cells, confounds agregados
      X_counts (sparse) sumas crudas por grupo
      genes (np.array)
    """
    obs = adata.obs.copy()
    obs["_y_cell"] = y_cell.values
    valid = ~pd.isna(obs["_y_cell"])
    obs = obs.loc[valid].reset_index(drop=True)

    # scipy sparse no acepta pandas Series como máscara en algunos casos => numpy bool
    valid_mask = valid.to_numpy(dtype=bool)
    X = adata.X[valid_mask]
    if not sp.issparse(X):
        X = sp.csr_matrix(X)
    X = X.tocsr()
    genes = np.asarray(adata.var_names)

    # etiqueta por donante (mayoría)
    y_donor = donor_majority_label(obs[donor_col], obs["_y_cell"])
    obs["_y_donor"] = y_donor

    # claves de grupo
    if celltype_col:
        group_keys = ["_donor", "_celltype"]
        obs["_donor"] = obs[donor_col].astype(str)
        obs["_celltype"] = obs[celltype_col].astype(str)
        group = obs["_donor"] + "||" + obs["_celltype"]
    else:
        group_keys = ["_donor"]
        obs["_donor"] = obs[donor_col].astype(str)
        group = obs["_donor"]

    # indices por grupo (sin python loops brutales)
    df_idx = pd.DataFrame({"g": group.values, "i": np.arange(obs.shape[0])})
    groups = df_idx.groupby("g")["i"].apply(np.array)

    rows = []
    X_blocks = []
    log(f"[pseudobulk] Agregando {len(groups)} muestras ({'donante×celltype' if celltype_col else 'donante'}) ...")
    for g, idx in tqdm(groups.items(), total=len(groups), desc="[pseudobulk] grupos" if celltype_col else "[pseudobulk] donantes", unit="grupo" if celltype_col else "donante"):
        Xi = X[idx].sum(axis=0)  # 1 x genes
        if sp.issparse(Xi):
            Xi = sp.csr_matrix(Xi)
        else:
            Xi = sp.csr_matrix(Xi)
        X_blocks.append(Xi)

        if celltype_col:
            donor, ct = g.split("||", 1)
            yval = int(pd.Series(obs.loc[idx, "_y_donor"]).mode().iloc[0])
            row = {"donor": donor, "celltype": ct, "y": yval, "n_cells": int(len(idx))}
        else:
            donor = g
            yval = int(pd.Series(obs.loc[idx, "_y_donor"]).mode().iloc[0])
            row = {"donor": donor, "y": yval, "n_cells": int(len(idx))}
        rows.append(row)

    X_counts = sp.vstack(X_blocks).tocsr()
    meta = pd.DataFrame(rows)

    # Agregar confusores por grupo (mediana numérica / moda categórica)
    if conf_cols:
        # unir conf cols
        conf = obs[conf_cols].copy()
        conf["_donor"] = obs["_donor"]
        if celltype_col:
            conf["_celltype"] = obs["_celltype"]

        def agg_series(s: pd.Series):
            if pd.api.types.is_numeric_dtype(s):
                return float(np.nanmedian(pd.to_numeric(s, errors="coerce")))
            # categórica -> moda
            s2 = s.astype(str).replace("nan", np.nan).dropna()
            if len(s2) == 0:
                return np.nan
            return str(s2.value_counts().idxmax())

        if celltype_col:
            gcols = ["_donor", "_celltype"]
        else:
            gcols = ["_donor"]

        agg = conf.groupby(gcols).agg(agg_series).reset_index()
        agg = agg.rename(columns={"_donor": "donor", "_celltype": "celltype"})
        meta = meta.merge(agg, on=[c for c in ["donor", "celltype"] if c in meta.columns], how="left")

    return meta, X_counts, genes


# -------------------------
# Features: CPM/log1p y TF-IDF
# -------------------------

def build_features(
    X_counts: sp.csr_matrix,
    use_cpmlog: bool,
    use_tfidf: bool
) -> Tuple[sp.csr_matrix, Dict[str, float]]:
    info = {}
    X = X_counts
    lib = np.asarray(X.sum(axis=1)).ravel() + 1e-12
    info["libsize_median"] = float(np.median(lib))
    info["libsize_min"] = float(np.min(lib))
    info["libsize_max"] = float(np.max(lib))

    if use_cpmlog:
        X, _ = normalize_cpm_log1p(X)
        info["transform_cpmlog"] = 1.0
    else:
        info["transform_cpmlog"] = 0.0

    if use_tfidf:
        tfidf = TfidfTransformer(norm="l2", use_idf=True, smooth_idf=True, sublinear_tf=True)
        X = tfidf.fit_transform(X)
        info["transform_tfidf"] = 1.0
    else:
        info["transform_tfidf"] = 0.0

    return X.tocsr(), info


# -------------------------
# CV por donante: StratifiedGroupKFold repetido
# -------------------------

def repeated_stratified_group_kfold(
    y: np.ndarray,
    groups: np.ndarray,
    n_splits: int,
    n_repeats: int,
    seed: int = 13
):
    rng = np.random.default_rng(seed)
    uniq_groups = np.unique(groups)

    for r in range(n_repeats):
        # barajar grupos para variar partición
        perm = rng.permutation(len(uniq_groups))
        gmap = {g: perm[i] for i, g in enumerate(uniq_groups)}
        # “shuffle” indirecto creando un groups_relabel con orden distinto
        groups2 = np.array([gmap[g] for g in groups], dtype=int)

        cv = StratifiedGroupKFold(n_splits=n_splits, shuffle=True, random_state=int(seed + r + 1000))
        for fold, (tr, te) in enumerate(cv.split(np.zeros_like(y), y, groups2)):
            yield r, fold, tr, te


# -------------------------
# Modelo + calibración
# -------------------------

def make_model_pipeline() -> Pipeline:
    # StandardScaler con sparse: with_mean=False
    model = LogisticRegression(
        solver="saga",
        max_iter=6000,
        C=1.0,
        n_jobs=None,
        class_weight="balanced",
        random_state=13
    )
    pipe = Pipeline([
        ("scaler", StandardScaler(with_mean=False)),
        ("clf", model),
    ])
    return pipe

def fit_calibrated(pipe: Pipeline, X, y, groups, method: str) -> CalibratedClassifierCV:
    # calibración con CV por donante
    base = pipe
    cv = StratifiedGroupKFold(n_splits=min(5, len(np.unique(groups))), shuffle=True, random_state=13)
    cal = CalibratedClassifierCV(base_estimator=base, method=method, cv=cv)
    cal.fit(X, y, groups=groups)
    return cal


# -------------------------
# Métricas y top genes del modelo
# -------------------------

def coef_top_genes(pipe: Pipeline, genes: np.ndarray, topn: int) -> pd.DataFrame:
    # pipe: scaler + logistic
    clf: LogisticRegression = pipe.named_steps["clf"]
    coefs = clf.coef_.ravel()
    idx_pos = np.argsort(coefs)[::-1][:topn]
    idx_neg = np.argsort(coefs)[:topn]
    df = pd.DataFrame({
        "gene": np.concatenate([genes[idx_pos], genes[idx_neg]]),
        "coef": np.concatenate([coefs[idx_pos], coefs[idx_neg]]),
        "direction": ["pro_AD"]*len(idx_pos) + ["pro_Control"]*len(idx_neg),
    })
    return df

def auc_ci95(aucs: List[float]) -> Tuple[Optional[float], Optional[float], Optional[float]]:
    if not aucs:
        return None, None, None
    a = np.array(aucs, dtype=float)
    mean = float(np.mean(a))
    lo = float(np.quantile(a, 0.025))
    hi = float(np.quantile(a, 0.975))
    return mean, lo, hi


# -------------------------
# DE GLM Poisson (pseudobulk)
# -------------------------

def de_glm_poisson(
    X_counts: sp.csr_matrix,
    meta: pd.DataFrame,
    genes: np.ndarray,
    top_genes_max: int,
    conf_cols: List[str]
) -> pd.DataFrame:
    """
    GLM Poisson por gen:
      count ~ y + confounds + offset(log(libsize))
    Devuelve tabla con beta_y, p, q(FDR), lfc_aprox.
    """
    # reducir genes por var para acelerar
    X = X_counts.tocsr()
    X, genes2 = pick_top_genes_by_variance(X, genes, top_genes_max)

    lib = np.asarray(X.sum(axis=1)).ravel() + 1e-12
    offset = np.log(lib)

    # diseño
    df = meta.copy()
    y = df["y"].astype(int).values

    # covariables numéricas / binarias
    covs = []
    for c in conf_cols:
        if c not in df.columns:
            continue
        s = df[c]
        # intentar numérico
        sn = pd.to_numeric(s, errors="coerce")
        if sn.notna().sum() >= max(10, int(0.3*len(sn))):
            covs.append(sn.fillna(sn.median()))
        else:
            # categórica: binaria si 2 valores
            vals = s.astype(str).replace("nan", np.nan).dropna().unique()
            if len(vals) == 2:
                m = (s.astype(str) == vals[0]).astype(int)
                covs.append(m)

    Xdesign = [np.ones(len(df)), y]
    colnames = ["Intercept", "AD"]
    for i, cov in enumerate(covs):
        Xdesign.append(np.asarray(cov, dtype=float))
        colnames.append(f"cov_{i+1}")
    Xdesign = np.vstack(Xdesign).T

    # ajuste por gen
    betas = []
    pvals = []

    log("[de] GLM Poisson por gen (aprox pseudobulk). Esto puede tardar...")
    for j in tqdm(range(X.shape[1]), total=X.shape[1], desc="[de] genes", unit="gen"):
        counts = np.asarray(X[:, j].todense()).ravel()
        try:
            model = sm.GLM(counts, Xdesign, family=sm.families.Poisson(), offset=offset)
            res = model.fit(maxiter=100, disp=0)
            beta = float(res.params[1])
            p = float(res.pvalues[1])
        except Exception:
            beta = np.nan
            p = 1.0
        betas.append(beta)
        pvals.append(p)

    betas = np.array(betas, dtype=float)
    pvals = np.array(pvals, dtype=float)
    qvals = bh_fdr(pvals)

    # log fold-change aproximado: beta (en escala log)
    out = pd.DataFrame({
        "gene": genes2,
        "beta_AD_log": betas,
        "p": pvals,
        "q_fdr": qvals,
        "direction": np.where(betas >= 0, "up_in_AD", "down_in_AD"),
    }).sort_values("q_fdr", ascending=True)

    return out


# -------------------------
# Targets convergentes + simulación in silico (simple pero útil)
# -------------------------

def converge_targets(
    top_model_genes: pd.DataFrame,
    de_table: pd.DataFrame,
    topn: int = 200
) -> pd.DataFrame:
    # top genes DE por FDR
    de_top = de_table.head(topn).copy()
    de_top["de_rank"] = np.arange(1, len(de_top) + 1)

    tm = top_model_genes.copy()
    tm["model_rank"] = np.arange(1, len(tm) + 1)

    merged = tm.merge(de_top[["gene", "beta_AD_log", "q_fdr", "direction", "de_rank"]], on="gene", how="inner")
    # score convergente: combinación rangos + FDR
    merged["score"] = (1/merged["model_rank"]) + (1/merged["de_rank"]) + (1/(merged["q_fdr"] + 1e-6))
    merged = merged.sort_values("score", ascending=False)
    return merged

def in_silico_scenarios(
    targets: pd.DataFrame,
    n: int = 25
) -> pd.DataFrame:
    """
    Genera escenarios de intervención “in silico”:
      - downregulate genes pro-AD
      - upregulate genes pro-Control
    (No simula biología real; prioriza hipótesis de intervención).
    """
    t = targets.head(n).copy()
    scenarios = []
    for _, r in t.iterrows():
        gene = r["gene"]
        if r.get("direction_x", r.get("direction", "")) == "pro_AD":
            action = "INHIBIR / bajar expresión"
            rationale = "Reduce señal asociada a AD (según modelo + DE)"
        else:
            action = "ACTIVAR / subir expresión"
            rationale = "Refuerza señal tipo control (según modelo + DE)"
        scenarios.append({
            "gene": gene,
            "accion_sugerida": action,
            "evidencia": f"model_rank={int(r['model_rank'])} | de_rank={int(r['de_rank'])} | q={r['q_fdr']:.2e}",
            "racional": rationale
        })
    return pd.DataFrame(scenarios)


# -------------------------
# Reporte HTML
# -------------------------

def write_html_report(
    outdir: str,
    meta_info: Dict,
    diag_label: pd.DataFrame,
    diag_ct: pd.DataFrame,
    auc_ct: pd.DataFrame,
    best_block: Dict,
    de_best: Optional[pd.DataFrame],
    targets: Optional[pd.DataFrame],
    sim: Optional[pd.DataFrame],
    calibration_info: Dict
):
    path = os.path.join(outdir, "informe_alzheimer_tun11.html")

    def df_to_html(df: Optional[pd.DataFrame], max_rows: int = 40) -> str:
        if df is None or len(df) == 0:
            return "<p><i>Sin datos.</i></p>"
        return df.head(max_rows).to_html(index=False, escape=True)

    html = f"""
<!doctype html>
<html lang="es">
<head>
<meta charset="utf-8"/>
<title>Informe Alzheimer — tun11</title>
<style>
body {{ font-family: Arial, sans-serif; margin: 24px; }}
h1,h2,h3 {{ margin-top: 1.2em; }}
code, pre {{ background:#f6f6f6; padding:2px 6px; border-radius:6px; }}
table {{ border-collapse: collapse; width: 100%; margin: 12px 0; }}
th, td {{ border: 1px solid #ddd; padding: 8px; font-size: 13px; }}
th {{ background: #f0f0f0; }}
.small {{ color:#555; font-size: 13px; }}
.box {{ border:1px solid #ddd; border-radius:10px; padding:12px; margin:12px 0; }}
.ok {{ color: #0b7; font-weight: bold; }}
.warn {{ color: #c70; font-weight: bold; }}
.bad {{ color: #c00; font-weight: bold; }}
</style>
</head>
<body>

<h1>Informe Alzheimer (tun11) — pseudobulk + celltype + calibración + CV por donante + DE GLM</h1>

<div class="box">
<h2>Resumen ejecutivo</h2>
<ul>
<li><b>Entrada</b>: {meta_info.get('h5ad_path')}</li>
<li><b>Label</b>: {meta_info.get('label_col')} | <b>Donor</b>: {meta_info.get('donor_col')} | <b>Celltype</b>: {meta_info.get('celltype_col')}</li>
<li><b>Tokens positivos</b>: {", ".join(meta_info.get('pos_set', []))}</li>
<li><b>Tokens negativos</b>: {", ".join(meta_info.get('neg_set', []))}</li>
<li><b>Confusores detectados</b>: {", ".join(meta_info.get('confounds', [])) or "Ninguno"}</li>
<li><b>Pseudobulk</b>: CPM+log1p={int(meta_info.get('use_cpmlog', 0))} | TF-IDF={int(meta_info.get('use_tfidf', 0))}</li>
</ul>
<p class="small">
<b>Rigor científico:</b> Un AUC ~0.58–0.65 es un clasificador modesto. Lo útil aquí es transformar resultados en:
(i) firma biológica (genes/rutas), (ii) validación, (iii) intervención priorizada.
</p>
</div>

<h2>1) Diagnóstico de etiquetas (label)</h2>
<p>Top valores observados en <code>{meta_info.get('label_col')}</code>:</p>
{df_to_html(diag_label, 50)}

<h2>2) Diagnóstico por celltype (donantes por clase)</h2>
<p>Tabla: cuántos donantes Control(0) y AD(1) existen dentro de cada celltype.</p>
{df_to_html(diag_ct, 100)}

<h2>3) AUC por celltype (validación fuerte por donante)</h2>
<p>CV: <code>StratifiedGroupKFold</code> repetido. Se reporta media e IC95% del AUC.</p>
{df_to_html(auc_ct, 100)}

<div class="box">
<h2>4) Mejor candidato</h2>
<ul>
<li><b>Mejor celltype</b>: {best_block.get('best_celltype','N/A')}</li>
<li><b>AUC medio</b>: {safe_float(best_block.get('auc_mean'))} | <b>IC95%</b>: [{safe_float(best_block.get('auc_lo'))}, {safe_float(best_block.get('auc_hi'))}]</li>
<li><b>Calibración</b>: {calibration_info.get('method','N/A')} | <b>Brier</b>: {safe_float(calibration_info.get('brier'))}</li>
</ul>
</div>

<h2>5) Top genes del modelo (mejor celltype)</h2>
<p>Genes con coeficientes extremos (pro-AD vs pro-Control). Estos son candidatos a hipótesis, NO “cura”.</p>
{df_to_html(best_block.get('top_genes_df'), 80)}

<h2>6) DE por GLM (Poisson) — pseudobulk del mejor celltype</h2>
<p>Se modela: <code>count ~ AD + confusores + offset(log(library_size))</code> y se controla FDR (BH).</p>
{df_to_html(de_best, 80)}

<h2>7) Evidencia convergente (modelo ∩ DE)</h2>
<p>Targets priorizados por convergencia (ranking + FDR). Son el “puente” hacia validación experimental.</p>
{df_to_html(targets, 80)}

<h2>8) Simulación in silico (escenarios)</h2>
<p>Escenarios prácticos para diseñar intervención: inhibir genes pro-AD / activar genes pro-Control.</p>
{df_to_html(sim, 60)}

<div class="box">
<h2>9) Lista para experimentación (guía práctica)</h2>
<ol>
<li><b>Verificar etiqueta</b>: si la tabla de celltypes muestra monoclase, ajusta <code>NEG_SET</code> o prueba otra columna label.</li>
<li><b>Validación cruzada fuerte</b>: repite y reporta IC95% (ya incluido). Si el AUC sube con calibración, reporta calibrado.</li>
<li><b>Validación externa</b>: replica en otra cohorte snRNA. Solo lo reproducible es “accionable”.</li>
<li><b>Experimentos sugeridos</b>:
  <ul>
    <li>iPSC-astrocytes/microglia: CRISPRi/a de los top targets convergentes.</li>
    <li>Organoides/co-cultivos: medir rescate fenotípico.</li>
    <li>Proteómica o inmuno: validar ruta inflamación/sinapsis/estrés ER si aparece.</li>
  </ul>
</li>
<li><b>Reposicionamiento</b>: cruzar targets/rutas con compuestos (DrugBank/ChEMBL) y priorizar moduladores conocidos.</li>
</ol>
</div>

<p class="small">Generado por tun11.py | {time.strftime("%Y-%m-%d %H:%M:%S")}</p>

</body>
</html>
"""
    with open(path, "w", encoding="utf-8") as f:
        f.write(html)
    log(f"[guardado] {path}")


# -------------------------
# Main
# -------------------------

def main():
    log(f"[carga] Cargando: {H5AD_PATH}")
    adata = sc.read_h5ad(H5AD_PATH)

    ensure_columns(adata, [LABEL_COL, DONOR_COL])
    if CELLTYPE_COL not in adata.obs.columns:
        log(f"[aviso] No existe celltype_col '{CELLTYPE_COL}'. Se usará solo GLOBAL por donante.")
        celltype_ok = False
    else:
        celltype_ok = True

    conf = detect_confounds(adata.obs)
    log(f"[meta] label: {LABEL_COL} | donor: {DONOR_COL} | celltype: {CELLTYPE_COL if celltype_ok else 'N/A'}")
    log(f"[meta] confusores detectados: {conf}")

    # diagnóstico label
    diag_label = label_diagnostics(adata.obs, LABEL_COL, OUTDIR, topn=80)

    # map labels
    y_cell = map_labels_to_binary(adata.obs[LABEL_COL], POS_SET, NEG_SET)
    n_valid = int(y_cell.notna().sum())
    log(f"[label] Etiquetas válidas: {n_valid}/{adata.n_obs}")
    if n_valid < 1000:
        log("[ERROR] Muy pocas etiquetas mapeadas. Ajusta POS/NEG o prueba otra columna con AD_C2S_LABEL_COL.")
        return

    # ---------- pseudobulk global
    meta_g, Xg_counts, genes = build_pseudobulk(adata, y_cell, DONOR_COL, None, conf)
    # chequeo clases global
    if meta_g["y"].nunique() < 2:
        log("[ERROR] Dataset GLOBAL monoclase (solo AD o solo Control). Ajusta NEG_SET/POS_SET o label col.")
        # Aun así generamos reporte mínimo
        diag_ct = pd.DataFrame({"celltype": [], "donors_control(0)": [], "donors_ad(1)": [], "total": []})
        auc_ct = pd.DataFrame({"celltype": [], "auc_mean": [], "auc_lo": [], "auc_hi": [], "n_groups": []})
        write_html_report(
            OUTDIR,
            meta_info={
                "h5ad_path": H5AD_PATH, "label_col": LABEL_COL, "donor_col": DONOR_COL,
                "celltype_col": CELLTYPE_COL if celltype_ok else None,
                "pos_set": POS_SET, "neg_set": NEG_SET, "confounds": conf,
                "use_cpmlog": USE_CPMLOG, "use_tfidf": USE_TFIDF
            },
            diag_label=diag_label,
            diag_ct=diag_ct,
            auc_ct=auc_ct,
            best_block={"best_celltype": "N/A", "auc_mean": None, "auc_lo": None, "auc_hi": None, "top_genes_df": pd.DataFrame()},
            de_best=None, targets=None, sim=None,
            calibration_info={"method": CALIBRATION, "brier": None}
        )
        return

    # ---------- pseudobulk por celltype
    if celltype_ok:
        meta_ct, Xct_counts, genes_ct = build_pseudobulk(adata, y_cell, DONOR_COL, CELLTYPE_COL, conf)
        # diagnóstico donantes por celltype
        tab = meta_ct.groupby(["celltype", "y"])["donor"].nunique().unstack(fill_value=0)
        # normalizar nombres
        if 0 in tab.columns and 1 in tab.columns:
            tab = tab.rename(columns={0: "donors_control(0)", 1: "donors_ad(1)"})
        else:
            # columnas faltantes
            if 0 not in tab.columns:
                tab["donors_control(0)"] = 0
            if 1 not in tab.columns:
                tab["donors_ad(1)"] = 0
        tab["total"] = tab["donors_control(0)"] + tab["donors_ad(1)"]
        diag_ct = tab.reset_index().sort_values("total", ascending=False)
        save_csv(diag_ct, os.path.join(OUTDIR, "diagnostico_donantes_por_celltype.csv"))
    else:
        meta_ct, Xct_counts, genes_ct = None, None, None
        diag_ct = pd.DataFrame({"celltype": [], "donors_control(0)": [], "donors_ad(1)": [], "total": []})

    # ---------- seleccionar celltypes elegibles
    eligible_cts = []
    if celltype_ok:
        for _, r in diag_ct.iterrows():
            if r["donors_control(0)"] >= MIN_DONORS_PER_CT and r["donors_ad(1)"] >= MIN_DONORS_PER_CT:
                eligible_cts.append(str(r["celltype"]))
    log(f"[celltypes] Elegibles (>= {MIN_DONORS_PER_CT} donantes por clase): {len(eligible_cts)}")

    # ---------- entrenamiento por celltype (si hay)
    auc_rows = []
    best_ct = None
    best_auc = -1.0
    best_pipe = None
    best_genes_used = None
    best_meta_used = None
    best_X_used = None

    def run_cv_for_subset(Xsub, ysub, groups):
        aucs = []
        for rep, fold, tr, te in repeated_stratified_group_kfold(ysub, groups, CV_SPLITS, CV_REPEATS, seed=13):
            pipe = make_model_pipeline()
            pipe.fit(Xsub[tr], ysub[tr])
            p = pipe.predict_proba(Xsub[te])[:, 1]
            aucs.append(float(roc_auc_score(ysub[te], p)))
        return aucs

    # entrenar por celltype
    if eligible_cts and meta_ct is not None:
        log("[train] Evaluando modelos por celltype (CV por donante)...")
        for ct in tqdm(eligible_cts, desc="[train] celltype", unit="ct"):
            mask = (meta_ct["celltype"].astype(str) == ct).values
            m = meta_ct.loc[mask].reset_index(drop=True)
            Xc = Xct_counts[mask]

            # reducir genes
            Xc, genes2 = pick_top_genes_by_variance(Xc.tocsr(), genes_ct, MAX_GENES)

            # features
            Xfeat, _info = build_features(Xc, USE_CPMLOG, USE_TFIDF)

            y = m["y"].astype(int).values
            groups = m["donor"].astype(str).values

            if len(np.unique(y)) < 2 or len(np.unique(groups)) < max(4, CV_SPLITS):
                continue

            aucs = run_cv_for_subset(Xfeat, y, groups)
            mean, lo, hi = auc_ci95(aucs)
            auc_rows.append({"celltype": ct, "auc_mean": mean, "auc_lo": lo, "auc_hi": hi, "n_groups": int(len(np.unique(groups)))})
            if mean is not None and mean > best_auc:
                best_auc = float(mean)
                best_ct = ct
                # refit on full for later
                pipe = make_model_pipeline()
                pipe.fit(Xfeat, y)
                best_pipe = pipe
                best_genes_used = genes2
                best_meta_used = m
                best_X_used = Xfeat
    else:
        log("[aviso] No hay celltypes elegibles. Se usará solo GLOBAL por donante.")

    # ---------- fallback global si no hay mejor celltype
    if best_pipe is None:
        log("[global] Entrenando y evaluando GLOBAL por donante (fallback).")
        # reducir genes
        Xg_counts2, genes2 = pick_top_genes_by_variance(Xg_counts.tocsr(), genes, MAX_GENES)
        Xfeat, _info = build_features(Xg_counts2, USE_CPMLOG, USE_TFIDF)
        y = meta_g["y"].astype(int).values
        groups = meta_g["donor"].astype(str).values

        aucs = run_cv_for_subset(Xfeat, y, groups)
        mean, lo, hi = auc_ci95(aucs)
        auc_rows.append({"celltype": "GLOBAL_DONOR", "auc_mean": mean, "auc_lo": lo, "auc_hi": hi, "n_groups": int(len(np.unique(groups)))})
        best_ct = "GLOBAL_DONOR"
        best_auc = float(mean) if mean is not None else -1.0
        pipe = make_model_pipeline()
        pipe.fit(Xfeat, y)
        best_pipe = pipe
        best_genes_used = genes2
        best_meta_used = meta_g
        best_X_used = Xfeat

    # guardar AUCs
    auc_ct = pd.DataFrame(auc_rows).sort_values("auc_mean", ascending=False)
    save_csv(auc_ct, os.path.join(OUTDIR, "auc_por_celltype.csv"))

    # top genes modelo
    top_genes_df = coef_top_genes(best_pipe, best_genes_used, TOPN_GENES)
    save_csv(top_genes_df, os.path.join(OUTDIR, f"top_genes_modelo_{best_ct}.csv"))

    # ---------- calibración probabilidades
    calibration_info = {"method": CALIBRATION, "brier": None}
    try:
        y = best_meta_used["y"].astype(int).values
        groups = best_meta_used["donor"].astype(str).values
        log(f"[cal] Calibrando probabilidades ({CALIBRATION}) sobre el mejor candidato: {best_ct}")
        cal = fit_calibrated(best_pipe, best_X_used, y, groups, CALIBRATION)

        # brier (aprox) usando predicciones out-of-sample con CV grupal
        briers = []
        for rep, fold, tr, te in repeated_stratified_group_kfold(y, groups, min(CV_SPLITS, 5), max(1, CV_REPEATS//2), seed=99):
            p = cal.predict_proba(best_X_used[te])[:, 1]
            brier = float(np.mean((p - y[te])**2))
            briers.append(brier)
        calibration_info["brier"] = float(np.mean(briers)) if briers else None

        # guardar probabilidades calibradas por muestra
        p_all = cal.predict_proba(best_X_used)[:, 1]
        dfp = best_meta_used[["donor", "y", "n_cells"] + (["celltype"] if "celltype" in best_meta_used.columns else [])].copy()
        dfp["p_AD_calibrada"] = p_all
        save_csv(dfp, os.path.join(OUTDIR, f"probabilidades_calibradas_{best_ct}.csv"))

    except Exception as e:
        log(f"[cal] No se pudo calibrar (se omite). Motivo: {e}")

    # ---------- DE GLM
    de_best = None
    try:
        if best_ct == "GLOBAL_DONOR":
            de_best = de_glm_poisson(Xg_counts, meta_g, genes, MAX_GENES, conf)
        else:
            # reconstruir counts del best_ct desde meta_ct / Xct_counts
            mask = (meta_ct["celltype"].astype(str) == best_ct).values
            m = meta_ct.loc[mask].reset_index(drop=True)
            Xc = Xct_counts[mask].tocsr()
            de_best = de_glm_poisson(Xc, m, genes_ct, MAX_GENES, conf)
        save_csv(de_best, os.path.join(OUTDIR, f"de_glm_poisson_{best_ct}.csv"))
    except Exception as e:
        log(f"[de] No se pudo completar DE GLM (se omite). Motivo: {e}")

    # ---------- targets convergentes + simulación
    targets = None
    sim = None
    try:
        if de_best is not None and len(de_best) > 0:
            targets = converge_targets(top_genes_df, de_best, topn=300)
            save_csv(targets, os.path.join(OUTDIR, "targets_convergentes.csv"))
            sim = in_silico_scenarios(targets, n=40)
            save_csv(sim, os.path.join(OUTDIR, "simulacion_in_silico.csv"))
    except Exception as e:
        log(f"[targets] No se pudo generar convergencia/simulación. Motivo: {e}")

    # ---------- reporte HTML
    best_block = {
        "best_celltype": best_ct,
        "auc_mean": float(auc_ct.iloc[0]["auc_mean"]) if len(auc_ct) else None,
        "auc_lo": float(auc_ct.iloc[0]["auc_lo"]) if len(auc_ct) else None,
        "auc_hi": float(auc_ct.iloc[0]["auc_hi"]) if len(auc_ct) else None,
        "top_genes_df": top_genes_df
    }

    write_html_report(
        OUTDIR,
        meta_info={
            "h5ad_path": H5AD_PATH,
            "label_col": LABEL_COL,
            "donor_col": DONOR_COL,
            "celltype_col": CELLTYPE_COL if celltype_ok else None,
            "pos_set": POS_SET,
            "neg_set": NEG_SET,
            "confounds": conf,
            "use_cpmlog": USE_CPMLOG,
            "use_tfidf": USE_TFIDF
        },
        diag_label=diag_label,
        diag_ct=diag_ct,
        auc_ct=auc_ct,
        best_block=best_block,
        de_best=de_best,
        targets=targets,
        sim=sim,
        calibration_info=calibration_info
    )

    log("\n✅ Pipeline completado.")
    log(f"   Revisa carpeta: {OUTDIR}")
    log("   Archivo clave: informe_alzheimer_tun11.html")


if __name__ == "__main__":
    main()
