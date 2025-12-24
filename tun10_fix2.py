#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
tun10.py — Pipeline avanzado (pseudobulk + CV por donante + calibración + DE-GLM + priorización + simulación + reporte)

- Pseudobulk por DONANTE×CELLTYPE con normalización CPM + log1p.
- Evaluación robusta: Repeated StratifiedGroupKFold (por donante) + IC 95% del AUC.
- Calibración de probabilidades con CalibratedClassifierCV (sigmoid/isotonic).
- DE aproximado con GLM (Poisson) + offset (library size) + FDR.
- Priorización de targets con evidencia convergente (modelo ∩ DE).
- Simulación in silico (escenarios) sobre el modelo calibrado.
- Reporte HTML extenso + CSVs.

Uso:
  python tun10.py

Entradas (por defecto):
  ad_c2s_out/data_processed/adata_pp.h5ad

Variables de entorno (opcional):
  AD_C2S_ADATA_PP, AD_C2S_OUTDIR_ADV
  AD_C2S_LABEL_COL, AD_C2S_DONOR_COL, AD_C2S_CELLTYPE_COL
  AD_C2S_POS_SET, AD_C2S_NEG_SET
  AD_C2S_FORCE_LABEL_MAP  (JSON donor->0/1)
  AD_C2S_MIN_DONORS_PER_CT, AD_C2S_MIN_DONORS_PER_CLASS
  AD_C2S_N_SPLITS, AD_C2S_N_REPEATS
  AD_C2S_CALIB_METHOD (sigmoid|isotonic)
  AD_C2S_C_GRID, AD_C2S_TOPN_GENES
  AD_C2S_DE_ALPHA_FDR, AD_C2S_DE_MAX_GENES
  AD_C2S_SIM_TOPK_TARGETS, AD_C2S_SIM_FACTOR
"""

from __future__ import annotations

import os
import sys
import json
import warnings
from dataclasses import dataclass
from typing import List, Optional, Tuple, Dict

import numpy as np
import pandas as pd
from tqdm import tqdm

warnings.filterwarnings("ignore", category=FutureWarning)
warnings.filterwarnings("ignore", category=UserWarning)

def die(msg: str, code: int = 1) -> None:
    print("\n[ERROR] " + msg + "\n", file=sys.stderr)
    raise SystemExit(code)

def info(msg: str) -> None:
    print(msg, flush=True)

def env(name: str, default: str) -> str:
    v = os.environ.get(name)
    return default if v is None or str(v).strip() == "" else str(v)

def parse_list_env(name: str, default_csv: str) -> List[str]:
    raw = env(name, default_csv)
    return [x.strip().lower() for x in raw.split(",") if x.strip()]

def safe_mkdir(path: str) -> None:
    os.makedirs(path, exist_ok=True)

def ensure_deps():
    try:
        import scanpy as sc  # noqa
        import scipy.sparse as sp  # noqa
        import sklearn  # noqa
        import statsmodels.api as sm  # noqa
    except Exception as e:
        die(f"Faltan dependencias. Instala con pip. Detalle: {e}")

ensure_deps()

import scanpy as sc
import scipy.sparse as sp

from sklearn.model_selection import StratifiedGroupKFold
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score
from sklearn.calibration import CalibratedClassifierCV

import statsmodels.api as sm
from statsmodels.stats.multitest import multipletests

# -----------------------------
# Configuración
# -----------------------------
ADPP = env("AD_C2S_ADATA_PP", r"ad_c2s_out\data_processed\adata_pp.h5ad")
OUTDIR = env("AD_C2S_OUTDIR_ADV", r"ad_c2s_out\reports_advanced_tun10")
LABEL_COL = env("AD_C2S_LABEL_COL", "Pathology")
DONOR_COL = env("AD_C2S_DONOR_COL", "ROSMAP_IndividualID")
CELLTYPE_COL = env("AD_C2S_CELLTYPE_COL", "RNA.Class")

POS_SET = parse_list_env("AD_C2S_POS_SET", "ad,alz,alzheimer,earlyad,latead")
NEG_SET = parse_list_env("AD_C2S_NEG_SET", "control,ctl,healthy,no_ad,noad,nonad,normal,nci,cognitively_normal")

MIN_DONORS_PER_CT = int(env("AD_C2S_MIN_DONORS_PER_CT", "10"))
MIN_DONORS_PER_CLASS = int(env("AD_C2S_MIN_DONORS_PER_CLASS", "3"))

N_SPLITS = int(env("AD_C2S_N_SPLITS", "5"))
N_REPEATS = int(env("AD_C2S_N_REPEATS", "5"))
CALIB_METHOD = env("AD_C2S_CALIB_METHOD", "sigmoid").strip().lower()

C_GRID = [float(x) for x in env("AD_C2S_C_GRID", "0.25,0.5,1,2,4").split(",") if x.strip()]
TOPN_GENES = int(env("AD_C2S_TOPN_GENES", "200"))

DE_ALPHA_FDR = float(env("AD_C2S_DE_ALPHA_FDR", "0.05"))
DE_MAX_GENES = int(env("AD_C2S_DE_MAX_GENES", "5000"))

SIM_TOPK_TARGETS = int(env("AD_C2S_SIM_TOPK_TARGETS", "25"))
SIM_FACTOR = float(env("AD_C2S_SIM_FACTOR", "0.5"))

FORCE_LABEL_MAP_JSON = os.environ.get("AD_C2S_FORCE_LABEL_MAP", "").strip()

# posibles confusores (si existen en obs)
CONF_CANDIDATES = [
    "age", "Age", "age_death", "age_at_death", "sex", "Sex", "gender", "Gender",
    "RIN", "rin", "PMI", "pmi", "region", "Region", "batch", "Batch",
    "braak", "Braak", "cerad", "CERAD", "cogdx", "CogDx", "diagnosis", "Dx"
]

# -----------------------------
# Etiquetado
# -----------------------------
def normalize_text(x) -> str:
    if pd.isna(x):
        return ""
    return str(x).strip().lower()

def infer_binary_label(series: pd.Series, pos_set: List[str], neg_set: List[str]) -> pd.Series:
    out = []
    for v in series.astype(str).tolist():
        t = normalize_text(v)
        y = np.nan
        for tok in pos_set:
            if tok in t:
                y = 1
                break
        if np.isnan(y):
            for tok in neg_set:
                if tok in t:
                    y = 0
                    break
        out.append(y)
    return pd.Series(out, index=series.index, dtype="float")

def apply_force_label_map(adata: sc.AnnData, donor_col: str, y: pd.Series) -> pd.Series:
    if not FORCE_LABEL_MAP_JSON:
        return y
    try:
        m = json.loads(FORCE_LABEL_MAP_JSON)
        if not isinstance(m, dict):
            info("[aviso] AD_C2S_FORCE_LABEL_MAP no es dict JSON. Se ignora.")
            return y
        donors = adata.obs[donor_col].astype(str)
        y2 = y.copy()
        for i, d in donors.items():
            if d in m:
                y2.loc[i] = float(m[d])
        info(f"[label] Aplicada sobreescritura manual por donante: {len(m)} claves.")
        return y2
    except Exception as e:
        info(f"[aviso] No se pudo parsear AD_C2S_FORCE_LABEL_MAP: {e}. Se ignora.")
        return y

# -----------------------------
# Pseudobulk + normalización
# -----------------------------
def cpm_log1p(X: sp.spmatrix) -> sp.spmatrix:
    if not sp.issparse(X):
        X = sp.csr_matrix(X)
    X = X.tocsr()
    lib = np.asarray(X.sum(axis=1)).ravel()
    lib[lib == 0] = 1.0
    scale = 1e6 / lib
    Xc = X.multiply(scale[:, None])
    Xc.data = np.log1p(Xc.data)
    return Xc

def aggregate_confounds(df_obs: pd.DataFrame, group_keys: List[str], conf_cols: List[str]) -> pd.DataFrame:
    out = df_obs[group_keys].copy()
    for c in conf_cols:
        if c not in df_obs.columns:
            continue
        s = df_obs[c]
        out[c] = pd.to_numeric(s, errors="coerce") if pd.api.types.is_numeric_dtype(s) else s.astype(str)
    g = out.groupby(group_keys, observed=True)
    rows = []
    for name, sub in g:
        row = dict(zip(group_keys, name if isinstance(name, tuple) else (name,)))
        for c in conf_cols:
            if c not in sub.columns:
                continue
            if pd.api.types.is_numeric_dtype(sub[c]):
                row[c] = float(pd.to_numeric(sub[c], errors="coerce").mean())
            else:
                vals = sub[c].replace("nan", np.nan).dropna()
                row[c] = vals.mode().iloc[0] if len(vals) else ""
        rows.append(row)
    return pd.DataFrame(rows)

def build_pseudobulk(
    adata: sc.AnnData,
    y_bin: np.ndarray,
    donor_col: str,
    celltype_col: str,
    conf_cols: List[str],
) -> Tuple[pd.DataFrame, sp.spmatrix, List[str]]:
    obs = adata.obs.copy()
    obs["_y"] = y_bin
    valid = ~pd.isna(obs["_y"]) & obs[donor_col].notna() & obs[celltype_col].notna()
    valid = np.asarray(valid.values, dtype=bool)

    if valid.sum() == 0:
        die("No hay células válidas para pseudobulk (revisa columnas y etiquetado).")

    X = adata.X[valid]
    if not sp.issparse(X):
        X = sp.csr_matrix(X)
    X = X.tocsr()

    donors = obs.loc[valid, donor_col].astype(str).values
    cts = obs.loc[valid, celltype_col].astype(str).values
    yv = obs.loc[valid, "_y"].astype(int).values

    keys = pd.MultiIndex.from_arrays([donors, cts], names=["donor", "celltype"])
    df_keys = pd.DataFrame({"donor": donors, "celltype": cts, "y": yv}, index=keys)
    groups = df_keys.groupby(level=[0, 1], sort=False)

    uniq_groups = list(groups.indices.keys())
    info(f"[pseudobulk] Agregando {len(uniq_groups)} muestras (donante×celltype) ...")

    rows = []
    mats = []
    for (d, ct), idx in tqdm(groups.indices.items(), total=len(uniq_groups), desc="[pseudobulk] grupos", unit="grupo"):
        idx = np.asarray(idx, dtype=int)
        Xg = X[idx].sum(axis=0)
        Xg = Xg.tocsr() if sp.issparse(Xg) else sp.csr_matrix(Xg)
        mats.append(Xg)
        yg = int(round(float(np.mean(yv[idx]))))
        rows.append({"donor": d, "celltype": ct, "y": yg, "n_cells": int(len(idx))})

    X_pb = sp.vstack(mats).tocsr()
    df_meta = pd.DataFrame(rows)

    obs_v = obs.loc[valid].copy()
    # Asegura que existen las columnas 'donor' y 'celltype' para agrupar confusores
    obs_v['donor'] = obs_v[donor_col].astype(str)
    obs_v['celltype'] = obs_v[celltype_col].astype(str)
    conf_df = aggregate_confounds(obs_v.reset_index(drop=True), ['donor', 'celltype'], conf_cols)


    genes = list(map(str, adata.var_names))
    return df_meta, X_pb, genes

def standardize_confounds(df: pd.DataFrame, conf_cols: List[str]) -> Tuple[np.ndarray, List[str]]:
    X_num = []
    names = []
    for c in conf_cols:
        if c not in df.columns:
            continue
        s = df[c]
        if pd.api.types.is_numeric_dtype(s):
            v = pd.to_numeric(s, errors="coerce")
            v = v.fillna(v.median()).values.reshape(-1, 1)
            X_num.append(v)
            names.append(c)
    X = np.hstack(X_num) if len(X_num) else np.zeros((len(df), 0), dtype=float)
    if X.shape[1] > 0:
        X = StandardScaler(with_mean=True, with_std=True).fit_transform(X)
    return X, names

def join_features(X_gene: sp.spmatrix, X_conf: np.ndarray) -> sp.spmatrix:
    if X_conf.shape[1] == 0:
        return X_gene
    return sp.hstack([X_gene, sp.csr_matrix(X_conf)]).tocsr()

# -----------------------------
# CV repetido
# -----------------------------
def repeated_sgkf_splits(y: np.ndarray, groups: np.ndarray, n_splits: int, n_repeats: int, base_seed: int = 13):
    y = np.asarray(y, dtype=int)
    groups = np.asarray(groups, dtype=str)
    for r in range(n_repeats):
        seed = base_seed + r * 997
        sgkf = StratifiedGroupKFold(n_splits=n_splits, shuffle=True, random_state=seed)
        for fold, (tr, te) in enumerate(sgkf.split(np.zeros_like(y), y, groups=groups), start=1):
            yield r + 1, fold, seed, tr, te

def make_model(C: float) -> LogisticRegression:
    return LogisticRegression(
        solver="lbfgs",
        C=C,
        max_iter=8000,
        class_weight="balanced",
        random_state=13
    )

def fit_auc(Xtr, ytr, Xte, yte, C: float) -> float:
    model = make_model(C)
    model.fit(Xtr, ytr)
    p = model.predict_proba(Xte)[:, 1]
    return float(roc_auc_score(yte, p))

def evaluate_celltype(df_meta: pd.DataFrame, X_norm: sp.spmatrix, genes: List[str], ct: str, conf_cols: List[str]):
    sub = df_meta["celltype"].astype(str) == str(ct)
    df_ct = df_meta.loc[sub].reset_index(drop=True)
    X_ct = X_norm[sub.values]
    y = df_ct["y"].astype(int).values
    groups = df_ct["donor"].astype(str).values

    donor_by_class = df_ct.groupby("donor")["y"].mean().round().astype(int)
    n0 = int((donor_by_class == 0).sum())
    n1 = int((donor_by_class == 1).sum())
    if min(n0, n1) < MIN_DONORS_PER_CLASS:
        return None

    X_conf, conf_names = standardize_confounds(df_ct, conf_cols)
    X_all = join_features(X_ct, X_conf)

    best_C, best_mean = None, -1.0
    for C in C_GRID:
        aucs = []
        for rep, fold, seed, tr, te in repeated_sgkf_splits(y, groups, N_SPLITS, N_REPEATS):
            ytr, yte = y[tr], y[te]
            if len(np.unique(ytr)) < 2 or len(np.unique(yte)) < 2:
                continue
            try:
                aucs.append(fit_auc(X_all[tr], ytr, X_all[te], yte, C))
            except Exception:
                pass
        if len(aucs) >= max(3, N_SPLITS):
            m = float(np.mean(aucs))
            if m > best_mean:
                best_mean, best_C = m, C

    if best_C is None:
        return None

    fold_rows, aucs = [], []
    for rep, fold, seed, tr, te in repeated_sgkf_splits(y, groups, N_SPLITS, N_REPEATS):
        ytr, yte = y[tr], y[te]
        if len(np.unique(ytr)) < 2 or len(np.unique(yte)) < 2:
            continue
        try:
            model = make_model(best_C)
            model.fit(X_all[tr], ytr)
            p = model.predict_proba(X_all[te])[:, 1]
            auc = float(roc_auc_score(yte, p))
            aucs.append(auc)
            fold_rows.append({"celltype": ct, "repeat": rep, "fold": fold, "seed": seed, "C": best_C, "auc": auc})
        except Exception:
            continue

    if len(aucs) == 0:
        return None

    lo, hi = np.percentile(aucs, [2.5, 97.5])

    final_model = make_model(best_C)
    final_model.fit(X_all, y)

    return {
        "celltype": ct,
        "n_samples": int(len(df_ct)),
        "n_donors": int(df_ct["donor"].nunique()),
        "donors_class0": n0,
        "donors_class1": n1,
        "best_C": float(best_C),
        "auc_mean": float(np.mean(aucs)),
        "auc_std": float(np.std(aucs)),
        "auc_ci95_lo": float(lo),
        "auc_ci95_hi": float(hi),
        "n_folds_used": int(len(aucs)),
        "confounds_used": ", ".join(conf_names),
        "_df_ct": df_ct,
        "_X_gene": X_ct,
        "_X_all": X_all,
        "_y": y,
        "_groups": groups,
        "_conf_names": conf_names,
        "_fold_rows": fold_rows,
        "_model": final_model
    }

def calibrate_model(summary: dict, method: str):
    cv = StratifiedGroupKFold(n_splits=5, shuffle=True, random_state=13)
    calib = CalibratedClassifierCV(estimator=summary["_model"], method=method, cv=cv)
    calib.fit(summary["_X_all"], summary["_y"], groups=summary["_groups"])
    proba = calib.predict_proba(summary["_X_all"])[:, 1]
    brier = float(np.mean((proba - summary["_y"]) ** 2))
    return calib, {"brier": brier}

# -----------------------------
# DE-GLM Poisson
# -----------------------------
def run_de_glm_poisson(df_ct: pd.DataFrame, X_counts: sp.spmatrix, genes: List[str], conf_cols: List[str]):
    X = X_counts.tocsr()
    lib = np.asarray(X.sum(axis=1)).ravel()
    lib[lib == 0] = 1.0
    offset = np.log(lib)

    gene_means = np.asarray(X.mean(axis=0)).ravel()
    idx = np.argsort(gene_means)[::-1][:min(DE_MAX_GENES, X.shape[1])]
    Xs = X[:, idx]
    genes_sel = [genes[i] for i in idx]

    y = df_ct["y"].astype(int).values
    Z = []
    for c in conf_cols:
        if c in df_ct.columns and pd.api.types.is_numeric_dtype(df_ct[c]):
            v = pd.to_numeric(df_ct[c], errors="coerce")
            v = v.fillna(v.median()).values.reshape(-1, 1)
            Z.append(v)
    Z = np.hstack(Z) if len(Z) else np.zeros((len(df_ct), 0), dtype=float)

    X_design = np.column_stack([np.ones(len(y)), y, Z])

    betas = np.zeros(len(genes_sel), dtype=float)
    pvals = np.ones(len(genes_sel), dtype=float)

    info(f"[de] GLM Poisson con offset: genes={len(genes_sel)}")
    for j in tqdm(range(len(genes_sel)), desc="[de] genes", unit="gen"):
        endog = np.asarray(Xs[:, j].todense()).ravel()
        try:
            glm = sm.GLM(endog, X_design, family=sm.families.Poisson(), offset=offset)
            res = glm.fit(maxiter=200, disp=0)
            betas[j] = float(res.params[1])
            pvals[j] = float(res.pvalues[1])
        except Exception:
            betas[j] = 0.0
            pvals[j] = 1.0

    qvals = multipletests(pvals, alpha=DE_ALPHA_FDR, method="fdr_bh")[1]
    return pd.DataFrame({
        "gene": genes_sel,
        "beta_y": betas,
        "logFC_approx": betas,
        "pval": pvals,
        "qval": qvals,
        "signif_fdr": qvals <= DE_ALPHA_FDR
    }).sort_values("pval").reset_index(drop=True)

# -----------------------------
# Simulación
# -----------------------------
def simulate(df_ct: pd.DataFrame, X_gene_norm: sp.spmatrix, genes: List[str], calib, conf_cols: List[str], targets: List[str]):
    y = df_ct["y"].astype(int).values
    X_conf, _ = standardize_confounds(df_ct, conf_cols)
    X_all = join_features(X_gene_norm, X_conf)
    base_p = calib.predict_proba(X_all)[:, 1]
    base_ad = float(np.mean(base_p[y == 1])) if np.any(y == 1) else float("nan")

    gene_to_idx = {g: i for i, g in enumerate(genes)}
    rows = []
    for g in targets:
        if g not in gene_to_idx:
            continue
        j = gene_to_idx[g]
        mask = (y == 1)
        if mask.sum() == 0:
            continue
        Xc = X_gene_norm.tocsc(copy=True)
        col = Xc.getcol(j).tocoo()
        data2 = []
        for r, v in zip(col.row, col.data):
            data2.append(v * SIM_FACTOR if mask[r] else v)
        Xc[:, j] = sp.coo_matrix((np.array(data2), (col.row, col.col)), shape=col.shape).tocsc()
        X_mod = Xc.tocsr()
        X_all2 = join_features(X_mod, X_conf)
        p2 = calib.predict_proba(X_all2)[:, 1]
        ad2 = float(np.mean(p2[y == 1]))
        rows.append({"gene": g, "factor_en_AD": SIM_FACTOR, "p_AD_base": base_ad, "p_AD_post": ad2, "delta_p_AD": ad2 - base_ad})
    return pd.DataFrame(rows).sort_values("delta_p_AD").reset_index(drop=True)

# -----------------------------
# Reporte HTML
# -----------------------------
def df_to_html(df: pd.DataFrame, max_rows: int = 80) -> str:
    if df is None or len(df) == 0:
        return "<p><em>Sin datos.</em></p>"
    return df.head(max_rows).to_html(index=False, escape=True)

def write_report(path: str, meta: dict, auc_df: pd.DataFrame, folds_df: pd.DataFrame, best: dict,
                 top_df: pd.DataFrame, de_df: pd.DataFrame, targets_df: pd.DataFrame, sim_df: pd.DataFrame, calib_metrics: dict):
    best_ct = best["celltype"]
    html = f"""<!doctype html>
<html lang='es'>
<head>
<meta charset='utf-8'/>
<title>Informe Alzheimer — tun10</title>
<style>
body {{ font-family: Arial, sans-serif; margin: 18px; }}
h1,h2,h3 {{ margin-top: 22px; }}
table {{ border-collapse: collapse; width: 100%; margin: 10px 0; }}
th, td {{ border: 1px solid #ddd; padding: 6px; font-size: 13px; }}
th {{ background: #f0f0f0; }}
.small {{ color:#666; font-size: 12px; }}
.warn {{ background:#fff7e6; border:1px solid #ffd591; padding:10px; border-radius:6px; }}
.ok {{ background:#f6ffed; border:1px solid #b7eb8f; padding:10px; border-radius:6px; }}
</style>
</head>
<body>
<h1>Informe avanzado Alzheimer — tun10</h1>

<div class='warn'><b>Rigor:</b> este pipeline genera hipótesis (genes/rutas/targets). No implica causalidad ni “cura”.</div>

<h2>Resumen</h2>
<table>
<tr><th>Campo</th><th>Valor</th></tr>
<tr><td>AnnData</td><td>{meta.get('adata_path','')}</td></tr>
<tr><td>Células</td><td>{meta.get('n_cells','')}</td></tr>
<tr><td>Genes</td><td>{meta.get('n_genes','')}</td></tr>
<tr><td>Label</td><td>{meta.get('label_col','')}</td></tr>
<tr><td>Donor</td><td>{meta.get('donor_col','')}</td></tr>
<tr><td>Celltype</td><td>{meta.get('celltype_col','')}</td></tr>
<tr><td>Confusores</td><td>{", ".join(meta.get('confounds', []))}</td></tr>
</table>

<h2>AUC por celltype (Repeated StratifiedGroupKFold)</h2>
{df_to_html(auc_df, 200)}
<h3>Auditoría folds</h3>
{df_to_html(folds_df, 200)}

<h2>Mejor celltype</h2>
<div class='ok'><b>{best_ct}</b> — AUC media {best['auc_mean']:.4f} (CI95 [{best['auc_ci95_lo']:.4f}, {best['auc_ci95_hi']:.4f}]) | Brier={calib_metrics.get('brier', float('nan')):.4f}</div>

<h2>Top features (modelo)</h2>
{df_to_html(top_df, 120)}

<h2>DE (GLM Poisson + offset + FDR)</h2>
{df_to_html(de_df, 120)}

<h2>Targets priorizados (modelo ∩ DE)</h2>
{df_to_html(targets_df, 120)}

<h2>Simulación in silico</h2>
<p class='small'>En muestras AD se reduce la expresión normalizada del gen (factor {SIM_FACTOR}) y se mide Δprobabilidad.</p>
{df_to_html(sim_df, 120)}

<h2>Lista para experimentación</h2>
<ul>
  <li><b>Validación externa:</b> repetir en otra cohorte.</li>
  <li><b>Validación causal:</b> iPSC-microglía/astroglía, CRISPRi/a de targets y medir fenotipos.</li>
  <li><b>Co-cultivos / organoides:</b> neurona–microglía para efectos no autónomos.</li>
  <li><b>Reposicionamiento:</b> mapear targets a fármacos/compuestos (bases externas) y priorizar por seguridad.</li>
</ul>

<p class='small'>Salida: {OUTDIR}</p>
</body></html>
"""
    with open(path, "w", encoding="utf-8") as f:
        f.write(html)

# -----------------------------
# MAIN
# -----------------------------
def main():
    safe_mkdir(OUTDIR)

    info(f"[carga] Cargando: {ADPP}")
    adata = sc.read_h5ad(ADPP)

    for c in [LABEL_COL, DONOR_COL, CELLTYPE_COL]:
        if c not in adata.obs.columns:
            die(f"No existe la columna '{c}' en adata.obs")

    conf_detected = [c for c in CONF_CANDIDATES if c in adata.obs.columns]
    info(f"[meta] label: {LABEL_COL} | donor: {DONOR_COL} | celltype: {CELLTYPE_COL}")
    info(f"[meta] confusores detectados: {conf_detected if conf_detected else 'ninguno'}")

    y_raw = infer_binary_label(adata.obs[LABEL_COL], POS_SET, NEG_SET)
    y_raw = apply_force_label_map(adata, DONOR_COL, y_raw)
    valid = ~pd.isna(y_raw)
    info(f"[label] Etiquetas válidas: {int(valid.sum())}/{adata.n_obs}")
    if int(valid.sum()) < 100:
        die("Muy pocas etiquetas válidas. Ajusta NEG/POS_SET o usa otra columna.")

    # diagnóstico
    diag_path = os.path.join(OUTDIR, "diagnostico_top_valores_label.csv")
    adata.obs.assign(_label_txt=adata.obs[LABEL_COL].astype(str)).groupby("_label_txt").size().sort_values(ascending=False).head(50).to_csv(diag_path, header=["count"])
    info(f"[diag] {diag_path}")

    y_bin = y_raw.values

    df_meta, X_counts, genes = build_pseudobulk(adata, y_bin, DONOR_COL, CELLTYPE_COL, conf_detected)
    X_norm = cpm_log1p(X_counts)

    # elegibles
    diag_ct = (
        df_meta.groupby(["celltype","y"])["donor"].nunique().unstack().reindex(columns=[0,1], fill_value=0).reset_index()
        .rename(columns={0: "donors_class0", 1: "donors_class1"})
    )
    diag_ct["donors_total"] = diag_ct["donors_class0"] + diag_ct["donors_class1"]
    diag_ct.to_csv(os.path.join(OUTDIR, "diagnostico_donantes_por_celltype.csv"), index=False, encoding="utf-8")

    elig = diag_ct[
        (diag_ct["donors_total"] >= MIN_DONORS_PER_CT) &
        (diag_ct["donors_class0"] >= MIN_DONORS_PER_CLASS) &
        (diag_ct["donors_class1"] >= MIN_DONORS_PER_CLASS)
    ]
    celltypes = elig["celltype"].astype(str).tolist()
    info(f"[celltypes] Elegibles: {len(celltypes)}")

    if len(celltypes) == 0:
        die("No hay celltypes con donantes de ambas clases. Revisa etiquetado o prueba otra columna de label.")

    auc_rows, fold_rows = [], []
    best = None

    for ct in tqdm(celltypes, desc="[train] por celltype", unit="ct"):
        res = evaluate_celltype(df_meta, X_norm, genes, ct, conf_detected)
        if res is None:
            continue
        fold_rows.extend(res.pop("_fold_rows"))
        auc_rows.append({k: v for k, v in res.items() if not k.startswith("_") and k != "_model"})
        if best is None or res["auc_mean"] > best["auc_mean"]:
            best = res

    if best is None:
        die("No se pudo entrenar ningún celltype (revisa tokens/monoclase).")

    auc_df = pd.DataFrame(auc_rows).sort_values("auc_mean", ascending=False).reset_index(drop=True)
    folds_df = pd.DataFrame(fold_rows)

    auc_df.to_csv(os.path.join(OUTDIR, "auc_por_celltype.csv"), index=False, encoding="utf-8")
    folds_df.to_csv(os.path.join(OUTDIR, "cv_folds_auc.csv"), index=False, encoding="utf-8")

    info(f"[best] {best['celltype']} AUC={best['auc_mean']:.4f}")

    calib, calib_metrics = calibrate_model(best, CALIB_METHOD)
    pd.DataFrame([{"celltype": best["celltype"], **calib_metrics}]).to_csv(os.path.join(OUTDIR, "calibration_metrics.csv"), index=False, encoding="utf-8")

    # top features
    feature_names = genes + best["_conf_names"]
    coef = best["_model"].coef_.ravel()
    top_df = pd.DataFrame({"feature": feature_names, "coef": coef, "abs": np.abs(coef)}).sort_values("abs", ascending=False).head(TOPN_GENES).reset_index(drop=True)
    top_df.to_csv(os.path.join(OUTDIR, f"top_features_{best['celltype']}.csv"), index=False, encoding="utf-8")

    # DE
    sub = (df_meta["celltype"].astype(str) == best["celltype"]).values
    de_df = run_de_glm_poisson(best["_df_ct"], X_counts[sub], genes, conf_detected)
    de_df.to_csv(os.path.join(OUTDIR, f"de_glm_poisson_{best['celltype']}.csv"), index=False, encoding="utf-8")

    # targets convergentes
    top_genes_model = top_df[top_df["feature"].isin(genes)].copy()
    de_sig = de_df[de_df["qval"] <= DE_ALPHA_FDR].copy()
    targets_df = top_genes_model.merge(de_sig, left_on="feature", right_on="gene", how="inner")
    targets_df["direction_consistent"] = np.sign(targets_df["coef"]) == np.sign(targets_df["beta_y"])
    targets_df["score"] = targets_df["abs"] * (-np.log10(targets_df["pval"] + 1e-300)) * targets_df["direction_consistent"].astype(int)
    targets_df = targets_df.sort_values("score", ascending=False).reset_index(drop=True)
    targets_df.to_csv(os.path.join(OUTDIR, f"prioritized_targets_{best['celltype']}.csv"), index=False, encoding="utf-8")

    # simulación
    if len(targets_df) >= 5:
        sim_genes = targets_df["feature"].head(SIM_TOPK_TARGETS).astype(str).tolist()
    else:
        sim_genes = top_genes_model["feature"].head(SIM_TOPK_TARGETS).astype(str).tolist()
    sim_df = simulate(best["_df_ct"], best["_X_gene"], genes, calib, conf_detected, sim_genes)
    sim_df.to_csv(os.path.join(OUTDIR, f"simulacion_in_silico_{best['celltype']}.csv"), index=False, encoding="utf-8")

    # reporte
    meta = {
        "adata_path": ADPP,
        "n_cells": int(adata.n_obs),
        "n_genes": int(adata.n_vars),
        "label_col": LABEL_COL,
        "donor_col": DONOR_COL,
        "celltype_col": CELLTYPE_COL,
        "confounds": conf_detected
    }
    report_path = os.path.join(OUTDIR, "informe_alzheimer_tun10.html")
    write_report(report_path, meta, auc_df, folds_df, best, top_df, de_df, targets_df, sim_df, calib_metrics)
    info(f"[guardado] {report_path}")
    info("\n✅ Listo. Abre el HTML y revisa CSVs en: " + OUTDIR)

if __name__ == "__main__":
    main()