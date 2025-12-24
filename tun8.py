#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
tun8.py — Pipeline Alzheimer (automático y robusto)
==================================================

Qué hace (end-to-end):
1) Carga adata preprocesado (por defecto: ad_c2s_out/data_processed/adata_pp.h5ad)
2) Diagnostica etiquetas: valores reales en Pathology (u otra col), tokens POS/NEG, balance por donante.
3) Construye pseudobulk:
   - Donante × Celltype (si hay ambas clases)
   - Si no hay suficientes celltypes elegibles, fallback a pseudobulk por Donante (global)
4) Entrena modelos por celltype (split por donante) y calcula AUC
   - LogisticRegression (saga, class_weight balanced, robusto)
   - Calibración opcional (isotonic) si hay suficientes muestras
5) Selecciona el mejor celltype por AUC y exporta:
   - AUC por celltype
   - Top genes por coeficientes (interpretables)
   - Tabla pseudobulk del mejor celltype
6) Diferencial simple (DE) en pseudobulk del mejor celltype:
   - logFC + t-test (robusto, sin prometer causalidad)
7) Simulación in silico (intervención):
   - “knockdown” (↓) de genes pro-AD y “upregulation” (↑) de anti-AD
   - Reporta cuánto baja el “score AD” medio estimado
8) Genera un informe HTML extenso con todo (incluye advertencias de rigor).

Variables de entorno útiles:
- AD_C2S_ADATA_PP       : ruta a adata_pp.h5ad
- AD_C2S_OUTDIR         : carpeta salida (default: ad_c2s_out/reports_tun8)
- AD_C2S_LABEL_COL      : columna etiqueta (default: Pathology)
- AD_C2S_DONOR_COL      : columna donante (default: ROSMAP_IndividualID)
- AD_C2S_CELLTYPE_COL   : columna celltype (default: RNA.Class)
- AD_C2S_POS_SET        : tokens positivos (CSV)
- AD_C2S_NEG_SET        : tokens negativos (CSV)
- AD_C2S_MIN_DONORS_CT  : mínimo donantes por celltype para entrenar (default: 10)
- AD_C2S_TEST_SIZE      : tamaño test (default: 0.25)
- AD_C2S_SEED           : semilla (default: 13)
- AD_C2S_TOPN_GENES     : top genes (default: 50)
- AD_C2S_CALIBRATE      : 1 para calibrar (default: 0)
- AD_C2S_SIM_DELTA      : intensidad intervención (default: 0.25)
"""

import os
import sys
import json
import math
import time
import warnings
from dataclasses import dataclass
from typing import Dict, List, Optional, Tuple

import numpy as np
import pandas as pd

warnings.filterwarnings("ignore", category=FutureWarning)

def die(msg: str, code: int = 1):
    print("\n[ERROR]", msg, file=sys.stderr)
    sys.exit(code)

# Dependencias “late import” para que el error sea limpio
def import_deps():
    try:
        import scanpy as sc
        import scipy.sparse as sp
        from scipy.stats import ttest_ind
        from sklearn.model_selection import GroupShuffleSplit
        from sklearn.preprocessing import StandardScaler
        from sklearn.pipeline import Pipeline
        from sklearn.linear_model import LogisticRegression
        from sklearn.metrics import roc_auc_score, classification_report
        from sklearn.calibration import CalibratedClassifierCV
        from tqdm import tqdm
    except Exception as e:
        die(
            "Faltan dependencias o fallo al importar.\n"
            f"Detalle: {e}\n\n"
            "Instala en tu .venv:\n"
            "  pip install scanpy scipy scikit-learn tqdm pandas numpy"
        )
    return sc, sp, ttest_ind, GroupShuffleSplit, StandardScaler, Pipeline, LogisticRegression, roc_auc_score, classification_report, CalibratedClassifierCV, tqdm


def now_str():
    return time.strftime("%Y-%m-%d %H:%M:%S")

def norm_text(x) -> str:
    if x is None or (isinstance(x, float) and np.isnan(x)):
        return ""
    return str(x).strip().lower()

def parse_csv_tokens(env_val: str, fallback: List[str]) -> List[str]:
    if not env_val:
        return fallback
    toks = []
    for t in env_val.split(","):
        t = t.strip().lower()
        if t:
            toks.append(t)
    return toks if toks else fallback

def ensure_dir(p: str):
    os.makedirs(p, exist_ok=True)

@dataclass
class Config:
    adata_path: str
    outdir: str
    label_col: str
    donor_col: str
    celltype_col: str
    pos_tokens: List[str]
    neg_tokens: List[str]
    min_donors_ct: int
    test_size: float
    seed: int
    topn_genes: int
    calibrate: bool
    sim_delta: float

def load_config() -> Config:
    adata_path = os.getenv("AD_C2S_ADATA_PP", r"ad_c2s_out\data_processed\adata_pp.h5ad")
    outdir = os.getenv("AD_C2S_OUTDIR", r"ad_c2s_out\reports_tun8")

    label_col = os.getenv("AD_C2S_LABEL_COL", "Pathology")
    donor_col = os.getenv("AD_C2S_DONOR_COL", "ROSMAP_IndividualID")
    celltype_col = os.getenv("AD_C2S_CELLTYPE_COL", "RNA.Class")

    pos_default = ["alz", "alzheimer", "earlyad", "latead"]
    neg_default = ["nonad", "noad", "no_ad", "control", "ctl", "healthy", "normal", "nci", "cognitively normal"]

    pos_tokens = parse_csv_tokens(os.getenv("AD_C2S_POS_SET", ""), pos_default)
    neg_tokens = parse_csv_tokens(os.getenv("AD_C2S_NEG_SET", ""), neg_default)

    min_donors_ct = int(os.getenv("AD_C2S_MIN_DONORS_CT", "10"))
    test_size = float(os.getenv("AD_C2S_TEST_SIZE", "0.25"))
    seed = int(os.getenv("AD_C2S_SEED", "13"))
    topn_genes = int(os.getenv("AD_C2S_TOPN_GENES", "50"))
    calibrate = os.getenv("AD_C2S_CALIBRATE", "0").strip() == "1"
    sim_delta = float(os.getenv("AD_C2S_SIM_DELTA", "0.25"))

    return Config(
        adata_path=adata_path,
        outdir=outdir,
        label_col=label_col,
        donor_col=donor_col,
        celltype_col=celltype_col,
        pos_tokens=pos_tokens,
        neg_tokens=neg_tokens,
        min_donors_ct=min_donors_ct,
        test_size=test_size,
        seed=seed,
        topn_genes=topn_genes,
        calibrate=calibrate,
        sim_delta=sim_delta,
    )

def map_labels_series(s: pd.Series, pos_tokens: List[str], neg_tokens: List[str]) -> Tuple[pd.Series, Dict[str, int], pd.DataFrame]:
    """
    Convierte valores de etiqueta a {0,1} por “contiene token”.
    Devuelve:
      y (pd.Series int con NaN para no mapeados),
      mapping resumen,
      top_values (tabla top valores normalizados)
    """
    s_norm = s.map(norm_text)
    vc = s_norm.value_counts(dropna=False).head(30)
    top_values = pd.DataFrame({"valor": vc.index.astype(str), "count": vc.values})

    y = pd.Series(index=s.index, dtype="float64")
    pos_set = set([t.lower() for t in pos_tokens])
    neg_set = set([t.lower() for t in neg_tokens])

    # Regla: si contiene token neg -> 0, si contiene pos -> 1
    # (si contiene ambos, gana el NEG para evitar falsos positivos por tokens cortos)
    def classify(txt: str) -> Optional[int]:
        if not txt:
            return None
        hit_neg = any(tok in txt for tok in neg_set)
        hit_pos = any(tok in txt for tok in pos_set)
        if hit_neg:
            return 0
        if hit_pos:
            return 1
        return None

    y_vals = s_norm.map(classify)
    y.loc[:] = y_vals.astype("float64")

    mapping = {"control_like": 0, "ad_like": 1}
    return y, mapping, top_values

def safe_bool_mask(mask_like) -> np.ndarray:
    """Convierte Series/lista a np.ndarray bool para indexar sparse matrices."""
    if isinstance(mask_like, pd.Series):
        return mask_like.to_numpy(dtype=bool)
    return np.asarray(mask_like, dtype=bool)

def build_pseudobulk(
    adata,
    sp,
    label_col: str,
    donor_col: str,
    celltype_col: Optional[str] = None,
    agg: str = "mean",
    tqdm=None,
) -> pd.DataFrame:
    """
    Pseudobulk:
      - Si celltype_col existe: agrupa por (donor, celltype) y asigna y por donor (mayoría)
      - Si celltype_col None: agrupa por donor

    Devuelve DataFrame:
      columnas: donor, celltype (opcional), y, n_cells + genes...
    """
    obs = adata.obs
    if label_col not in obs.columns:
        die(f"No existe la columna de etiqueta: {label_col}")
    if donor_col not in obs.columns:
        die(f"No existe la columna donante: {donor_col}")

    if celltype_col is not None and celltype_col not in obs.columns:
        die(f"No existe la columna celltype: {celltype_col}")

    # y_cell con NaN si no mapeado
    y_cell, mapping, _top = map_labels_series(obs[label_col], CFG.pos_tokens, CFG.neg_tokens)
    valid = ~y_cell.isna()

    valid_mask = safe_bool_mask(valid)
    X = adata.X[valid_mask]
    donors = obs.loc[valid, donor_col].astype(str).values
    yb = y_cell.loc[valid].astype(int).values

    if celltype_col is not None:
        cts = obs.loc[valid, celltype_col].astype(str).values
        groups = pd.DataFrame({"donor": donors, "celltype": cts, "y": yb})
        group_keys = list(zip(groups["donor"].values, groups["celltype"].values))
    else:
        groups = pd.DataFrame({"donor": donors, "y": yb})
        group_keys = list(groups["donor"].values)

    # Resolver y por donor (mayoría) para estabilidad
    donor_y = (
        pd.DataFrame({"donor": donors, "y": yb})
        .groupby("donor")["y"]
        .agg(lambda z: int(np.round(np.mean(z))))
    )

    # Agrupar índices
    idx_by_group: Dict[str, List[int]] = {}
    for i, g in enumerate(group_keys):
        idx_by_group.setdefault(g, []).append(i)

    var_names = adata.var_names.astype(str).tolist()

    rows = []
    it = idx_by_group.items()
    if tqdm is not None:
        it = tqdm(it, total=len(idx_by_group), desc="[pseudobulk] grupos", unit="grupo")

    for g, idxs in it:
        idxs_arr = np.asarray(idxs, dtype=int)
        Xg = X[idxs_arr]
        if sp.issparse(Xg):
            if agg == "mean":
                v = np.asarray(Xg.mean(axis=0)).ravel()
            else:
                v = np.asarray(Xg.sum(axis=0)).ravel()
        else:
            v = Xg.mean(axis=0) if agg == "mean" else Xg.sum(axis=0)

        if celltype_col is not None:
            donor, ct = g
            y = int(donor_y.loc[donor]) if donor in donor_y.index else int(np.round(np.mean(yb[idxs_arr])))
            row = {"donor": donor, "celltype": ct, "y": y, "n_cells": int(len(idxs))}
        else:
            donor = g
            y = int(donor_y.loc[donor]) if donor in donor_y.index else int(np.round(np.mean(yb[idxs_arr])))
            row = {"donor": donor, "y": y, "n_cells": int(len(idxs))}

        # Genes
        for j, gene in enumerate(var_names):
            row[gene] = float(v[j])
        rows.append(row)

    df = pd.DataFrame(rows)
    return df

def eligible_celltypes(df_pb: pd.DataFrame, min_donors_ct: int) -> pd.DataFrame:
    """
    Devuelve tabla por celltype:
      donors_control, donors_ad, donors_total, elegible
    """
    rows = []
    for ct, g in df_pb.groupby("celltype"):
        donors = g["donor"].astype(str)
        y = g["y"].astype(int)
        # Donantes únicos por clase
        d0 = set(donors[y == 0])
        d1 = set(donors[y == 1])
        rows.append({
            "celltype": ct,
            "donantes_control": len(d0),
            "donantes_ad": len(d1),
            "donantes_total": len(set(donors)),
            "elegible": (len(set(donors)) >= min_donors_ct) and (len(d0) >= 2) and (len(d1) >= 2),
        })
    return pd.DataFrame(rows).sort_values(["elegible", "donantes_total"], ascending=[False, False])

def train_eval_logreg(
    df: pd.DataFrame,
    donor_col: str = "donor",
    y_col: str = "y",
    test_size: float = 0.25,
    seed: int = 13,
    calibrate: bool = False,
):
    """
    Split por donor (GroupShuffleSplit), entrena logreg robusta y devuelve:
      auc, report_text, model, feature_names, y_test, p_test, idx_test
    """
    from sklearn.model_selection import GroupShuffleSplit
    from sklearn.preprocessing import StandardScaler
    from sklearn.pipeline import Pipeline
    from sklearn.linear_model import LogisticRegression
    from sklearn.metrics import roc_auc_score, classification_report
    from sklearn.calibration import CalibratedClassifierCV

    groups = df[donor_col].astype(str).values
    y = df[y_col].astype(int).values

    # Safety: necesita 2 clases
    if len(np.unique(y)) < 2:
        return None, "Dataset monoclase (no se puede entrenar).", None, None, None, None, None

    # Features = todo menos metadata
    meta_cols = {donor_col, y_col, "n_cells", "celltype"}
    feat_cols = [c for c in df.columns if c not in meta_cols]
    X = df[feat_cols].astype(np.float32).values

    splitter = GroupShuffleSplit(n_splits=1, test_size=test_size, random_state=seed)
    (tr, te) = next(splitter.split(X, y, groups=groups))

    Xtr, Xte = X[tr], X[te]
    ytr, yte = y[tr], y[te]

    # Pipeline robusto: estandarización + saga (aguanta high-dim) + balanced
    base = Pipeline(steps=[
        ("scaler", StandardScaler(with_mean=True, with_std=True)),
        ("clf", LogisticRegression(
            solver="saga",
            max_iter=5000,
            class_weight="balanced",
            C=1.0,
            n_jobs=None
        ))
    ])

    if calibrate and (len(ytr) >= 40) and (len(np.unique(ytr)) == 2):
        model = CalibratedClassifierCV(base, method="isotonic", cv=3)
    else:
        model = base

    model.fit(Xtr, ytr)
    p = model.predict_proba(Xte)[:, 1]
    auc = float(roc_auc_score(yte, p))

    yhat = (p >= 0.5).astype(int)
    rep = classification_report(yte, yhat, digits=4)

    return auc, rep, model, np.array(feat_cols), yte, p, te

def top_genes_from_model(model, feat_cols: np.ndarray, topn: int = 50) -> pd.DataFrame:
    """
    Extrae coeficientes interpretables (si es LogisticRegression sin calibración).
    Si está calibrado, intenta acceder al estimador base.
    """
    clf = model
    # Si calibrado, coger el “base_estimator” entrenado (interno)
    if hasattr(model, "calibrated_classifiers_") and model.calibrated_classifiers_:
        # CalibratedClassifierCV -> cada fold tiene un estimator
        # Para interpretabilidad, tomamos el primero (aprox)
        clf = model.calibrated_classifiers_[0].estimator

    # Pipeline: scaler + clf
    if hasattr(clf, "named_steps"):
        inner = clf.named_steps.get("clf", None)
        if inner is None or not hasattr(inner, "coef_"):
            return pd.DataFrame()
        coef = inner.coef_.ravel()
    else:
        if not hasattr(clf, "coef_"):
            return pd.DataFrame()
        coef = clf.coef_.ravel()

    df = pd.DataFrame({"gene": feat_cols, "coef": coef})
    df["abs_coef"] = df["coef"].abs()
    df = df.sort_values("abs_coef", ascending=False).head(topn).copy()
    df["direction"] = np.where(df["coef"] > 0, "↑ asociado a AD", "↓ asociado a AD")
    return df

def simple_de_pseudobulk(df: pd.DataFrame, top_genes: List[str], y_col: str = "y") -> pd.DataFrame:
    """
    DE simple en pseudobulk: logFC + t-test
    (ojo: esto NO sustituye modelos GLM (DESeq2/edgeR), pero sirve para priorizar).
    """
    from scipy.stats import ttest_ind

    y = df[y_col].astype(int).values
    g0 = df.loc[y == 0, top_genes]
    g1 = df.loc[y == 1, top_genes]

    out = []
    eps = 1e-8
    for gene in top_genes:
        a = g1[gene].astype(float).values
        b = g0[gene].astype(float).values
        # logFC en escala lineal -> log2(mean1/mean0)
        m1 = float(np.mean(a) + eps)
        m0 = float(np.mean(b) + eps)
        logfc = math.log(m1 / m0, 2)
        t, p = ttest_ind(a, b, equal_var=False, nan_policy="omit")
        out.append({"gene": gene, "log2FC_AD_vs_Control": logfc, "pvalue": float(p) if not np.isnan(p) else 1.0})
    res = pd.DataFrame(out).sort_values(["pvalue", "log2FC_AD_vs_Control"], ascending=[True, False])
    return res

def simulate_intervention(df: pd.DataFrame, model, feat_cols: np.ndarray, top_df: pd.DataFrame, delta: float = 0.25) -> pd.DataFrame:
    """
    Simulación in silico:
      - genes pro-AD (coef>0): reducimos expresión (1-delta)
      - genes anti-AD (coef<0): aumentamos expresión (1+delta)
    Reporta cambios en probabilidad media AD en el dataset (pseudobulk del mejor CT).
    """
    # Preparar X
    meta_cols = {"donor", "y", "n_cells", "celltype"}
    feats = [c for c in df.columns if c not in meta_cols]
    X = df[feats].astype(np.float32).values

    # Pred base
    p0 = model.predict_proba(X)[:, 1]
    base_mean = float(np.mean(p0))

    # genes a tocar (top genes)
    tg = top_df.copy()
    if tg.empty:
        return pd.DataFrame([{
            "escenario": "sin_coeficientes",
            "prob_media_AD_base": base_mean,
            "prob_media_AD_intervencion": base_mean,
            "delta": 0.0
        }])

    gene_to_idx = {g: i for i, g in enumerate(feats)}
    Xsim = X.copy()

    touched = 0
    for _, r in tg.iterrows():
        gene = str(r["gene"])
        if gene not in gene_to_idx:
            continue
        j = gene_to_idx[gene]
        coef = float(r["coef"])
        if coef > 0:
            Xsim[:, j] = Xsim[:, j] * (1.0 - delta)
        else:
            Xsim[:, j] = Xsim[:, j] * (1.0 + delta)
        touched += 1

    p1 = model.predict_proba(Xsim)[:, 1]
    sim_mean = float(np.mean(p1))
    return pd.DataFrame([{
        "escenario": f"intervencion_top{touched}_delta{delta}",
        "prob_media_AD_base": base_mean,
        "prob_media_AD_intervencion": sim_mean,
        "delta": sim_mean - base_mean
    }])

def df_to_html_table(df: pd.DataFrame, max_rows: int = 30) -> str:
    if df is None or df.empty:
        return "<p><i>(vacío)</i></p>"
    return df.head(max_rows).to_html(index=False, escape=True)

def write_report_html(path: str, ctx: Dict):
    html = f"""<!doctype html>
<html lang="es"><head><meta charset="utf-8"/>
<title>Informe Alzheimer — tun8</title>
<style>
body {{ font-family: Arial, sans-serif; margin: 24px; line-height: 1.35; }}
.small {{ color:#555; font-size: 0.95em; }}
.card {{ border:1px solid #ddd; border-radius:10px; padding:14px; margin:12px 0; }}
table {{ border-collapse: collapse; width: 100%; }}
th, td {{ border: 1px solid #ddd; padding: 6px; font-size: 0.95em; }}
th {{ background: #fafafa; }}
code {{ background:#f4f4f4; padding:2px 4px; border-radius:4px; }}
</style></head><body>

<h1>Informe Alzheimer — tun8 (automático, robusto)</h1>
<p class="small">Generado: {ctx["generated_at"]}</p>

<div class="card">
<h2>Resumen ejecutivo</h2>
<ul>
  <li><b>Entrada</b>: <code>{ctx["adata_path"]}</code></li>
  <li><b>Label</b>: <code>{ctx["label_col"]}</code> |
      <b>Donor</b>: <code>{ctx["donor_col"]}</code> |
      <b>Celltype</b>: <code>{ctx["celltype_col"]}</code></li>
  <li><b>Tokens POS</b>: <code>{", ".join(ctx["pos_tokens"])}</code></li>
  <li><b>Tokens NEG</b>: <code>{", ".join(ctx["neg_tokens"])}</code></li>
  <li><b>Min donantes/CT</b>: {ctx["min_donors_ct"]}</li>
  <li><b>Calibración</b>: {"sí" if ctx["calibrate"] else "no"}</li>
  <li><b>Mejor celltype</b>: <code>{ctx.get("best_celltype","N/A")}</code> |
      <b>AUC</b>: {ctx.get("best_auc_str","N/A")}</li>
</ul>
</div>

<div class="card">
<h2>Diagnóstico de etiquetas (cell-level)</h2>
<p><b>Top valores en la columna de etiqueta (normalizados):</b></p>
{ctx["top_values_html"]}
<p class="small">
Si ves que los valores reales no contienen tus tokens NEG/POS, ajusta <code>AD_C2S_NEG_SET</code> y/o <code>AD_C2S_POS_SET</code>.
</p>
</div>

<div class="card">
<h2>Donantes por clase (donor-level)</h2>
{ctx["donor_class_html"]}
</div>

<div class="card">
<h2>Donantes por celltype y clase (donor-level)</h2>
{ctx["donor_ct_html"]}
</div>

<div class="card">
<h2>AUC por celltype (split por donante)</h2>
{ctx["auc_ct_html"]}
</div>

<div class="card">
<h2>Top genes (modelo del mejor celltype)</h2>
{ctx["top_genes_html"]}
<p class="small">
<b>Interpretación:</b> estos genes son <i>asociativos</i>. Úsalos para generar hipótesis (rutas/targets) y luego validar experimentalmente.
</p>
</div>

<div class="card">
<h2>Diferencial simple (DE) en pseudobulk del mejor celltype</h2>
{ctx["de_html"]}
<p class="small">
Esto es una aproximación (t-test + logFC). Para DE “de verdad”, lo ideal es un GLM tipo DESeq2/edgeR (R) o un pipeline equivalente.
</p>
</div>

<div class="card">
<h2>Simulación in silico (intervención)</h2>
{ctx["sim_html"]}
<p class="small">
La simulación <b>no prueba causalidad</b>. Sirve para priorizar targets: si al “modular” genes el score baja consistentemente, es señal para diseñar experimentos.
</p>
</div>

<div class="card">
<h2>Recomendaciones (para subir AUC con rigor)</h2>
<ol>
<li><b>Etiquetado</b>: valida que AD vs Control esté bien definido (y evita tokens cortos ambiguos como “ad”).</li>
<li><b>Split por donante</b> siempre (ya lo hacemos). Repite 10 seeds y reporta media±IC.</li>
<li><b>Mejorar features</b>: en vez de usar todos los genes, prueba:
  <ul>
    <li>selección por DE (top 500-2000 por celltype),</li>
    <li>rutas/módulos (scores por pathway),</li>
    <li>corrección de covariables si existen (edad, sexo, región, batch).</li>
  </ul>
</li>
<li><b>Modelo</b>: prueba Elastic-Net (C y l1_ratio) con CV por donante.</li>
<li><b>Validación externa</b>: otro dataset snRNA (otra cohorte) para confirmar firmas.</li>
</ol>
</div>

<div class="card">
<h2>Archivos exportados</h2>
<ul>
{ctx["exports_html"]}
</ul>
</div>

</body></html>
"""
    with open(path, "w", encoding="utf-8") as f:
        f.write(html)

def donor_level_balance(obs: pd.DataFrame, y_cell: pd.Series, donor_col: str) -> pd.DataFrame:
    valid = ~y_cell.isna()
    df = pd.DataFrame({
        "donor": obs.loc[valid, donor_col].astype(str).values,
        "y": y_cell.loc[valid].astype(int).values
    })
    # etiqueta donor por mayoría
    donor_y = df.groupby("donor")["y"].mean().round().astype(int)
    vc = donor_y.value_counts()
    return pd.DataFrame({
        "clase": vc.index.astype(int),
        "n_donantes": vc.values
    }).sort_values("clase")

def main():
    global CFG
    sc, sp, ttest_ind, GroupShuffleSplit, StandardScaler, Pipeline, LogisticRegression, roc_auc_score, classification_report, CalibratedClassifierCV, tqdm = import_deps()
    CFG = load_config()
    ensure_dir(CFG.outdir)

    print(f"[carga] Cargando AnnData preprocesado: {CFG.adata_path}")
    adata = sc.read_h5ad(CFG.adata_path)

    print(f"[meta] label: {CFG.label_col} | donor: {CFG.donor_col} | celltype: {CFG.celltype_col}")
    obs = adata.obs

    # Diagnóstico de etiquetas
    y_cell, mapping, top_values = map_labels_series(obs[CFG.label_col], CFG.pos_tokens, CFG.neg_tokens)
    n_valid = int((~y_cell.isna()).sum())
    print(f"[label] Etiquetas válidas: {n_valid}/{adata.n_obs} | mapping={mapping}")

    # Guardar diagnóstico etiquetas
    diag_path = os.path.join(CFG.outdir, "diagnostico_etiquetas.csv")
    top_values.to_csv(diag_path, index=False, encoding="utf-8")

    # Balance por donante global
    donor_bal = donor_level_balance(obs, y_cell, CFG.donor_col)
    donor_bal_path = os.path.join(CFG.outdir, "donantes_por_clase.csv")
    donor_bal.to_csv(donor_bal_path, index=False, encoding="utf-8")

    # Pseudobulk donor×celltype
    print("[pseudobulk] Agregando donante×celltype ...")
    df_pb = build_pseudobulk(
        adata=adata,
        sp=sp,
        label_col=CFG.label_col,
        donor_col=CFG.donor_col,
        celltype_col=CFG.celltype_col,
        agg="mean",
        tqdm=tqdm
    )

    pb_path = os.path.join(CFG.outdir, "pseudobulk_donor_celltype.csv")
    df_pb.to_csv(pb_path, index=False, encoding="utf-8")

    # Diagnóstico donantes por celltype y clase
    ct_stats = eligible_celltypes(df_pb, CFG.min_donors_ct)
    ct_stats_path = os.path.join(CFG.outdir, "donantes_por_celltype_y_clase.csv")
    ct_stats.to_csv(ct_stats_path, index=False, encoding="utf-8")

    # Entrenar por celltype elegibles
    elig = ct_stats[ct_stats["elegible"] == True]["celltype"].astype(str).tolist()
    auc_rows = []
    best = {"celltype": None, "auc": -1, "model": None, "feat_cols": None, "df": None, "report": None}

    if len(elig) == 0:
        print("[aviso] No hay celltypes elegibles (ambas clases y min donantes). Fallback a pseudobulk por DONANTE (global).")
        # Pseudobulk por donor (global)
        df_global = build_pseudobulk(
            adata=adata,
            sp=sp,
            label_col=CFG.label_col,
            donor_col=CFG.donor_col,
            celltype_col=None,
            agg="mean",
            tqdm=tqdm
        )
        global_path = os.path.join(CFG.outdir, "pseudobulk_global_por_donante.csv")
        df_global.to_csv(global_path, index=False, encoding="utf-8")

        auc, rep, model, feat_cols, yte, pte, _ = train_eval_logreg(
            df_global, donor_col="donor", y_col="y",
            test_size=CFG.test_size, seed=CFG.seed, calibrate=CFG.calibrate
        )
        if auc is None:
            die("Dataset monoclase a nivel DONANTE. Revisa tokens POS/NEG o prueba otra etiqueta (AD_C2S_LABEL_COL).")

        auc_rows.append({
            "celltype": "GLOBAL_DONOR",
            "auc": auc,
            "n_samples": len(df_global),
            "n_donors": df_global["donor"].nunique(),
            "n_pos": int((df_global["y"] == 1).sum()),
            "n_neg": int((df_global["y"] == 0).sum())
        })
        best.update({"celltype": "GLOBAL_DONOR", "auc": auc, "model": model, "feat_cols": feat_cols, "df": df_global, "report": rep})
    else:
        print(f"[celltypes] Entrenando por celltype (elegibles={len(elig)}) ...")
        for ct in tqdm(elig, desc="[train] por celltype", unit="ct"):
            dfi = df_pb[df_pb["celltype"].astype(str) == str(ct)].copy()
            # Asegurar 2 clases
            if dfi["y"].nunique() < 2:
                continue
            auc, rep, model, feat_cols, yte, pte, _ = train_eval_logreg(
                dfi, donor_col="donor", y_col="y",
                test_size=CFG.test_size, seed=CFG.seed, calibrate=CFG.calibrate
            )
            if auc is None:
                continue
            auc_rows.append({
                "celltype": ct,
                "auc": auc,
                "n_samples": len(dfi),
                "n_donors": dfi["donor"].nunique(),
                "n_pos": int((dfi["y"] == 1).sum()),
                "n_neg": int((dfi["y"] == 0).sum())
            })
            if auc > best["auc"]:
                best.update({"celltype": ct, "auc": auc, "model": model, "feat_cols": feat_cols, "df": dfi, "report": rep})

    auc_df = pd.DataFrame(auc_rows).sort_values("auc", ascending=False)
    auc_path = os.path.join(CFG.outdir, "auc_por_celltype.csv")
    auc_df.to_csv(auc_path, index=False, encoding="utf-8")

    if best["celltype"] is None:
        die("No se pudo entrenar ningún modelo. Revisa etiquetas (tokens) o prueba otra columna de label.")

    print(f"[best] Mejor: {best['celltype']} | AUC={best['auc']:.4f}")

    # Top genes
    top_genes_df = top_genes_from_model(best["model"], best["feat_cols"], topn=CFG.topn_genes)
    top_path = os.path.join(CFG.outdir, "top_genes_mejor_modelo.csv")
    top_genes_df.to_csv(top_path, index=False, encoding="utf-8")

    # Pseudobulk del mejor CT
    best_pb_path = os.path.join(CFG.outdir, "pseudobulk_mejor_celltype.csv")
    best["df"].to_csv(best_pb_path, index=False, encoding="utf-8")

    # DE simple sobre top genes (si existen)
    if not top_genes_df.empty:
        genes_for_de = top_genes_df["gene"].astype(str).tolist()
        de_df = simple_de_pseudobulk(best["df"], genes_for_de, y_col="y")
    else:
        de_df = pd.DataFrame()

    de_path = os.path.join(CFG.outdir, "de_simple_mejor_celltype.csv")
    de_df.to_csv(de_path, index=False, encoding="utf-8")

    # Simulación in silico
    sim_df = simulate_intervention(best["df"], best["model"], best["feat_cols"], top_genes_df, delta=CFG.sim_delta)
    sim_path = os.path.join(CFG.outdir, "simulacion_in_silico.csv")
    sim_df.to_csv(sim_path, index=False, encoding="utf-8")

    # Informe HTML
    exports = [
        ("diagnostico_etiquetas.csv", diag_path),
        ("donantes_por_clase.csv", donor_bal_path),
        ("pseudobulk_donor_celltype.csv", pb_path),
        ("donantes_por_celltype_y_clase.csv", ct_stats_path),
        ("auc_por_celltype.csv", auc_path),
        ("top_genes_mejor_modelo.csv", top_path),
        ("pseudobulk_mejor_celltype.csv", best_pb_path),
        ("de_simple_mejor_celltype.csv", de_path),
        ("simulacion_in_silico.csv", sim_path),
    ]

    exports_html = "\n".join([f"<li><code>{os.path.basename(p)}</code> — <span class='small'>{p}</span></li>" for _, p in exports])

    report_path = os.path.join(CFG.outdir, "informe_alzheimer_tun8.html")

    ctx = {
        "generated_at": now_str(),
        "adata_path": CFG.adata_path,
        "label_col": CFG.label_col,
        "donor_col": CFG.donor_col,
        "celltype_col": CFG.celltype_col,
        "pos_tokens": CFG.pos_tokens,
        "neg_tokens": CFG.neg_tokens,
        "min_donors_ct": CFG.min_donors_ct,
        "calibrate": CFG.calibrate,
        "best_celltype": best["celltype"],
        "best_auc_str": f"{best['auc']:.4f}",
        "top_values_html": df_to_html_table(top_values, max_rows=30),
        "donor_class_html": df_to_html_table(donor_bal, max_rows=10),
        "donor_ct_html": df_to_html_table(ct_stats.drop(columns=["elegible"], errors="ignore"), max_rows=30),
        "auc_ct_html": df_to_html_table(auc_df, max_rows=30),
        "top_genes_html": df_to_html_table(top_genes_df, max_rows=50),
        "de_html": df_to_html_table(de_df, max_rows=50),
        "sim_html": df_to_html_table(sim_df, max_rows=20),
        "exports_html": exports_html,
    }

    write_report_html(report_path, ctx)

    # Guardar resumen JSON
    summary = {
        "generated_at": ctx["generated_at"],
        "best_celltype": best["celltype"],
        "best_auc": best["auc"],
        "calibrate": CFG.calibrate,
        "min_donors_ct": CFG.min_donors_ct,
        "pos_tokens": CFG.pos_tokens,
        "neg_tokens": CFG.neg_tokens,
        "report_path": report_path
    }
    with open(os.path.join(CFG.outdir, "summary.json"), "w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2, ensure_ascii=False)

    print("\n✅ tun8 completado.")
    print(f"   Reporte: {report_path}")
    print(f"   Carpeta: {CFG.outdir}")

if __name__ == "__main__":
    main()
