#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""tun5.py — Pipeline avanzado Alzheimer (pseudobulk + modelos por celltype + DE + simulación + reporte)

Este script está diseñado para resolver los problemas que has visto:
- Errores de indexado sparse con máscaras de pandas (Series.nonzero) -> FIX usando np.asarray(bool).
- “Monoclase” (solo AD o solo Control) -> diagnóstico exhaustivo + opciones para corregir tokens o forzar mapeo manual.
- Falta de celltypes con ambas clases -> selección automática + relajación de umbrales + fallback GLOBAL.
- Informe HTML extenso con todo lo relevante y pasos rigurosos de investigación.

Ejecución:
  (.venv) python tun5.py

Variables de entorno (opcional):
  AD_C2S_ADATA_PATH             Ruta a adata_pp.h5ad (default: ad_c2s_out\data_processed\adata_pp.h5ad)
  AD_C2S_OUTDIR                 Carpeta salida (default: ad_c2s_out\reports_advanced)
  AD_C2S_LABEL_COL              Columna etiqueta (default: Pathology)
  AD_C2S_DONOR_COL              Columna donante (default: ROSMAP_IndividualID)
  AD_C2S_CELLTYPE_COL           Columna celltype (default: RNA.Class)

  AD_C2S_POS_SET                tokens positivos separados por coma
  AD_C2S_NEG_SET                tokens negativos separados por coma
  AD_C2S_FORCE_LABEL_MAP_CSV    CSV opcional con mapeo manual por donante: donor,label (label en {0,1})

  AD_C2S_MIN_DONORS_PER_CT       mínimo donantes totales por celltype (default: 20)
  AD_C2S_MIN_PER_CLASS_PER_CT    mínimo donantes por clase dentro de celltype (default: 8)

  AD_C2S_CV_REPEATS              repeticiones CV (default: 10)
  AD_C2S_CV_SPLITS               folds por repetición (default: 5)

  AD_C2S_TOPN_GENES              top genes para tablas/ranking (default: 50)
  AD_C2S_PRIOR_AD                prior P(AD) para Bayes (default: 0.5)

  AD_C2S_INTERV_DELTA            delta aplicado en simulación (en unidades de X) (default: 0.25)

NOTA: esto NO es una “cura”. Es un sistema para generar hipótesis biológicas y priorizar targets a validar.
"""

from __future__ import annotations

import os
import sys
import json
import math
import time
import warnings
from dataclasses import dataclass
from typing import Dict, List, Tuple, Optional

import numpy as np
import pandas as pd
from tqdm import tqdm

import matplotlib.pyplot as plt

from sklearn.model_selection import RepeatedStratifiedKFold
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import Pipeline
from sklearn.linear_model import LogisticRegression
from sklearn.naive_bayes import GaussianNB
from sklearn.metrics import roc_auc_score

from scipy import sparse
from scipy.stats import ttest_ind


# ---------------- utilidades ----------------

def die(msg: str, code: int = 1) -> None:
    print("\n[ERROR] " + msg + "\n", file=sys.stderr)
    raise SystemExit(code)

def info(msg: str) -> None:
    print(msg, flush=True)

def env(key: str, default: str) -> str:
    return os.environ.get(key, default)

def env_int(key: str, default: int) -> int:
    try:
        return int(os.environ.get(key, str(default)))
    except Exception:
        return default

def env_float(key: str, default: float) -> float:
    try:
        return float(os.environ.get(key, str(default)))
    except Exception:
        return default

def parse_token_set(s: str) -> List[str]:
    parts = [p.strip().lower() for p in s.split(",") if p.strip()]
    seen, out = set(), []
    for p in parts:
        if p not in seen:
            out.append(p)
            seen.add(p)
    return out

def safe_str(x) -> str:
    return "" if x is None else str(x)

def normalize_label_text(x: str) -> str:
    x = safe_str(x).strip().lower()
    return x.replace("-", "_").replace(" ", "_")

def bh_fdr(pvals: np.ndarray) -> np.ndarray:
    p = np.asarray(pvals, dtype=float)
    n = p.size
    order = np.argsort(p)
    out = np.empty(n, dtype=float)
    prev = 1.0
    for i in range(n - 1, -1, -1):
        idx = order[i]
        rank = i + 1
        val = p[idx] * n / rank
        if val > prev:
            val = prev
        prev = val
        out[idx] = min(val, 1.0)
    return out


# ---------------- carga AnnData ----------------

def load_anndata(path: str):
    try:
        import scanpy as sc
    except Exception as e:
        die(f"Falta scanpy. Instala dependencias. Detalle: {e}")
    if not os.path.exists(path):
        die(f"No existe el archivo AnnData: {path}")
    info(f"[carga] Cargando AnnData preprocesado: {path}")
    return sc.read_h5ad(path)


# ---------------- etiquetado robusto ----------------

@dataclass
class LabelingResult:
    y_cell: np.ndarray
    y_name: str
    mapping: Dict[str, int]
    top_values: pd.DataFrame
    pos_hits: List[str]
    neg_hits: List[str]
    monoclase: bool

def _token_hit(text: str, token: str) -> bool:
    import re
    token = re.escape(token)
    return re.search(rf"(^|[_\W]){token}([_\W]|$)", text) is not None

def map_labels(adata, label_col: str,
               pos_tokens: List[str],
               neg_tokens: List[str],
               force_map_csv: Optional[str] = None,
               donor_col: Optional[str] = None) -> LabelingResult:

    if label_col not in adata.obs.columns:
        die(f"La columna de etiqueta '{label_col}' no existe. Ejemplos: {list(adata.obs.columns)[:25]}")
    ser = adata.obs[label_col].astype(str)

    vc = ser.value_counts(dropna=False).head(25)
    top_df = pd.DataFrame({"valor": vc.index.astype(str), "conteo": vc.values})
    top_df["%"] = (top_df["conteo"] / len(ser) * 100.0).round(3)

    mapping_used = {}
    pos_hits, neg_hits = [], []

    if force_map_csv:
        if not donor_col or donor_col not in adata.obs.columns:
            die("AD_C2S_FORCE_LABEL_MAP_CSV requiere AD_C2S_DONOR_COL válido.")
        if not os.path.exists(force_map_csv):
            die(f"No existe AD_C2S_FORCE_LABEL_MAP_CSV: {force_map_csv}")
        df_map = pd.read_csv(force_map_csv)
        if not {"donor", "label"}.issubset(df_map.columns):
            die("CSV manual debe tener columnas: donor,label")
        d2y = {str(d): int(y) for d, y in zip(df_map["donor"], df_map["label"])}
        donors = adata.obs[donor_col].astype(str).values
        y = np.array([d2y.get(d, -1) for d in donors], dtype=int)
        mapping_used = {"manual_csv": 1}
    else:
        text = ser.map(normalize_label_text).values
        y = np.full(len(text), -1, dtype=int)

        for i, t in enumerate(text):
            hit_neg = any(_token_hit(t, tok) for tok in neg_tokens)
            hit_pos = any(_token_hit(t, tok) for tok in pos_tokens)

            # regla anti-trampa: nonad/noad/no_ad/non_ad => NEG, aunque contenga 'ad'
            if _token_hit(t, "nonad") or _token_hit(t, "noad") or _token_hit(t, "no_ad") or _token_hit(t, "non_ad"):
                hit_neg, hit_pos = True, False

            if hit_pos and not hit_neg:
                y[i] = 1
                if len(pos_hits) < 20:
                    pos_hits.append(ser.iloc[i])
            elif hit_neg and not hit_pos:
                y[i] = 0
                if len(neg_hits) < 20:
                    neg_hits.append(ser.iloc[i])
            else:
                y[i] = -1

        mapping_used = {"control_like": 0, "ad_like": 1}

    valid = y >= 0
    y_valid = y[valid]
    monoclase = (len(np.unique(y_valid)) < 2) if len(y_valid) else True

    return LabelingResult(
        y_cell=y,
        y_name=label_col,
        mapping=mapping_used,
        top_values=top_df,
        pos_hits=pos_hits,
        neg_hits=neg_hits,
        monoclase=monoclase,
    )


# ---------------- pseudobulk ----------------

def _ensure_csr(X):
    if sparse.issparse(X):
        return X.tocsr()
    return sparse.csr_matrix(X)

def build_pseudobulk_donor_celltype(adata, y_cell: np.ndarray,
                                    donor_col: str, celltype_col: str,
                                    min_cells_per_group: int = 50) -> pd.DataFrame:
    if donor_col not in adata.obs.columns:
        die(f"No existe donor_col '{donor_col}' en adata.obs")
    if celltype_col not in adata.obs.columns:
        die(f"No existe celltype_col '{celltype_col}' en adata.obs")

    X = _ensure_csr(adata.X)
    genes = adata.var_names.astype(str).tolist()

    donors = adata.obs[donor_col].astype(str).values
    cts = adata.obs[celltype_col].astype(str).values

    valid_mask = np.asarray(y_cell >= 0, dtype=bool)  # FIX: evita Series.nonzero
    donors = donors[valid_mask]
    cts = cts[valid_mask]
    yv = y_cell[valid_mask]
    Xv = X[valid_mask]

    group_keys = pd.Series(donors) + "||" + pd.Series(cts)
    gids, uniques = pd.factorize(group_keys, sort=False)
    n_groups = len(uniques)

    info(f"[pseudobulk] Agregando grupos donante×celltype: {n_groups} ...")
    rows = []
    for g in tqdm(range(n_groups), desc="[pseudobulk] grupos", unit="grupo"):
        idx = np.where(gids == g)[0]
        if idx.size < min_cells_per_group:
            continue
        donor, ct = uniques[g].split("||", 1)
        yg = yv[idx]
        # si un grupo mezcla clases, se descarta para evitar contaminación
        if len(np.unique(yg)) > 1:
            continue
        y = int(yg[0])
        sub = Xv[idx]
        mean_vec = np.asarray(sub.mean(axis=0)).ravel()
        rows.append([donor, ct, y, int(idx.size), *mean_vec.tolist()])

    if not rows:
        die("No se pudo construir ningún pseudobulk (revisa columnas y min_cells_per_group).")

    cols = ["donor", "celltype", "y", "n_cells"] + genes
    return pd.DataFrame(rows, columns=cols)

def build_pseudobulk_donor_only(df_pb: pd.DataFrame, genes: List[str]) -> pd.DataFrame:
    rows = []
    for donor, g in df_pb.groupby("donor"):
        ys = g["y"].unique()
        if len(ys) != 1:
            continue
        y = int(ys[0])
        w = g["n_cells"].values.astype(float)
        X = g[genes].values.astype(float)
        mean_vec = np.average(X, axis=0, weights=w)
        rows.append([donor, "GLOBAL", y, int(w.sum()), *mean_vec.tolist()])
    cols = ["donor", "celltype", "y", "n_cells"] + genes
    return pd.DataFrame(rows, columns=cols)


# ---------------- diagnóstico celltypes ----------------

def donor_balance_by_celltype(df_pb: pd.DataFrame) -> pd.DataFrame:
    tmp = (df_pb.groupby(["celltype", "y"])["donor"]
           .nunique()
           .reset_index(name="n_donors"))
    pivot = tmp.pivot_table(index="celltype", columns="y", values="n_donors", fill_value=0)
    pivot.columns = [f"donantes_{'control' if c==0 else 'AD'}" for c in pivot.columns]
    pivot["donantes_total"] = pivot.sum(axis=1)
    return pivot.reset_index()

def pick_eligible_celltypes(balance: pd.DataFrame, min_total: int, min_per_class: int) -> List[str]:
    eligible = []
    for _, r in balance.iterrows():
        n0 = int(r.get("donantes_control", 0))
        n1 = int(r.get("donantes_AD", 0))
        nt = int(r.get("donantes_total", n0 + n1))
        if nt >= min_total and n0 >= min_per_class and n1 >= min_per_class:
            eligible.append(r["celltype"])
    return eligible


# ---------------- entrenamiento y AUC con IC ----------------

def auc_ci(values: List[float]) -> Tuple[float, float, float]:
    arr = np.array(values, dtype=float)
    m = float(np.mean(arr)) if arr.size else float("nan")
    lo = float(np.percentile(arr, 2.5)) if arr.size else float("nan")
    hi = float(np.percentile(arr, 97.5)) if arr.size else float("nan")
    return m, lo, hi

@dataclass
class ModelResult:
    celltype: str
    auc_logreg_mean: float
    auc_logreg_ci95: Tuple[float, float]
    auc_nb_mean: float
    auc_nb_ci95: Tuple[float, float]
    n_samples: int
    n_donors: int
    class_counts: Dict[int, int]

def train_eval_celltype(df_pb: pd.DataFrame, genes: List[str], celltype: str,
                        repeats: int, splits: int, random_state: int = 42) -> ModelResult:
    df = df_pb[df_pb["celltype"] == celltype].copy()
    y = df["y"].astype(int).values
    X = df[genes].values.astype(np.float32)

    uniq = np.unique(y)
    if uniq.size < 2:
        cc = {int(uniq[0]): len(df)} if uniq.size else {}
        return ModelResult(celltype, float("nan"), (float("nan"), float("nan")),
                           float("nan"), (float("nan"), float("nan")),
                           len(df), df["donor"].nunique(), cc)

    logreg = Pipeline([
        ("scaler", StandardScaler(with_mean=True, with_std=True)),
        ("clf", LogisticRegression(
            solver="lbfgs",
            max_iter=8000,
            class_weight="balanced",
            C=1.0
        ))
    ])
    nb = Pipeline([
        ("scaler", StandardScaler(with_mean=True, with_std=True)),
        ("clf", GaussianNB())
    ])

    rkf = RepeatedStratifiedKFold(n_splits=splits, n_repeats=repeats, random_state=random_state)
    auc_lr, auc_nb = [], []
    for tr, te in rkf.split(X, y):
        Xtr, Xte = X[tr], X[te]
        ytr, yte = y[tr], y[te]

        logreg.fit(Xtr, ytr)
        auc_lr.append(roc_auc_score(yte, logreg.predict_proba(Xte)[:, 1]))

        nb.fit(Xtr, ytr)
        auc_nb.append(roc_auc_score(yte, nb.predict_proba(Xte)[:, 1]))

    mlr, llr, hlr = auc_ci(auc_lr)
    mnb, lnb, hnb = auc_ci(auc_nb)
    cc = {int(k): int(v) for k, v in zip(*np.unique(y, return_counts=True))}
    return ModelResult(celltype, mlr, (llr, hlr), mnb, (lnb, hnb), len(df), df["donor"].nunique(), cc)

def fit_final_logreg(df_pb: pd.DataFrame, genes: List[str], celltype: str):
    df = df_pb[df_pb["celltype"] == celltype].copy()
    y = df["y"].astype(int).values
    X = df[genes].values.astype(np.float32)
    pipe = Pipeline([
        ("scaler", StandardScaler(with_mean=True, with_std=True)),
        ("clf", LogisticRegression(
            solver="lbfgs", max_iter=12000, class_weight="balanced", C=1.0
        ))
    ])
    pipe.fit(X, y)
    return pipe, df


# ---------------- DE + volcano ----------------

def differential_expression_ttest(df_ct: pd.DataFrame, genes: List[str]) -> pd.DataFrame:
    X = df_ct[genes].values.astype(np.float32)
    y = df_ct["y"].astype(int).values
    X0 = X[y == 0]
    X1 = X[y == 1]
    if X0.shape[0] < 2 or X1.shape[0] < 2:
        die("DE requiere >=2 muestras por clase en pseudobulk.")

    m0 = X0.mean(axis=0)
    m1 = X1.mean(axis=0)
    logfc = m1 - m0

    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        _, p = ttest_ind(X1, X0, axis=0, equal_var=False, nan_policy="omit")
    p = np.nan_to_num(p, nan=1.0, posinf=1.0, neginf=1.0)
    q = bh_fdr(p)

    df = pd.DataFrame({
        "gene": genes,
        "mean_control": m0,
        "mean_ad": m1,
        "logFC_ad_minus_control": logfc,
        "pval": p,
        "qval": q
    }).sort_values("qval", ascending=True)
    return df

def volcano_plot(df_de: pd.DataFrame, out_png: str, topn: int = 15):
    df = df_de.copy()
    df["neglog10p"] = -np.log10(np.clip(df["pval"].values, 1e-300, 1.0))

    plt.figure(figsize=(10, 6))
    plt.scatter(df["logFC_ad_minus_control"].values, df["neglog10p"].values, s=10, alpha=0.6)
    plt.xlabel("logFC (AD - Control)")
    plt.ylabel("-log10(p)")
    plt.title("Volcano plot (DE pseudobulk)")

    top = df.head(topn)
    for _, r in top.iterrows():
        plt.text(r["logFC_ad_minus_control"], r["neglog10p"], r["gene"], fontsize=8)

    plt.tight_layout()
    plt.savefig(out_png, dpi=160)
    plt.close()


# ---------------- intervención in silico ----------------

def simulate_intervention(pipe, df_ct: pd.DataFrame, genes: List[str],
                          df_de: pd.DataFrame, delta: float, topn: int = 25) -> pd.DataFrame:
    X = df_ct[genes].values.astype(np.float32)
    y = df_ct["y"].astype(int).values
    X_ad = X[y == 1]
    if X_ad.shape[0] < 3:
        die("Simulación requiere al menos 3 muestras AD en pseudobulk.")

    base = pipe.predict_proba(X_ad)[:, 1]
    base_mean = float(base.mean())

    df_de2 = df_de.set_index("gene")
    pro = df_de[df_de["logFC_ad_minus_control"] > 0].head(topn)["gene"].tolist()
    anti = df_de[df_de["logFC_ad_minus_control"] < 0].head(topn)["gene"].tolist()

    gene_to_idx = {g: i for i, g in enumerate(genes)}
    rows = []

    def eval_gene(g: str, direction: str) -> Optional[float]:
        i = gene_to_idx.get(g)
        if i is None:
            return None
        X_mod = X_ad.copy()
        if direction == "down":
            X_mod[:, i] -= delta
        else:
            X_mod[:, i] += delta
        p = pipe.predict_proba(X_mod)[:, 1]
        return float(p.mean() - base_mean)

    for g in pro:
        d = eval_gene(g, "down")
        if d is None:
            continue
        rows.append({
            "gene": g,
            "accion": f"↓ {g} (bajar)",
            "grupo": "pro-AD",
            "logFC": float(df_de2.loc[g, "logFC_ad_minus_control"]),
            "qval": float(df_de2.loc[g, "qval"]),
            "delta_prob_media": d
        })

    for g in anti:
        d = eval_gene(g, "up")
        if d is None:
            continue
        rows.append({
            "gene": g,
            "accion": f"↑ {g} (subir)",
            "grupo": "anti-AD",
            "logFC": float(df_de2.loc[g, "logFC_ad_minus_control"]),
            "qval": float(df_de2.loc[g, "qval"]),
            "delta_prob_media": d
        })

    out = pd.DataFrame(rows)
    if not out.empty:
        out = out.sort_values("delta_prob_media", ascending=True)
    return out


# ---------------- Bayes por donante ----------------

def donor_posterior_bayes(df_pb: pd.DataFrame, pipe_by_ct: Dict[str, object],
                          genes: List[str], prior_ad: float = 0.5) -> pd.DataFrame:
    prior_odds = prior_ad / max(1e-12, (1.0 - prior_ad))
    rows = []
    for donor, g in df_pb.groupby("donor"):
        log_odds = math.log(prior_odds)
        used = 0
        for _, r in g.iterrows():
            ct = r["celltype"]
            model = pipe_by_ct.get(ct)
            if model is None:
                continue
            x = r[genes].values.astype(np.float32).reshape(1, -1)
            p = float(model.predict_proba(x)[0, 1])
            p = min(max(p, 1e-6), 1 - 1e-6)
            log_odds += math.log(p / (1.0 - p))
            used += 1

        post_odds = math.exp(log_odds) if used else prior_odds
        post = post_odds / (1.0 + post_odds)
        y_true = int(g["y"].mode().iloc[0]) if "y" in g else -1
        rows.append({
            "donor": donor,
            "y_true": y_true,
            "n_muestras_usadas": used,
            "posterior_P_AD": float(post)
        })
    return pd.DataFrame(rows).sort_values("posterior_P_AD", ascending=False)


# ---------------- reporte HTML (extenso) ----------------

def df_to_html_table(df: pd.DataFrame, max_rows: int = 40) -> str:
    d = df.copy()
    if len(d) > max_rows:
        d = d.head(max_rows)
    return d.to_html(index=False, escape=True)

def write_html_report(out_html: str,
                      meta: Dict,
                      label_res: LabelingResult,
                      balance: pd.DataFrame,
                      auc_table: pd.DataFrame,
                      best_ct: str,
                      top_genes: Optional[pd.DataFrame],
                      de_head: Optional[pd.DataFrame],
                      volcano_png: Optional[str],
                      intervention_head: Optional[pd.DataFrame],
                      donor_post: Optional[pd.DataFrame],
                      notes: str) -> None:

    now = time.strftime("%Y-%m-%d %H:%M:%S")
    style = """
    body { font-family: Arial, sans-serif; margin: 24px; }
    h1 { margin-bottom: 6px; }
    h2 { margin-top: 28px; border-bottom: 1px solid #ddd; padding-bottom: 6px; }
    table { border-collapse: collapse; width: 100%; margin: 10px 0; }
    th, td { border: 1px solid #ddd; padding: 6px 8px; font-size: 12px; }
    th { background: #f5f5f5; }
    pre { background:#111; color:#eee; padding:12px; overflow:auto; }
    .small { color: #555; font-size: 12px; }
    """

    acciones = """<ol>
<li>Abre este informe y mira los <b>Top valores</b> en la columna de etiqueta: si no existen controles, el dataset/columna no sirve para AD vs Control.</li>
<li>Si todos los donantes quedan como AD, ajusta <code>AD_C2S_NEG_SET</code> con los textos reales: <code>NoAD, Normal, Cognitively normal, NCI</code>, etc.</li>
<li>Si <code>Pathology</code> no es buena etiqueta, prueba otra con <code>AD_C2S_LABEL_COL</code>: <code>diagnosis, Dx, braak, cerad, cogdx</code>, etc.</li>
<li>Comprueba si el dataset cargado contiene controles (puede ser un subset filtrado solo AD).</li>
<li>Forzar etiquetado manual: exporta donante→label, edita a mano y pásalo como <code>AD_C2S_FORCE_LABEL_MAP_CSV</code>.</li>
<li>Para entrenar por celltype: necesitas donantes AD y Control dentro del mismo celltype (en pseudobulk).</li>
</ol>"""

    siguientes = """<div style='white-space:pre-wrap'>
NOTA IMPORTANTE:
AUC ~0.55–0.65 no es “cura”, es un clasificador débil/moderado. Lo útil es generar hipótesis y validarlas.

Plan científico (accionable):

1) Etiquetado impecable (sin esto, todo lo demás es ruido)
2) Pseudobulk por donante×celltype + diferencial (DE) por celltype
3) Rutas y módulos (GO/Reactome/KEGG): agrupar en módulos biológicos
4) Priorización de targets: combinar DE + pesos del modelo + estabilidad por CV
5) Validación cruzada fuerte (por donante/cohorte) + intervalos de confianza
6) Validación externa con otra cohorte snRNA
7) De modelo → hipótesis experimental (causalidad):
   - iPSC microglía/astro/neuronas + CRISPRi/a en top genes
   - co-cultivos / organoides
   - proteómica / inmuno para confirmar ruta
8) Traducción a intervención:
   - reposicionamiento de fármacos (targets/rutas) y pruebas in vitro/in vivo
</div>"""

    volcano_html = ""
    if volcano_png and os.path.exists(volcano_png):
        volcano_html = f"<p><img src='{os.path.basename(volcano_png)}' style='max-width:100%; border:1px solid #ddd;'/></p>"

    html = f"""<!doctype html>
<html lang='es'>
<head>
  <meta charset='utf-8'/>
  <title>Informe Alzheimer (tun5)</title>
  <style>{style}</style>
</head>
<body>
  <h1>Informe avanzado Alzheimer — tun5</h1>
  <p class='small'>Fecha: {now}</p>

  <h2>Resumen</h2>
  <ul>
    <li><b>AnnData</b>: {meta.get('adata_path','')}</li>
    <li><b>células</b>: {meta.get('n_cells')}</li>
    <li><b>genes</b>: {meta.get('n_genes')}</li>
    <li><b>X sparse</b>: {meta.get('x_sparse')}</li>
    <li><b>columnas</b>: label={meta.get('label_col')} | donor={meta.get('donor_col')} | celltype={meta.get('celltype_col')}</li>
  </ul>

  <h2>Diagnóstico de etiqueta (label)</h2>
  <p>POS (AD): {', '.join(meta.get('pos_tokens',[]))}</p>
  <p>NEG (Control): {', '.join(meta.get('neg_tokens',[]))}</p>
  <h3>Top valores en label</h3>
  {df_to_html_table(label_res.top_values, 25)}
  <p><b>Monoclase:</b> {'SI' if label_res.monoclase else 'NO'}</p>

  <h2>Donantes por celltype y clase</h2>
  {df_to_html_table(balance.sort_values('donantes_total', ascending=False), 60)}

  <h2>AUC por celltype</h2>
  {df_to_html_table(auc_table.sort_values('auc_logreg_mean', ascending=False), 60)}
  <p><b>Mejor celltype:</b> {safe_str(best_ct)}</p>

  <h2>Genes más relevantes (pesos del modelo)</h2>
  {df_to_html_table(top_genes if top_genes is not None else pd.DataFrame({'info':['No disponible']}), 80)}

  <h2>DE (diferencial) — mejor celltype</h2>
  {df_to_html_table(de_head if de_head is not None else pd.DataFrame({'info':['No disponible']}), 50)}
  {volcano_html}

  <h2>Simulación in silico de intervención (proxy)</h2>
  {df_to_html_table(intervention_head if intervention_head is not None else pd.DataFrame({'info':['No disponible']}), 80)}

  <h2>Posterior Bayes por donante</h2>
  {df_to_html_table(donor_post if donor_post is not None else pd.DataFrame({'info':['No disponible']}), 60)}

  <h2>Acciones recomendadas si tu dataset queda monoclase</h2>
  {acciones}

  <h2>Siguientes pasos científicos (rigurosos) para avanzar</h2>
  {siguientes}

  <h2>Notas de ejecución</h2>
  <pre>{notes}</pre>
</body>
</html>
"""

    with open(out_html, "w", encoding="utf-8") as f:
        f.write(html)


# ---------------- main ----------------

def main():
    ADATA_PATH = env("AD_C2S_ADATA_PATH", r"ad_c2s_out\data_processed\adata_pp.h5ad")
    OUTDIR = env("AD_C2S_OUTDIR", r"ad_c2s_out\reports_advanced")
    LABEL_COL = env("AD_C2S_LABEL_COL", "Pathology")
    DONOR_COL = env("AD_C2S_DONOR_COL", "ROSMAP_IndividualID")
    CELLTYPE_COL = env("AD_C2S_CELLTYPE_COL", "RNA.Class")

    POS_SET = parse_token_set(env("AD_C2S_POS_SET", "ad,alz,alzheimer,earlyad,latead"))
    NEG_SET = parse_token_set(env("AD_C2S_NEG_SET", "control,ctl,healthy,nonad,noad,no_ad,non_ad,normal,nci,cognitively_normal"))

    FORCE_MAP_CSV = os.environ.get("AD_C2S_FORCE_LABEL_MAP_CSV", None)

    MIN_DONORS_PER_CT = env_int("AD_C2S_MIN_DONORS_PER_CT", 20)
    MIN_PER_CLASS = env_int("AD_C2S_MIN_PER_CLASS_PER_CT", 8)
    CV_REPEATS = env_int("AD_C2S_CV_REPEATS", 10)
    CV_SPLITS = env_int("AD_C2S_CV_SPLITS", 5)
    TOPN = env_int("AD_C2S_TOPN_GENES", 50)
    PRIOR_AD = env_float("AD_C2S_PRIOR_AD", 0.5)
    DELTA = env_float("AD_C2S_INTERV_DELTA", 0.25)

    os.makedirs(OUTDIR, exist_ok=True)

    adata = load_anndata(ADATA_PATH)
    info(f"[meta] label: {LABEL_COL} | donor: {DONOR_COL} | celltype: {CELLTYPE_COL}")

    meta = dict(
        adata_path=ADATA_PATH,
        label_col=LABEL_COL,
        donor_col=DONOR_COL,
        celltype_col=CELLTYPE_COL,
        n_cells=int(adata.n_obs),
        n_genes=int(adata.n_vars),
        x_sparse=bool(sparse.issparse(adata.X)),
        pos_tokens=POS_SET,
        neg_tokens=NEG_SET,
    )

    label_res = map_labels(adata, LABEL_COL, POS_SET, NEG_SET, force_map_csv=FORCE_MAP_CSV, donor_col=DONOR_COL)
    valid = (label_res.y_cell >= 0)
    info(f"[label] Etiquetas válidas: {valid.sum()}/{len(valid)} | mapping={label_res.mapping}")

    if valid.sum() < 1000:
        die("Muy pocas células etiquetadas. Ajusta tokens POS/NEG o usa mapeo manual por donante.")

    df_pb = build_pseudobulk_donor_celltype(adata, label_res.y_cell, DONOR_COL, CELLTYPE_COL, min_cells_per_group=50)
    genes = adata.var_names.astype(str).tolist()

    balance = donor_balance_by_celltype(df_pb)
    diag_csv = os.path.join(OUTDIR, "diagnostico_donantes_por_celltype.csv")
    balance.to_csv(diag_csv, index=False, encoding="utf-8")
    info(f"[diag] Guardado diagnóstico: {diag_csv}")

    notes = []
    notes.append(f"MIN_DONORS_PER_CT={MIN_DONORS_PER_CT}, MIN_PER_CLASS={MIN_PER_CLASS}, CV_REPEATS={CV_REPEATS}, CV_SPLITS={CV_SPLITS}")

    eligible = pick_eligible_celltypes(balance, MIN_DONORS_PER_CT, MIN_PER_CLASS)

    # relaja automáticamente si hace falta
    if not eligible:
        for mt, mp in [(12, 6), (10, 5), (8, 4), (6, 3), (4, 2), (2, 1)]:
            eligible = pick_eligible_celltypes(balance, mt, mp)
            notes.append(f"Auto-relax: min_total={mt}, min_per_class={mp} -> elegibles={len(eligible)}")
            if eligible:
                break

    auc_rows = []
    pipe_by_ct: Dict[str, object] = {}
    best_ct = "GLOBAL"
    top_genes = None
    de_head = None
    volcano_png = None
    intervention_head = None
    donor_post = None

    if eligible:
        info(f"[celltypes] Elegibles: {eligible}")
        for ct in tqdm(eligible, desc="[train] por celltype", unit="ct"):
            res = train_eval_celltype(df_pb, genes, ct, repeats=CV_REPEATS, splits=CV_SPLITS)
            auc_rows.append({
                "celltype": ct,
                "auc_logreg_mean": res.auc_logreg_mean,
                "auc_logreg_ci95_lo": res.auc_logreg_ci95[0],
                "auc_logreg_ci95_hi": res.auc_logreg_ci95[1],
                "auc_nb_mean": res.auc_nb_mean,
                "auc_nb_ci95_lo": res.auc_nb_ci95[0],
                "auc_nb_ci95_hi": res.auc_nb_ci95[1],
                "n_samples": res.n_samples,
                "n_donors": res.n_donors,
                "class_counts": json.dumps(res.class_counts),
            })

        auc_table = pd.DataFrame(auc_rows)
        auc_table.to_csv(os.path.join(OUTDIR, "auc_por_celltype.csv"), index=False, encoding="utf-8")

        auc_sorted = auc_table.sort_values("auc_logreg_mean", ascending=False)
        best_ct = auc_sorted.iloc[0]["celltype"]
        info(f"[best] Mejor celltype: {best_ct} (según AUC LogReg)")

        # fit finales (para Bayes y para ranking)
        for ct in eligible:
            pipe, _ = fit_final_logreg(df_pb, genes, ct)
            pipe_by_ct[ct] = pipe

        best_pipe = pipe_by_ct[best_ct]
        df_best = df_pb[df_pb["celltype"] == best_ct].copy()

        # top genes por coeficientes
        coef = best_pipe.named_steps["clf"].coef_.ravel()
        top_idx = np.argsort(np.abs(coef))[::-1][:TOPN]
        top_genes = pd.DataFrame({"gene": np.array(genes)[top_idx], "weight": coef[top_idx]})
        top_genes.to_csv(os.path.join(OUTDIR, f"mejores_genes_{best_ct}.csv"), index=False, encoding="utf-8")

        # DE + volcano
        df_de = differential_expression_ttest(df_best, genes)
        df_de.to_csv(os.path.join(OUTDIR, f"de_{best_ct}.csv"), index=False, encoding="utf-8")
        volcano_png = os.path.join(OUTDIR, f"volcano_{best_ct}.png")
        volcano_plot(df_de, volcano_png, topn=15)
        de_head = df_de.head(50)

        # intervención
        df_interv = simulate_intervention(best_pipe, df_best, genes, df_de, delta=DELTA, topn=25)
        df_interv.to_csv(os.path.join(OUTDIR, f"intervenciones_in_silico_{best_ct}.csv"), index=False, encoding="utf-8")
        intervention_head = df_interv.head(80)

        # Bayes por donante
        donor_post = donor_posterior_bayes(df_pb, pipe_by_ct, genes, prior_ad=PRIOR_AD)
        donor_post.to_csv(os.path.join(OUTDIR, "donor_posterior_bayes.csv"), index=False, encoding="utf-8")

    else:
        # fallback GLOBAL
        info("[aviso] No hay celltypes balanceados. Fallback GLOBAL (donante).")

        df_global = build_pseudobulk_donor_only(df_pb, genes)
        if df_global["y"].nunique() < 2:
            auc_table = pd.DataFrame([{
                "celltype": "GLOBAL",
                "auc_logreg_mean": np.nan,
                "auc_logreg_ci95_lo": np.nan,
                "auc_logreg_ci95_hi": np.nan,
                "auc_nb_mean": np.nan,
                "auc_nb_ci95_lo": np.nan,
                "auc_nb_ci95_hi": np.nan,
                "n_samples": len(df_global),
                "n_donors": df_global["donor"].nunique(),
                "class_counts": json.dumps({int(k): int(v) for k, v in zip(*np.unique(df_global["y"].values, return_counts=True))}),
                "nota": "MONOCLASE a nivel donante: revisa tokens o usa mapeo manual."
            }])
            auc_table.to_csv(os.path.join(OUTDIR, "auc_por_celltype.csv"), index=False, encoding="utf-8")
            report_html = os.path.join(OUTDIR, "informe_alzheimer_tun5.html")
            write_html_report(report_html, meta, label_res, balance, auc_table, "GLOBAL",
                              top_genes=None, de_head=None, volcano_png=None,
                              intervention_head=None, donor_post=None,
                              notes="\n".join(notes + ["GLOBAL monoclase: no se entrena."]))
            die("Dataset monoclase a nivel DONANTE. Abre el informe HTML y corrige tokens/label o usa mapeo manual.")
        else:
            # entrenar global
            res = train_eval_celltype(df_global, genes, "GLOBAL", repeats=CV_REPEATS, splits=CV_SPLITS)
            auc_table = pd.DataFrame([{
                "celltype": "GLOBAL",
                "auc_logreg_mean": res.auc_logreg_mean,
                "auc_logreg_ci95_lo": res.auc_logreg_ci95[0],
                "auc_logreg_ci95_hi": res.auc_logreg_ci95[1],
                "auc_nb_mean": res.auc_nb_mean,
                "auc_nb_ci95_lo": res.auc_nb_ci95[0],
                "auc_nb_ci95_hi": res.auc_nb_ci95[1],
                "n_samples": res.n_samples,
                "n_donors": res.n_donors,
                "class_counts": json.dumps(res.class_counts),
                "nota": "Fallback GLOBAL por falta de celltypes balanceados."
            }])
            auc_table.to_csv(os.path.join(OUTDIR, "auc_por_celltype.csv"), index=False, encoding="utf-8")

            pipe, df_fit = fit_final_logreg(df_global, genes, "GLOBAL")
            pipe_by_ct = {"GLOBAL": pipe}

            coef = pipe.named_steps["clf"].coef_.ravel()
            top_idx = np.argsort(np.abs(coef))[::-1][:TOPN]
            top_genes = pd.DataFrame({"gene": np.array(genes)[top_idx], "weight": coef[top_idx]})
            top_genes.to_csv(os.path.join(OUTDIR, "mejores_genes_GLOBAL.csv"), index=False, encoding="utf-8")

            df_de = differential_expression_ttest(df_fit, genes)
            df_de.to_csv(os.path.join(OUTDIR, "de_GLOBAL.csv"), index=False, encoding="utf-8")
            volcano_png = os.path.join(OUTDIR, "volcano_GLOBAL.png")
            volcano_plot(df_de, volcano_png, topn=15)
            de_head = df_de.head(50)

            df_interv = simulate_intervention(pipe, df_fit, genes, df_de, delta=DELTA, topn=25)
            df_interv.to_csv(os.path.join(OUTDIR, "intervenciones_in_silico_GLOBAL.csv"), index=False, encoding="utf-8")
            intervention_head = df_interv.head(80)

            donor_post = donor_posterior_bayes(df_fit, pipe_by_ct, genes, prior_ad=PRIOR_AD)
            donor_post.to_csv(os.path.join(OUTDIR, "donor_posterior_bayes.csv"), index=False, encoding="utf-8")

    # escribir informe (si llegamos aquí, hay auc_table creado)
    report_html = os.path.join(OUTDIR, "informe_alzheimer_tun5.html")
    write_html_report(report_html, meta, label_res, balance, auc_table, best_ct,
                      top_genes=top_genes, de_head=de_head, volcano_png=volcano_png,
                      intervention_head=intervention_head, donor_post=donor_post,
                      notes="\n".join(notes))
    info("\n✅ tun5 completado.")
    info(f"   Salida: {OUTDIR}")
    info(f"   Informe: {report_html}")


if __name__ == "__main__":
    warnings.filterwarnings("ignore", category=FutureWarning)
    main()
