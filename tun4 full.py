#!/usr/bin/env python3
# -*- coding: utf-8 -*-

"""
tun4.py — Pseudobulk + modelos por celltype + fallback global + INFORME EXTENSO (HTML)

Qué hace:
1) Carga adata_pp.h5ad preprocesado.
2) Diagnostica columnas (label/donor/celltype) y valores.
3) Mapea etiquetas a AD(1) vs Control(0) con tokens configurables.
4) Construye pseudobulk por (donor×celltype) y diagnóstico de clases por celltype.
5) Si hay celltypes entrenables (2 clases), entrena modelos por celltype y calcula AUC.
6) Si no, hace fallback global por donante.
7) Si en algún nivel queda 1 sola clase (imposible entrenar), NO revienta: genera informe explicando por qué.
8) Genera un informe HTML largo y detallado + CSVs.

Variables de entorno útiles:
- AD_C2S_OUTDIR              (default: ad_c2s_out)
- AD_C2S_ADATA_PP            ruta a adata_pp.h5ad
- AD_C2S_LABEL_COL           (default: Pathology)
- AD_C2S_DONOR_COL           (default: ROSMAP_IndividualID)
- AD_C2S_CELLTYPE_COL        (default: RNA.Class)

Etiquetas:
- AD_C2S_POS_SET             tokens para AD (default: ad,alz,alzheimer,earlyad,latead)
- AD_C2S_NEG_SET             tokens para Control (default: control,ctl,healthy,no_ad,noad,nonad)

Modelado:
- AD_C2S_MIN_DONORS_PER_CT   (default: 12)  -> se baja automáticamente hasta 1 si hace falta
- AD_C2S_TEST_SIZE           (default: 0.25)
- AD_C2S_SEED                (default: 42)
- AD_C2S_TOPN_GENES          (default: 250)
"""

import os
import sys
import json
import textwrap
from datetime import datetime
from typing import Tuple, Optional, Dict, List

import numpy as np
import pandas as pd
from tqdm import tqdm

# -----------------------------
# Configuración
# -----------------------------
OUTDIR = os.environ.get("AD_C2S_OUTDIR", "ad_c2s_out")
IN_ADATA = os.environ.get("AD_C2S_ADATA_PP", os.path.join(OUTDIR, "data_processed", "adata_pp.h5ad"))
REPORT_DIR = os.path.join(OUTDIR, "reports_advanced")

LABEL_COL = os.environ.get("AD_C2S_LABEL_COL", "Pathology")
DONOR_COL = os.environ.get("AD_C2S_DONOR_COL", "ROSMAP_IndividualID")
CELLTYPE_COL = os.environ.get("AD_C2S_CELLTYPE_COL", "RNA.Class")

MIN_DONORS_PER_CT = int(os.environ.get("AD_C2S_MIN_DONORS_PER_CT", "12"))
TEST_SIZE = float(os.environ.get("AD_C2S_TEST_SIZE", "0.25"))
SEED = int(os.environ.get("AD_C2S_SEED", "42"))
TOPN_GENES = int(os.environ.get("AD_C2S_TOPN_GENES", "250"))

POS_SET = [x.strip().lower() for x in os.environ.get("AD_C2S_POS_SET", "ad,alz,alzheimer,earlyad,latead").split(",") if x.strip()]
NEG_SET = [x.strip().lower() for x in os.environ.get("AD_C2S_NEG_SET", "control,ctl,healthy,no_ad,noad,nonad").split(",") if x.strip()]

np.random.seed(SEED)

# -----------------------------
# Utilidades
# -----------------------------
def info(msg: str):
    print(msg, flush=True)

def warn(msg: str):
    print("[aviso] " + msg, flush=True)

def die(msg: str):
    print("\n[ERROR] " + msg + "\n", file=sys.stderr, flush=True)
    sys.exit(1)

def ensure_dir(p: str):
    os.makedirs(p, exist_ok=True)

def now_str():
    return datetime.now().strftime("%Y-%m-%d %H:%M:%S")

def is_sparse(x) -> bool:
    try:
        import scipy.sparse as sp
        return sp.issparse(x)
    except Exception:
        return False

def safe_str_series(s: pd.Series) -> pd.Series:
    return s.astype("string").fillna("NA").astype(str)

def suggest_celltype_columns(obs_cols: List[str]) -> List[str]:
    candidates = []
    for c in obs_cols:
        cl = c.lower()
        if any(k in cl for k in ["celltype", "cell_type", "class", "cluster", "annotation", "ctype", "cell"]):
            candidates.append(c)
    return candidates[:30]

def value_counts_table(series: pd.Series, topn=30) -> pd.DataFrame:
    vc = series.value_counts(dropna=False).head(topn)
    df = vc.reset_index()
    df.columns = ["valor", "conteo"]
    df["%"] = (df["conteo"] / max(1, int(series.shape[0])) * 100).round(3)
    return df

def html_escape(s: str) -> str:
    return (str(s)
            .replace("&", "&amp;")
            .replace("<", "&lt;")
            .replace(">", "&gt;")
            .replace('"', "&quot;")
            .replace("'", "&#039;"))

def df_to_html_table(df: pd.DataFrame, max_rows=50) -> str:
    if df is None or len(df) == 0:
        return "<p><em>Sin datos</em></p>"
    df2 = df.copy()
    if len(df2) > max_rows:
        df2 = df2.head(max_rows)
    # escape
    df2 = df2.applymap(lambda x: html_escape(x))
    return df2.to_html(index=False, escape=False)

# -----------------------------
# Etiquetado robusto
# -----------------------------
def map_label_value(v: object) -> Optional[int]:
    if v is None or (isinstance(v, float) and np.isnan(v)):
        return None
    s = str(v).strip().lower()

    # tokens negativos primero (por si aparecen cosas tipo "no_ad")
    if any(tok in s for tok in NEG_SET):
        return 0
    if any(tok in s for tok in POS_SET):
        return 1

    # heurísticas simples
    if s in ("1", "true", "yes", "ad"):
        return 1
    if s in ("0", "false", "no", "control"):
        return 0

    return None

def label_diagnostics(obs: pd.DataFrame, label_col: str) -> Dict:
    s = obs[label_col]
    s_str = safe_str_series(s)
    vc = value_counts_table(s_str, topn=40)

    # muestra ejemplos de strings que disparan POS/NEG
    def hits(tokens):
        out = []
        for val in s_str.unique()[:5000]:
            v = str(val).lower()
            if any(t in v for t in tokens):
                out.append(val)
        return out[:30]

    diag = {
        "label_col": label_col,
        "n_cells": int(len(s_str)),
        "n_unique_values": int(pd.Series(s_str).nunique(dropna=False)),
        "top_values": vc,
        "pos_tokens": POS_SET,
        "neg_tokens": NEG_SET,
        "examples_pos_hit": hits(POS_SET),
        "examples_neg_hit": hits(NEG_SET),
    }
    return diag

# -----------------------------
# Split por donante (estratificado si se puede)
# -----------------------------
def donor_stratified_split(donors: np.ndarray, y: np.ndarray, test_size: float, seed: int) -> Tuple[np.ndarray, np.ndarray]:
    from sklearn.model_selection import StratifiedShuffleSplit

    df = pd.DataFrame({"donor": donors, "y": y})
    donor_mean = df.groupby("donor")["y"].mean()
    donor_ids = donor_mean.index.values
    donor_y = (donor_mean.values >= 0.5).astype(int)

    if len(np.unique(donor_y)) < 2:
        rng = np.random.default_rng(seed)
        perm = rng.permutation(len(donor_ids))
        n_test = max(1, int(round(test_size * len(donor_ids))))
        test_d = set(donor_ids[perm[:n_test]])
        train_idx = np.where(~np.isin(donors, list(test_d)))[0]
        test_idx = np.where(np.isin(donors, list(test_d)))[0]
        return train_idx, test_idx

    sss = StratifiedShuffleSplit(n_splits=1, test_size=test_size, random_state=seed)
    tr_d_idx, te_d_idx = next(sss.split(donor_ids, donor_y))
    train_d = set(donor_ids[tr_d_idx])
    test_d = set(donor_ids[te_d_idx])

    train_idx = np.where(np.isin(donors, list(train_d)))[0]
    test_idx  = np.where(np.isin(donors, list(test_d)))[0]
    return train_idx, test_idx

# -----------------------------
# Pseudobulk
# -----------------------------
def pseudobulk_group_sum(X, idxs):
    if is_sparse(X):
        return np.asarray(X[idxs].sum(axis=0)).ravel()
    return X[idxs].sum(axis=0)

def get_gene_names(adata) -> np.ndarray:
    return np.asarray(adata.var_names).astype(str)

def build_pseudobulk_donor_celltype(adata, donor_col, celltype_col, y_bin) -> pd.DataFrame:
    """
    adata ya está filtrada (solo válidas). y_bin es np.array alineado con adata.obs.
    """
    genes = get_gene_names(adata)
    donors = safe_str_series(adata.obs[donor_col]).values
    cts = safe_str_series(adata.obs[celltype_col]).values
    y = np.asarray(y_bin, dtype=int)

    X = adata.X
    if is_sparse(X):
        X = X.tocsr()

    group_id = np.array([f"{d}|{ct}" for d, ct in zip(donors, cts)], dtype=str)
    uniq_groups, inv = np.unique(group_id, return_inverse=True)

    rows = []
    for gidx, g in enumerate(tqdm(uniq_groups, desc="[pseudobulk] grupos", unit="grupo")):
        idx = np.where(inv == gidx)[0]
        d, ct = g.split("|", 1)
        y_grp = int(np.mean(y[idx]) >= 0.5)
        vec = pseudobulk_group_sum(X, idx)
        rows.append((d, ct, y_grp, vec, int(len(idx))))

    donors_out = [r[0] for r in rows]
    cts_out = [r[1] for r in rows]
    y_out = [r[2] for r in rows]
    n_cells = [r[4] for r in rows]
    mat = np.vstack([r[3] for r in rows])

    df = pd.DataFrame(mat, columns=genes)
    df.insert(0, "n_cells", n_cells)
    df.insert(0, "y", y_out)
    df.insert(0, "celltype", cts_out)
    df.insert(0, "donor", donors_out)
    return df

def build_pseudobulk_donor_only(adata, donor_col, y_bin) -> pd.DataFrame:
    genes = get_gene_names(adata)
    donors = safe_str_series(adata.obs[donor_col]).values
    y = np.asarray(y_bin, dtype=int)

    X = adata.X
    if is_sparse(X):
        X = X.tocsr()

    uniq_d, inv = np.unique(donors, return_inverse=True)

    rows = []
    for didx, d in enumerate(tqdm(uniq_d, desc="[pseudobulk] donantes", unit="donante")):
        idx = np.where(inv == didx)[0]
        y_grp = int(np.mean(y[idx]) >= 0.5)
        vec = pseudobulk_group_sum(X, idx)
        rows.append((d, y_grp, vec, int(len(idx))))

    donors_out = [r[0] for r in rows]
    y_out = [r[1] for r in rows]
    n_cells = [r[3] for r in rows]
    mat = np.vstack([r[2] for r in rows])

    df = pd.DataFrame(mat, columns=genes)
    df.insert(0, "n_cells", n_cells)
    df.insert(0, "y", y_out)
    df.insert(0, "celltype", ["GLOBAL"] * len(df))
    df.insert(0, "donor", donors_out)
    return df

def donors_by_celltype_and_class(df_pb: pd.DataFrame) -> pd.DataFrame:
    diag = (
        df_pb.groupby(["celltype", "y"])["donor"]
        .nunique()
        .unstack(fill_value=0)
        .rename(columns={0: "donantes_control", 1: "donantes_AD"})
        .reset_index()
    )
    if "donantes_control" not in diag.columns:
        diag["donantes_control"] = 0
    if "donantes_AD" not in diag.columns:
        diag["donantes_AD"] = 0
    diag["donantes_total"] = diag["donantes_control"] + diag["donantes_AD"]
    return diag

def pick_eligible_celltypes(diag: pd.DataFrame, min_donors_total: int) -> List[str]:
    ok = diag[
        (diag["donantes_total"] >= min_donors_total) &
        (diag["donantes_control"] > 0) &
        (diag["donantes_AD"] > 0)
    ]["celltype"].astype(str).tolist()
    return ok

# -----------------------------
# Modelado
# -----------------------------
def train_eval_models(df: pd.DataFrame, seed: int, test_size: float) -> Tuple[Optional[float], Optional[float], Dict, Dict]:
    """
    Devuelve:
    - auc_lr, auc_nb
    - artifact (modelos + scaler + columnas + split)
    - metrics (reportables)
    """
    from sklearn.preprocessing import MaxAbsScaler
    from sklearn.linear_model import LogisticRegression
    from sklearn.naive_bayes import MultinomialNB
    from sklearn.metrics import roc_auc_score, classification_report

    meta_cols = {"donor", "celltype", "y", "n_cells"}
    gene_cols = [c for c in df.columns if c not in meta_cols]

    y = df["y"].values.astype(int)
    donors = df["donor"].values.astype(str)
    X = df[gene_cols].values

    # Caso imposible: solo 1 clase
    uniq = np.unique(y)
    if len(uniq) < 2:
        return None, None, {"gene_cols": gene_cols}, {
            "error": f"Solo hay una clase en estos datos (y únicos = {uniq.tolist()}). No se puede entrenar.",
            "n_samples": int(len(df)),
            "class_counts": {int(k): int(v) for k, v in pd.Series(y).value_counts().to_dict().items()},
        }

    tr_idx, te_idx = donor_stratified_split(donors, y, test_size=test_size, seed=seed)

    scaler = MaxAbsScaler()
    Xtr_s = scaler.fit_transform(X[tr_idx])
    Xte_s = scaler.transform(X[te_idx])

    # Logistic Regression robusta
    auc_lr = None
    lr = LogisticRegression(
        solver="saga",
        penalty="l2",
        C=1.0,
        max_iter=20000,
        random_state=seed,
        class_weight="balanced",
    )
    lr.fit(Xtr_s, y[tr_idx])
    p_lr = lr.predict_proba(Xte_s)[:, 1]
    auc_lr = float(roc_auc_score(y[te_idx], p_lr))
    rep_lr = classification_report(y[te_idx], (p_lr >= 0.5).astype(int), output_dict=True, zero_division=0)

    # Naive Bayes multinomial (sobre X sin escalar)
    auc_nb = None
    nb = MultinomialNB(alpha=1.0)
    nb.fit(X[tr_idx], y[tr_idx])
    p_nb = nb.predict_proba(X[te_idx])[:, 1]
    auc_nb = float(roc_auc_score(y[te_idx], p_nb))
    rep_nb = classification_report(y[te_idx], (p_nb >= 0.5).astype(int), output_dict=True, zero_division=0)

    artifact = {
        "gene_cols": gene_cols,
        "scaler": scaler,
        "logreg": lr,
        "nb": nb,
        "split": {"train_idx": tr_idx, "test_idx": te_idx},
        "proba_test_logreg": p_lr,
        "proba_test_nb": p_nb,
        "y_test": y[te_idx],
        "donors_test": donors[te_idx],
    }
    metrics = {
        "n_samples": int(len(df)),
        "n_donors": int(pd.Series(donors).nunique()),
        "class_counts": {int(k): int(v) for k, v in pd.Series(y).value_counts().to_dict().items()},
        "auc_logreg": auc_lr,
        "auc_nb": auc_nb,
        "report_logreg": rep_lr,
        "report_nb": rep_nb,
    }
    return auc_lr, auc_nb, artifact, metrics

def top_genes_from_logreg(df: pd.DataFrame, artifact: Dict, topn: int) -> pd.DataFrame:
    """
    Genera top genes SOLO si se puede (2 clases). Si no, devuelve df vacío con explicación.
    """
    meta_cols = {"donor", "celltype", "y", "n_cells"}
    gene_cols = artifact.get("gene_cols") or [c for c in df.columns if c not in meta_cols]
    if "logreg" not in artifact or "scaler" not in artifact:
        return pd.DataFrame({"nota": ["No hay modelo LogisticRegression entrenado (posible monoclase)."]})

    y = df["y"].values.astype(int)
    if len(np.unique(y)) < 2:
        return pd.DataFrame({"nota": ["No se pueden calcular pesos: solo hay una clase en estos datos."]})

    scaler = artifact["scaler"]
    lr = artifact["logreg"]
    X = df[gene_cols].values
    Xs = scaler.fit_transform(X)
    lr.fit(Xs, y)

    coefs = lr.coef_.ravel()
    out = pd.DataFrame({"gene": gene_cols, "weight": coefs})
    out["abs_weight"] = out["weight"].abs()
    out = out.sort_values("abs_weight", ascending=False).head(topn).drop(columns=["abs_weight"])
    return out

# -----------------------------
# Informe HTML extenso
# -----------------------------
def write_html_report(path: str, context: Dict):
    # Monta secciones largas
    def sec(title, body_html):
        return f"""
        <section>
          <h2>{html_escape(title)}</h2>
          {body_html}
        </section>
        """

    def p(txt):
        return f"<p>{html_escape(txt)}</p>"

    def pre(txt):
        return f"<pre>{html_escape(txt)}</pre>"

    # Build
    parts = []
    parts.append(f"<h1>Informe avanzado Alzheimer (pseudobulk + modelos)</h1>")
    parts.append(p(f"Fecha: {now_str()}"))
    parts.append(p(f"Entrada AnnData: {context.get('in_adata')}"))
    parts.append(p(f"Columnas: label={context.get('label_col')} | donor={context.get('donor_col')} | celltype={context.get('celltype_col')}"))

    # Resumen dataset
    ds = context.get("dataset_summary", {})
    parts.append(sec("Resumen del dataset",
                     "<ul>" +
                     "".join([f"<li><b>{html_escape(k)}</b>: {html_escape(v)}</li>" for k, v in ds.items()]) +
                     "</ul>"))

    # Diagnóstico label
    ld = context.get("label_diag", {})
    body = []
    body.append(p("Objetivo: entender por qué el mapeo AD vs Control puede estar dejando el dataset monoclase."))
    body.append(p(f"Tokens POS (AD): {', '.join(ld.get('pos_tokens', []))}"))
    body.append(p(f"Tokens NEG (Control): {', '.join(ld.get('neg_tokens', []))}"))
    body.append("<h3>Top valores en la columna de etiqueta</h3>")
    body.append(df_to_html_table(ld.get("top_values")))
    body.append("<h3>Ejemplos de valores que disparan POS</h3>")
    body.append(pre("\n".join([str(x) for x in ld.get("examples_pos_hit", [])]) or "—"))
    body.append("<h3>Ejemplos de valores que disparan NEG</h3>")
    body.append(pre("\n".join([str(x) for x in ld.get("examples_neg_hit", [])]) or "—"))
    parts.append(sec("Diagnóstico de etiqueta (label)", "".join(body)))

    # Distribuciones tras mapping
    parts.append(sec("Distribución de clases tras mapeo",
                     df_to_html_table(context.get("mapped_class_counts_df"))))

    # Diagnóstico celltype
    parts.append(sec("Diagnóstico de donantes por celltype y clase",
                     df_to_html_table(context.get("diag_celltype"))))

    # AUC
    parts.append(sec("Resultados AUC (por celltype o fallback GLOBAL)",
                     df_to_html_table(context.get("auc_table"))))

    # Mejor celltype
    best = context.get("best", {})
    if best:
        parts.append(sec("Mejor celltype (si aplica)", "<ul>" + "".join([
            f"<li><b>{html_escape(k)}</b>: {html_escape(v)}</li>" for k, v in best.items()
        ]) + "</ul>"))

    # Top genes
    parts.append(sec("Genes relevantes (pesos del modelo si entrenable)",
                     df_to_html_table(context.get("top_genes"), max_rows=60)))

    # Consejos para arreglar monoclase
    tips = context.get("tips", [])
    parts.append(sec("Acciones recomendadas si tu dataset queda monoclase", "<ol>" + "".join([f"<li>{html_escape(t)}</li>" for t in tips]) + "</ol>"))

    # Texto largo: “cómo seguir”
    next_steps = context.get("next_steps_text", "")
    parts.append(sec("Siguientes pasos científicos (rigurosos) para avanzar", "<div style='white-space:pre-wrap'>" + html_escape(next_steps) + "</div>"))

    html = f"""
    <!doctype html>
    <html lang="es">
    <head>
      <meta charset="utf-8"/>
      <title>Informe Alzheimer</title>
      <style>
        body {{ font-family: Arial, sans-serif; margin: 24px; }}
        h1 {{ margin-bottom: 6px; }}
        h2 {{ margin-top: 28px; border-bottom: 1px solid #ddd; padding-bottom: 6px; }}
        table {{ border-collapse: collapse; width: 100%; margin: 10px 0; }}
        th, td {{ border: 1px solid #ddd; padding: 6px 8px; font-size: 12px; }}
        th {{ background: #f5f5f5; }}
        pre {{ background:#111; color:#eee; padding:12px; overflow:auto; }}
        section {{ margin-bottom: 26px; }}
      </style>
    </head>
    <body>
      {''.join(parts)}
    </body>
    </html>
    """
    with open(path, "w", encoding="utf-8") as f:
        f.write(html)

# -----------------------------
# MAIN
# -----------------------------
def main():
    ensure_dir(REPORT_DIR)

    try:
        import scanpy as sc
    except Exception as e:
        die(f"No puedo importar scanpy: {e}")

    if not os.path.exists(IN_ADATA):
        die(f"No existe el archivo: {IN_ADATA}")

    info(f"[carga] Cargando AnnData preprocesado: {IN_ADATA}")
    adata = sc.read_h5ad(IN_ADATA)

    # Validación columnas
    for col in [LABEL_COL, DONOR_COL, CELLTYPE_COL]:
        if col not in adata.obs.columns:
            warn(f"Falta columna '{col}' en adata.obs.")
            obs_cols = list(adata.obs.columns)
            warn("Sugerencias de columnas tipo celltype/cluster:")
            for c in suggest_celltype_columns(obs_cols):
                warn(f"  - {c}")
            die(f"No puedo continuar: falta '{col}'.")

    info(f"[meta] label: {LABEL_COL} | donor: {DONOR_COL} | celltype: {CELLTYPE_COL}")

    # Contexto del informe
    report_ctx = {
        "in_adata": IN_ADATA,
        "label_col": LABEL_COL,
        "donor_col": DONOR_COL,
        "celltype_col": CELLTYPE_COL,
        "dataset_summary": {
            "células (obs)": str(int(adata.n_obs)),
            "genes (var)": str(int(adata.n_vars)),
            "matriz X sparse": str(bool(is_sparse(adata.X))),
            "obs columns": str(len(adata.obs.columns)),
        },
    }

    # Diagnóstico de label
    report_ctx["label_diag"] = label_diagnostics(adata.obs, LABEL_COL)

    # Mapear etiquetas y filtrar
    y_raw = adata.obs[LABEL_COL]
    y_mapped = y_raw.map(map_label_value)

    valid_mask = pd.notna(y_mapped).to_numpy(dtype=bool)
    y_bin = y_mapped[valid_mask].astype(int).to_numpy()

    info(f"[label] Etiquetas válidas: {int(valid_mask.sum())}/{adata.n_obs} | mapping={{'control_like': 0, 'ad_like': 1}}")

    # Guardar counts
    mapped_counts = pd.Series(y_bin).value_counts().sort_index()
    report_ctx["mapped_class_counts_df"] = pd.DataFrame({
        "clase": mapped_counts.index.astype(int),
        "conteo": mapped_counts.values,
        "%": (mapped_counts.values / max(1, len(y_bin)) * 100).round(3)
    })

    # Si no hay suficientes etiquetas válidas
    if len(y_bin) < 10:
        warn("Muy pocas etiquetas válidas tras el mapeo. Se generará informe y se detendrá.")
        report_ctx["diag_celltype"] = pd.DataFrame({"nota": ["No se pudo calcular: muy pocas etiquetas válidas."]})
        report_ctx["auc_table"] = pd.DataFrame({"nota": ["No entrenado."]})
        report_ctx["top_genes"] = pd.DataFrame({"nota": ["No entrenado."]})
        report_ctx["tips"] = build_tips_monoclase()
        report_ctx["next_steps_text"] = build_next_steps_text()
        out_html = os.path.join(REPORT_DIR, "informe_alzheimer.html")
        write_html_report(out_html, report_ctx)
        info(f"[guardado] {out_html}")
        return

    # Filtramos AnnData para que todo quede alineado
    adata_f = adata[valid_mask].copy()

    # Pseudobulk donor×celltype
    df_pb = build_pseudobulk_donor_celltype(adata_f, DONOR_COL, CELLTYPE_COL, y_bin)
    info(f"[pseudobulk] Agregando {len(df_pb)} muestras (donante×celltype) ...")

    # Diagnóstico celltype
    diag = donors_by_celltype_and_class(df_pb).sort_values("donantes_total", ascending=False)
    diag_path = os.path.join(REPORT_DIR, "diagnostico_donantes_por_celltype.csv")
    diag.to_csv(diag_path, index=False, encoding="utf-8")
    info(f"[diag] Guardado diagnóstico: {diag_path}")
    report_ctx["diag_celltype"] = diag

    # Elegibles adaptativos
    min_try = MIN_DONORS_PER_CT
    eligible = []
    while min_try >= 1:
        eligible = pick_eligible_celltypes(diag, min_try)
        info(f"[celltypes] Elegibles con >= {min_try} donantes_total y 2 clases: {len(eligible)}")
        if len(eligible) > 0:
            break
        min_try -= 1

    results_rows = []
    best = {}
    top_genes_df = pd.DataFrame({"nota": ["No disponible (sin entrenamiento)"]})

    # Caso A: entrenar por celltype si se puede
    if len(eligible) > 0:
        artifacts = {}
        for ct in tqdm(eligible, desc="[train] por celltype", unit="ct"):
            sub = df_pb[df_pb["celltype"].astype(str) == str(ct)].copy()
            auc_lr, auc_nb, art, metrics = train_eval_models(sub, seed=SEED, test_size=TEST_SIZE)
            results_rows.append({
                "celltype": ct,
                "auc_logreg": auc_lr,
                "auc_nb": auc_nb,
                "n_samples": int(len(sub)),
                "n_donors": int(sub["donor"].nunique()),
                "class_counts": json.dumps(metrics.get("class_counts", {}), ensure_ascii=False),
                "nota": metrics.get("error", "")
            })
            artifacts[ct] = (sub, art, metrics)

        df_auc = pd.DataFrame(results_rows).sort_values("auc_logreg", ascending=False, na_position="last")
        report_ctx["auc_table"] = df_auc
        auc_csv = os.path.join(REPORT_DIR, "auc_por_celltype.csv")
        df_auc.to_csv(auc_csv, index=False, encoding="utf-8")
        info(f"[guardado] {auc_csv}")

        # Mejor celltype con AUC válido
        df_valid = df_auc[pd.notna(df_auc["auc_logreg"])].copy()
        if len(df_valid) > 0:
            best_ct = str(df_valid.iloc[0]["celltype"])
            best_auc = float(df_valid.iloc[0]["auc_logreg"])
            best = {"celltype": best_ct, "auc_logreg": f"{best_auc:.4f}"}
            report_ctx["best"] = best

            sub, art, metrics = artifacts[best_ct]
            top_genes_df = top_genes_from_logreg(sub, art, TOPN_GENES)
            genes_csv = os.path.join(REPORT_DIR, f"mejores_genes_{best_ct}.csv")
            top_genes_df.to_csv(genes_csv, index=False, encoding="utf-8")
            info(f"[guardado] {genes_csv}")
        else:
            warn("No hay AUC válidos (posible monoclase en todos los celltypes).")
            report_ctx["best"] = {}
            top_genes_df = pd.DataFrame({"nota": ["No entrenable: monoclase por celltype."]})

    # Caso B: fallback GLOBAL por donante
    else:
        warn("No hay celltypes con donantes de ambas clases. Fallback GLOBAL (solo donante).")

        df_global = build_pseudobulk_donor_only(adata_f, DONOR_COL, y_bin)
        info(f"[global] Muestras (donantes): {len(df_global)} | donantes únicos: {df_global['donor'].nunique()}")

        auc_lr, auc_nb, art, metrics = train_eval_models(df_global, seed=SEED, test_size=TEST_SIZE)

        df_auc = pd.DataFrame([{
            "celltype": "GLOBAL",
            "auc_logreg": auc_lr,
            "auc_nb": auc_nb,
            "n_samples": int(len(df_global)),
            "n_donors": int(df_global["donor"].nunique()),
            "class_counts": json.dumps(metrics.get("class_counts", {}), ensure_ascii=False),
            "nota": metrics.get("error", "")
        }])
        report_ctx["auc_table"] = df_auc

        auc_csv = os.path.join(REPORT_DIR, "auc_por_celltype.csv")
        df_auc.to_csv(auc_csv, index=False, encoding="utf-8")
        info(f"[guardado] {auc_csv}")

        # Top genes solo si se puede entrenar
        top_genes_df = top_genes_from_logreg(df_global, art, TOPN_GENES)
        genes_csv = os.path.join(REPORT_DIR, "mejores_genes_GLOBAL.csv")
        top_genes_df.to_csv(genes_csv, index=False, encoding="utf-8")
        info(f"[guardado] {genes_csv}")

        # Si monoclase, deja recomendación en best
        if metrics.get("error"):
            report_ctx["best"] = {"celltype": "GLOBAL", "nota": "No entrenable (monoclase). Revisa etiqueta/valores."}
        else:
            report_ctx["best"] = {"celltype": "GLOBAL", "auc_logreg": f"{auc_lr:.4f}"}

    report_ctx["top_genes"] = top_genes_df
    report_ctx["tips"] = build_tips_monoclase()
    report_ctx["next_steps_text"] = build_next_steps_text()

    # Guardar informe HTML
    out_html = os.path.join(REPORT_DIR, "informe_alzheimer.html")
    write_html_report(out_html, report_ctx)
    info(f"[guardado] {out_html}")

    info("\n✅ Terminado. Revisa:")
    info(f"   - {REPORT_DIR}")
    info("   - informe_alzheimer.html (muy detallado)")
    info("   - diagnostico_donantes_por_celltype.csv")
    info("   - auc_por_celltype.csv\n")


def build_tips_monoclase() -> List[str]:
    return [
        "Abre 'informe_alzheimer.html' y mira los 'Top valores en Pathology' para ver si realmente existen controles.",
        "Si todos los donantes están quedando como AD (clase 1), ajusta AD_C2S_NEG_SET para capturar el texto real de controles (por ejemplo: 'NoAD', 'Normal', 'Cognitively normal', 'NCI', etc.).",
        "Si la columna Pathology no es buena para AD vs Control, prueba otra columna como etiqueta (AD_C2S_LABEL_COL). En muchos datasets hay columnas tipo: 'diagnosis', 'Dx', 'braak', 'cerad', 'cogdx', etc.",
        "Comprueba si el dataset que has cargado realmente contiene controles. Puede ser un subconjunto solo de AD, o un filtrado previo.",
        "Si quieres forzar el etiquetado manualmente: exporta la tabla de donantes y etiqueta a mano (donor->label) y reinyecta esa etiqueta en adata.obs.",
        "Para entrenar por celltype: necesitas que en el mismo celltype existan donantes AD y Control (pseudobulk). Si no ocurre, hay sesgo o el celltype solo aparece en AD/Control."
    ]


def build_next_steps_text() -> str:
    return textwrap.dedent("""
    NOTA IMPORTANTE (rigor científico):
    Un modelo con AUC ~0.58–0.62 (como lo que has visto) NO es “cura”, es un clasificador débil.
    Lo útil es convertirlo en:
      - hipótesis biológicas (genes/rutas),
      - validación experimental,
      - y diseño de intervención.

    Siguientes pasos recomendados (realistas, accionables y alineados con investigación seria):

    1) Verificar el etiquetado (fundamental)
       - Antes de cualquier “descubrimiento”, asegura que AD vs Control está bien definido.
       - Si tu dataset quedó monoclase, no hay inferencia causal ni predictiva.
       - El informe te muestra exactamente qué valores hay en Pathology y qué tokens se están detectando.

    2) Pseudobulk por donante×celltype + DE (diferencial)
       - Para cada celltype con ambas clases:
         a) Pseudobulk (ya lo haces)
         b) Diferencial (DE) AD vs Control (p.ej. test de Wald/GLM o al menos logFC + t-test robusto)
       - Resultado: lista de genes con efecto consistente a nivel donante.

    3) Rutas y módulos (enriquecimiento)
       - Haz enriquecimiento con rutas (GO, KEGG, Reactome) usando top genes.
       - Pero lo importante: no “GO por GO”; agrupa en módulos (inflamación, sinapsis, mielina, estrés ER, etc.)

    4) Priorización de targets (intervención in silico)
       - Con tu mejor celltype (microglía suele ser candidato, pero en tu ejecución salió Ast):
         a) define “firma AD” = genes up/down
         b) simula intervención: “si reduzco genes pro-AD y aumento anti-AD, ¿baja score?”
       - Esto produce rankings de genes (targets).

    5) Validación cruzada fuerte
       - Evita leakage: splits SIEMPRE por donante, idealmente por cohorte.
       - Repite 5–10 splits (bootstrap) y reporta intervalos de confianza del AUC.

    6) Validación externa
       - Usa otro dataset snRNA (otra cohorte) para confirmar si los mismos genes/rutas aparecen.

    7) De modelo → hipótesis experimental
       - Diseña experimentos:
         - iPSC-derived microglia/astrocytes + perturbación CRISPRi/a de top genes
         - organoides / co-cultivos neurona-microglía
         - validación con proteómica o inmuno (si la ruta sugiere inflamación)
       - El objetivo es comprobar causalidad, no correlación.

    8) “Buscar cura” (traducción a intervención)
       - Una “cura” se acerca cuando:
         - identificas un target con efecto reproducible,
         - validas que modificarlo revierte fenotipo en modelos,
         - y encuentras fármacos/compuestos (reposicionamiento) que modulen ese target/ruta.

    Si quieres, el siguiente script (tun5) puede automatizar:
      - DE por celltype (pseudobulk),
      - estimación de efectos + volcano,
      - enriquecimiento offline (sin API),
      - y un “intervention score” con simulaciones.
    """).strip()


if __name__ == "__main__":
    main()
