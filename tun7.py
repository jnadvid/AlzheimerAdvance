#!/usr/bin/env python3
# -*- coding: utf-8 -*-

from __future__ import annotations

"""
tun7.py — Pipeline robusto (pseudobulk + modelos por celltype + reporte HTML)
Soluciona el bug típico: "nonad" contiene "ad" (matching por subcadena) => monoclase falsa.

Ejecutar:
  (.venv) python tun7.py

Entradas / salidas:
  - Lee:  ad_c2s_out/data_processed/adata_pp.h5ad
  - Escribe: ad_c2s_out/reports_tun7/*
    * informe_alzheimer_tun7.html
    * diagnostico_etiquetas.csv
    * donantes_por_celltype_y_clase.csv
    * auc_por_celltype.csv
    * top_genes_mejor_celltype.csv
    * pseudobulk_mejor_celltype.csv (si aplica)
    * donor_level_table_para_etiquetado_manual.csv (si hay monoclase)
"""

import os
import re
import sys
import warnings
from dataclasses import dataclass
from datetime import datetime
from typing import Dict, List, Tuple, Optional

import numpy as np
import pandas as pd

warnings.filterwarnings("ignore", category=UserWarning)


def die(msg: str, code: int = 1):
    print("\n[ERROR] " + msg + "\n", file=sys.stderr)
    sys.exit(code)

def info(msg: str):
    print(msg, flush=True)

# Dependencias “pesadas” al final para errores claros
def import_deps():
    try:
        import scanpy as sc
        import scipy.sparse as sp
        from tqdm import tqdm
        from sklearn.model_selection import GroupShuffleSplit
        from sklearn.preprocessing import StandardScaler
        from sklearn.linear_model import LogisticRegression
        from sklearn.metrics import roc_auc_score
        from sklearn.calibration import CalibratedClassifierCV
    except Exception as e:
        die(f"Faltan dependencias: {e}\n\nInstala:\n  pip install scanpy scipy tqdm scikit-learn pandas numpy")
    return sc, sp, tqdm, GroupShuffleSplit, StandardScaler, LogisticRegression, roc_auc_score, CalibratedClassifierCV


# ----------------------------
# Config (env vars)
# ----------------------------
IN_ADATA = os.getenv("AD_C2S_ADATA_PP", r"ad_c2s_out\data_processed\adata_pp.h5ad")
OUTDIR = os.getenv("AD_C2S_OUTDIR_ADV", r"ad_c2s_out\reports_tun7")

LABEL_COL = os.getenv("AD_C2S_LABEL_COL", "Pathology")
DONOR_COL = os.getenv("AD_C2S_DONOR_COL", "ROSMAP_IndividualID")
CELLTYPE_COL = os.getenv("AD_C2S_CELLTYPE_COL", "RNA.Class")

# Tokens recomendados (sin "ad" para evitar colisiones con "nonad")
POS_SET_DEFAULT = ["alz", "alzheimer", "earlyad", "latead"]
NEG_SET_DEFAULT = ["nonad", "noad", "no_ad", "control", "ctl", "healthy", "normal", "nci", "cognitively normal"]

POS_SET = [t.strip().lower() for t in os.getenv("AD_C2S_POS_SET", ",".join(POS_SET_DEFAULT)).split(",") if t.strip()]
NEG_SET = [t.strip().lower() for t in os.getenv("AD_C2S_NEG_SET", ",".join(NEG_SET_DEFAULT)).split(",") if t.strip()]

# Criterios
MIN_DONORS_PER_CT = int(os.getenv("AD_C2S_MIN_DONORS_PER_CT", "10"))
TEST_SIZE = float(os.getenv("AD_C2S_TEST_SIZE", "0.25"))
RANDOM_STATE = int(os.getenv("AD_C2S_SEED", "13"))

# Modelado
TOPN_GENES = int(os.getenv("AD_C2S_TOPN_GENES", "50"))
MAX_ITER = int(os.getenv("AD_C2S_MAX_ITER", "5000"))
C_REG = float(os.getenv("AD_C2S_C", "1.0"))

# Pseudobulk
PSEUDOBULK_AGG = os.getenv("AD_C2S_PSEUDOBULK_AGG", "mean").lower()  # mean o sum


# ----------------------------
# Etiquetado robusto
# ----------------------------
def normalize_label(x) -> str:
    if x is None:
        return ""
    s = str(x).strip().lower()
    s = re.sub(r"\s+", " ", s)
    return s

def compile_word_regex(tokens: List[str]) -> List[re.Pattern]:
    regs = []
    for t in tokens:
        t = re.escape(t)
        regs.append(re.compile(rf"(^|[^a-z0-9]){t}([^a-z0-9]|$)"))
    return regs

POS_RE = compile_word_regex(POS_SET)
NEG_RE = compile_word_regex(NEG_SET)

def map_label_to_binary(s_norm: str) -> Optional[int]:
    if not s_norm:
        return None
    # Primero NEG para que "nonad" gane siempre
    for r in NEG_RE:
        if r.search(s_norm):
            return 0
    for r in POS_RE:
        if r.search(s_norm):
            return 1
    return None

def build_cell_level_y(adata, label_col: str):
    s = adata.obs[label_col].astype(str).map(normalize_label)
    y = s.map(map_label_to_binary)
    return y.to_numpy(), s.to_numpy()

def donor_label_from_cells(donor_ids: np.ndarray, y_cell: np.ndarray) -> Dict[str, int]:
    df = pd.DataFrame({"donor": donor_ids, "y": y_cell})
    df = df.dropna()
    out = {}
    for donor, g in df.groupby("donor"):
        counts = g["y"].value_counts()
        c0 = int(counts.get(0, 0))
        c1 = int(counts.get(1, 0))
        if c0 == 0 and c1 == 0:
            continue
        if c1 > c0:
            out[donor] = 1
        elif c0 > c1:
            out[donor] = 0
        else:
            out[donor] = 1
    return out


# ----------------------------
# Pseudobulk
# ----------------------------
def pseudobulk(adata, donors: np.ndarray, celltypes: Optional[np.ndarray] = None) -> pd.DataFrame:
    sc, sp, tqdm, *_ = import_deps()
    X = adata.X
    var_names = np.array(adata.var_names)

    if celltypes is None:
        group_index = pd.Series(donors.astype(str))
    else:
        group_index = pd.Series(list(zip(donors.astype(str), celltypes.astype(str))))

    info("[pseudobulk] Construyendo índices de grupo ...")
    grp_to_idx = {}
    for i, g in enumerate(group_index.to_list()):
        grp_to_idx.setdefault(g, []).append(i)

    rows, metas = [], []
    agg = PSEUDOBULK_AGG if PSEUDOBULK_AGG in ("mean", "sum") else "mean"

    from tqdm import tqdm as _tqdm
    it = _tqdm(grp_to_idx.items(), total=len(grp_to_idx), desc="[pseudobulk] grupos", unit="grupo")

    for g, idxs in it:
        idxs_np = np.asarray(idxs, dtype=np.int64)
        Xi = X[idxs_np]

        if sp.issparse(Xi):
            v = np.asarray(Xi.sum(axis=0)).ravel() if agg == "sum" else np.asarray(Xi.mean(axis=0)).ravel()
        else:
            v = Xi.sum(axis=0) if agg == "sum" else Xi.mean(axis=0)

        rows.append(v.astype(np.float32))

        if celltypes is None:
            metas.append({"donor": str(g), "celltype": "GLOBAL"})
        else:
            d, ct = g
            metas.append({"donor": str(d), "celltype": str(ct)})

    Xmat = np.vstack(rows).astype(np.float32)
    dfX = pd.DataFrame(Xmat, columns=var_names)
    dfM = pd.DataFrame(metas)
    return pd.concat([dfM, dfX], axis=1)


# ----------------------------
# Train/eval
# ----------------------------
@dataclass
class ModelResult:
    celltype: str
    auc: Optional[float]
    n_samples: int
    n_donors: int
    n_pos: int
    n_neg: int
    top_genes: pd.DataFrame

def train_logreg_group_split(
    df: pd.DataFrame,
    y: np.ndarray,
    groups: np.ndarray,
    feature_cols: List[str],
    test_size: float = 0.25,
    seed: int = 13
):
    sc, sp, tqdm, GroupShuffleSplit, StandardScaler, LogisticRegression, roc_auc_score, CalibratedClassifierCV = import_deps()

    if len(np.unique(y)) < 2:
        return None, None, None, None

    gss = GroupShuffleSplit(n_splits=1, test_size=test_size, random_state=seed)
    idx = np.arange(len(y))
    train_idx, test_idx = next(gss.split(idx, y, groups=groups))

    X_train = df.iloc[train_idx][feature_cols].to_numpy(dtype=np.float32)
    X_test  = df.iloc[test_idx][feature_cols].to_numpy(dtype=np.float32)
    y_train = y[train_idx].astype(int)
    y_test  = y[test_idx].astype(int)

    scaler = StandardScaler(with_mean=True, with_std=True)
    Xs_train = scaler.fit_transform(X_train)
    Xs_test  = scaler.transform(X_test)

    base = LogisticRegression(
        max_iter=MAX_ITER,
        C=C_REG,
        solver="lbfgs",
        class_weight="balanced",
        random_state=seed
    )

    clf = CalibratedClassifierCV(base, method="isotonic", cv=3)
    clf.fit(Xs_train, y_train)

    p = clf.predict_proba(Xs_test)[:, 1]
    auc = float(roc_auc_score(y_test, p))
    return auc, clf, p, y_test

def top_genes_from_model(df: pd.DataFrame, y: np.ndarray, feature_cols: List[str], topn=50) -> pd.DataFrame:
    sc, sp, tqdm, GroupShuffleSplit, StandardScaler, LogisticRegression, roc_auc_score, CalibratedClassifierCV = import_deps()

    if len(np.unique(y)) < 2:
        return pd.DataFrame(columns=["gene", "coef", "abs_coef", "direction"])

    X = df[feature_cols].to_numpy(dtype=np.float32)
    y = y.astype(int)

    scaler = StandardScaler(with_mean=True, with_std=True)
    Xs = scaler.fit_transform(X)

    lr = LogisticRegression(
        max_iter=MAX_ITER,
        C=C_REG,
        solver="lbfgs",
        class_weight="balanced",
        random_state=RANDOM_STATE
    )
    lr.fit(Xs, y)
    coef = lr.coef_.ravel()

    out = pd.DataFrame({
        "gene": feature_cols,
        "coef": coef,
        "abs_coef": np.abs(coef),
        "direction": np.where(coef >= 0, "↑ asociado a AD", "↓ asociado a AD")
    }).sort_values("abs_coef", ascending=False).head(topn)

    return out


# ----------------------------
# Reporte HTML
# ----------------------------
def df_to_html_table(df: pd.DataFrame, max_rows=40) -> str:
    if df is None or len(df) == 0:
        return "<p><em>(vacío)</em></p>"
    return df.head(max_rows).to_html(index=False, border=1, escape=True)

def write_report(path: str,
                 meta: Dict,
                 top_label_values: pd.Series,
                 diag_ct: pd.DataFrame,
                 auc_df: pd.DataFrame,
                 best_res: Optional[ModelResult],
                 notes: List[str],
                 exported_files: List[str]):

    gen = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
    best_auc_str = "N/A"
    best_ct = "N/A"
    if best_res and best_res.auc is not None:
        best_auc_str = f"{best_res.auc:.4f}"
        best_ct = best_res.celltype

    html = f"""<!doctype html>
<html lang="es"><head><meta charset="utf-8"/>
<title>Informe Alzheimer — tun7</title>
<style>
body {{ font-family: Arial, sans-serif; margin: 24px; line-height: 1.35; }}
.small {{ color:#555; font-size: 0.95em; }}
.card {{ border:1px solid #ddd; border-radius:10px; padding:14px; margin:12px 0; }}
table {{ border-collapse: collapse; width: 100%; }}
th, td {{ border: 1px solid #ddd; padding: 6px; font-size: 0.95em; }}
th {{ background: #fafafa; }}
code {{ background:#f4f4f4; padding:2px 4px; border-radius:4px; }}
</style></head><body>

<h1>Informe Alzheimer — tun7 (automático, robusto)</h1>
<p class="small">Generado: {gen}</p>

<div class="card">
<h2>Resumen</h2>
<ul>
  <li><b>Entrada</b>: <code>{meta.get("input","")}</code></li>
  <li><b>Label</b>: <code>{meta.get("label_col","")}</code> |
      <b>Donor</b>: <code>{meta.get("donor_col","")}</code> |
      <b>Celltype</b>: <code>{meta.get("celltype_col","")}</code></li>
  <li><b>Tokens POS</b>: <code>{", ".join(meta.get("pos_set",[]))}</code></li>
  <li><b>Tokens NEG</b>: <code>{", ".join(meta.get("neg_set",[]))}</code></li>
  <li><b>Min donantes/CT</b>: {meta.get("min_donors_per_ct","")}</li>
  <li><b>Pseudobulk agg</b>: {meta.get("pseudobulk_agg","")}</li>
  <li><b>Mejor celltype</b>: <code>{best_ct}</code> | <b>AUC</b>: {best_auc_str}</li>
</ul>
</div>

<div class="card">
<h2>Diagnóstico de etiquetas (cell-level)</h2>
<p><b>Top valores en la columna de etiqueta (normalizados):</b></p>
{df_to_html_table(top_label_values.reset_index().rename(columns={"index":"valor", 0:"conteo"}), max_rows=20)}
</div>

<div class="card">
<h2>Donantes por celltype y clase (donor-level)</h2>
{df_to_html_table(diag_ct, max_rows=80)}
</div>

<div class="card">
<h2>AUC por celltype (split por donante)</h2>
{df_to_html_table(auc_df, max_rows=80)}
</div>

<div class="card">
<h2>Top genes del mejor modelo</h2>
{df_to_html_table(best_res.top_genes if best_res else pd.DataFrame(), max_rows=80)}
</div>

<div class="card">
<h2>Notas y próximos pasos</h2>
<ul>
{''.join([f"<li>{x}</li>" for x in notes])}
</ul>
</div>

<div class="card">
<h2>Archivos exportados</h2>
<ul>
{''.join([f"<li><code>{x}</code></li>" for x in exported_files])}
</ul>
</div>

</body></html>
"""
    with open(path, "w", encoding="utf-8") as f:
        f.write(html)


# ----------------------------
# Main
# ----------------------------
def main():
    os.makedirs(OUTDIR, exist_ok=True)
    sc, sp, tqdm, GroupShuffleSplit, StandardScaler, LogisticRegression, roc_auc_score, CalibratedClassifierCV = import_deps()

    info(f"[carga] Cargando AnnData preprocesado: {IN_ADATA}")
    if not os.path.exists(IN_ADATA):
        die(f"No existe el archivo: {IN_ADATA}")

    adata = sc.read_h5ad(IN_ADATA)

    for col in [LABEL_COL, DONOR_COL, CELLTYPE_COL]:
        if col not in adata.obs.columns:
            die(f"Falta columna en adata.obs: '{col}'.")

    info(f"[meta] label: {LABEL_COL} | donor: {DONOR_COL} | celltype: {CELLTYPE_COL}")

    # Etiquetas cell-level robustas
    y_cell, s_norm = build_cell_level_y(adata, LABEL_COL)
    valid_mask = ~pd.isna(y_cell)

    y_cell_valid = y_cell[valid_mask].astype(int)
    donors_valid = adata.obs[DONOR_COL].astype(str).to_numpy()[valid_mask]
    celltypes_valid = adata.obs[CELLTYPE_COL].astype(str).to_numpy()[valid_mask]

    top_vals = pd.Series(s_norm).value_counts().head(20)
    diag_labels_path = os.path.join(OUTDIR, "diagnostico_etiquetas.csv")
    pd.DataFrame({"valor": top_vals.index, "conteo": top_vals.values}).to_csv(diag_labels_path, index=False, encoding="utf-8")

    c0 = int((y_cell_valid == 0).sum())
    c1 = int((y_cell_valid == 1).sum())
    info(f"[label] Etiquetas válidas: {len(y_cell_valid)}/{adata.n_obs} | control={c0} ad={c1}")

    if len(np.unique(y_cell_valid)) < 2:
        manual_path = os.path.join(OUTDIR, "donor_level_table_para_etiquetado_manual.csv")
        dfm = pd.DataFrame({"donor": donors_valid, "label_raw_norm": pd.Series(s_norm)[valid_mask].to_numpy(), "y_cell": y_cell_valid})
        donor_summary = (dfm.groupby("donor")["y_cell"].value_counts().unstack(fill_value=0)
                           .rename(columns={0:"n_control_cells", 1:"n_ad_cells"}).reset_index())
        donor_summary.to_csv(manual_path, index=False, encoding="utf-8")
        die("Monoclase a nivel célula tras mapeo. Revisa POS/NEG o cambia columna label. "
            f"Exportado: {manual_path}")

    # Etiqueta donor-level por mayoría
    donor2y = donor_label_from_cells(donors_valid, y_cell_valid)
    donor_y = pd.Series(donors_valid).map(donor2y).to_numpy()

    df_diag = pd.DataFrame({"donor": donors_valid, "celltype": celltypes_valid, "y_donor": donor_y}).dropna()
    diag_ct = (df_diag.groupby(["celltype", "y_donor"])["donor"].nunique()
                     .unstack(fill_value=0).reset_index()
                     .rename(columns={0:"donantes_control", 1:"donantes_ad"}))
    diag_ct["donantes_total"] = diag_ct["donantes_control"] + diag_ct["donantes_ad"]

    diag_ct_path = os.path.join(OUTDIR, "donantes_por_celltype_y_clase.csv")
    diag_ct.to_csv(diag_ct_path, index=False, encoding="utf-8")

    elig = diag_ct[
        (diag_ct["donantes_control"] >= max(1, MIN_DONORS_PER_CT//2)) &
        (diag_ct["donantes_ad"] >= max(1, MIN_DONORS_PER_CT//2)) &
        (diag_ct["donantes_total"] >= MIN_DONORS_PER_CT)
    ]["celltype"].astype(str).tolist()

    notes = []
    exported = [diag_labels_path, diag_ct_path]
    auc_df = pd.DataFrame()
    best = None

    if len(elig) == 0:
        info("[aviso] No hay celltypes elegibles. Fallback GLOBAL (solo donante).")
        notes.append("No hay celltypes con donantes de ambas clases y mínimo suficiente. Fallback a GLOBAL por donante.")

        df_pb = pseudobulk(adata[valid_mask].copy(), donors_valid, celltypes=None)
        y_pb = df_pb["donor"].map(donor2y).to_numpy()

        if len(np.unique(y_pb)) < 2:
            manual_path = os.path.join(OUTDIR, "donor_level_table_para_etiquetado_manual.csv")
            diag_global = (pd.DataFrame({"donor": donors_valid, "y_cell": y_cell_valid})
                           .groupby("donor")["y_cell"].value_counts().unstack(fill_value=0)
                           .rename(columns={0:"n_control_cells", 1:"n_ad_cells"}).reset_index())
            diag_global.to_csv(manual_path, index=False, encoding="utf-8")
            die("A nivel DONANTE sigue habiendo monoclase. "
                f"Exportado: {manual_path}")

        feature_cols = [c for c in df_pb.columns if c not in ("donor", "celltype")]
        groups = df_pb["donor"].astype(str).to_numpy()

        auc, model, p_test, y_test = train_logreg_group_split(df_pb, y_pb.astype(int), groups, feature_cols, test_size=TEST_SIZE, seed=RANDOM_STATE)
        top_genes = top_genes_from_model(df_pb, y_pb.astype(int), feature_cols, topn=TOPN_GENES)

        auc_df = pd.DataFrame([{
            "celltype": "GLOBAL",
            "auc": auc,
            "n_samples": int(len(df_pb)),
            "n_donors": int(df_pb["donor"].nunique()),
            "n_pos": int((y_pb == 1).sum()),
            "n_neg": int((y_pb == 0).sum())
        }])

        auc_path = os.path.join(OUTDIR, "auc_por_celltype.csv")
        auc_df.to_csv(auc_path, index=False, encoding="utf-8")
        exported.append(auc_path)

        genes_path = os.path.join(OUTDIR, "top_genes_mejor_celltype.csv")
        top_genes.to_csv(genes_path, index=False, encoding="utf-8")
        exported.append(genes_path)

        best = ModelResult("GLOBAL", auc, len(df_pb), int(df_pb["donor"].nunique()),
                           int((y_pb == 1).sum()), int((y_pb == 0).sum()), top_genes)

    else:
        info(f"[celltypes] Elegibles (>= {MIN_DONORS_PER_CT} donantes y 2 clases): {elig}")

        df_pb_all = pseudobulk(adata[valid_mask].copy(), donors_valid, celltypes=celltypes_valid)
        df_pb_all["y"] = df_pb_all["donor"].map(donor2y).to_numpy()

        auc_rows = []
        results = []

        for ct in elig:
            df_ct = df_pb_all[df_pb_all["celltype"] == ct].copy()
            df_ct = df_ct.dropna(subset=["y"])
            y_ct = df_ct["y"].astype(int).to_numpy()

            if len(np.unique(y_ct)) < 2:
                continue

            feature_cols = [c for c in df_ct.columns if c not in ("donor", "celltype", "y")]
            groups = df_ct["donor"].astype(str).to_numpy()

            auc, model, p_test, y_test = train_logreg_group_split(df_ct, y_ct, groups, feature_cols, test_size=TEST_SIZE, seed=RANDOM_STATE)
            top_genes = top_genes_from_model(df_ct, y_ct, feature_cols, topn=TOPN_GENES)

            res = ModelResult(ct, auc, len(df_ct), int(df_ct["donor"].nunique()),
                              int((y_ct == 1).sum()), int((y_ct == 0).sum()), top_genes)
            results.append(res)

            auc_rows.append({
                "celltype": ct,
                "auc": auc,
                "n_samples": int(len(df_ct)),
                "n_donors": int(df_ct["donor"].nunique()),
                "n_pos": int((y_ct == 1).sum()),
                "n_neg": int((y_ct == 0).sum())
            })

        if len(results) == 0:
            die("No se pudo entrenar en ningún celltype elegible (algo raro en etiquetas/filtrado).")

        auc_df = pd.DataFrame(auc_rows).sort_values("auc", ascending=False)
        auc_path = os.path.join(OUTDIR, "auc_por_celltype.csv")
        auc_df.to_csv(auc_path, index=False, encoding="utf-8")
        exported.append(auc_path)

        best = sorted(results, key=lambda r: (r.auc if r.auc is not None else -1), reverse=True)[0]
        genes_path = os.path.join(OUTDIR, "top_genes_mejor_celltype.csv")
        best.top_genes.to_csv(genes_path, index=False, encoding="utf-8")
        exported.append(genes_path)

        best_pb_path = os.path.join(OUTDIR, "pseudobulk_mejor_celltype.csv")
        df_pb_all[df_pb_all["celltype"] == best.celltype].to_csv(best_pb_path, index=False, encoding="utf-8")
        exported.append(best_pb_path)

        notes.append("Entrenamiento con split por donante (evita leakage).")
        notes.append("Top genes = hipótesis asociativas (prioriza rutas/targets y validación).")

    report_path = os.path.join(OUTDIR, "informe_alzheimer_tun7.html")

    meta = {
        "input": IN_ADATA,
        "label_col": LABEL_COL,
        "donor_col": DONOR_COL,
        "celltype_col": CELLTYPE_COL,
        "pos_set": POS_SET,
        "neg_set": NEG_SET,
        "min_donors_per_ct": MIN_DONORS_PER_CT,
        "pseudobulk_agg": PSEUDOBULK_AGG
    }

    top_vals_series = pd.Series(s_norm).value_counts().head(20)

    write_report(
        report_path,
        meta=meta,
        top_label_values=top_vals_series,
        diag_ct=diag_ct.sort_values("donantes_total", ascending=False),
        auc_df=auc_df,
        best_res=best,
        notes=notes + [
            "Si aún hay monoclase: revisa tokens POS/NEG y evita tokens cortos (como 'ad').",
            "Paso siguiente: enriquecer rutas con los top genes del mejor celltype y validar experimentalmente."
        ],
        exported_files=exported + [report_path]
    )

    info(f"[guardado] Informe: {report_path}")
    info("✅ tun7 completado.")

if __name__ == "__main__":
    main()
