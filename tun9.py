#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
tun9.py — Pipeline avanzado y AUTOMÁTICO (pseudobulk + modelos por celltype + AUC robusto + DE + simulación + reporte HTML)

Objetivo (investigación seria):
- Convertir scRNA/snRNA en señales a nivel DONANTE (pseudobulk), evitando leakage.
- Evaluar por celltype (donante×celltype) para localizar el tejido/célula más informativa.
- Exportar: AUC por celltype (con múltiples seeds), top genes del mejor modelo, DE simple, simulación in silico.
- Generar un informe HTML EXTENSO con todo lo relevante y avisos si el dataset queda monoclase.

Requisitos:
- Haber ejecutado tu pipeline anterior y tener: ad_c2s_out/data_processed/adata_pp.h5ad
- Paquetes: scanpy, numpy, pandas, scipy, scikit-learn, tqdm, matplotlib (opcional pero recomendado)

Ejecutar:
  python tun9.py

Variables de entorno útiles:
  AD_C2S_IN_H5AD=ad_c2s_out\\data_processed\\adata_pp.h5ad
  AD_C2S_OUTDIR=ad_c2s_out\\reports_tun9
  AD_C2S_LABEL_COL=Pathology
  AD_C2S_DONOR_COL=ROSMAP_IndividualID
  AD_C2S_CELLTYPE_COL=RNA.Class

  AD_C2S_POS_SET=alz,alzheimer,earlyad,latead
  AD_C2S_NEG_SET=nonad,noad,no_ad,control,ctl,healthy,normal,nci,cognitively normal

  AD_C2S_MIN_DONORS_PER_CT=10
  AD_C2S_TEST_SIZE=0.25
  AD_C2S_SEEDS=13,23,37,41,59,73,101,131,151,181
  AD_C2S_TOPN_GENES=50
  AD_C2S_DE_TOP=250
  AD_C2S_SIM_TOP=50
  AD_C2S_SIM_DELTA=0.25
  AD_C2S_CALIBRATE=0   (1 para calibrar probabilidades con Platt/Isotonic)
"""

from __future__ import annotations

import os
import sys
import time
import math
import warnings
from dataclasses import dataclass
from typing import Dict, List, Tuple, Optional

import numpy as np
import pandas as pd


def _err(msg: str, exit_code: int = 1):
    print("\n[ERROR]", msg, file=sys.stderr)
    sys.exit(exit_code)


def _warn(msg: str):
    print(f"[aviso] {msg}")


def _info(msg: str):
    print(msg)


def _import_deps():
    """Late imports para errores limpios."""
    try:
        import scanpy as sc
        from scipy import sparse
        from tqdm import tqdm
        from sklearn.model_selection import GroupShuffleSplit
        from sklearn.preprocessing import StandardScaler
        from sklearn.pipeline import Pipeline
        from sklearn.linear_model import LogisticRegression
        from sklearn.metrics import roc_auc_score, classification_report
        from sklearn.calibration import CalibratedClassifierCV
    except Exception as e:
        _err(
            "Faltan dependencias o falló un import.\n"
            f"Detalle: {e}\n\n"
            "Solución típica:\n"
            "  pip install -U scanpy scipy scikit-learn tqdm matplotlib\n"
        )
    return sc, sparse, tqdm, GroupShuffleSplit, StandardScaler, Pipeline, LogisticRegression, roc_auc_score, classification_report, CalibratedClassifierCV


def _parse_set_env(varname: str, default_csv: str) -> List[str]:
    s = os.getenv(varname, default_csv).strip()
    items = [x.strip().lower() for x in s.split(",") if x.strip()]
    # unique preserving order
    seen = set()
    out = []
    for it in items:
        if it not in seen:
            out.append(it)
            seen.add(it)
    return out


def _to_str_norm(x) -> str:
    if x is None or (isinstance(x, float) and np.isnan(x)):
        return ""
    return str(x).strip().lower()


def map_labels_with_tokens(series: pd.Series, pos_tokens: List[str], neg_tokens: List[str]) -> Tuple[np.ndarray, Dict[str, int]]:
    """
    Mapea un texto -> {0,1} según tokens. Devuelve y_bin (int) y mapping descriptivo.

    Regla anti-ambigüedad:
    - Busca NEG y POS; si ambos aparecen, prioriza NEG si detecta "nonad/noad/no_ad".
    """
    vals = series.astype(str).map(_to_str_norm).values
    y = np.full(len(vals), -1, dtype=np.int32)

    for i, v in enumerate(vals):
        hit_neg = any(t in v for t in neg_tokens)
        hit_pos = any(t in v for t in pos_tokens)
        if hit_neg and not hit_pos:
            y[i] = 0
        elif hit_pos and not hit_neg:
            y[i] = 1
        elif hit_neg and hit_pos:
            if ("nonad" in v) or ("noad" in v) or ("no_ad" in v):
                y[i] = 0
            else:
                y[i] = 1

    mapping = {"control_like": 0, "ad_like": 1}
    return y, mapping


def top_value_counts(series: pd.Series, n: int = 20) -> pd.DataFrame:
    vals = series.astype(str).map(_to_str_norm)
    vc = vals.value_counts(dropna=False).head(n).reset_index()
    vc.columns = ["valor", "count"]
    return vc


@dataclass
class TrainResult:
    celltype: str
    auc_mean: Optional[float]
    auc_std: Optional[float]
    auc_seeds: Dict[int, float]
    n_samples: int
    n_donors: int
    n_pos: int
    n_neg: int
    best_seed: Optional[int]
    best_model: Optional[object]
    best_coef: Optional[np.ndarray]
    feature_names: Optional[np.ndarray]
    report_text: Optional[str]


def _build_pseudobulk(
    X,
    donors: np.ndarray,
    celltypes: np.ndarray,
    y_bin: np.ndarray,
    var_names: np.ndarray,
    sparse_mod
) -> pd.DataFrame:
    """
    Construye pseudobulk por donor×celltype (media por grupo).
    IMPORTANTE: convierte masks a numpy bool para evitar errores scipy (Series.nonzero).
    """
    donors = np.asarray(donors)
    celltypes = np.asarray(celltypes)
    y_bin = np.asarray(y_bin)

    valid = (y_bin >= 0) & pd.notna(donors) & pd.notna(celltypes)
    valid = np.asarray(valid, dtype=bool)

    donors_v = donors[valid].astype(str)
    cell_v = celltypes[valid].astype(str)
    y_v = y_bin[valid].astype(int)

    if sparse_mod.issparse(X):
        Xv = X[valid]
    else:
        Xv = np.asarray(X)[valid]

    groups = pd.DataFrame({"donor": donors_v, "celltype": cell_v, "y": y_v})
    groups["key"] = groups["donor"].astype(str) + "||" + groups["celltype"].astype(str)

    # label por grupo = mayoría
    y_grp = groups.groupby("key")["y"].agg(lambda s: int(np.round(s.mean())))
    keys = y_grp.index.values
    donors_g = np.array([k.split("||")[0] for k in keys], dtype=object)
    cell_g = np.array([k.split("||")[1] for k in keys], dtype=object)
    y_g = y_grp.values.astype(int)

    key_to_rows = groups.groupby("key").indices
    n_groups = len(keys)
    n_genes = len(var_names)
    pb = np.zeros((n_groups, n_genes), dtype=np.float32)

    from tqdm import tqdm
    for gi, k in enumerate(tqdm(keys, desc="[pseudobulk] grupos", unit="grupo")):
        idx = key_to_rows[k]
        if sparse_mod.issparse(Xv):
            m = Xv[idx].mean(axis=0)
            pb[gi, :] = np.asarray(m).ravel()
        else:
            pb[gi, :] = Xv[idx].mean(axis=0)

    df = pd.DataFrame(pb, columns=var_names)
    df.insert(0, "y", y_g)
    df.insert(0, "celltype", cell_g)
    df.insert(0, "donor", donors_g)
    return df


def _build_pseudobulk_global(
    X,
    donors: np.ndarray,
    y_bin: np.ndarray,
    var_names: np.ndarray,
    sparse_mod
) -> pd.DataFrame:
    """Pseudobulk SOLO por donor (fallback)."""
    donors = np.asarray(donors)
    y_bin = np.asarray(y_bin)
    valid = (y_bin >= 0) & pd.notna(donors)
    valid = np.asarray(valid, dtype=bool)

    donors_v = donors[valid].astype(str)
    y_v = y_bin[valid].astype(int)

    if sparse_mod.issparse(X):
        Xv = X[valid]
    else:
        Xv = np.asarray(X)[valid]

    groups = pd.DataFrame({"donor": donors_v, "y": y_v})
    y_grp = groups.groupby("donor")["y"].agg(lambda s: int(np.round(s.mean())))
    donors_g = y_grp.index.values.astype(object)
    y_g = y_grp.values.astype(int)

    key_to_rows = groups.groupby("donor").indices
    n_groups = len(donors_g)
    n_genes = len(var_names)
    pb = np.zeros((n_groups, n_genes), dtype=np.float32)

    from tqdm import tqdm
    for gi, k in enumerate(tqdm(donors_g, desc="[pseudobulk] donantes", unit="donante")):
        idx = key_to_rows[k]
        if sparse_mod.issparse(Xv):
            m = Xv[idx].mean(axis=0)
            pb[gi, :] = np.asarray(m).ravel()
        else:
            pb[gi, :] = Xv[idx].mean(axis=0)

    df = pd.DataFrame(pb, columns=var_names)
    df.insert(0, "y", y_g)
    df.insert(0, "celltype", "GLOBAL")
    df.insert(0, "donor", donors_g)
    return df


def _eligible_celltypes(df_pb: pd.DataFrame, min_donors: int) -> pd.DataFrame:
    g = df_pb.groupby(["celltype", "y"])["donor"].nunique().unstack(fill_value=0)
    if 0 not in g.columns:
        g[0] = 0
    if 1 not in g.columns:
        g[1] = 0
    g = g.reset_index().rename(columns={0: "donantes_control", 1: "donantes_ad"})
    g["donantes_total"] = g["donantes_control"] + g["donantes_ad"]
    g["elegible"] = (g["donantes_control"] >= 1) & (g["donantes_ad"] >= 1) & (g["donantes_total"] >= min_donors)
    return g


def _train_one_celltype(
    df_ct: pd.DataFrame,
    test_size: float,
    seed: int,
    calibrate: bool,
    GroupShuffleSplit,
    StandardScaler,
    Pipeline,
    LogisticRegression,
    roc_auc_score,
    classification_report,
    CalibratedClassifierCV
) -> Tuple[Optional[float], Optional[object], Optional[np.ndarray], Optional[np.ndarray], Optional[str]]:
    y = df_ct["y"].values.astype(int)
    donors = df_ct["donor"].values.astype(str)
    X = df_ct.drop(columns=["donor", "celltype", "y"]).values.astype(np.float32)

    if len(np.unique(y)) < 2:
        return None, None, None, None, None

    gss = GroupShuffleSplit(n_splits=1, test_size=test_size, random_state=seed)
    train_idx, test_idx = next(gss.split(X, y, groups=donors))

    Xtr, Xte = X[train_idx], X[test_idx]
    ytr, yte = y[train_idx], y[test_idx]

    if len(np.unique(ytr)) < 2 or len(np.unique(yte)) < 2:
        return None, None, None, None, None

    base = Pipeline(steps=[
        ("scaler", StandardScaler(with_mean=True, with_std=True)),
        ("clf", LogisticRegression(
            solver="saga",
            penalty="elasticnet",
            l1_ratio=0.5,
            C=1.0,
            max_iter=5000,
            class_weight="balanced",
            random_state=seed,
            n_jobs=None
        ))
    ])

    if calibrate:
        model = CalibratedClassifierCV(base, method="isotonic", cv=3)
    else:
        model = base

    model.fit(Xtr, ytr)

    p = model.predict_proba(Xte)[:, 1]
    auc = float(roc_auc_score(yte, p))
    rep = classification_report(yte, (p >= 0.5).astype(int), digits=4)

    coef = None
    if calibrate:
        try:
            coef = model.base_estimator.named_steps["clf"].coef_.ravel()
        except Exception:
            coef = None
    else:
        try:
            coef = model.named_steps["clf"].coef_.ravel()
        except Exception:
            coef = None

    feat_names = df_ct.drop(columns=["donor", "celltype", "y"]).columns.values
    return auc, model, coef, feat_names, rep


def train_by_celltype(
    df_pb: pd.DataFrame,
    min_donors: int,
    test_size: float,
    seeds: List[int],
    calibrate: bool,
    GroupShuffleSplit,
    StandardScaler,
    Pipeline,
    LogisticRegression,
    roc_auc_score,
    classification_report,
    CalibratedClassifierCV
) -> Tuple[pd.DataFrame, Dict[str, TrainResult], str]:
    diag = _eligible_celltypes(df_pb, min_donors=min_donors)
    elig = diag[diag["elegible"]].copy()
    if len(elig) == 0:
        return diag, {}, "No hay celltypes elegibles (ambas clases + donantes suficientes)."

    results: Dict[str, TrainResult] = {}
    for ct in elig["celltype"].tolist():
        df_ct = df_pb[df_pb["celltype"] == ct].copy()
        n_samples = len(df_ct)
        n_donors = df_ct["donor"].nunique()
        n_pos = int((df_ct["y"] == 1).sum())
        n_neg = int((df_ct["y"] == 0).sum())

        aucs: Dict[int, float] = {}
        best = (-1.0, None, None, None, None)  # auc, model, coef, feat_names, rep

        for sd in seeds:
            auc, model, coef, feat_names, rep = _train_one_celltype(
                df_ct, test_size, sd, calibrate,
                GroupShuffleSplit, StandardScaler, Pipeline, LogisticRegression,
                roc_auc_score, classification_report, CalibratedClassifierCV
            )
            if auc is None:
                continue
            aucs[sd] = float(auc)
            if auc > best[0]:
                best = (auc, model, coef, feat_names, rep)

        if len(aucs) == 0:
            res = TrainResult(ct, None, None, {}, n_samples, n_donors, n_pos, n_neg, None, None, None, None, None)
        else:
            auc_vals = np.array(list(aucs.values()), dtype=float)
            res = TrainResult(
                celltype=ct,
                auc_mean=float(auc_vals.mean()),
                auc_std=float(auc_vals.std(ddof=1)) if len(auc_vals) > 1 else 0.0,
                auc_seeds=aucs,
                n_samples=n_samples,
                n_donors=n_donors,
                n_pos=n_pos,
                n_neg=n_neg,
                best_seed=int(max(aucs, key=lambda k: aucs[k])),
                best_model=best[1],
                best_coef=best[2],
                feature_names=best[3],
                report_text=best[4]
            )
        results[ct] = res

    return diag, results, "OK"


def pick_best_celltype(results: Dict[str, TrainResult]) -> Optional[TrainResult]:
    best = None
    for r in results.values():
        if r.auc_mean is None:
            continue
        if best is None or r.auc_mean > best.auc_mean:
            best = r
    return best


def top_genes_from_coef(feature_names: np.ndarray, coef: np.ndarray, topn: int) -> pd.DataFrame:
    df = pd.DataFrame({"gene": feature_names, "coef": coef})
    df["abs_coef"] = df["coef"].abs()
    df = df.sort_values("abs_coef", ascending=False).head(topn).copy()
    df["direction"] = np.where(df["coef"] > 0, "↑ asociado a AD", "↓ asociado a AD")
    return df


def de_simple_ttest(df_ct: pd.DataFrame, genes: List[str]) -> pd.DataFrame:
    from scipy.stats import ttest_ind
    ad = df_ct[df_ct["y"] == 1]
    co = df_ct[df_ct["y"] == 0]
    out = []
    for g in genes:
        xa = ad[g].values.astype(float)
        xc = co[g].values.astype(float)
        log2fc = float((xa.mean() - xc.mean()) / math.log(2.0))
        try:
            p = float(ttest_ind(xa, xc, equal_var=False, nan_policy="omit").pvalue)
        except Exception:
            p = float("nan")
        out.append((g, log2fc, p))
    return pd.DataFrame(out, columns=["gene", "log2FC_AD_vs_Control", "pvalue"]).sort_values("pvalue", na_position="last")


def simulate_intervention(
    df_ct: pd.DataFrame,
    coef: np.ndarray,
    feature_names: np.ndarray,
    top_k: int,
    delta: float
) -> pd.DataFrame:
    X = df_ct.drop(columns=["donor", "celltype", "y"]).values.astype(np.float32)
    w = coef.astype(np.float32)
    base = X @ w
    base_p = 1.0 / (1.0 + np.exp(-base))

    idx = np.argsort(np.abs(w))[::-1][:top_k]
    X2 = X.copy()
    for j in idx:
        if w[j] > 0:
            X2[:, j] = X2[:, j] - delta
        else:
            X2[:, j] = X2[:, j] + delta

    new = X2 @ w
    new_p = 1.0 / (1.0 + np.exp(-new))

    return pd.DataFrame([{
        "escenario": f"intervencion_top{top_k}_delta{delta}",
        "prob_media_AD_base": float(np.mean(base_p)),
        "prob_media_AD_intervencion": float(np.mean(new_p)),
        "delta": float(np.mean(new_p) - np.mean(base_p)),
    }])


def _safe_float(x) -> str:
    if x is None:
        return "N/A"
    try:
        if math.isnan(float(x)) or math.isinf(float(x)):
            return "N/A"
    except Exception:
        return "N/A"
    return f"{float(x):.4f}"


def write_html_report(
    out_html: str,
    meta: Dict,
    vc_labels: pd.DataFrame,
    donors_by_class: pd.DataFrame,
    donors_ct: pd.DataFrame,
    auc_table: pd.DataFrame,
    best: Optional[TrainResult],
    top_genes: Optional[pd.DataFrame],
    de_df: Optional[pd.DataFrame],
    sim_df: Optional[pd.DataFrame],
    extra_notes: List[str],
    exported_files: List[str]
):
    now = time.strftime("%Y-%m-%d %H:%M:%S")
    best_ct = best.celltype if best else "N/A"
    best_auc = _safe_float(best.auc_mean) if best else "N/A"

    def _df_to_html(df: Optional[pd.DataFrame]) -> str:
        if df is None or len(df) == 0:
            return "<p class='small'>(vacío)</p>"
        return df.to_html(index=False, escape=True)

    files_html = "\n".join([f"<li><code>{os.path.basename(p)}</code> — <span class='small'>{p}</span></li>" for p in exported_files])
    notes_html = "".join([f"<li>{n}</li>" for n in extra_notes]) if extra_notes else "<li>(sin notas adicionales)</li>"

    html = f"""<!doctype html>
<html lang="es">
<head>
<meta charset="utf-8"/>
<title>Informe Alzheimer — tun9</title>
<style>
body {{ font-family: Arial, sans-serif; margin: 24px; line-height: 1.35; }}
.small {{ color:#555; font-size: 0.95em; }}
.card {{ border:1px solid #ddd; border-radius:10px; padding:14px; margin:12px 0; }}
table {{ border-collapse: collapse; width: 100%; }}
th, td {{ border: 1px solid #ddd; padding: 6px; font-size: 0.95em; }}
th {{ background: #fafafa; }}
code {{ background:#f4f4f4; padding:2px 4px; border-radius:4px; }}
pre {{ background:#f7f7f7; padding:10px; border-radius:10px; }}
</style>
</head>
<body>

<h1>Informe Alzheimer — tun9 (automático, robusto)</h1>
<p class="small">Generado: {now}</p>

<div class="card">
<h2>Resumen ejecutivo</h2>
<ul>
  <li><b>Entrada</b>: <code>{meta.get("in_h5ad","")}</code></li>
  <li><b>Label</b>: <code>{meta.get("label_col","")}</code> |
      <b>Donor</b>: <code>{meta.get("donor_col","")}</code> |
      <b>Celltype</b>: <code>{meta.get("celltype_col","")}</code></li>
  <li><b>Tokens POS</b>: <code>{", ".join(meta.get("pos_tokens", []))}</code></li>
  <li><b>Tokens NEG</b>: <code>{", ".join(meta.get("neg_tokens", []))}</code></li>
  <li><b>Min donantes/CT</b>: {meta.get("min_donors_per_ct", "")}</li>
  <li><b>Seeds</b>: <code>{",".join(map(str, meta.get("seeds", [])))}</code></li>
  <li><b>Calibración</b>: {"sí" if meta.get("calibrate", False) else "no"}</li>
  <li><b>Mejor celltype</b>: <code>{best_ct}</code> |
      <b>AUC media</b>: {best_auc}</li>
</ul>
<p class="small">
<b>Nota crítica:</b> un AUC ~0.60–0.65 indica señal moderada. Útil para generar <i>hipótesis</i> (genes/rutas) y priorizar validaciones, no para concluir causalidad.
</p>
</div>

<div class="card">
<h2>Diagnóstico de etiquetas (cell-level)</h2>
<p><b>Top valores en la columna de etiqueta (normalizados):</b></p>
{_df_to_html(vc_labels)}
</div>

<div class="card">
<h2>Donantes por clase (donor-level)</h2>
{_df_to_html(donors_by_class)}
</div>

<div class="card">
<h2>Donantes por celltype y clase</h2>
{_df_to_html(donors_ct)}
</div>

<div class="card">
<h2>AUC por celltype (split por donante, múltiples seeds)</h2>
{_df_to_html(auc_table)}
<p class="small">
AUC = media±desviación sobre seeds válidas. Seeds degeneradas (sin ambas clases en train/test) se descartan.
</p>
</div>

<div class="card">
<h2>Mejor modelo — detalles</h2>
<p><b>Celltype:</b> <code>{best_ct}</code> | <b>AUC media:</b> {best_auc} | <b>Mejor seed:</b> {best.best_seed if best else "N/A"}</p>
<pre>{(best.report_text or "").strip() if best else ""}</pre>
</div>

<div class="card">
<h2>Top genes del mejor modelo (por |coef|)</h2>
{_df_to_html(top_genes)}
</div>

<div class="card">
<h2>DE simple (t-test) en pseudobulk del mejor celltype</h2>
{_df_to_html(de_df)}
</div>

<div class="card">
<h2>Simulación in silico (intervención)</h2>
{_df_to_html(sim_df)}
</div>

<div class="card">
<h2>Acciones recomendadas si tu dataset queda monoclase</h2>
<ol>
<li>Abre este informe y mira los <b>Top valores</b> en la columna de etiqueta para ver si realmente existen controles.</li>
<li>Si todos los donantes quedan como AD, ajusta <code>AD_C2S_NEG_SET</code> (ej.: <i>NoAD</i>, <i>Normal</i>, <i>Cognitively normal</i>, <i>NCI</i>).</li>
<li>Si la columna actual no sirve, prueba otra columna: <code>AD_C2S_LABEL_COL</code> (p.ej.: diagnosis, Dx, braak, cerad, cogdx).</li>
<li>Comprueba si el dataset cargado contiene controles (podría ser un subconjunto solo AD).</li>
<li>Si quieres, etiqueta manualmente donante→clase (exporta tabla y reinyecta en adata.obs).</li>
<li>Para entrenar por celltype necesitas donantes AD y Control dentro del mismo celltype.</li>
</ol>
</div>

<div class="card">
<h2>Siguientes pasos científicos (rigurosos) para avanzar hacia hipótesis terapéuticas</h2>
<ol>
<li><b>Validación del etiquetado</b> (fundamental).</li>
<li><b>Pseudobulk + DE robusto</b> (ideal con GLM/DESeq2/edgeR o equivalente) para obtener genes consistentes a nivel donante.</li>
<li><b>Rutas/módulos</b>: agrupa señales en módulos biológicos (inflamación, sinapsis, mielina, estrés ER, etc.).</li>
<li><b>Priorización de targets</b>: combina coeficientes + DE + conocimiento de rutas; evita “un gen mágico”.</li>
<li><b>Validación cruzada fuerte</b>: 5–10 splits por donante y CI del AUC.</li>
<li><b>Validación externa</b>: otra cohorte snRNA para confirmar genes/rutas.</li>
<li><b>Translación experimental</b>: iPSC/CRISPRi/a, co-cultivos, organoides, proteómica/inmuno según ruta.</li>
</ol>
</div>

<div class="card">
<h2>Notas y alertas</h2>
<ul>{notes_html}</ul>
</div>

<div class="card">
<h2>Archivos exportados</h2>
<ul>{files_html}</ul>
</div>

</body></html>"""
    with open(out_html, "w", encoding="utf-8") as f:
        f.write(html)


def main():
    sc, sparse, tqdm, GroupShuffleSplit, StandardScaler, Pipeline, LogisticRegression, roc_auc_score, classification_report, CalibratedClassifierCV = _import_deps()

    IN_H5AD = os.getenv("AD_C2S_IN_H5AD", r"ad_c2s_out\data_processed\adata_pp.h5ad")
    OUTDIR = os.getenv("AD_C2S_OUTDIR", r"ad_c2s_out\reports_tun9")
    LABEL_COL = os.getenv("AD_C2S_LABEL_COL", "Pathology")
    DONOR_COL = os.getenv("AD_C2S_DONOR_COL", "ROSMAP_IndividualID")
    CELLTYPE_COL = os.getenv("AD_C2S_CELLTYPE_COL", "RNA.Class")

    POS_TOKENS = _parse_set_env("AD_C2S_POS_SET", "alz,alzheimer,earlyad,latead")
    NEG_TOKENS = _parse_set_env("AD_C2S_NEG_SET", "nonad,noad,no_ad,control,ctl,healthy,normal,nci,cognitively normal")

    MIN_DONORS = int(os.getenv("AD_C2S_MIN_DONORS_PER_CT", "10"))
    TEST_SIZE = float(os.getenv("AD_C2S_TEST_SIZE", "0.25"))
    SEEDS = [int(s.strip()) for s in os.getenv("AD_C2S_SEEDS", "13,23,37,41,59,73,101,131,151,181").split(",") if s.strip()]
    TOPN_GENES = int(os.getenv("AD_C2S_TOPN_GENES", "50"))
    DE_TOP = int(os.getenv("AD_C2S_DE_TOP", "250"))
    SIM_TOP = int(os.getenv("AD_C2S_SIM_TOP", "50"))
    SIM_DELTA = float(os.getenv("AD_C2S_SIM_DELTA", "0.25"))
    CALIBRATE = os.getenv("AD_C2S_CALIBRATE", "0").strip() == "1"

    os.makedirs(OUTDIR, exist_ok=True)

    _info(f"[carga] Cargando AnnData preprocesado: {IN_H5AD}")
    adata = sc.read_h5ad(IN_H5AD)

    for col in [LABEL_COL, DONOR_COL, CELLTYPE_COL]:
        if col not in adata.obs.columns:
            _err(f"No existe la columna '{col}' en adata.obs. Ejemplo columnas: {list(adata.obs.columns)[:30]} ...")

    _info(f"[meta] label: {LABEL_COL} | donor: {DONOR_COL} | celltype: {CELLTYPE_COL}")

    y_bin, mapping = map_labels_with_tokens(adata.obs[LABEL_COL], POS_TOKENS, NEG_TOKENS)
    valid_mask = (y_bin >= 0)
    _info(f"[label] Etiquetas válidas: {int(valid_mask.sum())}/{len(y_bin)} | mapping={mapping}")

    vc = top_value_counts(adata.obs[LABEL_COL], n=30)
    vc_path = os.path.join(OUTDIR, "diagnostico_etiquetas.csv")
    vc.to_csv(vc_path, index=False, encoding="utf-8")

    donors = adata.obs[DONOR_COL].astype(str).values
    donors_valid = donors[valid_mask]
    y_valid = y_bin[valid_mask]
    donor_df = pd.DataFrame({"donor": donors_valid, "y": y_valid})
    donor_level = donor_df.groupby("donor")["y"].agg(lambda s: int(np.round(s.mean())))
    donors_by_class = donor_level.value_counts().rename_axis("clase").reset_index(name="n_donantes").sort_values("clase")
    donors_by_class_path = os.path.join(OUTDIR, "donantes_por_clase.csv")
    donors_by_class.to_csv(donors_by_class_path, index=False, encoding="utf-8")

    exported_files = [vc_path, donors_by_class_path]
    extra_notes: List[str] = []

    if donors_by_class["clase"].nunique() < 2:
        _warn("Dataset monoclase a nivel DONANTE. No se puede entrenar AD vs Control con este etiquetado.")
        extra_notes.append("Monoclase a nivel donante: revisa tokens/columna de etiqueta (ver tablas de diagnóstico).")
        out_html = os.path.join(OUTDIR, "informe_alzheimer_tun9.html")
        meta = dict(
            in_h5ad=IN_H5AD,
            label_col=LABEL_COL,
            donor_col=DONOR_COL,
            celltype_col=CELLTYPE_COL,
            pos_tokens=POS_TOKENS,
            neg_tokens=NEG_TOKENS,
            min_donors_per_ct=MIN_DONORS,
            seeds=SEEDS,
            calibrate=CALIBRATE,
        )
        write_html_report(out_html, meta, vc, donors_by_class, pd.DataFrame(), pd.DataFrame(), None, None, None, None, extra_notes, exported_files + [out_html])
        _info(f"[guardado] {out_html}")
        return

    # Pseudobulk donor×celltype
    var_names = adata.var_names.values.astype(str)
    celltypes = adata.obs[CELLTYPE_COL].astype(str).values
    _info("[pseudobulk] Agregando muestras (donante×celltype) ...")
    df_pb = _build_pseudobulk(adata.X, donors, celltypes, y_bin, var_names, sparse)
    pb_path = os.path.join(OUTDIR, "pseudobulk_donor_celltype.csv")
    df_pb.to_csv(pb_path, index=False, encoding="utf-8")
    exported_files.append(pb_path)

    donors_ct = _eligible_celltypes(df_pb, min_donors=1).drop(columns=["elegible"])
    donors_ct_path = os.path.join(OUTDIR, "donantes_por_celltype_y_clase.csv")
    donors_ct.to_csv(donors_ct_path, index=False, encoding="utf-8")
    exported_files.append(donors_ct_path)

    diag_ct = _eligible_celltypes(df_pb, min_donors=MIN_DONORS)
    diag_ct_path = os.path.join(OUTDIR, "diagnostico_donantes_por_celltype.csv")
    diag_ct.to_csv(diag_ct_path, index=False, encoding="utf-8")
    exported_files.append(diag_ct_path)

    diag, results, status = train_by_celltype(
        df_pb=df_pb,
        min_donors=MIN_DONORS,
        test_size=TEST_SIZE,
        seeds=SEEDS,
        calibrate=CALIBRATE,
        GroupShuffleSplit=GroupShuffleSplit,
        StandardScaler=StandardScaler,
        Pipeline=Pipeline,
        LogisticRegression=LogisticRegression,
        roc_auc_score=roc_auc_score,
        classification_report=classification_report,
        CalibratedClassifierCV=CalibratedClassifierCV
    )

    if status != "OK" or len(results) == 0:
        _warn("No hay celltypes elegibles. Fallback GLOBAL (pseudobulk solo por donante).")
        extra_notes.append("No había celltypes elegibles; se usó fallback GLOBAL (solo donante).")
        df_pb = _build_pseudobulk_global(adata.X, donors, y_bin, var_names, sparse)
        pb_path = os.path.join(OUTDIR, "pseudobulk_global_donor.csv")
        df_pb.to_csv(pb_path, index=False, encoding="utf-8")
        exported_files.append(pb_path)

        diag, results, status = train_by_celltype(
            df_pb=df_pb,
            min_donors=2,
            test_size=TEST_SIZE,
            seeds=SEEDS,
            calibrate=CALIBRATE,
            GroupShuffleSplit=GroupShuffleSplit,
            StandardScaler=StandardScaler,
            Pipeline=Pipeline,
            LogisticRegression=LogisticRegression,
            roc_auc_score=roc_auc_score,
            classification_report=classification_report,
            CalibratedClassifierCV=CalibratedClassifierCV
        )

    auc_rows = []
    for ct, r in results.items():
        auc_rows.append({
            "celltype": ct,
            "auc_media": r.auc_mean,
            "auc_std": r.auc_std,
            "n_samples": r.n_samples,
            "n_donors": r.n_donors,
            "n_pos": r.n_pos,
            "n_neg": r.n_neg,
            "seeds_validas": len(r.auc_seeds),
        })
    auc_table = pd.DataFrame(auc_rows).sort_values("auc_media", ascending=False)
    auc_path = os.path.join(OUTDIR, "auc_por_celltype.csv")
    auc_table.to_csv(auc_path, index=False, encoding="utf-8")
    exported_files.append(auc_path)

    best = pick_best_celltype(results)

    top_genes_df = None
    de_df = None
    sim_df = None

    if best and best.best_coef is not None and best.feature_names is not None:
        top_genes_df = top_genes_from_coef(best.feature_names, best.best_coef, TOPN_GENES)
        top_path = os.path.join(OUTDIR, "top_genes_mejor_modelo.csv")
        top_genes_df.to_csv(top_path, index=False, encoding="utf-8")
        exported_files.append(top_path)

        df_ct = df_pb[df_pb["celltype"] == best.celltype].copy()
        pb_best_path = os.path.join(OUTDIR, "pseudobulk_mejor_celltype.csv")
        df_ct.to_csv(pb_best_path, index=False, encoding="utf-8")
        exported_files.append(pb_best_path)

        # DE sobre DE_TOP genes por |coef|
        idx = np.argsort(np.abs(best.best_coef))[::-1][:max(DE_TOP, TOPN_GENES)]
        genes_for_de = best.feature_names[idx].tolist()
        de_df = de_simple_ttest(df_ct, genes_for_de)
        de_path = os.path.join(OUTDIR, "de_simple_mejor_celltype.csv")
        de_df.to_csv(de_path, index=False, encoding="utf-8")
        exported_files.append(de_path)

        sim_df = simulate_intervention(df_ct, best.best_coef, best.feature_names, top_k=SIM_TOP, delta=SIM_DELTA)
        sim_path = os.path.join(OUTDIR, "simulacion_in_silico.csv")
        sim_df.to_csv(sim_path, index=False, encoding="utf-8")
        exported_files.append(sim_path)
    else:
        extra_notes.append("No se pudieron extraer coeficientes del mejor modelo (split degenerado o calibración).")

    out_html = os.path.join(OUTDIR, "informe_alzheimer_tun9.html")
    meta = dict(
        in_h5ad=IN_H5AD,
        label_col=LABEL_COL,
        donor_col=DONOR_COL,
        celltype_col=CELLTYPE_COL,
        pos_tokens=POS_TOKENS,
        neg_tokens=NEG_TOKENS,
        min_donors_per_ct=MIN_DONORS,
        seeds=SEEDS,
        calibrate=CALIBRATE,
    )
    write_html_report(out_html, meta, vc, donors_by_class, donors_ct, auc_table, best, top_genes_df, de_df, sim_df, extra_notes, exported_files + [out_html])

    _info("\n✅ Pipeline tun9 completado.")
    _info(f"   Revisa: {out_html}")
    _info(f"   Carpeta: {OUTDIR}")


if __name__ == "__main__":
    warnings.filterwarnings("default")
    main()
