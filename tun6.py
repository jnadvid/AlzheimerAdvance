#!/usr/bin/env python3
# -*- coding: utf-8 -*-

"""
tun6.py — Pipeline avanzado automático (pseudobulk + modelos por celltype + DE + estabilidad + calibración + Bayes + reporte HTML)

Uso:
  python tun6.py

Entrada esperada:
  ad_c2s_out/data_processed/adata_pp.h5ad

Salidas:
  ad_c2s_out/reports_tun6/  (CSVs + modelos + informe HTML)

Variables de entorno (opcional):
  AD_C2S_IN_H5AD              Ruta adata_pp.h5ad (default: ad_c2s_out/data_processed/adata_pp.h5ad)
  AD_C2S_OUTDIR               Carpeta salida (default: ad_c2s_out/reports_tun6)
  AD_C2S_LABEL_COL            (default: Pathology)
  AD_C2S_DONOR_COL            (default: ROSMAP_IndividualID)
  AD_C2S_CELLTYPE_COL         (default: RNA.Class)

  AD_C2S_POS_SET              tokens positivos (default: "ad,alz,alzheimer,earlyad,latead")
  AD_C2S_NEG_SET              tokens negativos (default: "control,ctl,healthy,no_ad,noad,nonad,normal,nci,cognitively normal")

  AD_C2S_MIN_SAMPLES_PER_CT   min pseudobulk muestras por celltype (default: 50)
  AD_C2S_TOPN_GENES           top genes para listados y estabilidad (default: 50)
  AD_C2S_HVG_LIMIT            max genes usados en modelos (default: 2000)  # si adata_pp ya está HVG, se respetará
  AD_C2S_CV_REPEATS           repeticiones CV (default: 30)
  AD_C2S_TEST_FRACTION        fracción test en cada split (default: 0.2)
  AD_C2S_BOOTSTRAP_REPEATS    bootstraps para estabilidad (default: 100)

  AD_C2S_CALIBRATION          "isotonic" o "sigmoid" (default: isotonic)
"""

import os
import sys
import math
import json
import time
import warnings
from dataclasses import dataclass
from typing import Dict, List, Tuple, Optional

import numpy as np
import pandas as pd
from tqdm import tqdm

warnings.filterwarnings("ignore", category=UserWarning)
warnings.filterwarnings("ignore", category=FutureWarning)

def eprint(*args, **kwargs):
    print(*args, file=sys.stderr, **kwargs)

def die(msg: str, code: int = 1):
    eprint("\n[ERROR]\n" + msg + "\n")
    sys.exit(code)

def ensure_dir(p: str):
    os.makedirs(p, exist_ok=True)

def now_ts():
    return time.strftime("%Y-%m-%d %H:%M:%S")

def read_env(name: str, default: str) -> str:
    v = os.environ.get(name, "").strip()
    return v if v else default

def read_env_int(name: str, default: int) -> int:
    v = os.environ.get(name, "").strip()
    if not v:
        return default
    try:
        return int(v)
    except:
        return default

def read_env_float(name: str, default: float) -> float:
    v = os.environ.get(name, "").strip()
    if not v:
        return default
    try:
        return float(v)
    except:
        return default

def parse_token_set(s: str) -> List[str]:
    return [x.strip().lower() for x in s.split(",") if x.strip()]

def safe_str(x) -> str:
    try:
        if pd.isna(x):
            return ""
    except:
        pass
    return str(x)

def normalize_label_text(x) -> str:
    return safe_str(x).strip().lower()

def map_labels(series: pd.Series, pos_tokens: List[str], neg_tokens: List[str]) -> Tuple[np.ndarray, Dict[str,int], Dict[str,int]]:
    """
    Devuelve y_bin (0/1) con -1 para no mapeadas.
    mapping: {'control_like':0,'ad_like':1}
    counts_raw: conteo de valores originales (top)
    """
    txt = series.astype(str).map(normalize_label_text)
    y = np.full(len(txt), -1, dtype=np.int32)

    def has_any(t: str, tokens: List[str]) -> bool:
        # token match por substring simple (robusto a "lateAD", "Cognitively normal", etc.)
        for tok in tokens:
            if tok and tok in t:
                return True
        return False

    for i, t in enumerate(txt.values):
        if has_any(t, pos_tokens):
            y[i] = 1
        elif has_any(t, neg_tokens):
            y[i] = 0

    mapping = {"control_like": 0, "ad_like": 1}
    counts_raw = txt.value_counts().head(30).to_dict()
    return y, mapping, counts_raw

def auc_ci95(aucs: List[float]) -> Tuple[float, float, float]:
    if len(aucs) == 0:
        return (float("nan"), float("nan"), float("nan"))
    a = np.array(aucs, dtype=float)
    mean = float(np.nanmean(a))
    lo = float(np.nanpercentile(a, 2.5))
    hi = float(np.nanpercentile(a, 97.5))
    return mean, lo, hi

def fdr_bh(pvals: np.ndarray) -> np.ndarray:
    """Benjamini-Hochberg FDR."""
    p = np.asarray(pvals, dtype=float)
    n = p.size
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
    out[order] = np.clip(q, 0, 1)
    return out

@dataclass
class Artifacts:
    outdir: str
    paths: Dict[str, str]

def setup_paths(outdir: str) -> Artifacts:
    ensure_dir(outdir)
    paths = {
        "auc_csv": os.path.join(outdir, "auc_por_celltype.csv"),
        "diag_csv": os.path.join(outdir, "diagnostico_donantes_por_celltype.csv"),
        "pseudobulk_csv": os.path.join(outdir, "pseudobulk_matrix.csv"),  # grande, pero útil
        "best_model_joblib": os.path.join(outdir, "mejor_modelo.joblib"),
        "best_scaler_joblib": os.path.join(outdir, "mejor_scaler.joblib"),
        "best_calibrator_joblib": os.path.join(outdir, "mejor_calibrador.joblib"),
        "best_features_json": os.path.join(outdir, "mejor_features.json"),
        "best_genes_csv": os.path.join(outdir, "mejores_genes.csv"),
        "de_dir": os.path.join(outdir, "DE_por_celltype"),
        "stability_dir": os.path.join(outdir, "estabilidad_por_celltype"),
        "cell_probs_csv": os.path.join(outdir, "probabilidades_por_muestra.csv"),
        "donor_bayes_csv": os.path.join(outdir, "posterior_bayes_por_donante.csv"),
        "report_html": os.path.join(outdir, "informe_alzheimer_tun6.html"),
        "run_meta_json": os.path.join(outdir, "run_meta.json"),
    }
    ensure_dir(paths["de_dir"])
    ensure_dir(paths["stability_dir"])
    return Artifacts(outdir=outdir, paths=paths)

def load_adata(h5ad_path: str):
    try:
        import scanpy as sc
    except Exception as e:
        die(f"No puedo importar scanpy. Error: {e}")

    if not os.path.exists(h5ad_path):
        die(f"No existe el archivo de entrada: {h5ad_path}\nCrea primero adata_pp.h5ad con tun3/tun2.")

    print(f"[{now_ts()}] [carga] Cargando AnnData: {h5ad_path}")
    adata = sc.read_h5ad(h5ad_path)
    return adata

def choose_features(adata, limit: int = 2000) -> np.ndarray:
    """
    Si adata.var tiene 'highly_variable', usa esas. Si no, usa todos.
    Devuelve índices de genes seleccionados.
    """
    if "highly_variable" in adata.var.columns:
        hv = adata.var["highly_variable"].values.astype(bool)
        idx = np.where(hv)[0]
        if idx.size == 0:
            idx = np.arange(adata.n_vars)
    else:
        idx = np.arange(adata.n_vars)

    if idx.size > limit:
        idx = idx[:limit]
    return idx

def build_pseudobulk_donor_celltype(adata, y_bin: np.ndarray, donor_col: str, celltype_col: str, gene_idx: np.ndarray) -> Tuple[pd.DataFrame, pd.DataFrame]:
    """
    Construye pseudobulk por (donor, celltype). Devuelve:
      - df_meta: columnas ['donor','celltype','y','n_cells']
      - df_X: matriz genes (log-mean) index alineado con df_meta
    Nota: usa media sobre células (robusto) y log1p si no parece log.
    """
    from scipy import sparse

    # máscara válida (no -1)
    valid = (y_bin >= 0)
    # scipy sparse no acepta Series bool => usar ndarray bool
    valid = np.asarray(valid, dtype=bool)

    donors = adata.obs[donor_col].astype(str).values
    cts = adata.obs[celltype_col].astype(str).values

    donors_v = donors[valid]
    cts_v = cts[valid]
    y_v = y_bin[valid]

    X = adata.X
    # Selección genes
    Xg = X[:, gene_idx]
    Xg_v = Xg[valid, :]

    # Garantizar CSR para slicing y agregados eficientes
    if sparse.issparse(Xg_v):
        Xg_v = Xg_v.tocsr()
    else:
        Xg_v = np.asarray(Xg_v, dtype=np.float32)

    # Grupos
    group_keys = np.array([f"{d}|||{ct}" for d, ct in zip(donors_v, cts_v)], dtype=object)
    uniq, inv = np.unique(group_keys, return_inverse=True)

    rows = []
    mats = []

    print(f"[{now_ts()}] [pseudobulk] Agregando {len(uniq)} muestras (donante×celltype) ...")
    for gi in tqdm(range(len(uniq)), desc="[pseudobulk] grupos", unit="grupo"):
        mask = (inv == gi)
        n_cells = int(mask.sum())
        if n_cells == 0:
            continue
        key = uniq[gi]
        d, ct = key.split("|||")
        y_group = int(np.round(y_v[mask].mean()))  # deben ser homogéneas por donor, pero por robustez

        # media sobre células
        if sparse.issparse(Xg_v):
            sub = Xg_v[mask, :]
            mean_vec = np.asarray(sub.mean(axis=0)).ravel()
        else:
            mean_vec = Xg_v[mask, :].mean(axis=0)

        # log1p por robustez (muchos pipelines ya están log; si ya lo está, el daño es bajo en ranking)
        mean_vec = np.log1p(np.maximum(mean_vec, 0))

        rows.append((d, ct, y_group, n_cells))
        mats.append(mean_vec)

    df_meta = pd.DataFrame(rows, columns=["donor", "celltype", "y", "n_cells"])
    df_X = pd.DataFrame(np.vstack(mats), columns=adata.var_names[gene_idx].astype(str))
    return df_meta, df_X

def donor_diagnosis_table(df_meta: pd.DataFrame) -> pd.DataFrame:
    """
    Tabla donantes por celltype y clase (para diagnosticar por qué no hay 2 clases en algunos CT)
    """
    g = (df_meta.groupby(["celltype", "y"])["donor"]
         .nunique()
         .reset_index()
         .rename(columns={"donor": "n_donantes"}))
    pivot = g.pivot_table(index="celltype", columns="y", values="n_donantes", fill_value=0).reset_index()
    # y=0 y y=1
    if 0 not in pivot.columns:
        pivot[0] = 0
    if 1 not in pivot.columns:
        pivot[1] = 0
    pivot = pivot.rename(columns={0: "donantes_control", 1: "donantes_ad"})
    pivot["donantes_total"] = pivot["donantes_control"] + pivot["donantes_ad"]
    return pivot.sort_values("donantes_total", ascending=False)

def select_celltypes(diag: pd.DataFrame, min_samples: int) -> List[str]:
    # elegible si ambos >0 y total >= min_samples
    elig = diag[(diag["donantes_control"] > 0) & (diag["donantes_ad"] > 0) & (diag["donantes_total"] >= min_samples)]
    return elig["celltype"].astype(str).tolist()

def repeated_group_splits(df_meta: pd.DataFrame, test_fraction: float, repeats: int, seed: int = 42) -> List[Tuple[np.ndarray, np.ndarray]]:
    """
    Splits por DONANTE (evitar leakage). Usa GroupShuffleSplit repetido.
    """
    from sklearn.model_selection import GroupShuffleSplit

    groups = df_meta["donor"].values
    y = df_meta["y"].values.astype(int)
    idx = np.arange(len(df_meta))

    splitter = GroupShuffleSplit(n_splits=repeats, test_size=test_fraction, random_state=seed)
    splits = []
    for train_idx, test_idx in splitter.split(idx, y, groups):
        splits.append((train_idx, test_idx))
    return splits

def train_eval_logreg_auc(X: np.ndarray, y: np.ndarray, splits: List[Tuple[np.ndarray,np.ndarray]]) -> List[float]:
    from sklearn.preprocessing import StandardScaler
    from sklearn.linear_model import LogisticRegression
    from sklearn.metrics import roc_auc_score

    aucs = []
    for tr, te in splits:
        Xtr, Xte = X[tr], X[te]
        ytr, yte = y[tr], y[te]

        # si monoclase en un split, saltar
        if len(np.unique(ytr)) < 2 or len(np.unique(yte)) < 2:
            continue

        scaler = StandardScaler(with_mean=False)  # sparse-friendly si fuera
        Xtr_s = scaler.fit_transform(Xtr)
        Xte_s = scaler.transform(Xte)

        clf = LogisticRegression(
            max_iter=5000,
            solver="lbfgs",
            class_weight="balanced",
        )
        clf.fit(Xtr_s, ytr)
        p = clf.predict_proba(Xte_s)[:, 1]
        aucs.append(float(roc_auc_score(yte, p)))
    return aucs

def differential_expression_ttest(df_ct: pd.DataFrame, genes: List[str]) -> pd.DataFrame:
    """
    DE simple pero útil: t-test (Welch) sobre pseudobulk log1p(mean).
    Devuelve gene, logFC (mean AD - mean CTL), p, q.
    """
    from scipy.stats import ttest_ind

    y = df_ct["y"].values.astype(int)
    X = df_ct[genes].values.astype(np.float64)

    X0 = X[y == 0]
    X1 = X[y == 1]
    if X0.shape[0] < 2 or X1.shape[0] < 2:
        return pd.DataFrame(columns=["gene","logFC","pval","qval","mean_ctl","mean_ad","n_ctl","n_ad"])

    mean0 = X0.mean(axis=0)
    mean1 = X1.mean(axis=0)
    logfc = mean1 - mean0

    # Welch t-test
    tstat, pvals = ttest_ind(X1, X0, equal_var=False, axis=0, nan_policy="omit")
    pvals = np.nan_to_num(pvals, nan=1.0, posinf=1.0, neginf=1.0)
    qvals = fdr_bh(pvals)

    out = pd.DataFrame({
        "gene": genes,
        "logFC": logfc,
        "pval": pvals,
        "qval": qvals,
        "mean_ctl": mean0,
        "mean_ad": mean1,
        "n_ctl": X0.shape[0],
        "n_ad": X1.shape[0],
    }).sort_values(["qval","pval"], ascending=True)
    return out

def stability_bootstrap(df_ct: pd.DataFrame, genes: List[str], topn: int, repeats: int, seed: int = 123) -> pd.DataFrame:
    """
    Estabilidad: bootstrap a nivel MUESTRA pseudobulk.
    En cada bootstrap, entrenamos LogReg y guardamos top|coef|.
    Reporta frecuencia de aparición.
    """
    from sklearn.preprocessing import StandardScaler
    from sklearn.linear_model import LogisticRegression

    rng = np.random.default_rng(seed)
    X = df_ct[genes].values.astype(np.float32)
    y = df_ct["y"].values.astype(int)

    if len(np.unique(y)) < 2 or len(y) < 10:
        return pd.DataFrame(columns=["gene","freq","count","repeats"])

    counts = {g: 0 for g in genes}
    n = len(y)

    for _ in tqdm(range(repeats), desc="[stability] bootstrap", unit="rep"):
        idx = rng.integers(0, n, size=n)  # bootstrap
        Xb = X[idx]
        yb = y[idx]
        if len(np.unique(yb)) < 2:
            continue

        scaler = StandardScaler(with_mean=False)
        Xb_s = scaler.fit_transform(Xb)

        clf = LogisticRegression(
            max_iter=5000,
            solver="lbfgs",
            class_weight="balanced",
        )
        clf.fit(Xb_s, yb)

        coefs = clf.coef_.ravel()
        order = np.argsort(np.abs(coefs))[::-1][:topn]
        for j in order:
            counts[genes[j]] += 1

    df = pd.DataFrame({
        "gene": list(counts.keys()),
        "count": list(counts.values()),
    })
    df["repeats"] = repeats
    df["freq"] = df["count"] / max(repeats, 1)
    return df.sort_values("freq", ascending=False)

def fit_best_model_with_calibration(df_ct: pd.DataFrame, genes: List[str], calibration: str = "isotonic"):
    """
    Entrena modelo final (LogReg + calibración) sobre TODO df_ct.
    Retorna (scaler, clf, calibrator)
    """
    from sklearn.preprocessing import StandardScaler
    from sklearn.linear_model import LogisticRegression
    from sklearn.calibration import CalibratedClassifierCV

    X = df_ct[genes].values.astype(np.float32)
    y = df_ct["y"].values.astype(int)
    if len(np.unique(y)) < 2:
        return None, None, None

    scaler = StandardScaler(with_mean=False)
    Xs = scaler.fit_transform(X)

    base = LogisticRegression(max_iter=8000, solver="lbfgs", class_weight="balanced")
    # calibración CV interna (3-fold)
    cal = CalibratedClassifierCV(base, method=("isotonic" if calibration.lower().startswith("iso") else "sigmoid"), cv=3)
    cal.fit(Xs, y)
    return scaler, base, cal

def bayes_per_donor(df_meta: pd.DataFrame, probs: np.ndarray, prior: float = 0.5) -> pd.DataFrame:
    """
    Bayes simple por donante: combina evidencias por muestras (donor×celltype).
    Usa odds y producto (con clipping para estabilidad).
    """
    df = df_meta.copy()
    df["p_cal"] = probs
    # clipping para evitar inf
    eps = 1e-6
    p = np.clip(df["p_cal"].values.astype(float), eps, 1 - eps)
    odds = p / (1 - p)
    df["odds"] = odds

    rows = []
    for donor, sub in df.groupby("donor"):
        # prior odds
        prior_odds = prior / (1 - prior)
        # producto de odds (en log para estabilidad)
        log_odds = math.log(prior_odds) + np.sum(np.log(sub["odds"].values))
        post_odds = math.exp(np.clip(log_odds, -50, 50))
        post = post_odds / (1 + post_odds)
        rows.append({
            "donor": donor,
            "n_muestras": len(sub),
            "posterior_AD": post,
            "mean_p_cal": float(np.mean(sub["p_cal"].values)),
            "median_p_cal": float(np.median(sub["p_cal"].values)),
        })
    out = pd.DataFrame(rows).sort_values("posterior_AD", ascending=False)
    return out

def html_escape(s: str) -> str:
    return (s.replace("&","&amp;").replace("<","&lt;").replace(">","&gt;"))

def write_report_html(
    path: str,
    meta: Dict,
    top_label_values: Dict,
    diag_table: pd.DataFrame,
    auc_table: pd.DataFrame,
    best_ct: Optional[str],
    best_summary: Dict,
    best_genes: pd.DataFrame,
    de_preview: Dict[str, pd.DataFrame],
    stability_preview: Dict[str, pd.DataFrame],
    notes: List[str],
):
    def df_to_html(df: pd.DataFrame, max_rows: int = 30) -> str:
        if df is None or len(df) == 0:
            return "<p><em>(vacío)</em></p>"
        return df.head(max_rows).to_html(index=False, escape=True)

    best_auc = best_summary.get("auc_mean")
    best_ci = best_summary.get("auc_ci95")
    best_n = best_summary.get("n_samples")

    best_auc_str = f"{best_auc:.4f}" if isinstance(best_auc, (float,int)) and not np.isnan(best_auc) else "N/A"
    best_ci_str = f"{best_ci[0]:.4f}–{best_ci[1]:.4f}" if best_ci and all(isinstance(x,(float,int)) for x in best_ci) else "N/A"
    best_n_str = str(best_n) if best_n is not None else "N/A"

    # bloques DE/estabilidad
    de_blocks = ""
    for ct, df in de_preview.items():
        de_blocks += f"<h3>DE (pseudobulk) — {html_escape(ct)}</h3>\n" + df_to_html(df, 25)

    st_blocks = ""
    for ct, df in stability_preview.items():
        st_blocks += f"<h3>Estabilidad (bootstrap) — {html_escape(ct)}</h3>\n" + df_to_html(df, 25)

    top_vals_html = "<ul>" + "".join([f"<li><code>{html_escape(str(k))}</code>: {v}</li>" for k,v in list(top_label_values.items())[:25]]) + "</ul>"

    notes_html = "<ul>" + "".join([f"<li>{html_escape(n)}</li>" for n in notes]) + "</ul>"

    html = f"""<!doctype html>
<html lang="es">
<head>
<meta charset="utf-8"/>
<title>Informe Alzheimer — tun6</title>
<style>
body {{ font-family: Arial, sans-serif; margin: 24px; line-height: 1.35; }}
code, pre {{ background:#f4f4f4; padding:2px 4px; border-radius:4px; }}
h1,h2,h3 {{ margin-top: 22px; }}
.small {{ color:#555; font-size: 0.95em; }}
.card {{ border:1px solid #ddd; border-radius:10px; padding:14px; margin:12px 0; }}
table {{ border-collapse: collapse; width: 100%; }}
th, td {{ border: 1px solid #ddd; padding: 6px; font-size: 0.95em; }}
th {{ background: #fafafa; }}
</style>
</head>
<body>

<h1>Informe Alzheimer — tun6 (automático)</h1>
<p class="small">Generado: {html_escape(meta.get("generated_at",""))}</p>

<div class="card">
<h2>Resumen de ejecución</h2>
<ul>
  <li><b>Entrada</b>: <code>{html_escape(meta.get("in_h5ad",""))}</code></li>
  <li><b>Label</b>: <code>{html_escape(meta.get("label_col",""))}</code> | <b>Donor</b>: <code>{html_escape(meta.get("donor_col",""))}</code> | <b>Celltype</b>: <code>{html_escape(meta.get("celltype_col",""))}</code></li>
  <li><b>Tokens POS</b>: <code>{html_escape(meta.get("pos_tokens",""))}</code></li>
  <li><b>Tokens NEG</b>: <code>{html_escape(meta.get("neg_tokens",""))}</code></li>
  <li><b>Min samples/CT</b>: {html_escape(str(meta.get("min_samples_per_ct","")))}</li>
  <li><b>CV repeats</b>: {html_escape(str(meta.get("cv_repeats","")))}</li>
  <li><b>Bootstrap repeats</b>: {html_escape(str(meta.get("bootstrap_repeats","")))}</li>
  <li><b>Calibración</b>: {html_escape(meta.get("calibration",""))}</li>
</ul>
</div>

<div class="card">
<h2>Diagnóstico de etiquetas</h2>
<p><b>Top valores en la columna de etiqueta (normalizados a minúsculas):</b></p>
{top_vals_html}
<p class="small">Si ves que controles no se detectan bien, ajusta <code>AD_C2S_NEG_SET</code> o cambia <code>AD_C2S_LABEL_COL</code>.</p>
</div>

<div class="card">
<h2>Donantes por celltype y clase</h2>
{df_to_html(diag_table, 50)}
</div>

<div class="card">
<h2>AUC por celltype (CV repetida, split por donante)</h2>
{df_to_html(auc_table, 50)}
<p class="small">AUC “buena” y útil en ciencia suele requerir estabilidad (IC estrecho) y validación externa.</p>
</div>

<div class="card">
<h2>Mejor celltype elegido</h2>
<ul>
  <li><b>Celltype</b>: <code>{html_escape(best_ct or "N/A")}</code></li>
  <li><b>AUC media</b>: {best_auc_str}</li>
  <li><b>IC95%</b>: {best_ci_str}</li>
  <li><b>n muestras pseudobulk</b>: {best_n_str}</li>
</ul>
</div>

<div class="card">
<h2>Top genes (modelo + evidencia)</h2>
<p>Estos genes están ordenados por importancia del modelo (|coef|) y ayudan a generar hipótesis (NO causalidad).</p>
{df_to_html(best_genes, 60)}
</div>

<div class="card">
<h2>DE (pseudobulk) — previsualización</h2>
{de_blocks}
</div>

<div class="card">
<h2>Estabilidad por bootstrap — previsualización</h2>
{st_blocks}
</div>

<div class="card">
<h2>Notas y próximos pasos (rigor científico)</h2>
{notes_html}
</div>

</body>
</html>
"""
    with open(path, "w", encoding="utf-8") as f:
        f.write(html)

def main():
    # --- Config
    IN_H5AD = read_env("AD_C2S_IN_H5AD", os.path.join("ad_c2s_out", "data_processed", "adata_pp.h5ad"))
    OUTDIR = read_env("AD_C2S_OUTDIR", os.path.join("ad_c2s_out", "reports_tun6"))

    LABEL_COL = read_env("AD_C2S_LABEL_COL", "Pathology")
    DONOR_COL = read_env("AD_C2S_DONOR_COL", "ROSMAP_IndividualID")
    CELLTYPE_COL = read_env("AD_C2S_CELLTYPE_COL", "RNA.Class")

    POS_SET = parse_token_set(read_env("AD_C2S_POS_SET", "ad,alz,alzheimer,earlyad,latead"))
    NEG_SET = parse_token_set(read_env("AD_C2S_NEG_SET", "control,ctl,healthy,no_ad,noad,nonad,normal,nci,cognitively normal"))

    MIN_SAMPLES_PER_CT = read_env_int("AD_C2S_MIN_SAMPLES_PER_CT", 50)
    TOPN_GENES = read_env_int("AD_C2S_TOPN_GENES", 50)
    HVG_LIMIT = read_env_int("AD_C2S_HVG_LIMIT", 2000)
    CV_REPEATS = read_env_int("AD_C2S_CV_REPEATS", 30)
    TEST_FRAC = read_env_float("AD_C2S_TEST_FRACTION", 0.2)
    BOOT_REPEATS = read_env_int("AD_C2S_BOOTSTRAP_REPEATS", 100)
    CALIBRATION = read_env("AD_C2S_CALIBRATION", "isotonic")

    art = setup_paths(OUTDIR)

    # --- Carga
    adata = load_adata(IN_H5AD)

    # --- Columnas
    for col in [LABEL_COL, DONOR_COL, CELLTYPE_COL]:
        if col not in adata.obs.columns:
            die(f"Falta la columna '{col}' en adata.obs. Columnas disponibles (ej): {list(adata.obs.columns)[:20]}")

    print(f"[{now_ts()}] [meta] label: {LABEL_COL} | donor: {DONOR_COL} | celltype: {CELLTYPE_COL}")

    # --- Etiquetas
    y_bin, mapping, top_vals = map_labels(adata.obs[LABEL_COL], POS_SET, NEG_SET)
    valid_n = int((y_bin >= 0).sum())
    print(f"[{now_ts()}] [label] Etiquetas válidas: {valid_n}/{adata.n_obs} | mapping={mapping}")

    if valid_n < 100:
        die("Muy pocas etiquetas mapeadas. Ajusta AD_C2S_POS_SET/NEG_SET o cambia AD_C2S_LABEL_COL.")

    # --- Features
    gene_idx = choose_features(adata, HVG_LIMIT)
    genes = adata.var_names[gene_idx].astype(str).tolist()
    print(f"[{now_ts()}] [feat] Genes usados: {len(genes)} (HVG_LIMIT={HVG_LIMIT})")

    # --- Pseudobulk
    df_meta, df_X = build_pseudobulk_donor_celltype(adata, y_bin, DONOR_COL, CELLTYPE_COL, gene_idx)

    # Guardar pseudobulk (ojo: puede ser grande)
    df_pb = pd.concat([df_meta, df_X], axis=1)
    df_pb.to_csv(art.paths["pseudobulk_csv"], index=False, encoding="utf-8")
    print(f"[{now_ts()}] [guardado] Pseudobulk: {art.paths['pseudobulk_csv']}")

    # Diagnóstico
    diag = donor_diagnosis_table(df_meta)
    diag.to_csv(art.paths["diag_csv"], index=False, encoding="utf-8")
    print(f"[{now_ts()}] [diag] Guardado diagnóstico: {art.paths['diag_csv']}")

    # Selección de celltypes elegibles
    eligible = select_celltypes(diag, MIN_SAMPLES_PER_CT)
    if len(eligible) == 0:
        # fallback: bajar umbral gradualmente
        for thr in [30, 20, 12, 8, 5]:
            eligible = select_celltypes(diag, thr)
            if len(eligible) > 0:
                print(f"[{now_ts()}] [aviso] No hay celltypes con >= {MIN_SAMPLES_PER_CT}. Usando fallback >= {thr}.")
                MIN_SAMPLES_PER_CT = thr
                break

    notes = []
    if len(eligible) == 0:
        notes.append("No hay celltypes con ambas clases y suficiente número de donantes. Se requiere revisar etiquetas/columna o usar otro dataset/cohorte.")
        # Aun así generar informe básico
        auc_table = pd.DataFrame(columns=["celltype","n_samples","auc_mean","auc_lo","auc_hi","auc_ci_width","score_estabilidad"])
        best_ct = None
        best_summary = {}
        best_genes = pd.DataFrame(columns=["gene","coef","abs_coef","logFC","qval","stability_freq"])
        write_report_html(
            art.paths["report_html"],
            meta={
                "generated_at": now_ts(),
                "in_h5ad": IN_H5AD,
                "label_col": LABEL_COL,
                "donor_col": DONOR_COL,
                "celltype_col": CELLTYPE_COL,
                "pos_tokens": ",".join(POS_SET),
                "neg_tokens": ",".join(NEG_SET),
                "min_samples_per_ct": MIN_SAMPLES_PER_CT,
                "cv_repeats": CV_REPEATS,
                "bootstrap_repeats": BOOT_REPEATS,
                "calibration": CALIBRATION,
            },
            top_label_values=top_vals,
            diag_table=diag,
            auc_table=auc_table,
            best_ct=best_ct,
            best_summary=best_summary,
            best_genes=best_genes,
            de_preview={},
            stability_preview={},
            notes=notes,
        )
        print(f"[{now_ts()}] ✅ Informe generado (sin modelos por celltype): {art.paths['report_html']}")
        return

    print(f"[{now_ts()}] [celltypes] Elegibles: {len(eligible)} => {eligible}")

    # --- AUC por celltype (CV repetida por donante)
    auc_rows = []
    de_preview = {}
    st_preview = {}

    for ct in tqdm(eligible, desc="[train] por celltype", unit="ct"):
        df_ct_meta = df_meta[df_meta["celltype"] == ct].reset_index(drop=True)
        df_ct = pd.concat([df_ct_meta, df_X.loc[df_ct_meta.index].reset_index(drop=True)], axis=1)

        # sanity: dos clases
        if df_ct["y"].nunique() < 2:
            continue

        splits = repeated_group_splits(df_ct_meta, TEST_FRAC, CV_REPEATS, seed=42)
        X = df_ct[genes].values.astype(np.float32)
        y = df_ct["y"].values.astype(int)

        aucs = train_eval_logreg_auc(X, y, splits)
        m, lo, hi = auc_ci95(aucs)
        ciw = (hi - lo) if (not np.isnan(hi) and not np.isnan(lo)) else float("nan")

        # score que penaliza inestabilidad (CI ancho)
        score = m - 0.5 * (ciw if not np.isnan(ciw) else 0.0)

        auc_rows.append({
            "celltype": ct,
            "n_samples": len(df_ct),
            "auc_mean": m,
            "auc_lo": lo,
            "auc_hi": hi,
            "auc_ci_width": ciw,
            "score_estabilidad": score,
            "aucs_validos": len(aucs),
        })

        # DE preview
        de = differential_expression_ttest(df_ct[["y"] + genes], genes)
        if len(de) > 0:
            de_preview[ct] = de[["gene","logFC","pval","qval","mean_ctl","mean_ad"]].head(25)

        # Estabilidad preview
        st = stability_bootstrap(df_ct[["y"] + genes], genes, topn=TOPN_GENES, repeats=min(BOOT_REPEATS, 200), seed=123)
        if len(st) > 0:
            st_preview[ct] = st[["gene","freq","count","repeats"]].head(25)

    auc_table = pd.DataFrame(auc_rows).sort_values("score_estabilidad", ascending=False)
    auc_table.to_csv(art.paths["auc_csv"], index=False, encoding="utf-8")
    print(f"[{now_ts()}] [guardado] {art.paths['auc_csv']}")

    if len(auc_table) == 0:
        die("No se pudo entrenar en ningún celltype (posible monoclase en splits). Revisa etiquetas o baja umbrales.")

    best_ct = str(auc_table.iloc[0]["celltype"])
    best_summary = {
        "auc_mean": float(auc_table.iloc[0]["auc_mean"]),
        "auc_ci95": (float(auc_table.iloc[0]["auc_lo"]), float(auc_table.iloc[0]["auc_hi"])),
        "n_samples": int(auc_table.iloc[0]["n_samples"]),
    }
    print(f"[{now_ts()}] [best] Mejor celltype (estable): {best_ct} | AUC={best_summary['auc_mean']:.4f}")

    # --- Modelo final + calibración + genes
    df_best_meta = df_meta[df_meta["celltype"] == best_ct].reset_index(drop=True)
    df_best = pd.concat([df_best_meta, df_X.loc[df_best_meta.index].reset_index(drop=True)], axis=1)

    scaler, base, calibrator = fit_best_model_with_calibration(df_best[["y"] + genes], genes, calibration=CALIBRATION)
    if calibrator is None:
        die("No se pudo entrenar/calibrar el mejor modelo (monoclase). Revisa etiquetas y la clase por celltype.")

    # Guardar modelo/calibrador
    from joblib import dump
    dump(scaler, art.paths["best_scaler_joblib"])
    dump(base, art.paths["best_model_joblib"])
    dump(calibrator, art.paths["best_calibrator_joblib"])
    with open(art.paths["best_features_json"], "w", encoding="utf-8") as f:
        json.dump({"celltype": best_ct, "genes": genes}, f, ensure_ascii=False, indent=2)

    # Genes por coef
    # ojo: calibrator contiene estimadores internos, para coef usamos base entrenado "dentro" del calibrador, así que re-entrenamos base en todo para coef interpretables
    from sklearn.linear_model import LogisticRegression
    from sklearn.preprocessing import StandardScaler

    X = df_best[genes].values.astype(np.float32)
    y = df_best["y"].values.astype(int)
    sc2 = StandardScaler(with_mean=False)
    Xs = sc2.fit_transform(X)
    lr = LogisticRegression(max_iter=8000, solver="lbfgs", class_weight="balanced")
    lr.fit(Xs, y)
    coefs = lr.coef_.ravel()

    # DE y estabilidad completos para best_ct
    de_full = differential_expression_ttest(df_best[["y"] + genes], genes)
    st_full = stability_bootstrap(df_best[["y"] + genes], genes, topn=TOPN_GENES, repeats=BOOT_REPEATS, seed=777)

    # Guardar DE/estabilidad
    de_path = os.path.join(art.paths["de_dir"], f"DE_{best_ct}.csv")
    st_path = os.path.join(art.paths["stability_dir"], f"stability_{best_ct}.csv")
    de_full.to_csv(de_path, index=False, encoding="utf-8")
    st_full.to_csv(st_path, index=False, encoding="utf-8")

    # Combinar top genes
    df_coef = pd.DataFrame({"gene": genes, "coef": coefs, "abs_coef": np.abs(coefs)}).sort_values("abs_coef", ascending=False)
    top = df_coef.head(TOPN_GENES).copy()

    # unir con DE y estabilidad
    top = top.merge(de_full[["gene","logFC","qval"]], on="gene", how="left")
    top = top.merge(st_full[["gene","freq"]], on="gene", how="left").rename(columns={"freq":"stability_freq"})
    top.to_csv(art.paths["best_genes_csv"], index=False, encoding="utf-8")
    print(f"[{now_ts()}] [guardado] Top genes: {art.paths['best_genes_csv']}")

    # --- Probabilidades calibradas por muestra (donor×celltype) del mejor ct
    X_all = df_best[genes].values.astype(np.float32)
    X_all_s = scaler.transform(X_all)
    p_cal = calibrator.predict_proba(X_all_s)[:, 1]

    df_probs = df_best_meta.copy()
    df_probs["p_cal"] = p_cal
    df_probs.to_csv(art.paths["cell_probs_csv"], index=False, encoding="utf-8")
    print(f"[{now_ts()}] [guardado] Probabilidades: {art.paths['cell_probs_csv']}")

    # --- Bayes por donante
    df_bayes = bayes_per_donor(df_best_meta, p_cal, prior=0.5)
    df_bayes.to_csv(art.paths["donor_bayes_csv"], index=False, encoding="utf-8")
    print(f"[{now_ts()}] [guardado] Bayes donante: {art.paths['donor_bayes_csv']}")

    # --- Notas científicas
    notes.extend([
        "Este pipeline NO encuentra una 'cura'. Convierte señal transcriptómica en hipótesis (genes/rutas) para validación experimental.",
        "Si el IC95% del AUC es ancho, el resultado es inestable: aumenta donantes, repeticiones y valida en otra cohorte.",
        "Prioriza celltypes con n suficiente y con evidencia consistente (DE + estabilidad + coef). Microglía (Mic_Immune) suele ser clave, pero decide por estabilidad, no por intuición.",
        "Siguiente paso serio: validar targets en modelos (iPSC microglía/astrocitos, CRISPRi/a, co-cultivo) y buscar fármacos que modulen rutas reproducibles.",
    ])

    # --- Reporte HTML
    write_report_html(
        art.paths["report_html"],
        meta={
            "generated_at": now_ts(),
            "in_h5ad": IN_H5AD,
            "label_col": LABEL_COL,
            "donor_col": DONOR_COL,
            "celltype_col": CELLTYPE_COL,
            "pos_tokens": ",".join(POS_SET),
            "neg_tokens": ",".join(NEG_SET),
            "min_samples_per_ct": MIN_SAMPLES_PER_CT,
            "cv_repeats": CV_REPEATS,
            "bootstrap_repeats": BOOT_REPEATS,
            "calibration": CALIBRATION,
        },
        top_label_values=top_vals,
        diag_table=diag,
        auc_table=auc_table,
        best_ct=best_ct,
        best_summary=best_summary,
        best_genes=top,
        de_preview=de_preview if de_preview else {best_ct: de_full.head(25)},
        stability_preview=st_preview if st_preview else {best_ct: st_full.head(25)},
        notes=notes,
    )

    # meta json
    with open(art.paths["run_meta_json"], "w", encoding="utf-8") as f:
        json.dump({
            "generated_at": now_ts(),
            "input": IN_H5AD,
            "outdir": OUTDIR,
            "label_col": LABEL_COL,
            "donor_col": DONOR_COL,
            "celltype_col": CELLTYPE_COL,
            "pos_tokens": POS_SET,
            "neg_tokens": NEG_SET,
            "min_samples_per_ct": MIN_SAMPLES_PER_CT,
            "cv_repeats": CV_REPEATS,
            "test_fraction": TEST_FRAC,
            "bootstrap_repeats": BOOT_REPEATS,
            "calibration": CALIBRATION,
            "best_celltype": best_ct,
            "best_auc_mean": best_summary["auc_mean"],
            "best_auc_ci95": best_summary["auc_ci95"],
        }, f, ensure_ascii=False, indent=2)

    print("\n✅ Pipeline tun6 completado.")
    print(f"   Carpeta resultados: {OUTDIR}")
    print(f"   Informe HTML      : {art.paths['report_html']}\n")

if __name__ == "__main__":
    main()
