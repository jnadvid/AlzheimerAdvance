#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
tun3.py — Pipeline Alzheimer (AD) "celltype-focused" + frases de genes + modelos robustos + Bayes + simulación
-----------------------------------------------------------------------------------------------------------

ARREGLADO:
- Se evita el error "All arrays must be of the same length" guardando y_bin en adata.obs["_y_bin"].
- Así, cualquier filtrado de adata arrastra las etiquetas sin desincronizarse.

USO:
  python tun3.py

Requisitos:
  pip install -r requirements.txt
  pip install tqdm
"""

import os
import sys
import json
import time
import warnings
from typing import Optional, List, Tuple

os.environ["TRANSFORMERS_NO_TF"] = "1"

import numpy as np
import pandas as pd


def salir_error(msg: str, code: int = 1):
    print("\n[ERROR]\n" + msg + "\n", file=sys.stderr)
    sys.exit(code)


def info(msg: str):
    print(msg, flush=True)


def asegurar_dir(path: str):
    os.makedirs(path, exist_ok=True)


def importar_dependencias():
    try:
        import requests
        from bs4 import BeautifulSoup
        import scanpy as sc
        import scipy.sparse as sp

        from tqdm import tqdm

        from sklearn.feature_extraction.text import CountVectorizer
        from sklearn.linear_model import LogisticRegression
        from sklearn.naive_bayes import MultinomialNB
        from sklearn.metrics import roc_auc_score, classification_report
        from sklearn.model_selection import train_test_split

        from joblib import dump
    except Exception as e:
        salir_error(
            "Faltan dependencias o falló una importación:\n"
            f"  {e}\n\n"
            "Instala requisitos:\n"
            "  pip install -r requirements.txt\n"
            "Y añade tqdm:\n"
            "  pip install tqdm\n"
        )

    return (
        requests,
        BeautifulSoup,
        sc,
        sp,
        tqdm,
        CountVectorizer,
        LogisticRegression,
        MultinomialNB,
        roc_auc_score,
        classification_report,
        train_test_split,
        dump,
    )


MIT_INDEX_URL = "https://compbio.mit.edu/AD_Multiomic_MultiRegion/02_snRNA_h5ad/"


def listar_h5ad(requests, BeautifulSoup, index_url: str) -> List[str]:
    info(f"[índice] Consultando {index_url}")
    r = requests.get(index_url, timeout=60)
    r.raise_for_status()
    soup = BeautifulSoup(r.text, "html.parser")
    links = []
    for a in soup.find_all("a"):
        href = a.get("href", "")
        if href.lower().endswith(".h5ad"):
            links.append(href)
    links = sorted(list(dict.fromkeys(links)))
    return links


def descargar_archivo(requests, url: str, out_path: str):
    asegurar_dir(os.path.dirname(out_path))
    if os.path.exists(out_path) and os.path.getsize(out_path) > 0:
        info(f"[descarga] Usando archivo en caché: {out_path}")
        return

    info(f"[descarga] {url}")
    with requests.get(url, stream=True, timeout=60) as r:
        r.raise_for_status()
        total = int(r.headers.get("content-length", 0))
        done = 0
        t0 = time.time()
        with open(out_path, "wb") as f:
            for chunk in r.iter_content(chunk_size=1024 * 1024):
                if not chunk:
                    continue
                f.write(chunk)
                done += len(chunk)
                if total > 0:
                    pct = (done / total) * 100
                    speed = done / max(1e-9, (time.time() - t0)) / (1024 * 1024)
                    print(
                        f"\r  -> {pct:6.2f}%  ({done/1e9:,.2f}GB/{total/1e9:,.2f}GB)  {speed:,.2f} MB/s",
                        end="",
                        flush=True,
                    )
        if total > 0:
            print("", flush=True)
    info("[descarga] Hecho.")


def auto_col(adata, candidates: List[str]) -> Optional[str]:
    cols = list(adata.obs.columns)
    lower_map = {c.lower(): c for c in cols}
    for cand in candidates:
        if cand in cols:
            return cand
        if cand.lower() in lower_map:
            return lower_map[cand.lower()]
    return None


def detectar_columnas(adata) -> Tuple[str, str, Optional[str]]:
    label_col = auto_col(adata, ["Pathology", "diagnosis", "disease", "label", "status"])
    donor_col = auto_col(adata, ["ROSMAP_IndividualID", "donor", "donor_id", "individual", "patient", "subject", "Sample"])
    celltype_col = auto_col(adata, ["RNA.Class", "cell_type", "CellType", "celltype", "annotation", "cell_class"])

    if label_col is None:
        salir_error(
            "No se pudo detectar la columna de etiqueta.\n"
            f"Columnas disponibles: {list(adata.obs.columns)}\n"
            "Solución: define AD_C2S_LABEL_COL con una de esas columnas."
        )
    if donor_col is None:
        salir_error(
            "No se pudo detectar la columna de donante.\n"
            f"Columnas disponibles: {list(adata.obs.columns)}\n"
            "Solución: define AD_C2S_DONOR_COL con una de esas columnas."
        )
    return label_col, donor_col, celltype_col


def parse_set_env(env_value: Optional[str], default: List[str]) -> set:
    if env_value and env_value.strip():
        return set([x.strip().lower() for x in env_value.split(",") if x.strip()])
    return set([x.lower() for x in default])


def crear_y_bin_en_obs(adata, label_col: str, pos_set: set, neg_set: set) -> "anndata.AnnData":
    """
    Crea adata.obs["_y_bin"] con 1 AD, 0 Control y -1 desconocido.
    Filtra para quedarse solo con etiquetas válidas.
    """
    raw = adata.obs[label_col].astype(str).str.strip().str.lower()
    y_bin = np.full(len(raw), -1, dtype=np.int64)
    y_bin[raw.isin(pos_set)] = 1
    y_bin[raw.isin(neg_set)] = 0
    adata.obs["_y_bin"] = y_bin

    mask = (adata.obs["_y_bin"].values != -1)
    info(f"[label] Células con etiqueta válida (mapeada): {int(mask.sum()):,} / {len(mask):,}")
    adata = adata[mask].copy()

    y = adata.obs["_y_bin"].values.astype(int)
    uniq, cnt = np.unique(y, return_counts=True)
    info(f"[label] Conteo por clase (células): {dict(zip(uniq.tolist(), cnt.tolist()))}")

    if len(uniq) < 2:
        salir_error("Solo hay una clase tras el mapeo. Ajusta AD_C2S_POS_SET/NEG_SET o cambia columna.")

    return adata


def seleccionar_celltypes_implicados(
    adata,
    celltype_col: Optional[str],
    keep_list_env: str,
    topk: int,
    min_ct_cells: int
) -> Tuple["anndata.AnnData", List[str]]:
    """
    Filtra adata por tipos celulares "implicados" (enriquecidos en AD).
    Importante: y_bin está en adata.obs["_y_bin"], por lo que nunca se desincroniza.
    """
    if celltype_col is None:
        info("[ct] No hay columna de tipo celular → no se filtra por celltype.")
        return adata, []

    keep_list_env = (keep_list_env or "").strip()
    ct = adata.obs[celltype_col].astype(str)

    if keep_list_env:
        keep = [x.strip() for x in keep_list_env.split(",") if x.strip()]
        mask = ct.isin(keep).values
        adata2 = adata[mask].copy()
        info(f"[ct] Manteniendo celltypes (por env): {keep}")
        info(f"[ct] Células tras filtrar celltype: {adata2.n_obs:,}")
        return adata2, keep

    # Auto: score = log((AD+1)/(CTL+1))
    y = adata.obs["_y_bin"].values.astype(int)
    df = pd.DataFrame({"ct": ct.values, "y": y})
    counts = df.groupby(["ct", "y"]).size().unstack(fill_value=0)
    counts["total"] = counts.sum(axis=1)
    counts = counts[counts["total"] >= min_ct_cells].copy()

    if counts.shape[0] == 0:
        info("[ct] Ningún celltype supera el mínimo → no se filtra.")
        return adata, []

    a = counts.get(1, pd.Series(0, index=counts.index)).astype(float) + 1.0
    b = counts.get(0, pd.Series(0, index=counts.index)).astype(float) + 1.0
    score = np.log(a / b)
    ranked = score.sort_values(ascending=False)

    keep = ranked.head(topk).index.tolist()
    mask = ct.isin(keep).values
    adata2 = adata[mask].copy()

    info(f"[ct] Auto-selección TOP{topk} celltypes enriquecidos en AD: {keep}")
    info(f"[ct] Células tras filtrar celltype: {adata2.n_obs:,}")
    return adata2, keep


def detectar_mitocondriales(adata) -> np.ndarray:
    var_names = adata.var_names.astype(str)
    return np.array([name.upper().startswith("MT-") for name in var_names], dtype=bool)


def asegurar_float32(adata, sp):
    if sp.issparse(adata.X):
        adata.X = adata.X.astype(np.float32)
    else:
        adata.X = adata.X.astype(np.float32, copy=False)


def preprocesar(adata, sc, sp, hvg_n: int, hvg_flavor: str, assume_log: bool):
    info("[pp] QC + normalización + HVGs + PCA/UMAP (robusto, sin densificar) ...")
    asegurar_float32(adata, sp)

    adata.var["mt"] = detectar_mitocondriales(adata)
    sc.pp.calculate_qc_metrics(adata, qc_vars=["mt"], inplace=True)

    before = adata.n_obs
    adata = adata[adata.obs["n_genes_by_counts"] >= 200].copy()
    info(f"[pp] Filtrado por genes/célula >=200: {before:,} -> {adata.n_obs:,}")

    if not assume_log:
        sc.pp.normalize_total(adata, target_sum=1e4)
        sc.pp.log1p(adata)
        info("[pp] Normalización + log1p aplicada.")
    else:
        info("[pp] AD_C2S_ASSUME_LOG=1 → se omite log1p (se asume log).")

    hvg_flavor = hvg_flavor.lower().strip()
    if hvg_flavor not in {"seurat", "cell_ranger"}:
        info(f"[pp] flavor '{hvg_flavor}' no soportado → usando 'seurat'.")
        hvg_flavor = "seurat"

    sc.pp.highly_variable_genes(adata, n_top_genes=hvg_n, flavor=hvg_flavor)
    adata = adata[:, adata.var["highly_variable"]].copy()
    info(f"[pp] Subconjunto a HVGs: {adata.n_vars:,} genes")

    zero_center = not sp.issparse(adata.X)
    sc.pp.pca(adata, n_comps=50, zero_center=zero_center, svd_solver="arpack")
    info("[pp] PCA OK")

    sc.pp.neighbors(adata, n_neighbors=15, n_pcs=50)
    info("[pp] Vecinos OK")

    sc.tl.umap(adata)
    info("[pp] UMAP OK")
    return adata


def gene_sentences(adata, sp, top_genes: int, tqdm) -> List[str]:
    X = adata.X
    genes = np.array(adata.var_names.astype(str))
    sentences = []

    if sp.issparse(X):
        X = X.tocsr()

    for i in tqdm(range(adata.n_obs), desc="[sent] Generando frases", unit="célula"):
        if sp.issparse(X):
            row = X.getrow(i)
            if row.nnz == 0:
                sentences.append("")
                continue
            idx = row.indices
            val = row.data
            order = np.argsort(val)[::-1]
            idx = idx[order][:top_genes]
            sentences.append(" ".join(genes[idx]))
        else:
            row = np.asarray(X[i]).ravel()
            idx = np.argsort(row)[::-1][:top_genes]
            sentences.append(" ".join(genes[idx]))
    return sentences


def split_por_donante_estratificado(adata, donor_col: str, test_size: float, seed: int, train_test_split):
    """
    Split estratificado por DONANTE usando adata.obs["_y_bin"] (ya sincronizado).
    """
    donors = adata.obs[donor_col].astype(str).values
    y = adata.obs["_y_bin"].values.astype(int)

    donor_y = (
        pd.DataFrame({"donor": donors, "y": y})
        .groupby("donor")["y"]
        .agg(lambda s: int(np.round(s.mean())))
        .reset_index()
    )
    counts = donor_y["y"].value_counts().to_dict()
    info(f"[label] Donantes por clase (nivel donante): {counts}")

    if len(counts) < 2:
        salir_error(
            "A nivel DONANTE solo hay 1 clase.\n"
            "Solución: revisa AD_C2S_POS_SET/NEG_SET o usa otra columna de etiqueta."
        )

    train_donors, test_donors = train_test_split(
        donor_y["donor"].values,
        test_size=test_size,
        random_state=seed,
        stratify=donor_y["y"].values
    )

    idx_train = adata.obs[donor_col].astype(str).isin(train_donors).values
    idx_test  = adata.obs[donor_col].astype(str).isin(test_donors).values

    u_tr, c_tr = np.unique(y[idx_train], return_counts=True)
    u_te, c_te = np.unique(y[idx_test],  return_counts=True)
    info(f"[split] Clases en TRAIN: {dict(zip(u_tr.tolist(), c_tr.tolist()))}")
    info(f"[split] Clases en TEST : {dict(zip(u_te.tolist(), c_te.tolist()))}")

    if len(u_tr) < 2:
        salir_error("TRAIN quedó con una sola clase. Prueba bajar AD_C2S_TEST_SIZE o subir AD_C2S_MAX_CELLS.")
    return idx_train, idx_test


def entrenar_modelos(sentences, adata, idx_train, idx_test,
                     CountVectorizer, LogisticRegression, MultinomialNB,
                     roc_auc_score, classification_report,
                     out_proc: str, ngram: int, max_iter: int, C: float):

    y = adata.obs["_y_bin"].values.astype(int)

    ngram_range = (1, 1) if ngram <= 1 else (1, 2)
    info(f"[vec] Vectorizando (ngram_range={ngram_range}) ...")
    vectorizer = CountVectorizer(lowercase=False, token_pattern=r"(?u)\b\w+\b", min_df=2, ngram_range=ngram_range)
    X = vectorizer.fit_transform(sentences)

    Xtr, Xte = X[idx_train], X[idx_test]
    ytr, yte = y[idx_train], y[idx_test]

    info("[train] Entrenando LogisticRegression (robusta) ...")
    logreg = LogisticRegression(
        solver="saga",
        penalty="l2",
        C=float(C),
        max_iter=int(max_iter),
        n_jobs=-1,
        class_weight="balanced",
        verbose=0
    )
    logreg.fit(Xtr, ytr)
    prob_lr = logreg.predict_proba(Xte)[:, 1]
    pred_lr = (prob_lr >= 0.5).astype(int)
    rep_lr = classification_report(yte, pred_lr, digits=4)
    auc_lr = roc_auc_score(yte, prob_lr) if len(np.unique(yte)) == 2 else None

    info("[train] Informe LogisticRegression (TEST):")
    print(rep_lr, flush=True)
    if auc_lr is not None:
        info(f"[train] AUC ROC (LogReg): {auc_lr:.4f}")

    info("[train] Entrenando MultinomialNB (baseline bayesiano) ...")
    mnb = MultinomialNB(alpha=0.5)
    mnb.fit(Xtr, ytr)
    prob_nb = mnb.predict_proba(Xte)[:, 1]
    pred_nb = (prob_nb >= 0.5).astype(int)
    rep_nb = classification_report(yte, pred_nb, digits=4)
    auc_nb = roc_auc_score(yte, prob_nb) if len(np.unique(yte)) == 2 else None

    info("[train] Informe MultinomialNB (TEST):")
    print(rep_nb, flush=True)
    if auc_nb is not None:
        info(f"[train] AUC ROC (MNB): {auc_nb:.4f}")

    asegurar_dir(out_proc)
    from joblib import dump
    dump(vectorizer, os.path.join(out_proc, "vectorizer.joblib"))
    dump(logreg,     os.path.join(out_proc, "logreg_model.joblib"))
    dump(mnb,        os.path.join(out_proc, "mnb_model.joblib"))

    feat = np.array(vectorizer.get_feature_names_out())
    w = logreg.coef_.ravel()
    top_pos = np.argsort(w)[::-1][:80]
    top_neg = np.argsort(w)[:80]
    df_top = pd.DataFrame({
        "gene": np.concatenate([feat[top_pos], feat[top_neg]]),
        "weight": np.concatenate([w[top_pos], w[top_neg]]),
        "direction": ["AD-like(+)" for _ in range(len(top_pos))] + ["Control-like(-)" for _ in range(len(top_neg))]
    })
    df_top.to_csv(os.path.join(out_proc, "top_genes_logreg.csv"), index=False, encoding="utf-8")

    metrics = {
        "logreg": {"auc": auc_lr, "report": rep_lr, "C": C, "max_iter": max_iter, "solver": "saga"},
        "mnb":    {"auc": auc_nb, "report": rep_nb, "alpha": 0.5},
    }
    with open(os.path.join(out_proc, "metrics.json"), "w", encoding="utf-8") as f:
        json.dump(metrics, f, ensure_ascii=False, indent=2)

    return vectorizer, logreg, mnb, X


def bayes_por_donante(prior_ad: float, donor_ids: np.ndarray, prob_cell_ad: np.ndarray) -> pd.DataFrame:
    eps = 1e-6
    p = np.clip(prob_cell_ad, eps, 1 - eps)
    logit = np.log(p / (1 - p))

    df = pd.DataFrame({"donor": donor_ids.astype(str), "logit": logit, "p": p})
    agg = df.groupby("donor").agg(
        n_cells=("p", "size"),
        mean_p=("p", "mean"),
        sum_logit=("logit", "sum"),
        mean_logit=("logit", "mean"),
    ).reset_index()

    prior_ad = float(np.clip(prior_ad, 1e-6, 1 - 1e-6))
    prior_odds = prior_ad / (1 - prior_ad)
    post_odds = prior_odds * np.exp(agg["sum_logit"].clip(-200, 200))
    post_p = post_odds / (1 + post_odds)

    agg["prior_ad"] = prior_ad
    agg["posterior_ad"] = post_p
    return agg.sort_values("posterior_ad", ascending=False)


def main():
    (requests, BeautifulSoup, sc, sp, tqdm,
     CountVectorizer, LogisticRegression, MultinomialNB,
     roc_auc_score, classification_report, train_test_split, dump) = importar_dependencias()

    outdir = os.environ.get("AD_C2S_OUTDIR", "ad_c2s_out")
    raw_dir = os.path.join(outdir, "data_raw")
    proc_dir = os.path.join(outdir, "data_processed")
    asegurar_dir(raw_dir)
    asegurar_dir(proc_dir)

    seed = int(os.environ.get("AD_C2S_SEED", "42"))
    np.random.seed(seed)

    max_cells = int(os.environ.get("AD_C2S_MAX_CELLS", "200000"))
    pick_index = int(os.environ.get("AD_C2S_PICK_INDEX", "0"))

    top_genes = int(os.environ.get("AD_C2S_TOP_GENES", "512"))
    hvg_n = int(os.environ.get("AD_C2S_HVG_N", "2000"))
    hvg_flavor = os.environ.get("AD_C2S_HVG_FLAVOR", "seurat").strip()
    test_size = float(os.environ.get("AD_C2S_TEST_SIZE", "0.2"))
    assume_log = os.environ.get("AD_C2S_ASSUME_LOG", "0").strip() == "1"

    keep_ct_env = os.environ.get("AD_C2S_KEEP_CELLTYPES", "")
    topk_ct = int(os.environ.get("AD_C2S_TOPK_CELLTYPES", "6"))
    min_ct_cells = int(os.environ.get("AD_C2S_MIN_CT_CELLS", "1000"))

    logreg_maxiter = int(os.environ.get("AD_C2S_LOGREG_MAXITER", "4000"))
    logreg_C = float(os.environ.get("AD_C2S_LOGREG_C", "2.0"))
    ngram = int(os.environ.get("AD_C2S_NGRAM", "1"))
    prior_ad = float(os.environ.get("AD_C2S_PRIOR_AD", "0.5"))

    pos_set = parse_set_env(os.environ.get("AD_C2S_POS_SET"), default=["earlyad", "latead", "ad", "alz", "alzheimer"])
    neg_set = parse_set_env(os.environ.get("AD_C2S_NEG_SET"), default=["nonad", "control", "ctl", "healthy", "noad", "no_ad"])

    # 1) URL .h5ad
    direct_url = os.environ.get("AD_C2S_H5AD_URL", "").strip()
    if not direct_url:
        files = listar_h5ad(requests, BeautifulSoup, MIT_INDEX_URL)
        if not files:
            salir_error("No se encontraron archivos .h5ad en el índice.")
        info("\nArchivos .h5ad disponibles:")
        for i, fn in enumerate(files):
            info(f"  [{i:02d}] {fn}")
        if pick_index < 0 or pick_index >= len(files):
            salir_error(f"AD_C2S_PICK_INDEX fuera de rango (0..{len(files)-1}).")
        info(f"\n[selección] Usando índice {pick_index}.")
        direct_url = MIT_INDEX_URL + files[pick_index]

    # 2) Descarga
    filename = os.path.basename(direct_url.split("?")[0])
    local_h5ad = os.path.join(raw_dir, filename)
    descargar_archivo(requests, direct_url, local_h5ad)

    # 3) Carga
    info("[carga] Leyendo .h5ad (puede tardar)...")
    adata = sc.read_h5ad(local_h5ad)
    info(f"[carga] Dataset: {adata.n_obs:,} células × {adata.n_vars:,} genes")

    # 4) Submuestreo
    if adata.n_obs > max_cells:
        info(f"[carga] Submuestreando a {max_cells:,} (AD_C2S_MAX_CELLS).")
        idx = np.random.choice(adata.n_obs, size=max_cells, replace=False)
        adata = adata[idx].copy()
        info(f"[carga] AnnData en memoria: {adata.n_obs:,} células × {adata.n_vars:,} genes")

    # 5) Columnas
    forced_label = os.environ.get("AD_C2S_LABEL_COL", "").strip()
    forced_donor = os.environ.get("AD_C2S_DONOR_COL", "").strip()
    forced_celltype = os.environ.get("AD_C2S_CELLTYPE_COL", "").strip()

    auto_label, auto_donor, auto_celltype = detectar_columnas(adata)
    label_col = forced_label if forced_label else auto_label
    donor_col = forced_donor if forced_donor else auto_donor
    celltype_col = forced_celltype if forced_celltype else auto_celltype

    info(f"[meta] Columna etiqueta: {label_col}")
    info(f"[meta] Columna donante : {donor_col}")
    info(f"[meta] Columna celltype: {celltype_col if celltype_col else '(no disponible)'}")

    # 6) Etiquetas (se guardan en adata.obs["_y_bin"] y se filtran aquí)
    info("[label] Mapeando etiquetas AD-like(1) vs Control-like(0) ...")
    adata = crear_y_bin_en_obs(adata, label_col, pos_set, neg_set)

    # 7) Filtrado Alzheimer-focused por celltypes
    adata, kept_ct = seleccionar_celltypes_implicados(
        adata, celltype_col, keep_ct_env, topk_ct, min_ct_cells
    )

    # 8) Preprocesado (IMPORTANTE: adata sigue llevando _y_bin)
    adata = preprocesar(adata, sc, sp, hvg_n=hvg_n, hvg_flavor=hvg_flavor, assume_log=assume_log)
    adata.write(os.path.join(proc_dir, "adata_pp.h5ad"))
    info(f"[guardado] {os.path.join(proc_dir, 'adata_pp.h5ad')}")

    # 9) Frases
    info(f"[sent] Convirtiendo células → frases (top {top_genes} genes/célula) ...")
    sentences = gene_sentences(adata, sp, top_genes=top_genes, tqdm=tqdm)
    sent_path = os.path.join(proc_dir, "cell_sentences.txt")
    with open(sent_path, "w", encoding="utf-8") as f:
        for s in sentences:
            f.write(s + "\n")
    info(f"[guardado] {sent_path}")

    # 10) Split por donante (ahora ya NO puede desincronizar)
    idx_train, idx_test = split_por_donante_estratificado(
        adata, donor_col, test_size, seed, train_test_split
    )

    # 11) Entrenamiento
    vectorizer, logreg, mnb, X_all = entrenar_modelos(
        sentences, adata, idx_train, idx_test,
        CountVectorizer, LogisticRegression, MultinomialNB,
        roc_auc_score, classification_report,
        out_proc=proc_dir,
        ngram=ngram,
        max_iter=logreg_maxiter,
        C=logreg_C
    )

    # 12) Probabilidades por célula
    info("[pred] Calculando probabilidades por célula (LogReg y MNB) ...")
    prob_lr_all = logreg.predict_proba(X_all)[:, 1]
    prob_nb_all = mnb.predict_proba(X_all)[:, 1]

    df_cell = pd.DataFrame({
        "donor": adata.obs[donor_col].astype(str).values,
        "y_true": adata.obs["_y_bin"].values.astype(int),
        "p_ad_logreg": prob_lr_all,
        "p_ad_mnb": prob_nb_all,
    })
    if celltype_col and celltype_col in adata.obs.columns:
        df_cell["celltype"] = adata.obs[celltype_col].astype(str).values

    cell_probs_path = os.path.join(proc_dir, "cell_probabilities.csv")
    df_cell.to_csv(cell_probs_path, index=False, encoding="utf-8")
    info(f"[guardado] {cell_probs_path}")

    # 13) Bayes por donante (posterior)
    info(f"[bayes] Agregando evidencia por DONANTE (prior P(AD)={prior_ad}) ...")
    donors = adata.obs[donor_col].astype(str).values
    df_donor = bayes_por_donante(prior_ad=prior_ad, donor_ids=donors, prob_cell_ad=prob_lr_all)
    donor_path = os.path.join(proc_dir, "donor_posterior_bayes.csv")
    df_donor.to_csv(donor_path, index=False, encoding="utf-8")
    info(f"[guardado] {donor_path}")

    info("\n✅ Pipeline completado. Revisa la carpeta:")
    info(f"   {os.path.abspath(proc_dir)}")


if __name__ == "__main__":
    warnings.filterwarnings("default")
    main()
