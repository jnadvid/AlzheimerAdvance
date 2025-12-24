#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
AD C2S Plug & Play pipeline (single script) — Windows/venv friendly

What it does:
1) Lists and downloads a public ROSMAP snRNA-seq .h5ad from MIT CompBio index.
2) Loads the dataset with Scanpy.
3) Auto-detects key metadata columns (diagnosis + donor + optional cell type).
4) Preprocesses (QC, normalization, HVGs, PCA, UMAP).
5) Converts each cell into a "gene sentence" (top expressed genes per cell).
6) Trains a donor-split classifier (LogReg baseline) and exports top gene weights.

Usage:
  python run.py

Optional env vars:
  AD_C2S_H5AD_URL       - direct URL to a .h5ad file (skips index listing)
  AD_C2S_OUTDIR         - output directory (default: ./ad_c2s_out)
  AD_C2S_PICK_INDEX     - choose which file from index (default 0)
  AD_C2S_LABEL_COL      - force label column name (e.g., diagnosis)
  AD_C2S_DONOR_COL      - force donor column name (e.g., donor_id)
  AD_C2S_CELLTYPE_COL   - force cell type column name (optional)
  AD_C2S_POS_LABEL      - force which label value is the AD/positive class (e.g., AD)
  AD_C2S_NGENES_SENT    - number of genes per sentence (default 512)
  AD_C2S_MIN_DF         - CountVectorizer min_df (default 10)
"""

import os
# Prevent Transformers from trying to import TF/Keras stacks (common Windows headache).
os.environ.setdefault("TRANSFORMERS_NO_TF", "1")

import sys
import json
import time
import warnings
from typing import Optional, Tuple, List

import numpy as np
import pandas as pd


def _pip_friendly_err(msg: str):
    print("\n[ERROR]\n" + msg + "\n", file=sys.stderr)
    sys.exit(1)


def _import_deps():
    try:
        import requests
        from bs4 import BeautifulSoup
        import scanpy as sc
        import scipy.sparse as sp

        from sklearn.model_selection import GroupShuffleSplit
        from sklearn.feature_extraction.text import CountVectorizer
        from sklearn.linear_model import LogisticRegression
        from sklearn.metrics import roc_auc_score, classification_report
        from joblib import dump

        import matplotlib.pyplot as plt
    except Exception as e:
        _pip_friendly_err(
            "Missing dependency or import failed:\n"
            f"  {e}\n\n"
            "Install requirements:\n"
            "  pip install -r requirements.txt\n"
            "Tip (Windows): make sure you're inside a venv:\n"
            "  python -m venv .venv && .\\.venv\\Scripts\\Activate.ps1\n"
        )
    return requests, BeautifulSoup, sc, sp, GroupShuffleSplit, CountVectorizer, LogisticRegression, roc_auc_score, classification_report, dump, plt


MIT_INDEX_URL = "https://compbio.mit.edu/AD_Multiomic_MultiRegion/02_snRNA_h5ad/"

COMMON_LABEL_COLS = [
    "diagnosis", "Diagnosis", "dx", "Dx", "disease", "Disease", "condition", "Condition",
    "phenotype", "Phenotype", "case_control", "CaseControl", "group", "Group",
    "status", "Status", "AD_status", "ad_status"
]
COMMON_DONOR_COLS = [
    "donor_id", "DonorID", "donor", "Donor", "subject", "Subject", "individual", "Individual",
    "participant_id", "ParticipantID", "patient", "Patient", "sample_id", "SampleID",
    "projid", "ProjID", "orig.ident", "orig_ident", "donorid", "DonorId"
]
COMMON_CELLTYPE_COLS = [
    "cell_type", "celltype", "CellType", "cellType", "annotation", "Annotation",
    "major_cell_type", "MajorCellType", "subclass", "Subclass", "cluster", "Cluster",
    "cell_type_fine", "cell_type_coarse"
]


def _safe_mkdir(p: str):
    os.makedirs(p, exist_ok=True)


def _download_file(requests, url: str, out_path: str, chunk_mb: int = 4):
    _safe_mkdir(os.path.dirname(out_path))
    print(f"[download] {url}\n          -> {out_path}")
    with requests.get(url, stream=True, timeout=180) as r:
        r.raise_for_status()
        total = int(r.headers.get("content-length", 0))
        done = 0
        t0 = time.time()
        with open(out_path, "wb") as f:
            for chunk in r.iter_content(chunk_size=chunk_mb * 1024 * 1024):
                if not chunk:
                    continue
                f.write(chunk)
                done += len(chunk)
                if total:
                    pct = 100.0 * done / total
                    dt = max(time.time() - t0, 1e-6)
                    mbps = (done / (1024 * 1024)) / dt
                    print(f"\r          {pct:6.2f}%  ({done/1e9:.2f}GB/{total/1e9:.2f}GB)  {mbps:.2f} MB/s", end="")
    print("\n[download] done.")


def _list_h5ads(requests, BeautifulSoup) -> List[str]:
    print(f"[index] Fetching {MIT_INDEX_URL}")
    r = requests.get(MIT_INDEX_URL, timeout=60)
    r.raise_for_status()
    soup = BeautifulSoup(r.text, "html.parser")
    links = [a.get("href") for a in soup.find_all("a") if a.get("href")]
    h5ads = [x for x in links if x.endswith(".h5ad")]
    return h5ads


def _choose_h5ad(h5ads: List[str]) -> str:
    if not h5ads:
        _pip_friendly_err(
            "No .h5ad files found at MIT index. Verify in browser:\n"
            f"  {MIT_INDEX_URL}"
        )
    print("\nAvailable .h5ad files:")
    for i, f in enumerate(h5ads[:60]):
        print(f"  [{i:02d}] {f}")
    if len(h5ads) > 60:
        print(f"  ... ({len(h5ads)} total).")
    env_pick = os.environ.get("AD_C2S_PICK_INDEX")
    idx = 0
    if env_pick is not None:
        try:
            idx = int(env_pick)
        except Exception:
            idx = 0
    idx = max(0, min(idx, len(h5ads) - 1))
    print(f"\n[pick] Using index {idx}. Set AD_C2S_PICK_INDEX to choose another.")
    return h5ads[idx]


def _detect_column(df_cols: List[str], forced: Optional[str], candidates: List[str], purpose: str) -> str:
    if forced:
        if forced in df_cols:
            print(f"[meta] Using forced {purpose} column: {forced}")
            return forced
        _pip_friendly_err(f"Forced {purpose} column '{forced}' not found.\nAvailable columns:\n{df_cols}")

    for c in candidates:
        if c in df_cols:
            print(f"[meta] Detected {purpose} column: {c}")
            return c

    lower_map = {c.lower(): c for c in df_cols}
    for c in candidates:
        if c.lower() in lower_map:
            real = lower_map[c.lower()]
            print(f"[meta] Detected {purpose} column (case-insensitive): {real}")
            return real

    _pip_friendly_err(
        f"Could not auto-detect {purpose} column.\n"
        f"Available columns:\n{df_cols}\n\n"
        f"Fix: set env var AD_C2S_{purpose.upper()}_COL to one of the columns above."
    )


def _detect_optional_column(df_cols: List[str], forced: Optional[str], candidates: List[str], purpose: str) -> Optional[str]:
    if forced:
        if forced in df_cols:
            print(f"[meta] Using forced {purpose} column: {forced}")
            return forced
        _pip_friendly_err(f"Forced {purpose} column '{forced}' not found.\nAvailable columns:\n{df_cols}")

    for c in candidates:
        if c in df_cols:
            print(f"[meta] Detected {purpose} column: {c}")
            return c

    lower_map = {c.lower(): c for c in df_cols}
    for c in candidates:
        if c.lower() in lower_map:
            real = lower_map[c.lower()]
            print(f"[meta] Detected {purpose} column (case-insensitive): {real}")
            return real

    print(f"[meta] No {purpose} column detected (optional).")
    return None


def _binarize_labels(y: np.ndarray, pos_label_forced: Optional[str]) -> Tuple[np.ndarray, List[str], str]:
    labels = pd.Series(y.astype(str)).fillna("NA")
    uniq = sorted(labels.unique().tolist())
    if len(uniq) < 2:
        _pip_friendly_err(f"Need at least 2 label values. Found: {uniq}")

    ad_tokens = {"ad", "alzheimer", "alz", "alzheimer's", "alzheimer’s", "dementia", "case"}
    ctl_tokens = {"control", "ctl", "healthy", "normal", "nonad", "no_ad", "noad"}

    if pos_label_forced:
        pos = pos_label_forced
        if pos not in uniq:
            _pip_friendly_err(f"AD_C2S_POS_LABEL='{pos}' not in label values: {uniq}")
        y_bin = (labels == pos).astype(int).to_numpy()
        return y_bin, uniq, pos

    if len(uniq) == 2:
        score = []
        for u in uniq:
            lu = u.strip().lower()
            s = 0
            for t in ad_tokens:
                if t in lu:
                    s += 2
            for t in ctl_tokens:
                if t in lu:
                    s -= 2
            score.append(s)
        pos = uniq[int(np.argmax(score))]
        y_bin = (labels == pos).astype(int).to_numpy()
        print(f"[label] Using positive label='{pos}' (heuristic). Set AD_C2S_POS_LABEL to override.")
        return y_bin, uniq, pos

    is_ad = labels.str.lower().apply(lambda s: any(t in s for t in ad_tokens))
    is_ctl = labels.str.lower().apply(lambda s: any(t in s for t in ctl_tokens))
    if is_ad.any() and is_ctl.any():
        y_bin = is_ad.astype(int).to_numpy()
        kept = sorted(labels[is_ad | is_ctl].unique().tolist())
        print(f"[label] Multi-class detected. Mapping AD-like -> 1, control-like -> 0. Kept labels: {kept}")
        return y_bin, uniq, "AD-like"

    _pip_friendly_err(
        f"Label has >2 classes and could not map to AD vs Control.\n"
        f"Values: {uniq}\n"
        f"Fix: set AD_C2S_POS_LABEL to the AD label value, and/or pre-filter the dataset."
    )


def cells_to_gene_sentences(sp, adata, n_genes: int = 512) -> List[str]:
    """
    Convert each cell to a "gene sentence" of top expressed genes.

    - Works with dense or sparse X
    - Produces: "GENE1 GENE2 GENE3 ..."
    """
    X = adata.X
    genes = np.array(adata.var_names)

    sentences: List[str] = []
    if sp.issparse(X):
        X = X.tocsr()
        for i in range(X.shape[0]):
            row = X.getrow(i)
            if row.nnz == 0:
                sentences.append("")
                continue
            idx = row.indices
            vals = row.data
            topk = idx[np.argsort(vals)[::-1][:n_genes]]
            sentences.append(" ".join(genes[topk]))
    else:
        for i in range(X.shape[0]):
            vals = X[i]
            topk = np.argsort(vals)[::-1][:n_genes]
            sentences.append(" ".join(genes[topk]))

    return sentences


def main():
    warnings.filterwarnings("ignore")

    (
        requests, BeautifulSoup, sc, sp,
        GroupShuffleSplit, CountVectorizer, LogisticRegression,
        roc_auc_score, classification_report, dump, plt
    ) = _import_deps()

    outdir = os.environ.get("AD_C2S_OUTDIR", "ad_c2s_out")
    rawdir = os.path.join(outdir, "data_raw")
    prodir = os.path.join(outdir, "data_processed")
    moddir = os.path.join(outdir, "models")
    metdir = os.path.join(outdir, "metrics")
    figdir = os.path.join(outdir, "figures")
    for d in [rawdir, prodir, moddir, metdir, figdir]:
        _safe_mkdir(d)

    url = os.environ.get("AD_C2S_H5AD_URL")
    if not url:
        h5ads = _list_h5ads(requests, BeautifulSoup)
        fname = _choose_h5ad(h5ads)
        url = MIT_INDEX_URL + fname

    fname = os.path.basename(url)
    raw_path = os.path.join(rawdir, fname)
    if not os.path.exists(raw_path):
        _download_file(requests, url, raw_path)
    else:
        print(f"[download] Using cached file: {raw_path}")

    print("[load] Reading .h5ad (this can take a while)...")
    adata = sc.read_h5ad(raw_path)

    cols = list(adata.obs.columns)
    label_col = _detect_column(cols, os.environ.get("AD_C2S_LABEL_COL"), COMMON_LABEL_COLS, "label")
    donor_col = _detect_column(cols, os.environ.get("AD_C2S_DONOR_COL"), COMMON_DONOR_COLS, "donor")
    celltype_col = _detect_optional_column(cols, os.environ.get("AD_C2S_CELLTYPE_COL"), COMMON_CELLTYPE_COLS, "celltype")

    # ----------------------------
    # Preprocess
    # ----------------------------
    print("[pp] Filtering cells/genes + MT% QC + normalization + HVGs ...")
    sc.pp.filter_cells(adata, min_genes=200)
    sc.pp.filter_genes(adata, min_cells=20)

    # Try to find mitochondrial genes (human-style MT-)
    adata.var["mt"] = adata.var_names.str.upper().str.startswith("MT-")
    sc.pp.calculate_qc_metrics(adata, qc_vars=["mt"], inplace=True)

    if "pct_counts_mt" in adata.obs:
        adata = adata[adata.obs.pct_counts_mt < 10].copy()

    sc.pp.normalize_total(adata, target_sum=1e4)
    sc.pp.log1p(adata)

    sc.pp.highly_variable_genes(adata, n_top_genes=3000, flavor="seurat_v3")
    adata = adata[:, adata.var.highly_variable].copy()

    sc.pp.scale(adata, max_value=10)
    sc.tl.pca(adata)
    sc.pp.neighbors(adata, n_neighbors=15, n_pcs=30)
    sc.tl.umap(adata)

    processed_path = os.path.join(prodir, "adata_pp.h5ad")
    adata.write_h5ad(processed_path)
    print(f"[save] {processed_path}")

    # ----------------------------
    # Sentences
    # ----------------------------
    n_genes_sent = int(os.environ.get("AD_C2S_NGENES_SENT", "512"))
    print(f"[sent] Converting cells -> gene sentences (top {n_genes_sent} genes per cell) ...")
    sentences = cells_to_gene_sentences(sp, adata, n_genes=n_genes_sent)

    sent_path = os.path.join(prodir, "cell_sentences.txt")
    with open(sent_path, "w", encoding="utf-8") as f:
        for s in sentences:
            f.write(s + "\n")
    print(f"[save] {sent_path}")

    # ----------------------------
    # Labels & split
    # ----------------------------
    y = adata.obs[label_col].astype(str).values
    groups = adata.obs[donor_col].astype(str).values
    pos_label = os.environ.get("AD_C2S_POS_LABEL")

    y_bin, uniq, pos_used = _binarize_labels(y, pos_label)
    print(f"[label] Values: {uniq}")
    print(f"[label] Positive definition: {pos_used}")

    # ----------------------------
    # Train baseline
    # ----------------------------
    print("[train] Donor-split training (LogReg baseline) ...")
    gss = GroupShuffleSplit(n_splits=1, test_size=0.2, random_state=42)
    idx_train, idx_test = next(gss.split(sentences, y_bin, groups=groups))

    min_df = int(os.environ.get("AD_C2S_MIN_DF", "10"))
    vec = CountVectorizer(token_pattern=r"(?u)\b\w+\b", lowercase=False, min_df=min_df)
    Xtr = vec.fit_transform([sentences[i] for i in idx_train])
    Xte = vec.transform([sentences[i] for i in idx_test])

    clf = LogisticRegression(max_iter=2000)
    clf.fit(Xtr, y_bin[idx_train])

    proba = clf.predict_proba(Xte)[:, 1]
    auc = roc_auc_score(y_bin[idx_test], proba)
    print(f"[metrics] AUC (donor split) = {auc:.4f}")

    pred = (proba >= 0.5).astype(int)
    rep = classification_report(y_bin[idx_test], pred, digits=4)
    print(rep)

    # Save model pack
    pack = {
        "vectorizer": vec,
        "model": clf,
        "label_col": label_col,
        "donor_col": donor_col,
        "celltype_col": celltype_col,
        "unique_labels": uniq,
        "positive_definition": pos_used,
        "source_url": url,
        "n_genes_sentence": n_genes_sent,
        "min_df": min_df,
    }
    model_path = os.path.join(moddir, "ad_lr.joblib")
    dump(pack, model_path)
    print(f"[save] {model_path}")

    # Export top genes (coefficients)
    genes = np.array(vec.get_feature_names_out())
    weights = clf.coef_.ravel()
    dfw = pd.DataFrame({"gene": genes, "weight": weights}).sort_values("weight", ascending=False)

    top_pos = os.path.join(metdir, "top_genes_AD_positive.csv")
    top_neg = os.path.join(metdir, "top_genes_AD_negative.csv")
    dfw.head(300).to_csv(top_pos, index=False)
    dfw.tail(300).to_csv(top_neg, index=False)
    print(f"[save] {top_pos}")
    print(f"[save] {top_neg}")

    # UMAP figure
    try:
        colors = [label_col] + ([celltype_col] if celltype_col else [])
        sc.pl.umap(adata, color=colors, show=False)
        fig_path = os.path.join(figdir, "umap.png")
        plt.savefig(fig_path, dpi=200, bbox_inches="tight")
        plt.close()
        print(f"[save] {fig_path}")
    except Exception as e:
        print(f"[warn] Could not save UMAP figure: {e}")

    # Run summary
    summary = {
        "source_url": url,
        "raw_file": raw_path,
        "processed_file": processed_path,
        "sentences_file": sent_path,
        "label_col": label_col,
        "donor_col": donor_col,
        "celltype_col": celltype_col,
        "positive_definition": pos_used,
        "auc_donor_split": float(auc),
        "n_cells": int(adata.n_obs),
        "n_genes_hvg": int(adata.n_vars),
        "n_genes_sentence": int(n_genes_sent),
        "min_df": int(min_df),
    }
    with open(os.path.join(outdir, "run_summary.json"), "w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2, ensure_ascii=False)
    print(f"[save] {os.path.join(outdir, 'run_summary.json')}")

    print(
        "\n✅ DONE.\n"
        f"Outputs in: {outdir}\n"
        "- models/ad_lr.joblib\n"
        "- metrics/top_genes_*.csv\n"
        "- figures/umap.png (if generated)\n"
        "- run_summary.json\n"
    )


if __name__ == "__main__":
    main()
