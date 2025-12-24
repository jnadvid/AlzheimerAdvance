#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
tun2.py — Pipeline "AD + Cell2Sentence" (plug & play) en ESPAÑOL

Qué hace (resumen):
1) Lista y descarga un .h5ad público (ROSMAP snRNA-seq) desde el índice de MIT CompBio.
2) Carga el dataset con Scanpy.
3) Detecta/usa columnas clave: etiqueta (Pathology), donante (ROSMAP_IndividualID), tipo celular (RNA.Class opcional).
4) Preprocesa de forma más robusta (QC + HVGs + PCA + UMAP) sin reventar RAM.
5) Convierte células a "frases de genes" (top N genes por célula).
6) Entrena un clasificador baseline (LogReg) con split por DONANTE, estratificado por clase (evita “solo 1 clase”).

✅ Correcciones incluidas:
- Evita el crash de memoria de filter_cells: usa calculate_qc_metrics + filtrado por columnas.
- HVGs por defecto con flavor="seurat" (no requiere scikit-misc).
- Evita fallo de entrenamiento por “una sola clase”: split de donantes estratificado por clase (donor-level).
- Binarización robusta de etiquetas (strip/lower, sets positivos/negativos).
- Todo el texto por pantalla en español.

Uso:
  python tun2.py

Variables de entorno (opcionales):
  AD_C2S_H5AD_URL        URL directa a .h5ad (si no, usa el índice de MIT)
  AD_C2S_PICK_INDEX      índice del archivo dentro del listado (0 por defecto)
  AD_C2S_OUTDIR          carpeta de salida (por defecto: ./ad_c2s_out)
  AD_C2S_MAX_CELLS       submuestreo de células (por defecto 200000)
  AD_C2S_SEED            semilla (por defecto 42)

  AD_C2S_LABEL_COL       forzar columna etiqueta (por defecto auto)
  AD_C2S_DONOR_COL       forzar columna donante (por defecto auto)
  AD_C2S_CELLTYPE_COL    forzar columna tipo celular (opcional)

  AD_C2S_POS_SET         lista separada por comas de etiquetas positivas (AD-like)
  AD_C2S_NEG_SET         lista separada por comas de etiquetas negativas (control-like)

  AD_C2S_TOP_GENES       genes por célula en la frase (por defecto 512)
  AD_C2S_HVG_N           número de HVGs (por defecto 2000)
  AD_C2S_HVG_FLAVOR      seurat | cell_ranger | seurat_v3 (por defecto seurat)
  AD_C2S_TEST_SIZE       proporción test a nivel donante (por defecto 0.2)

  AD_C2S_ASSUME_LOG      "1" para asumir que ya está log y SALTAR sc.pp.log1p
"""

import os
import sys
import time
import json
import hashlib
import warnings
from typing import Optional, List, Tuple

# Fuerza a Transformers a no intentar TF (evita líos de keras/tf)
os.environ["TRANSFORMERS_NO_TF"] = "1"

import numpy as np
import pandas as pd


# ---------------------------
# Utilidades de consola
# ---------------------------
def salir_error(msg: str, code: int = 1):
    print("\n[ERROR]\n" + msg + "\n", file=sys.stderr)
    sys.exit(code)


def info(msg: str):
    print(msg, flush=True)


def asegurar_dir(path: str):
    os.makedirs(path, exist_ok=True)


def sha256_file(path: str, block_size: int = 1024 * 1024) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        while True:
            b = f.read(block_size)
            if not b:
                break
            h.update(b)
    return h.hexdigest()


# ---------------------------
# Dependencias "tardías"
# ---------------------------
def importar_dependencias():
    try:
        import requests
        from bs4 import BeautifulSoup
        import scanpy as sc
        import scipy.sparse as sp

        from sklearn.feature_extraction.text import CountVectorizer
        from sklearn.linear_model import LogisticRegression
        from sklearn.metrics import roc_auc_score, classification_report
        from sklearn.model_selection import train_test_split

        from joblib import dump

        # OJO: tu instalación de cell2sentence puede NO exponer "Cell2Sentence".
        # Por eso NO lo usamos como import obligatorio aquí. Hacemos fallback:
        try:
            from cell2sentence import Cell2Sentence  # type: ignore
            c2s_ok = True
        except Exception:
            Cell2Sentence = None  # type: ignore
            c2s_ok = False

    except Exception as e:
        salir_error(
            "Faltan dependencias o falló una importación:\n"
            f"  {e}\n\n"
            "Instala requisitos:\n"
            "  pip install -r requirements.txt\n"
            "Sugerencia (mejor reproducibilidad): usar Python 3.10 en un entorno limpio."
        )

    return requests, BeautifulSoup, sc, sp, CountVectorizer, LogisticRegression, roc_auc_score, classification_report, train_test_split, dump, Cell2Sentence, c2s_ok


# ---------------------------
# Descarga del .h5ad desde el índice de MIT
# ---------------------------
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
    # Filtrar duplicados/orden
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
                    print(f"\r  -> {pct:6.2f}%  ({done/1e9:,.2f}GB/{total/1e9:,.2f}GB)  {speed:,.2f} MB/s", end="", flush=True)
        if total > 0:
            print("", flush=True)
    info("[descarga] Hecho.")


# ---------------------------
# Detección de columnas meta
# ---------------------------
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
    # Etiqueta: Pathology suele estar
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


# ---------------------------
# Preprocesado robusto (memoria)
# ---------------------------
def asegurar_float32(adata, sp):
    # Reduce RAM en operaciones posteriores
    if sp.issparse(adata.X):
        adata.X = adata.X.astype(np.float32)
    else:
        adata.X = adata.X.astype(np.float32, copy=False)


def detectar_mitocondriales(adata) -> List[bool]:
    # Convención estándar: genes MT- / mt-
    var_names = adata.var_names.astype(str)
    return [name.upper().startswith("MT-") for name in var_names]


def preprocesar(adata, sc, sp, outdir: str, hvg_n: int, hvg_flavor: str, assume_log: bool):
    info("[pp] Filtrado células/genes + QC de mitocondriales + normalización + HVGs ...")

    # Asegura float32 para reducir picos
    asegurar_float32(adata, sp)

    # QC mito
    adata.var["mt"] = detectar_mitocondriales(adata)

    # calculate_qc_metrics es más estable que filter_cells en datasets enormes
    sc.pp.calculate_qc_metrics(adata, qc_vars=["mt"], inplace=True)

    # Umbrales típicos (ajustables si quieres)
    # Evitar densificar: filtrar por columnas calculadas
    before = adata.n_obs
    adata = adata[adata.obs["n_genes_by_counts"] >= 200].copy()
    after = adata.n_obs
    info(f"[pp] Filtrado por genes/célula >=200: {before:,} -> {after:,}")

    # Filtrar genes poco expresados (este paso puede tardar; aquí se hace suave)
    # En lugar de sc.pp.filter_genes(min_cells=3) (que puede ser pesado),
    # usamos una aproximación segura si la matriz es muy grande:
    try:
        sc.pp.filter_genes(adata, min_cells=3)
        info("[pp] Filtrado genes con min_cells=3: OK")
    except Exception as e:
        info(f"[pp] Aviso: no se pudo filtrar genes por min_cells (se continúa). Motivo: {e}")

    # Normalización / log
    # Si ya viene log-transformado, evita doble-log
    if assume_log:
        info("[pp] AD_C2S_ASSUME_LOG=1 → Se asume que ya está log. Se omite sc.pp.log1p.")
    else:
        # scanpy avisará si parece log; aún así, dejamos al usuario decidir con AD_C2S_ASSUME_LOG
        sc.pp.normalize_total(adata, target_sum=1e4)
        sc.pp.log1p(adata)
        info("[pp] Normalización + log1p aplicada.")

    # HVGs
    if hvg_flavor.lower() == "seurat_v3":
        info("[pp] HVGs con flavor=seurat_v3 (requiere scikit-misc).")
    else:
        info(f"[pp] HVGs con flavor={hvg_flavor} (sin dependencias extra).")

    sc.pp.highly_variable_genes(adata, n_top_genes=hvg_n, flavor=hvg_flavor)
    adata = adata[:, adata.var["highly_variable"]].copy()
    info(f"[pp] Subconjunto a HVGs: {adata.n_vars:,} genes")

    # Escalado/PCA/UMAP (ajustes conservadores)
    sc.pp.scale(adata, max_value=10)
    sc.tl.pca(adata, svd_solver="arpack")
    info("[pp] PCA OK")

    sc.pp.neighbors(adata, n_neighbors=15, n_pcs=50)
    info("[pp] Vecinos (neighbors) OK")

    sc.tl.umap(adata)
    info("[pp] UMAP OK")

    # Guardado
    proc_dir = os.path.join(outdir, "data_processed")
    asegurar_dir(proc_dir)
    out_h5ad = os.path.join(proc_dir, "adata_pp.h5ad")
    adata.write(out_h5ad)
    info(f"[guardado] {out_h5ad}")

    return adata


# ---------------------------
# "Cell2Sentence" (fallback simple)
# ---------------------------
def gene_sentences_fallback(adata, sp, top_genes: int) -> List[str]:
    """
    Convierte cada célula en una "frase" con los top_genes por expresión.
    Esto NO requiere Cell2Sentence. Es suficiente para un baseline.
    """
    X = adata.X
    sentences = []
    genes = np.array(adata.var_names.astype(str))

    if sp.issparse(X):
        X = X.tocsr()

    for i in range(adata.n_obs):
        if sp.issparse(X):
            row = X.getrow(i)
            if row.nnz == 0:
                sentences.append("")
                continue
            idx = row.indices
            val = row.data
            # ordena por valor descendente
            order = np.argsort(val)[::-1]
            idx = idx[order][:top_genes]
            sent = " ".join(genes[idx])
        else:
            row = np.asarray(X[i]).ravel()
            if row.size == 0:
                sentences.append("")
                continue
            idx = np.argsort(row)[::-1][:top_genes]
            sent = " ".join(genes[idx])
        sentences.append(sent)

    return sentences


# ---------------------------
# Binarización robusta de etiquetas + split por DONANTE estratificado
# ---------------------------
def parse_set_env(env_value: Optional[str], default: List[str]) -> set:
    if env_value and env_value.strip():
        return set([x.strip().lower() for x in env_value.split(",") if x.strip()])
    return set([x.lower() for x in default])


def construir_y_bin(adata, label_col: str, pos_set: set, neg_set: set) -> Tuple[np.ndarray, np.ndarray]:
    raw = adata.obs[label_col].astype(str).str.strip().str.lower()
    y_bin = np.full(len(raw), -1, dtype=np.int64)

    y_bin[raw.isin(pos_set)] = 1
    y_bin[raw.isin(neg_set)] = 0

    mask = (y_bin != -1)
    return y_bin, np.asarray(mask)


def split_por_donante_estratificado(
    adata,
    y_bin: np.ndarray,
    donor_col: str,
    test_size: float,
    seed: int,
    train_test_split
) -> Tuple[np.ndarray, np.ndarray]:
    donors = adata.obs[donor_col].astype(str).values
    df = pd.DataFrame({"donor": donors, "y": y_bin})

    # Etiqueta a nivel donante (mayoría/mean redondeada)
    donor_y = df.groupby("donor")["y"].agg(lambda s: int(np.round(s.mean()))).reset_index()

    counts = donor_y["y"].value_counts().to_dict()
    info(f"[label] Donantes por clase (nivel donante): {counts}")

    if len(counts) < 2:
        salir_error(
            "Tras limpiar etiquetas, solo hay 1 clase a nivel DONANTE.\n"
            "Esto impide un split estratificado.\n"
            "Solución: revisa AD_C2S_POS_SET/AD_C2S_NEG_SET o usa otra columna de etiqueta."
        )

    train_donors, test_donors = train_test_split(
        donor_y["donor"].values,
        test_size=test_size,
        random_state=seed,
        stratify=donor_y["y"].values
    )

    idx_train = adata.obs[donor_col].astype(str).isin(train_donors).values
    idx_test = adata.obs[donor_col].astype(str).isin(test_donors).values

    # Validación: ambas clases en train y test
    u_tr, c_tr = np.unique(y_bin[idx_train], return_counts=True)
    u_te, c_te = np.unique(y_bin[idx_test], return_counts=True)
    info(f"[split] Clases en TRAIN: {dict(zip(u_tr.tolist(), c_tr.tolist()))}")
    info(f"[split] Clases en TEST : {dict(zip(u_te.tolist(), c_te.tolist()))}")

    if len(u_tr) < 2:
        salir_error(
            "El conjunto TRAIN quedó con una sola clase.\n"
            "Prueba: bajar AD_C2S_TEST_SIZE (p.ej. 0.1) o subir AD_C2S_MAX_CELLS."
        )
    if len(u_te) < 2:
        info("[aviso] El conjunto TEST quedó con una sola clase. Se puede entrenar, pero AUC será inválido.")
    return idx_train, idx_test


# ---------------------------
# Entrenamiento baseline
# ---------------------------
def entrenar_baseline(sentences: List[str], y_bin: np.ndarray, idx_train: np.ndarray, idx_test: np.ndarray,
                      CountVectorizer, LogisticRegression, roc_auc_score, classification_report, outdir: str):
    info("[train] Entrenamiento con split por donante (baseline LogReg) ...")

    # Vectoriza (bolsa de palabras = genes)
    vectorizer = CountVectorizer(
        lowercase=False,
        token_pattern=r"(?u)\b\w+\b",
        min_df=2
    )
    X = vectorizer.fit_transform(sentences)

    Xtr = X[idx_train]
    Xte = X[idx_test]
    ytr = y_bin[idx_train]
    yte = y_bin[idx_test]

    clf = LogisticRegression(
        max_iter=200,
        n_jobs=-1,
        class_weight="balanced",
        solver="lbfgs"
    )
    clf.fit(Xtr, ytr)

    # Evaluación
    # Si test tiene 2 clases, AUC OK. Si no, informamos.
    yprob = clf.predict_proba(Xte)[:, 1]
    ypred = clf.predict(Xte)

    rep = classification_report(yte, ypred, digits=4)
    info("[train] Informe de clasificación (TEST):")
    print(rep, flush=True)

    unique_test = np.unique(yte)
    auc = None
    if len(unique_test) == 2:
        auc = roc_auc_score(yte, yprob)
        info(f"[train] AUC ROC (TEST): {auc:.4f}")
    else:
        info("[aviso] TEST tiene una sola clase → no se puede calcular AUC ROC de forma válida.")

    # Top genes por peso
    feat = np.array(vectorizer.get_feature_names_out())
    weights = clf.coef_.ravel()
    top_pos = np.argsort(weights)[::-1][:50]
    top_neg = np.argsort(weights)[:50]

    out_proc = os.path.join(outdir, "data_processed")
    asegurar_dir(out_proc)

    top_path = os.path.join(out_proc, "top_genes_logreg.csv")
    df_top = pd.DataFrame({
        "gene": np.concatenate([feat[top_pos], feat[top_neg]]),
        "weight": np.concatenate([weights[top_pos], weights[top_neg]]),
        "direction": ["AD-like(+)" for _ in range(len(top_pos))] + ["Control-like(-)" for _ in range(len(top_neg))]
    })
    df_top.to_csv(top_path, index=False, encoding="utf-8")
    info(f"[guardado] {top_path}")

    # Guardar modelo y vectorizador
    model_path = os.path.join(out_proc, "logreg_model.joblib")
    vect_path = os.path.join(out_proc, "vectorizer.joblib")
    from joblib import dump
    dump(clf, model_path)
    dump(vectorizer, vect_path)
    info(f"[guardado] {model_path}")
    info(f"[guardado] {vect_path}")

    # Guardar métricas
    metrics_path = os.path.join(out_proc, "metrics.json")
    metrics = {
        "auc": auc,
        "report": rep
    }
    with open(metrics_path, "w", encoding="utf-8") as f:
        json.dump(metrics, f, ensure_ascii=False, indent=2)
    info(f"[guardado] {metrics_path}")

    return clf, vectorizer


# ---------------------------
# MAIN
# ---------------------------
def main():
    # Cargar deps
    (requests, BeautifulSoup, sc, sp,
     CountVectorizer, LogisticRegression, roc_auc_score, classification_report,
     train_test_split, dump, Cell2Sentence, c2s_ok) = importar_dependencias()

    # Config
    outdir = os.environ.get("AD_C2S_OUTDIR", "ad_c2s_out")
    asegurar_dir(outdir)

    seed = int(os.environ.get("AD_C2S_SEED", "42"))
    np.random.seed(seed)

    max_cells = int(os.environ.get("AD_C2S_MAX_CELLS", "200000"))
    pick_index = int(os.environ.get("AD_C2S_PICK_INDEX", "0"))

    top_genes = int(os.environ.get("AD_C2S_TOP_GENES", "512"))
    hvg_n = int(os.environ.get("AD_C2S_HVG_N", "2000"))
    hvg_flavor = os.environ.get("AD_C2S_HVG_FLAVOR", "seurat").strip()
    test_size = float(os.environ.get("AD_C2S_TEST_SIZE", "0.2"))

    assume_log = os.environ.get("AD_C2S_ASSUME_LOG", "0").strip() == "1"

    # Sets por defecto (puedes ajustarlos vía env)
    pos_set = parse_set_env(os.environ.get("AD_C2S_POS_SET"), default=["earlyAD", "lateAD", "ad", "alz", "alzheimer"])
    neg_set = parse_set_env(os.environ.get("AD_C2S_NEG_SET"), default=["nonAD", "control", "ctl", "healthy", "noad", "no_ad"])

    # 1) Obtener URL del .h5ad
    direct_url = os.environ.get("AD_C2S_H5AD_URL", "").strip()

    if not direct_url:
        files = listar_h5ad(requests, BeautifulSoup, MIT_INDEX_URL)
        if not files:
            salir_error("No se encontraron archivos .h5ad en el índice.")
        info("\nArchivos .h5ad disponibles:")
        for i, fn in enumerate(files):
            info(f"  [{i:02d}] {fn}")

        if pick_index < 0 or pick_index >= len(files):
            salir_error(f"AD_C2S_PICK_INDEX fuera de rango. Debe estar entre 0 y {len(files)-1}.")
        info(f"\n[selección] Usando índice {pick_index}. (Cambia AD_C2S_PICK_INDEX para elegir otro.)")
        direct_url = MIT_INDEX_URL + files[pick_index]

    # 2) Descargar
    raw_dir = os.path.join(outdir, "data_raw")
    asegurar_dir(raw_dir)

    filename = os.path.basename(direct_url.split("?")[0])
    local_h5ad = os.path.join(raw_dir, filename)

    descargar_archivo(requests, direct_url, local_h5ad)

    # 3) Cargar
    info("[carga] Leyendo .h5ad (puede tardar)...")
    adata = sc.read_h5ad(local_h5ad)

    info(f"[carga] Dataset: {adata.n_obs:,} células × {adata.n_vars:,} genes")

    # 4) Submuestreo (si aplica)
    if adata.n_obs > max_cells:
        info(f"[carga] Submuestreando a {max_cells:,} (AD_C2S_MAX_CELLS para cambiar).")
        idx = np.random.choice(adata.n_obs, size=max_cells, replace=False)
        adata = adata[idx].copy()
        info(f"[carga] AnnData en memoria: {adata.n_obs:,} células × {adata.n_vars:,} genes")

    # 5) Columnas
    forced_label = os.environ.get("AD_C2S_LABEL_COL", "").strip()
    forced_donor = os.environ.get("AD_C2S_DONOR_COL", "").strip()
    forced_celltype = os.environ.get("AD_C2S_CELLTYPE_COL", "").strip()

    if forced_label and forced_label in adata.obs.columns:
        label_col = forced_label
    if forced_donor and forced_donor in adata.obs.columns:
        donor_col = forced_donor

    if forced_label and forced_label not in adata.obs.columns:
        salir_error(f"AD_C2S_LABEL_COL='{forced_label}' no existe en adata.obs.")
    if forced_donor and forced_donor not in adata.obs.columns:
        salir_error(f"AD_C2S_DONOR_COL='{forced_donor}' no existe en adata.obs.")

    if not forced_label or not forced_donor:
        auto_label, auto_donor, auto_celltype = detectar_columnas(adata)
        label_col = forced_label if forced_label else auto_label
        donor_col = forced_donor if forced_donor else auto_donor
        celltype_col = forced_celltype if forced_celltype else auto_celltype
    else:
        label_col = forced_label
        donor_col = forced_donor
        celltype_col = forced_celltype if forced_celltype else None

    info(f"[meta] Columna de etiqueta: {label_col}")
    info(f"[meta] Columna de donante : {donor_col}")
    if celltype_col:
        info(f"[meta] Columna de tipo celular: {celltype_col}")
    else:
        info("[meta] No se detectó columna de tipo celular (opcional).")

    # 6) Preprocesado
    # Nota: si Scanpy te avisa de log-transformado, puedes poner AD_C2S_ASSUME_LOG=1
    adata = preprocesar(adata, sc, sp, outdir, hvg_n=hvg_n, hvg_flavor=hvg_flavor, assume_log=assume_log)

    # 7) Etiquetas binarizadas robustas
    info("[label] Preparando etiquetas AD-like (1) vs Control-like (0) ...")
    y_bin, mask = construir_y_bin(adata, label_col, pos_set, neg_set)

    # Filtrar filas con etiqueta no mapeada
    kept = int(mask.sum())
    info(f"[label] Células con etiqueta válida (mapeada): {kept:,} / {len(mask):,}")
    adata = adata[mask].copy()
    y_bin = y_bin[mask]

    unique, counts = np.unique(y_bin, return_counts=True)
    info(f"[label] Conteo por clase (células): {dict(zip(unique.tolist(), counts.tolist()))}")
    info(f"[label] Definición: AD-like=1, Control-like=0")
    info(f"[label] Positivos (AD_C2S_POS_SET): {sorted(list(pos_set))}")
    info(f"[label] Negativos (AD_C2S_NEG_SET): {sorted(list(neg_set))}")

    if len(unique) < 2:
        salir_error(
            "Solo hay una clase tras el mapeo.\n"
            "Revisa AD_C2S_POS_SET / AD_C2S_NEG_SET o usa otra columna (AD_C2S_LABEL_COL)."
        )

    # 8) Convertir células → frases
    proc_dir = os.path.join(outdir, "data_processed")
    asegurar_dir(proc_dir)

    info(f"[sent] Convirtiendo células → frases de genes (top {top_genes} genes por célula) ...")

    # Si Cell2Sentence está disponible, podrías usarlo aquí, pero el fallback es suficiente y estable.
    # (Muchos installs de cell2sentence no exponen 'Cell2Sentence' correctamente.)
    sentences = gene_sentences_fallback(adata, sp, top_genes=top_genes)

    sent_path = os.path.join(proc_dir, "cell_sentences.txt")
    with open(sent_path, "w", encoding="utf-8") as f:
        for s in sentences:
            f.write(s + "\n")
    info(f"[guardado] {sent_path}")

    # 9) Split por donante estratificado
    idx_train, idx_test = split_por_donante_estratificado(
        adata=adata,
        y_bin=y_bin,
        donor_col=donor_col,
        test_size=test_size,
        seed=seed,
        train_test_split=train_test_split
    )

    # 10) Entrenar baseline
    entrenar_baseline(
        sentences=sentences,
        y_bin=y_bin,
        idx_train=idx_train,
        idx_test=idx_test,
        CountVectorizer=CountVectorizer,
        LogisticRegression=LogisticRegression,
        roc_auc_score=roc_auc_score,
        classification_report=classification_report,
        outdir=outdir
    )

    info("\n✅ Pipeline completado. Revisa la carpeta:")
    info(f"   {os.path.abspath(proc_dir)}")


if __name__ == "__main__":
    warnings.filterwarnings("default")
    main()