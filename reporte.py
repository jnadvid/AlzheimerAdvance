#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
reporte_ad.py — Reporte automatizado para tun3.py (AD C2S Plug&Play)

Lee:
  - ad_c2s_out/data_processed/metrics.json
  - ad_c2s_out/data_processed/top_genes_logreg.csv
  - ad_c2s_out/data_processed/cell_probabilities.csv
  - ad_c2s_out/data_processed/donor_posterior_bayes.csv
  - (opcional) ad_c2s_out/data_processed/adata_pp.h5ad

Genera:
  - ad_c2s_out/reports/reporte_ad.html
  - ad_c2s_out/reports/*.png
  - ad_c2s_out/reports/*.csv

Uso:
  python reporte_ad.py

Variables opcionales:
  AD_C2S_OUTDIR  -> carpeta base (default: ./ad_c2s_out)
  AD_REPORT_TOPN -> top N genes/donantes (default: 30)
  AD_EXTREME_HI  -> umbral alto p(AD) (default: 0.90)
  AD_EXTREME_LO  -> umbral bajo p(AD) (default: 0.10)
"""

import os
import json
import math
import datetime as dt
from pathlib import Path

import numpy as np
import pandas as pd

# Matplotlib (sin seaborn)
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt


def _print(msg: str):
    print(msg, flush=True)


def _safe_read_json(p: Path) -> dict:
    if not p.exists():
        return {}
    try:
        return json.loads(p.read_text(encoding="utf-8"))
    except Exception:
        try:
            return json.loads(p.read_text(encoding="utf-8-sig"))
        except Exception:
            return {}


def _ensure_dir(p: Path):
    p.mkdir(parents=True, exist_ok=True)


def _df_to_html_table(df: pd.DataFrame, title: str, max_rows: int = 30) -> str:
    if df is None or df.empty:
        return f"<h3>{title}</h3><p><i>Sin datos.</i></p>"
    dfx = df.copy()
    if len(dfx) > max_rows:
        dfx = dfx.head(max_rows)
    return (
        f"<h3>{title}</h3>"
        + dfx.to_html(index=False, escape=True, border=0, classes="table")
    )


def _save_plot_hist(values, title, xlabel, out_png: Path, bins=40):
    plt.figure()
    plt.hist(values, bins=bins)
    plt.title(title)
    plt.xlabel(xlabel)
    plt.ylabel("Frecuencia")
    plt.tight_layout()
    plt.savefig(out_png, dpi=160)
    plt.close()


def _save_plot_bar(series: pd.Series, title: str, xlabel: str, ylabel: str, out_png: Path, top_k=20):
    plt.figure(figsize=(10, 6))
    s = series.dropna()
    if len(s) > top_k:
        s = s.head(top_k)
    plt.bar(s.index.astype(str), s.values)
    plt.title(title)
    plt.xlabel(xlabel)
    plt.ylabel(ylabel)
    plt.xticks(rotation=45, ha="right")
    plt.tight_layout()
    plt.savefig(out_png, dpi=160)
    plt.close()


def _infer_columns_cell_probs(df: pd.DataFrame):
    """Intenta detectar nombres típicos."""
    cols = set(df.columns)

    # Probabilidades
    p_logreg = "p_ad_logreg" if "p_ad_logreg" in cols else None
    p_mnb = "p_ad_mnb" if "p_ad_mnb" in cols else None

    # Etiqueta binaria (si existe)
    y = None
    for cand in ["y", "label", "y_bin", "target", "class", "Pathology", "pathology"]:
        if cand in cols:
            y = cand
            break

    # Celltype
    ct = None
    for cand in ["RNA.Class", "celltype", "CellType", "cell_type", "cell_type_coarse", "celltype_coarse"]:
        if cand in cols:
            ct = cand
            break

    # Donor
    donor = None
    for cand in ["ROSMAP_IndividualID", "donor", "donor_id", "individual", "sample", "Subject", "subject"]:
        if cand in cols:
            donor = cand
            break

    return p_logreg, p_mnb, y, ct, donor


def _standardize_label_series(s: pd.Series):
    """Convierte etiquetas a {0,1} si es posible; si no, deja tal cual."""
    if s is None:
        return None
    if pd.api.types.is_numeric_dtype(s):
        # Asumimos ya 0/1
        return s
    # si es texto
    st = s.astype(str).str.strip().str.lower()
    map_pos = set(["1", "ad", "alz", "alzheimer", "latead", "earlyad", "case", "positivo", "pos"])
    map_neg = set(["0", "control", "ctl", "healthy", "noad", "no_ad", "nonad", "negativo", "neg"])
    out = []
    ok = True
    for v in st:
        if v in map_pos:
            out.append(1)
        elif v in map_neg:
            out.append(0)
        else:
            ok = False
            break
    if ok:
        return pd.Series(out, index=s.index)
    return s


def _try_scanpy_de(adata_path: Path, outdir: Path, label_col: str, celltype_col: str, topn: int = 50):
    """
    Opcional: diferencial de expresión por celltype usando Scanpy.
    Exporta un CSV por celltype en outdir/de/
    """
    try:
        import scanpy as sc
    except Exception:
        return {"ok": False, "msg": "Scanpy no está instalado. Se omite DE."}

    if not adata_path.exists():
        return {"ok": False, "msg": "No existe adata_pp.h5ad. Se omite DE."}

    try:
        _print("[DE] Cargando adata_pp.h5ad (esto puede tardar)...")
        adata = sc.read_h5ad(str(adata_path))
    except Exception as e:
        return {"ok": False, "msg": f"No se pudo leer adata_pp.h5ad: {e}"}

    if label_col not in adata.obs.columns:
        return {"ok": False, "msg": f"Etiqueta '{label_col}' no está en adata.obs. Se omite DE."}
    if celltype_col not in adata.obs.columns:
        return {"ok": False, "msg": f"Celltype '{celltype_col}' no está en adata.obs. Se omite DE."}

    de_dir = outdir / "de"
    _ensure_dir(de_dir)

    # Convertir etiqueta a str para Scanpy (agrupación)
    adata.obs["_label_tmp_"] = adata.obs[label_col].astype(str)

    # Ejecutar por celltype
    celltypes = adata.obs[celltype_col].astype(str).value_counts().index.tolist()
    results = []
    _print(f"[DE] Ejecutando rank_genes_groups por celltype ({len(celltypes)} tipos)...")

    for ct in celltypes:
        sub = adata[adata.obs[celltype_col].astype(str) == str(ct)].copy()
        # si hay muy pocas células, saltar
        if sub.n_obs < 500:
            continue

        # Debe haber al menos 2 grupos
        groups = sub.obs["_label_tmp_"].value_counts()
        if len(groups) < 2:
            continue

        # Elegir dos grupos más frecuentes
        top_groups = groups.index.tolist()[:2]
        g1, g0 = top_groups[0], top_groups[1]

        try:
            sc.tl.rank_genes_groups(sub, groupby="_label_tmp_", groups=[g1], reference=g0, method="wilcoxon")
            df = sc.get.rank_genes_groups_df(sub, group=g1)
            df = df.head(topn)
            df.insert(0, "celltype", ct)
            df.insert(1, "group", g1)
            df.insert(2, "reference", g0)

            out_csv = de_dir / f"de_{ct}.csv"
            df.to_csv(out_csv, index=False, encoding="utf-8")

            results.append({"celltype": ct, "group": g1, "reference": g0, "csv": str(out_csv)})
        except Exception as e:
            # continuar con el resto
            continue

    return {"ok": True, "msg": "DE completado (wilcoxon) para celltypes con suficiente tamaño.", "files": results}


def main():
    outbase = Path(os.environ.get("AD_C2S_OUTDIR", "ad_c2s_out")).resolve()
    proc = outbase / "data_processed"
    rep = outbase / "reports"
    _ensure_dir(rep)

    topn = int(os.environ.get("AD_REPORT_TOPN", "30"))
    thr_hi = float(os.environ.get("AD_EXTREME_HI", "0.90"))
    thr_lo = float(os.environ.get("AD_EXTREME_LO", "0.10"))

    _print(f"[reporte] Carpeta base: {outbase}")
    _print(f"[reporte] Leyendo: {proc}")

    metrics_path = proc / "metrics.json"
    genes_path = proc / "top_genes_logreg.csv"
    cellp_path = proc / "cell_probabilities.csv"
    donor_path = proc / "donor_posterior_bayes.csv"
    adata_path = proc / "adata_pp.h5ad"

    metrics = _safe_read_json(metrics_path)
    df_genes = pd.read_csv(genes_path) if genes_path.exists() else pd.DataFrame()
    df_cell = pd.read_csv(cellp_path) if cellp_path.exists() else pd.DataFrame()
    df_donor = pd.read_csv(donor_path) if donor_path.exists() else pd.DataFrame()

    # ---- Métricas (resumen)
    met_summary = []
    if metrics:
        for k, v in metrics.items():
            met_summary.append({"métrica": k, "valor": v})
    df_metrics = pd.DataFrame(met_summary)

    # ---- Donantes top/bottom
    df_donor_view = df_donor.copy()
    if not df_donor_view.empty:
        # detectar columna posterior
        post_col = None
        for cand in ["posterior_ad", "posterior", "p_ad_posterior", "P_AD_posterior"]:
            if cand in df_donor_view.columns:
                post_col = cand
                break
        if post_col is None:
            # si no, tomar primera numérica
            num_cols = [c for c in df_donor_view.columns if pd.api.types.is_numeric_dtype(df_donor_view[c])]
            post_col = num_cols[0] if num_cols else None

        donor_col = None
        for cand in ["donor", "ROSMAP_IndividualID", "donor_id", "subject", "Subject", "individual"]:
            if cand in df_donor_view.columns:
                donor_col = cand
                break

        if post_col:
            df_donor_top = df_donor_view.sort_values(post_col, ascending=False).head(topn)
            df_donor_bot = df_donor_view.sort_values(post_col, ascending=True).head(topn)
        else:
            df_donor_top = pd.DataFrame()
            df_donor_bot = pd.DataFrame()
    else:
        df_donor_top = pd.DataFrame()
        df_donor_bot = pd.DataFrame()
        post_col, donor_col = None, None

    # ---- Top genes AD vs Control (según peso)
    df_genes_view = df_genes.copy()
    pos_genes = neg_genes = pd.DataFrame()
    if not df_genes_view.empty:
        # detectar columnas de gene/weight
        gene_col = None
        for cand in ["gene", "token", "feature", "word"]:
            if cand in df_genes_view.columns:
                gene_col = cand
                break
        if gene_col is None:
            # fallback: primera columna string
            for c in df_genes_view.columns:
                if df_genes_view[c].dtype == object:
                    gene_col = c
                    break

        weight_col = None
        for cand in ["weight", "coef", "coefficient", "logreg_weight"]:
            if cand in df_genes_view.columns:
                weight_col = cand
                break
        if weight_col is None:
            # primera numérica
            num_cols = [c for c in df_genes_view.columns if pd.api.types.is_numeric_dtype(df_genes_view[c])]
            weight_col = num_cols[0] if num_cols else None

        if gene_col and weight_col:
            df_genes_view = df_genes_view[[gene_col, weight_col]].rename(columns={gene_col: "gen", weight_col: "peso"})
            df_genes_view = df_genes_view.sort_values("peso", ascending=False)
            pos_genes = df_genes_view.head(topn)
            neg_genes = df_genes_view.sort_values("peso", ascending=True).head(topn)

            # plot barras
            pos_plot = rep / "top_genes_ad_like.png"
            neg_plot = rep / "top_genes_control_like.png"
            _save_plot_bar(
                pos_genes.set_index("gen")["peso"],
                f"Top {min(topn,len(pos_genes))} genes asociados a AD-like (peso +)",
                "Gen",
                "Peso (LogReg)",
                pos_plot,
                top_k=min(20, topn),
            )
            _save_plot_bar(
                neg_genes.set_index("gen")["peso"].abs(),
                f"Top {min(topn,len(neg_genes))} genes asociados a Control-like (|peso|)",
                "Gen",
                "|Peso| (LogReg)",
                neg_plot,
                top_k=min(20, topn),
            )
        else:
            pos_plot = neg_plot = None
    else:
        pos_plot = neg_plot = None

    # ---- Análisis de probabilidades por célula
    p_logreg, p_mnb, y_col, ct_col, donor_col_cell = _infer_columns_cell_probs(df_cell)
    df_cell_view = df_cell.copy()

    extreme_summary = pd.DataFrame()
    celltype_extreme_hi = pd.DataFrame()
    celltype_extreme_lo = pd.DataFrame()

    plots = []

    if not df_cell_view.empty and (p_logreg or p_mnb):
        # Elegir prob principal
        pcol = p_logreg or p_mnb
        # Etiqueta binaria si existe
        if y_col is not None:
            df_cell_view["_y_std_"] = _standardize_label_series(df_cell_view[y_col])
        else:
            df_cell_view["_y_std_"] = np.nan

        # Hist global
        out_hist = rep / f"hist_{pcol}.png"
        _save_plot_hist(df_cell_view[pcol].dropna().values, f"Distribución global de {pcol}", pcol, out_hist)
        plots.append(out_hist.name)

        # Extremas
        hi = df_cell_view[df_cell_view[pcol] >= thr_hi].copy()
        lo = df_cell_view[df_cell_view[pcol] <= thr_lo].copy()

        # Guardar CSVs
        hi_csv = rep / "celdas_extremas_ad_like.csv"
        lo_csv = rep / "celdas_extremas_control_like.csv"
        hi.head(200000).to_csv(hi_csv, index=False, encoding="utf-8")
        lo.head(200000).to_csv(lo_csv, index=False, encoding="utf-8")

        # Conteo por celltype en extremas
        if ct_col is not None and ct_col in df_cell_view.columns:
            celltype_extreme_hi = hi[ct_col].astype(str).value_counts().reset_index()
            celltype_extreme_hi.columns = ["celltype", "n_celdas_extremas_ad"]
            celltype_extreme_lo = lo[ct_col].astype(str).value_counts().reset_index()
            celltype_extreme_lo.columns = ["celltype", "n_celdas_extremas_control"]

            # plots barras
            out_hi = rep / "extremas_ad_like_por_celltype.png"
            out_lo = rep / "extremas_control_like_por_celltype.png"
            _save_plot_bar(
                celltype_extreme_hi.set_index("celltype")["n_celdas_extremas_ad"],
                f"Células extremas AD-like (p≥{thr_hi}) por tipo celular",
                "Tipo celular",
                "N células",
                out_hi,
                top_k=20,
            )
            _save_plot_bar(
                celltype_extreme_lo.set_index("celltype")["n_celdas_extremas_control"],
                f"Células extremas Control-like (p≤{thr_lo}) por tipo celular",
                "Tipo celular",
                "N células",
                out_lo,
                top_k=20,
            )
            plots.extend([out_hi.name, out_lo.name])

        # Distribuciones por celltype (top 6)
        if ct_col is not None and ct_col in df_cell_view.columns:
            top_ct = df_cell_view[ct_col].astype(str).value_counts().head(6).index.tolist()
            for ct in top_ct:
                vals = df_cell_view.loc[df_cell_view[ct_col].astype(str) == ct, pcol].dropna().values
                outp = rep / f"hist_{pcol}_celltype_{ct}.png"
                _save_plot_hist(vals, f"{pcol} — distribución en {ct}", pcol, outp)
                plots.append(outp.name)

        # Resumen numérico
        extreme_summary = pd.DataFrame(
            [
                {"métrica": "N total células", "valor": int(len(df_cell_view))},
                {"métrica": f"N extremas AD-like (p≥{thr_hi})", "valor": int(len(hi))},
                {"métrica": f"N extremas Control-like (p≤{thr_lo})", "valor": int(len(lo))},
                {"métrica": f"Media {pcol}", "valor": float(df_cell_view[pcol].mean())},
                {"métrica": f"Mediana {pcol}", "valor": float(df_cell_view[pcol].median())},
            ]
        )
    else:
        pcol = None

    # ---- (Opcional) DE por celltype desde adata_pp.h5ad
    # Intentamos inferir label/celltype para DE:
    # - Preferimos usar los nombres que vimos en tun3: Pathology y RNA.Class,
    #   pero si no existen, lo reportamos.
    de_info = {"ok": False, "msg": "No ejecutado."}
    label_for_de = "Pathology"
    celltype_for_de = "RNA.Class"

    # Ejecuta solo si archivo existe (para no forzar)
    if adata_path.exists():
        _print("[DE] Intentando diferencial de expresión (opcional)...")
        de_info = _try_scanpy_de(adata_path, rep, label_for_de, celltype_for_de, topn=50)
        _print(f"[DE] {de_info.get('msg','')}")

    # ---- Exportar resúmenes CSV
    if not df_metrics.empty:
        df_metrics.to_csv(rep / "resumen_metricas.csv", index=False, encoding="utf-8")
    if not df_donor_top.empty:
        df_donor_top.to_csv(rep / "top_donantes_ad.csv", index=False, encoding="utf-8")
    if not df_donor_bot.empty:
        df_donor_bot.to_csv(rep / "top_donantes_control.csv", index=False, encoding="utf-8")
    if not extreme_summary.empty:
        extreme_summary.to_csv(rep / "resumen_extremos.csv", index=False, encoding="utf-8")
    if not celltype_extreme_hi.empty:
        celltype_extreme_hi.to_csv(rep / "extremas_ad_like_por_celltype.csv", index=False, encoding="utf-8")
    if not celltype_extreme_lo.empty:
        celltype_extreme_lo.to_csv(rep / "extremas_control_like_por_celltype.csv", index=False, encoding="utf-8")

    # ---- HTML Report
    now = dt.datetime.now().strftime("%Y-%m-%d %H:%M:%S")
    css = """
    <style>
      body { font-family: Arial, sans-serif; margin: 24px; }
      h1 { margin-bottom: 0; }
      .muted { color: #555; margin-top: 4px; }
      .card { border: 1px solid #ddd; border-radius: 12px; padding: 14px; margin: 14px 0; }
      .table { border-collapse: collapse; width: 100%; }
      .table th, .table td { border-bottom: 1px solid #eee; padding: 8px; text-align: left; font-size: 14px; }
      .grid { display: grid; grid-template-columns: 1fr 1fr; gap: 14px; }
      img { max-width: 100%; border: 1px solid #eee; border-radius: 10px; padding: 6px; background: #fff; }
      code { background: #f6f6f6; padding: 2px 6px; border-radius: 6px; }
    </style>
    """

    parts = []
    parts.append(f"<html><head><meta charset='utf-8'>{css}</head><body>")
    parts.append(f"<h1>Reporte Alzheimer (tun3)</h1>")
    parts.append(f"<div class='muted'>Generado: {now} · Base: <code>{outbase}</code></div>")

    # Estado general
    parts.append("<div class='card'>")
    parts.append("<h2>Resumen</h2>")
    parts.append("<ul>")
    parts.append(f"<li>Carpeta procesada: <code>{proc}</code></li>")
    parts.append(f"<li>Probabilidad principal usada: <code>{pcol if pcol else 'N/A'}</code></li>")
    parts.append(f"<li>Umbrales extremos: AD-like ≥ <code>{thr_hi}</code> · Control-like ≤ <code>{thr_lo}</code></li>")
    parts.append("</ul>")
    parts.append("</div>")

    # Métricas
    parts.append("<div class='card'>")
    parts.append("<h2>Métricas</h2>")
    parts.append(_df_to_html_table(df_metrics, "metrics.json", max_rows=200))
    parts.append("</div>")

    # Donantes
    parts.append("<div class='card'>")
    parts.append("<h2>Donantes (Bayes)</h2>")
    parts.append(_df_to_html_table(df_donor_top, f"Top {topn} donantes con mayor posterior AD", max_rows=topn))
    parts.append(_df_to_html_table(df_donor_bot, f"Top {topn} donantes con menor posterior AD (más Control)", max_rows=topn))
    parts.append("</div>")

    # Genes
    parts.append("<div class='card'>")
    parts.append("<h2>Genes (LogReg)</h2>")
    parts.append(_df_to_html_table(pos_genes, f"Top {topn} genes AD-like (peso positivo)", max_rows=topn))
    parts.append(_df_to_html_table(neg_genes, f"Top {topn} genes Control-like (peso negativo)", max_rows=topn))
    if pos_plot and neg_plot:
        parts.append("<div class='grid'>")
        parts.append(f"<div><h3>Top genes AD-like</h3><img src='{Path(pos_plot).name}'></div>")
        parts.append(f"<div><h3>Top genes Control-like</h3><img src='{Path(neg_plot).name}'></div>")
        parts.append("</div>")
    parts.append("</div>")

    # Probabilidades por célula
    parts.append("<div class='card'>")
    parts.append("<h2>Probabilidades por célula</h2>")
    parts.append(_df_to_html_table(extreme_summary, "Resumen numérico", max_rows=50))
    if pcol:
        parts.append(f"<h3>Distribución global</h3><img src='hist_{pcol}.png'>")
    if not celltype_extreme_hi.empty or not celltype_extreme_lo.empty:
        parts.append("<div class='grid'>")
        if (rep / "extremas_ad_like_por_celltype.png").exists():
            parts.append("<div><h3>Extremas AD-like por celltype</h3><img src='extremas_ad_like_por_celltype.png'></div>")
        if (rep / "extremas_control_like_por_celltype.png").exists():
            parts.append("<div><h3>Extremas Control-like por celltype</h3><img src='extremas_control_like_por_celltype.png'></div>")
        parts.append("</div>")

    # Hist por celltype (top 6)
    if pcol and ct_col:
        parts.append("<h3>Distribuciones por tipo celular (top 6)</h3>")
        imgs = [x for x in plots if x.startswith(f"hist_{pcol}_celltype_")]
        if imgs:
            parts.append("<div class='grid'>")
            for img in imgs:
                parts.append(f"<div><img src='{img}'></div>")
            parts.append("</div>")
    parts.append("</div>")

    # DE
    parts.append("<div class='card'>")
    parts.append("<h2>Diferencial de expresión (opcional)</h2>")
    parts.append(f"<p><b>Estado:</b> {'OK' if de_info.get('ok') else 'No ejecutado / omitido'} — {de_info.get('msg','')}</p>")
    if de_info.get("ok") and de_info.get("files"):
        df_de = pd.DataFrame(de_info["files"])
        parts.append(_df_to_html_table(df_de, "CSVs generados por celltype", max_rows=200))
        parts.append("<p>Carpeta: <code>reports/de/</code></p>")
    parts.append("</div>")

    # Qué hacer después
    parts.append("<div class='card'>")
    parts.append("<h2>Siguientes pasos recomendados</h2>")
    parts.append("<ol>")
    parts.append("<li>Revisar <code>top_genes_logreg.csv</code> y cruzar genes AD-like por <b>celltype</b>.</li>")
    parts.append("<li>Mirar <code>donor_posterior_bayes.csv</code> y comparar donantes extremos (composición celular y genes).</li>")
    parts.append("<li>Si DE se ejecutó: revisar <code>reports/de/de_*.csv</code> y hacer enriquecimiento de rutas (GO/Reactome/MSigDB).</li>")
    parts.append("<li>Pasar a <b>pseudobulk por donante+celltype</b> para resultados más robustos (menor ruido).</li>")
    parts.append("</ol>")
    parts.append("</div>")

    parts.append("</body></html>")

    report_html = rep / "reporte_ad.html"
    report_html.write_text("\n".join(parts), encoding="utf-8")
    _print(f"\n✅ Reporte generado:\n   {report_html}\n")
    _print(f"📁 Carpeta de reportes:\n   {rep}\n")


if __name__ == "__main__":
    main()
