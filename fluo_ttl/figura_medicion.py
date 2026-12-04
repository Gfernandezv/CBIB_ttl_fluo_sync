#!/usr/bin/env python
"""Figura de la diapositiva de medicion: los ROI que aumentan (D > 0) en pseudocolor y su aspecto por temperatura.

Izquierda : imagen media con los ROI de D > 0 coloreados por D (naranja = aumenta; escala PuOr_r como en los
            mapas del notebook 06). Los ROI con D <= 0 quedan como contorno gris tenue.
Centro    : recortes de los N ROI con mayor D, una fila por ROI y una columna por temperatura, en viridis
            (cada fila con una escala comun a todas sus columnas, como en el notebook 06).
Derecha   : para cada una de esas filas, el cambio de intensidad con la temperatura: ΔF/F₀ corregido por la deriva
            comun (%) en funcion de T, con la mediana de todos los ROI en gris como referencia.

Usa lo que ya dejo `fluo-ttl run` (registros.csv, por_roi.csv, tabla_genotipos.csv) y los archivos de Fiji del registro.
Ejecutalo desde la carpeta del repo, con el entorno donde corre el notebook 06:

    python fluo_ttl/figura_medicion.py --genotipo 1265 --registro 26 \\
        --datos "/Volumes/TOSHIBA EXT/Germán Fernandez/TRPM3/Fluo4" --res resultados_mac

Salida: PNG de 1664 x 450 px (x escala) = el panel inferior completo de la diapositiva: a la izquierda el recuadro
oscuro (560 px) con el mapa, a la derecha la grilla de recortes.
Cuidado al interpretar: elegir los ROI con D > 0 selecciona los que subieron, por azar o por deriva; el control es
aplicar el mismo criterio al Wt (ver los graficos --solo-positivos).
"""
import argparse
import os
import sys
import warnings
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.collections import PatchCollection
from matplotlib.patches import Circle, Polygon

warnings.filterwarnings("ignore")
from fluo_ttl import config, images, normalize  # noqa: E402


def medias_por_T(st, rg, temps, ancho_bin):
    """Media de los frames a cada temperatura (imagen completa); None si hay menos de 3 frames."""
    out = []
    for T in temps:
        m = rg.keep & (np.abs(rg.T - T) <= ancho_bin / 2)
        out.append(st[m].mean(0) if m.sum() >= 3 else None)
    return out


def recorte(media, r, caja):
    """Recorte centrado en el ROI; fuera del campo queda NaN (asi el ROI siempre queda al centro)."""
    if media is None:
        return None, (0, 0)
    h = caja // 2
    cx, cy = int(round(r["x"])), int(round(r["y"]))
    pad = np.pad(media.astype(float), h, constant_values=np.nan)
    return pad[cy:cy + 2 * h, cx:cx + 2 * h], (cx - h, cy - h)


def parche(r, radio=5):
    return Polygon(r["poligono"], closed=True) if r["poligono"] is not None else Circle((r["x"], r["y"]), radio)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--genotipo", required=True)
    ap.add_argument("--registro", type=int, required=True)
    ap.add_argument("--datos", required=True, help="carpeta raiz de los datos (la de fluo-ttl run)")
    ap.add_argument("--res", default="resultados_mac", help="carpeta de salida de fluo-ttl run")
    ap.add_argument("--n-top", type=int, default=4, help="numero de ROI (filas) en la grilla de recortes")
    ap.add_argument("--temps", type=float, nargs="+", default=[22, 25, 28, 31, 34, 37, 40])
    ap.add_argument("--excluir", type=int, nargs="*", default=[], help="numeros de ROI (los de la figura, desde 1) que no se muestran; la escala de las curvas se ajusta a los restantes")
    ap.add_argument("--margen-borde", type=int, default=20,
                    help="px: los ROI a esta distancia del borde del campo no entran en la grilla (artefactos de borde)")
    ap.add_argument("--caja", type=int, default=40, help="lado del recorte en pixeles de imagen")
    ap.add_argument("--vmax", type=float, default=5.0, help="D maxima de la escala de color (%%)")
    ap.add_argument("--salida", default=None)
    ap.add_argument("--escala", type=float, default=2.0, help="pixeles de salida por pixel de diapositiva")
    a = ap.parse_args()

    cfg = config.cargar()
    reg = pd.read_csv(f"{a.res}/registros.csv", dtype={"genotipo": str})
    por = pd.read_csv(f"{a.res}/por_roi.csv", dtype={"genotipo": str})
    sel = reg[(reg.genotipo == a.genotipo) & (reg.registro == a.registro) & reg.incluido]
    if sel.empty:
        sys.exit(f"No hay un registro incluido {a.genotipo} reg {a.registro} en {a.res}/registros.csv")
    f = sel.iloc[0]
    arch = images.archivos_registro(f, a.datos)
    rois = images.leer_rois(arch)
    if rois is None or not arch["stack"]:
        sys.exit(f"Faltan RoiSet/tabla o el stack clean_quant en {f['carpeta']}: {arch}")
    d = por[(por.genotipo == a.genotipo) & (por.registro == a.registro)].sort_values("roi").D.values
    if len(d) != len(rois):
        sys.exit(f"{len(rois)} ROI en el RoiSet y {len(d)} en por_roi.csv: no se pueden emparejar")
    pos = np.where(np.nan_to_num(d, nan=-1) > 0)[0]
    print(f"{len(pos)} de {len(rois)} ROI con D > 0")
    H0, W0 = images._imagen_fondo(arch).shape
    dentro = np.array([a.margen_borde <= r["y"] <= H0 - a.margen_borde and a.margen_borde <= r["x"] <= W0 - a.margen_borde
                       for r in rois])
    dd = np.where(dentro, np.nan_to_num(d, nan=-1e9), -1e9)
    for k in a.excluir:
        if 1 <= k <= len(dd):
            dd[k - 1] = -1e9
    top = [int(i) for i in np.argsort(-dd)[: a.n_top]]  # indices 0-based
    print("ROI mostrados (1..N, lejos del borde):", [i + 1 for i in top])

    img = images._imagen_fondo(arch)
    st = images.leer_stack(arch["stack"])
    rg = normalize.Registro(f, a.datos, cfg)
    st = st[: rg.n]
    H, W = img.shape

    # --- figura: 1664 x 450 px de diapositiva
    s = a.escala
    fig = plt.figure(figsize=(1664 * s / 100, 450 * s / 100), dpi=100, facecolor="#F6F5F0")
    nt = len(a.temps)
    px = lambda v: v / 1664
    # recuadro oscuro izquierdo (mismo tamano y borde verde que el recuadro de las diapositivas 2 y 3)
    fig.patches.append(matplotlib.patches.Rectangle((0, 0), px(560), 1, transform=fig.transFigure, facecolor="#16222B", edgecolor="none", zorder=-5))
    fig.patches.append(matplotlib.patches.Rectangle((0, 0), px(560), 10 / 450, transform=fig.transFigure, facecolor="#35B779", edgecolor="none", zorder=-4))
    alto_map = 0.80
    ancho_map_px = 450 * alto_map * W / H
    x_map = 560 / 2 - (ancho_map_px + 110) / 2 + 10
    x_cb = x_map + ancho_map_px + 28
    x_grid = 620
    celda = 450 * 0.80 / a.n_top

    ax = fig.add_axes([px(x_map), 0.12, px(ancho_map_px), alto_map], facecolor="black")
    ax.imshow(images._norm(img), cmap="gray", interpolation="nearest")
    cmap_full = plt.get_cmap("PuOr_r")
    cmap_pos = matplotlib.colors.ListedColormap(cmap_full(np.linspace(0.5, 1, 128)))
    norm = matplotlib.colors.Normalize(0, a.vmax)
    neg = [parche(rois[i]) for i in range(len(rois)) if i not in set(pos.tolist())]
    ax.add_collection(PatchCollection(neg, facecolor="none", edgecolor="#9AA39C", linewidth=0.4))
    pc = PatchCollection([parche(rois[i]) for i in pos], cmap=cmap_pos, norm=norm, alpha=0.8,
                         edgecolor="k", linewidth=0.3)
    pc.set_array(np.clip(d[pos], 0, a.vmax))
    ax.add_collection(pc)
    for k, i in enumerate(top, 1):
        r = rois[i]
        ax.text(r["x"], r["y"], str(i + 1), color="white", fontsize=8 * s / 2, ha="center", va="center", fontweight="bold")
    ax.set_xlim(-0.5, W - 0.5); ax.set_ylim(H - 0.5, -0.5); ax.set_xticks([]); ax.set_yticks([])
    for sp in ax.spines.values():
        sp.set_visible(False)
    fig.text(px(x_map), 0.12 + alto_map + 0.03, "ROI con D > 0 (n = %d de %d)" % (len(pos), len(rois)),
             fontsize=9 * s / 2, color="#F6F5F0", va="bottom")

    cax = fig.add_axes([px(x_cb), 0.12, px(16), alto_map])
    cb = fig.colorbar(pc, cax=cax)
    cb.set_label("D = ΔF/F₀ corregido a T alta (%)", fontsize=8 * s / 2, color="#F6F5F0")
    cb.ax.tick_params(labelsize=8 * s / 2, colors="#F6F5F0")
    cb.outline.set_edgecolor("#F6F5F0")

    # grilla de recortes por temperatura (viridis, escala propia por fila)
    y_top = 0.92
    alto_cel = celda / 450
    medias = medias_por_T(st, rg, a.temps, 1.0)
    met = normalize.metricas(rg)
    if met is None:
        sys.exit("Este registro no tiene suficientes frames basales para corregir la deriva.")
    _, _, M, cnt, bins = met
    centros = 0.5 * (bins[:-1] + bins[1:])
    ok_bin = cnt >= cfg["graficos"]["min_frames_bin"]
    ref = np.nanmedian(M[:, :], axis=0)
    sel_M = M[top][:, ok_bin]
    ymin = float(min(np.nanmin(sel_M), np.nanmin(ref[ok_bin]), 0)) - 0.5
    ymax = float(np.nanmax(sel_M)) + 0.5
    x_sp = x_grid + len(a.temps) * celda + 40
    ancho_sp = 1664 - 30 - x_sp
    for row, i in enumerate(top):
        res = [recorte(m, rois[i], a.caja) for m in medias]
        crops = [c for c, _ in res]
        org = res[0][1]
        poly = (np.asarray(rois[i]["poligono"], float) if rois[i]["poligono"] is not None else None)
        val = [c[np.isfinite(c)] for c in crops if c is not None]
        lo, hi = (np.percentile(np.concatenate(val), [1, 99.5]) if val else (0, 1))
        for col, (T, c) in enumerate(zip(a.temps, crops)):
            axc = fig.add_axes([px(x_grid + col * celda), y_top - (row + 1) * alto_cel, px(celda) * 0.96, alto_cel * 0.96])
            axc.set_xticks([]); axc.set_yticks([])
            for sp in axc.spines.values():
                sp.set_visible(False)
            if c is None:
                axc.set_facecolor("#D8DCD8")
                axc.text(0.5, 0.5, "sin\nframes", ha="center", va="center", fontsize=6 * s / 2, transform=axc.transAxes)
            else:
                cm = plt.get_cmap("viridis").copy(); cm.set_bad("#D8DCD8")
                axc.imshow(np.ma.masked_invalid(c), cmap=cm, vmin=lo, vmax=hi, interpolation="nearest")
                if poly is not None:
                    axc.plot(poly[:, 0] - org[0], poly[:, 1] - org[1], color="white", lw=0.7, alpha=0.9)
                    axc.plot([poly[-1, 0] - org[0], poly[0, 0] - org[0]], [poly[-1, 1] - org[1], poly[0, 1] - org[1]], color="white", lw=0.7, alpha=0.9)
                axc.set_xlim(-0.5, c.shape[1] - 0.5); axc.set_ylim(c.shape[0] - 0.5, -0.5)
            if row == 0:
                axc.set_title(f"{T:g} °C", fontsize=9 * s / 2, color="#16222B", pad=3)
            if col == 0:
                axc.set_ylabel(f"ROI {i + 1}", fontsize=9 * s / 2, color="#16222B", rotation=0, ha="right", va="center", labelpad=6)
        axs_ = fig.add_axes([px(x_sp), y_top - (row + 1) * alto_cel + alto_cel * 0.04, px(ancho_sp), alto_cel * 0.88], facecolor="white")
        axs_.plot(centros[ok_bin], ref[ok_bin], color="#9AA39C", lw=1.2, label="mediana de todos los ROI")
        axs_.plot(centros[ok_bin], M[i][ok_bin], color="#C2410C", lw=2.0, label=f"ROI {i + 1}")
        axs_.axhline(0, color="#16222B", lw=0.6, ls=":")
        axs_.axvline(cfg["normalizacion"]["T_alta"], color="#16222B", lw=0.6, ls="--")
        axs_.set_ylim(ymin, ymax); axs_.set_xlim(a.temps[0] - 1, a.temps[-1] + 1)
        axs_.tick_params(labelsize=7 * s / 2, colors="#16222B", length=2)
        for sp in ("top", "right"):
            axs_.spines[sp].set_visible(False)
        if row < len(top) - 1:
            axs_.set_xticklabels([])
        if row == 0:
            axs_.set_title("ΔF/F₀ corregido (%) vs temperatura · naranjo = ROI · gris = mediana de todos", fontsize=8 * s / 2, color="#16222B", pad=3, loc="left")
        if row == len(top) - 1:
            axs_.set_xlabel("T (°C)", fontsize=8 * s / 2, color="#16222B", labelpad=1)
    fig.text(px(x_grid), 0.03, "Media de los frames a cada temperatura · contorno blanco = ROI · misma escala en toda la fila (viridis) · linea punteada = 36 °C (D)",
             fontsize=9 * s / 2, color="#4A5560")
    salida = Path(a.salida) if a.salida else Path.cwd() / f"medicion_{a.genotipo}_{a.registro}.png"
    fig.savefig(salida, dpi=100, facecolor=fig.get_facecolor())
    print("listo:", salida)


if __name__ == "__main__":
    main()
