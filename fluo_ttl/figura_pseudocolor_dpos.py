#!/usr/bin/env python
"""Pseudocolor agrupado de un genotipo para la presentacion: el mapa muestra TODOS los ROI y la curva de arriba
(banda gris = IQR, linea negra = mediana) se calcula SOLO con los ROI con D > 0. Opcionalmente, en azul, la mediana
de un control (p. ej. Wt) con el mismo criterio.

Uso (desde la carpeta del repo, con el entorno fluo_ttl):
    python figura_pseudocolor_dpos.py --genotipo 1227 --datos "/Volumes/TOSHIBA EXT/Germán Fernandez/TRPM3/Fluo4" --control Wt
    python figura_pseudocolor_dpos.py --genotipo 1227 1236 1243 --datos ... --control Wt --salida ~/Desktop/diapo8
Por defecto usa todos los registros incluidos del genotipo (o --registros 20 26 29) y guarda
pseudocolor_<genotipo>_curvaDpos.png en la carpeta desde donde ejecutas.
"""
import argparse
import os
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from fluo_ttl import config as cfgmod, registry, normalize, plots


def cargar(reg, datos, cfg, genotipo, registros=None):
    sel = reg[(reg.genotipo == genotipo) & reg.incluido]
    if registros:
        sel = sel[sel.registro.astype(str).isin([str(x) for x in registros])]
    Ms, Ds, cnts, bins = [], [], [], None
    for _, f in sel.iterrows():
        m = normalize.metricas(normalize.Registro(f, datos, cfg))
        if m is None:
            continue
        info, roi, M, cnt, bins = m
        Ms.append(M); Ds.append(roi.D.values); cnts.append(cnt)
    if not Ms:
        sys.exit(f"No hay registros utilizables para {genotipo}.")
    return np.vstack(Ms), np.concatenate(Ds), np.sum(cnts, axis=0), bins, len(Ms)


def figura(geno, M, D, cnt, bins, nreg, cfg, ruta, control=None):
    g = cfg["graficos"]; vmax = g["escala_color_pct"]; centros = 0.5 * (bins[:-1] + bins[1:])
    ok = cnt >= g["min_frames_bin"]
    pos = np.nan_to_num(D, nan=-1) > 0
    Mm = M.copy(); Mm[:, ~ok] = np.nan
    orden = np.argsort(-np.nan_to_num(np.nanmean(Mm[:, centros >= 30], axis=1), nan=-99))
    fig = plt.figure(figsize=(9.5, 8.5))
    gs = fig.add_gridspec(3, 2, height_ratios=[1.1, 3.6, 0.7], width_ratios=[40, 1.2], hspace=0.12, wspace=0.03)
    a0 = fig.add_subplot(gs[0, 0]); a1 = fig.add_subplot(gs[1, 0], sharex=a0); a2 = fig.add_subplot(gs[2, 0], sharex=a0)
    q1, med, q3 = np.nanpercentile(Mm[pos], [25, 50, 75], axis=0)
    a0.fill_between(centros, q1, q3, color="0.8", step="mid", label="IQR (solo D > 0)")
    a0.plot(centros, med, "k-o", ms=3, label=f"mediana, solo D > 0 (n={pos.sum()})")
    if control is not None:
        nom, Mc = control; Mc = Mc.copy(); Mc[:, ~ok] = np.nan
        a0.plot(centros, np.nanmedian(Mc, 0), c="C0", ls="--", lw=1.5, label=f"control {nom}, mismo criterio (n={Mc.shape[0]})")
    a0.axhline(0, c="gray", ls="--", lw=.8)
    a0.set_ylabel("ΔF/F₀ corr. %\n(solo D > 0)")
    a0.legend(fontsize=7, loc="upper left", ncol=3, frameon=False)
    a0.set_title(f"{geno} ({nreg} registros): mapa = todos los ROI (n={M.shape[0]}) · curva = solo ROI con D > 0 ({pos.sum()}, {100 * pos.mean():.0f} %)", fontsize=10)
    plt.setp(a0.get_xticklabels(), visible=False)
    c = plt.get_cmap("PuOr_r").copy(); c.set_bad("0.85")
    im = a1.imshow(Mm[orden], aspect="auto", cmap=c, vmin=-vmax, vmax=vmax, interpolation="nearest", extent=[bins[0], bins[-1], M.shape[0], 0])
    a1.set_ylabel("ROIs ordenados por ΔF/F₀ medio a T ≥ 30 °C\n(mayor aumento arriba)"); plt.setp(a1.get_xticklabels(), visible=False)
    a2.bar(centros, cnt, width=1.0, color=np.where(~ok, "C3", "0.4")); a2.set_yscale("log"); a2.set_ylim(0.8, None)
    a2.set_ylabel("frames\npor bin"); a2.set_xlabel("Temperatura (°C)")
    for a in (a0, a1, a2):
        a.axvline(g["linea_C"], c="k", ls="--", lw=1.2)
    a1.set_xlim(bins[0], bins[-1])
    plt.colorbar(im, cax=fig.add_subplot(gs[1, 1]), label="ΔF/F₀ corr. (%)   [naranja = gana · violeta = pierde]")
    fig.savefig(ruta, dpi=130, bbox_inches="tight"); plt.close(fig)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--genotipo", nargs="+", required=True)
    ap.add_argument("--datos", required=True)
    ap.add_argument("--registros", nargs="+", default=None, help="solo con un genotipo")
    ap.add_argument("--control", default=None, help="genotipo de control (p. ej. Wt) al que se aplica el mismo criterio D > 0")
    ap.add_argument("--config", default=None)
    ap.add_argument("--salida", default=".")
    a = ap.parse_args()
    cfg = cfgmod.cargar(a.config); reg = registry.escanear(a.datos, cfg)
    control = None
    if a.control:
        Mc, Dc, *_ = cargar(reg, a.datos, cfg, a.control)
        control = (a.control, Mc[np.nan_to_num(Dc, nan=-1) > 0])
    os.makedirs(a.salida, exist_ok=True)
    for geno in a.genotipo:
        M, D, cnt, bins, nreg = cargar(reg, a.datos, cfg, geno, a.registros)
        ruta = Path(a.salida) / f"pseudocolor_{geno}_curvaDpos.png"
        figura(geno, M, D, cnt, bins, nreg, cfg, str(ruta), control if geno != a.control else None)
        print(f"{geno}: {M.shape[0]} ROI, {int((np.nan_to_num(D, nan=-1) > 0).sum())} con D > 0 -> {ruta}")


if __name__ == "__main__":
    main()
