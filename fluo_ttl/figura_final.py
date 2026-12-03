"""Figura final: rampa de temperatura, campos pseudocolor (basal / calor) y curvas dF/F0 por genotipo.

Una columna con una fila por genotipo. Las curvas muestran los ROI con linea base estable y
subida dependiente de la temperatura (selección circular por construcción: ilustra que los
mutantes responden, no cuantifica ni compara amplitudes). nt se muestra sin criterio de respuesta.
El eje X es el avance normalizado del calentamiento (0 = inicio, 1 = primer frame a 40 °C o al maximo del registro).

Requiere: resultados de `fluo-ttl run` (registros.csv), el config del experimento y la imagen de campos
`figuras/campos_representativos_norm_v13.png` (los recortes de los campos salen de ahí; sus coordenadas
están fijas en RB y CB).

Uso (desde la raiz del repo, con `pip install -e ".[imagenes]"`):
    python -m fluo_ttl.figura_final DATOS RESULTADOS -c mi_experimento.yaml \\
        --campos figuras/campos_representativos_norm_v13.png \\
        --excluir 1257/Nov252026_4 1257/Nov132026_8 -o figura_final.png

Salidas: PNG, SVG (texto editable en Inkscape) y PDF con el mismo nombre base.
"""
import argparse, os
import numpy as np, pandas as pd, matplotlib
matplotlib.use("Agg")
matplotlib.rcParams["svg.fonttype"] = "none"   # texto editable en el SVG
matplotlib.rcParams["pdf.fonttype"] = 3
import matplotlib.pyplot as plt
import matplotlib.gridspec as gs_
from PIL import Image
from fluo_ttl import config as cm, normalize

# Recortes (filas = genotipos en el orden de GEN, columnas = 20 °C y 40 °C) dentro de campos_representativos_norm_v13.png
RB = [(95, 462), (498, 865), (901, 1268), (1304, 1671), (1707, 2074), (2110, 2477), (2512, 2880), (2915, 3283)]
CB = [(59, 427), (433, 800), (806, 1173)]
GENOTIPOS = ["nt", "Wt", "1227", "1236", "1243", "1250", "1257", "1265"]
NOMBRES = {"nt": "Non-transfected", "Wt": "Wild type"}
RAMPA_TAU = 0.2032   # constante de la rampa esquematica: T = 22.5 (x<0); 22.5 + 17.5·(1 − exp(−x/tau)) (x≥0)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("datos"); ap.add_argument("resultados")
    ap.add_argument("-c", "--config", default="mi_experimento.yaml")
    ap.add_argument("--campos", required=True, help="PNG de campos representativos (v13)")
    ap.add_argument("-o", "--out", default="figura_final.png")
    ap.add_argument("--genotipos", default=",".join(GENOTIPOS))
    ap.add_argument("--deriva", type=float, default=1.0, help="|deriva lineal| maxima de la linea base (%%)")
    ap.add_argument("--sd", type=float, default=0.8, help="SD residual maxima de la linea base (%%)")
    ap.add_argument("--umbral", type=float, default=0.93, help="subida minima (P95 de Wt)")
    ap.add_argument("--suavizado", type=int, default=10, help="media movil en frames (10 = 5 s)")
    ap.add_argument("--excluir", nargs="*", default=[], help="carpetas a excluir (p. ej. 1257/Nov252026_4)")
    ap.add_argument("--nt-registro", default="nt/Nov242026_3", help="unico registro nt mostrado")
    ap.add_argument("--nt-mostrar", type=int, default=72, help="ROI nt dibujados (muestra aleatoria, semilla 7)")
    ap.add_argument("--relajado", default="1243:3.0,1.0,0.4",
                    help="genotipo:deriva,sd,umbral con regla relajada (vacio = ninguno)")
    a = ap.parse_args()

    GEN = a.genotipos.split(","); DR, SD, K, W = a.deriva, a.sd, a.umbral, a.suavizado
    OV = {}
    if a.relajado:
        g_, v_ = a.relajado.split(":"); OV[g_] = tuple(float(x) for x in v_.split(","))
    cfg = cm.cargar(a.config)
    reg = pd.read_csv(os.path.join(a.resultados, "registros.csv"), dtype={"genotipo": str})
    reg = reg[reg.incluido == True]; reg = reg[reg.genotipo.isin(GEN)]; reg = reg[~reg.carpeta.isin(a.excluir)]
    reg = reg[~((reg.genotipo == "nt") & (reg.carpeta != a.nt_registro))]
    m = cfg["subida_previa"]["margen_inicio_C"]; X0 = np.linspace(-0.5, 1, 301)
    A = {g: [] for g in GEN}; tot = {g: 0 for g in GEN}; est = {g: 0 for g in GEN}

    for _, f in reg.iterrows():
        try:
            r = normalize.Registro(f, a.datos, cfg); cor = normalize.corregir(r)
        except Exception:
            continue
        if cor is None:
            continue
        Fc, c, basal = cor; k = r.keep; T = r.T; n = r.n; idx = np.arange(n); g = str(f.genotipo)
        # inicio del calentamiento: primer indice con T > T0 + margen durante 8 frames seguidos
        ini = int(np.argmax(np.convolve((T > r.T0 + m).astype(float), np.ones(8), "valid") >= 8))
        pk = int(np.argmax(T)); Tt = min(float(np.nanmax(T)), 40.0); tend = int(np.argmax(T >= Tt - 0.5))
        k = k & (idx <= pk); kd = k & (idx <= tend); L = float(max(tend - ini, 1))
        prea = np.where(k & (idx < ini))[0]; hot = np.where(k & (T >= 38) & (idx <= pk + 40))[0]
        if len(prea) < 60 or len(hot) < 5:
            continue
        pw = prea[-90:]; t = idx[pw].astype(float); X = np.c_[t - t.mean(), np.ones_like(t)]
        co = np.linalg.lstsq(X, Fc[pw], rcond=None)[0]
        drift = co[0] * (t[-1] - t[0]); sd = (Fc[pw] - X @ co).std(0, ddof=2)
        Fr = Fc - Fc[pw[-30:]].mean(0); d = Fr[hot].mean(0)   # subida respecto de los ultimos 30 frames previos
        DRg, SDg, Kg = OV.get(g, (DR, SD, K))
        estable = (np.abs(drift) <= DRg) & (sd <= SDg)
        tot[g] += Fr.shape[1]; est[g] += int(estable.sum())
        sel = np.where(estable & ((d > Kg) if g != "nt" else True))[0]
        Fm = np.where(kd[:, None], Fr, np.nan)
        if W > 1:
            Fm = np.where(kd[:, None], pd.DataFrame(Fm).rolling(W, center=True, min_periods=1).mean().values, np.nan)
        for j in sel:
            xx = idx - ini; ok = (xx >= -60) & (idx <= tend) & ~np.isnan(Fm[:, j])
            A[g].append(np.interp(X0, xx[ok] / L, Fm[ok, j], left=np.nan, right=np.nan))

    col = {"nt": "k", "Wt": "#7f7f7f", "1227": "#d62728", "1236": "#ff7f0e", "1243": "#2ca02c",
           "1250": "#17becf", "1257": "#1f77b4", "1265": "#9467bd"}
    IMG = np.array(Image.open(a.campos).convert("RGB"))
    fig = plt.figure(figsize=(11.9, 16.4))
    G = gs_.GridSpec(9, 4, figure=fig, width_ratios=[1.05, 1, 1, 3.4], height_ratios=[0.75] + [1] * 8,
                     wspace=0.22, hspace=0.32, left=0.02, right=0.985, top=0.975, bottom=0.075)
    axs = [fig.add_subplot(G[r, 3]) for r in range(9)]; axr = axs[0]; ax = axs[1:]; FA = []
    for r_ in range(8):
        for c_ in range(2):
            a_ = fig.add_subplot(G[r_ + 1, c_ + 1]); FA.append(a_)
            (y0, y1), (x0, x1) = RB[r_], CB[[0, 2][c_]]
            a_.imshow(IMG[y0:y1, x0:x1]); a_.set_xticks([]); a_.set_yticks([])
            for sp in a_.spines.values(): sp.set_visible(False)
    for c_, tt in enumerate(["Baseline\n(20–23 °C)", "Heat\n(40 °C)"]):
        a_ = fig.add_subplot(G[0, c_ + 1]); a_.axis("off")
        a_.text(0.5, 0.22, tt, ha="center", va="center", fontsize=13, linespacing=1.25, fontweight="bold", color="#D55E00")
    for i, g in enumerate(GEN):
        arr = np.array(A[g]); n = len(arr)
        if g == "nt" and n > a.nt_mostrar:
            arr = arr[np.random.default_rng(7).choice(n, a.nt_mostrar, replace=False)]
        if n:
            q1, q3 = np.nanpercentile(arr, [25, 75], axis=0); ax[i].fill_between(X0, q1, q3, color="k", alpha=.12, lw=0)
            for z in arr: ax[i].plot(X0, z, color=col[g], lw=.5, alpha=(.28 if g == "nt" else .5))
            md = np.nanmedian(arr, 0); ax[i].plot(X0, md, color="w", lw=5, zorder=5); ax[i].plot(X0, md, color="k", lw=2.4, zorder=6)
        ax[i].axhline(0, color="k", ls=":", lw=.8); ax[i].axvline(0, color="#D55E00", ls="--", lw=1)
        ax[i].set_ylim(-2, 4); ax[i].set_yticks([-2, 0, 2, 4]); ax[i].set_ylabel("ΔF/F₀ (%)", fontsize=9.5)
        nm = NOMBRES.get(g, f"{g} ANAP")
        lb = fig.add_subplot(G[i + 1, 0]); lb.axis("off")
        lb.text(0.97, 0.5, nm, ha="right", va="center", fontsize=12.5, fontweight="bold", linespacing=1.3)
        print(f"{g}: {n} responding/shown, {est[g]} stable of {tot[g]} total")
    # rampa esquematica (suave, sin saltos): ilustra el calentamiento, no es un registro real
    xr = np.linspace(-0.5, 1.0, 3001)
    Tr = np.where(xr < 0, 22.5, 22.5 + 17.5 * (1 - np.exp(-np.clip(xr, 0, None) / RAMPA_TAU)))
    axr.plot(xr, Tr, color="#D55E00", lw=3); axr.axvline(0, color="#D55E00", ls="--", lw=1)
    axr.set_ylim(20, 42); axr.set_yticks([20, 30, 40]); axr.set_ylabel("T (°C)", fontsize=9.5)
    lb0 = fig.add_subplot(G[0, 0]); lb0.axis("off")
    lb0.text(0.97, 0.5, "Temperature\nramp", ha="right", va="center", fontsize=12.5, fontweight="bold", linespacing=1.3)
    axr.text(0.02, 41, "Heating onset", fontsize=9.5, color="#D55E00", va="top")
    for a_ in axs:
        a_.set_xlim(-0.5, 1.0); a_.spines["top"].set_visible(False); a_.spines["right"].set_visible(False)
    axs[-1].set_xlabel("Normalized heating progress (0 = onset, 1 = first frame at 40 °C)", fontsize=10.5)
    for a_ in axs[:-1]: a_.tick_params(labelbottom=False)
    p0 = FA[-2].get_position(); p2 = FA[-1].get_position()
    cax = fig.add_axes([p0.x0, 0.035, p2.x1 - p0.x0, 0.011])
    sm = matplotlib.cm.ScalarMappable(norm=matplotlib.colors.Normalize(0, 1.5), cmap="inferno")
    cb = fig.colorbar(sm, cax=cax, orientation="horizontal"); cb.set_ticks([0, 0.5, 1.0, 1.5])
    cb.set_label("Fluorescence intensity (normalized)", fontsize=8.8); cax.tick_params(labelsize=8.5)
    for xv, Tv, lab, dy, ha_ in [(-0.25, 22.5, "Baseline", 9, "center"), (1.0, 40.0, "Heat", 9, "right")]:
        axr.plot([xv], [Tv], "o", color="#D55E00", ms=8, mfc="white", mew=2, zorder=5, clip_on=False)
        axr.annotate(lab, (xv, Tv), xytext=(0, dy), textcoords="offset points", ha=ha_, fontsize=9.5, color="#D55E00")
    base = os.path.splitext(a.out)[0]
    for ext, kw in (("png", {"dpi": 115}), ("svg", {}), ("pdf", {})):
        fig.savefig(f"{base}.{ext}", bbox_inches="tight", pad_inches=0.15, **kw)
    print("guardado:", ", ".join(f"{base}.{e}" for e in ("png", "svg", "pdf")))


if __name__ == "__main__":
    main()
