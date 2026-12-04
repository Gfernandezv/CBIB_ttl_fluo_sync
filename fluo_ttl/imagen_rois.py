#!/usr/bin/env python
"""Imagen de los ROI (StarDist) sobre la imagen media del stack a distintas temperaturas, para la presentacion.

Por defecto: dos paneles, 20 C y 40 C (la temperatura maxima alcanzada si es menor que 40). Cada panel es la
media de los frames cuya temperatura esta mas cerca de la pedida (por defecto 30 frames). Misma escala de color
en ambos y los mismos contornos de ROI.

Uso:
    python imagen_rois.py "RUTA/Nov052026_26"
    python imagen_rois.py "RUTA/Nov052026_26" --temps 20 max --salida ~/Desktop/rois_26.png
    python imagen_rois.py "RUTA/Nov052026_26" --sin-temperatura      # una sola imagen, media de todo el stack

Busca en la carpeta de la muestra:
    imagen = limpieza_ij/*_clean_view.tif   (o *_clean_quant.tif si no hay vista)
    ROI    = rois_ij/*RoiSet.zip            (o --roiset RUTA.zip)
Los ROI estan en las coordenadas del stack limpio, por eso se dibujan sobre ese stack.

Requisitos (una vez):  pip install tifffile roifile numpy matplotlib pyabf
Por defecto guarda el PNG en la carpeta desde donde ejecutas (el disco de datos puede ser de solo lectura).
"""
import argparse
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import roifile
import tifffile


def uno(carpeta, patrones):
    for p in patrones:
        h = sorted(Path(carpeta).glob(p))
        if h:
            return h[0]
    return None


def temperatura_frames(carpeta, abf, n, canal_T, canal_ttl):
    """Temperatura de cada frame = media del canal de temperatura durante su pulso TTL (frame k = pulso k)."""
    import pyabf
    if abf is None:
        abfs = list(Path(carpeta).glob("*.abf"))
        if len(abfs) != 1:
            sys.exit(f"Encontre {len(abfs)} archivos .abf en {carpeta}; usa --abf.")
        abf = abfs[0]
    a = pyabf.ABF(str(abf))
    a.setSweep(0, channel=canal_T); T = a.sweepY.copy()
    a.setSweep(0, channel=canal_ttl); v = a.sweepY.copy()

    def pulsos(umbral):
        dd = np.diff((v > umbral).astype(int))
        on, off = np.where(dd == 1)[0] + 1, np.where(dd == -1)[0] + 1
        m = min(len(on), len(off))
        return on[:m], off[:m]

    cand = np.linspace(np.percentile(v, 50) + 0.02, v.max() * 0.95, 60)
    ok = [c for c in cand if len(pulsos(c)[0]) in (n, n + 1)]
    umbral = float(np.median(ok)) if ok else float((np.median(v) + v.max()) / 2)
    on, off = pulsos(umbral)
    if len(on) != n:
        print(f"AVISO: {len(on)} pulsos TTL para {n} frames; uso los primeros {min(len(on), n)}.")
    m = min(len(on), n)
    temp = np.full(n, np.nan)
    temp[:m] = [T[o:f + 1].mean() for o, f in zip(on[:m], off[:m])]
    return temp


def contornos(rois):
    out = []
    for r in rois:
        try:
            co = r.coordinates()
        except Exception:
            co = None
        if co is None or len(co) < 3:
            co = np.array([[r.left, r.top], [r.right, r.top], [r.right, r.bottom], [r.left, r.bottom]], float)
        out.append(np.vstack([co, co[:1]]) - 0.5)  # centro de pixel -> borde
    return out


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("carpeta", help="carpeta de la muestra")
    ap.add_argument("--imagen", help="stack a usar de fondo (por defecto clean_view)")
    ap.add_argument("--roiset", help="RoiSet.zip (por defecto el de rois_ij/)")
    ap.add_argument("--salida", default=None)
    ap.add_argument("--cmap", default="gray", help="LUT del fondo (gray, viridis, ...)")
    ap.add_argument("--color", default="#FF9F1C", help="color de los contornos")
    ap.add_argument("--grosor", type=float, default=1.2)
    ap.add_argument("--numeros", action="store_true", help="numerar los ROI (posicion en el RoiSet)")
    ap.add_argument("--p-bajo", type=float, default=1.0)
    ap.add_argument("--p-alto", type=float, default=99.7)
    ap.add_argument("--temps", nargs="+", default=["20", "40"],
                    help="temperaturas de los paneles; 'max' = la maxima alcanzada (por defecto: 20 40)")
    ap.add_argument("--n-frames", type=int, default=30, help="frames mas cercanos a cada temperatura")
    ap.add_argument("--abf", default=None, help="archivo abf (por defecto, el unico .abf de la carpeta)")
    ap.add_argument("--canal-T", type=int, default=0)
    ap.add_argument("--canal-ttl", type=int, default=1)
    ap.add_argument("--sin-temperatura", action="store_true", help="una sola imagen con la media de todo el stack")
    ap.add_argument("--escala", type=float, default=3.0, help="pixeles de salida por pixel de imagen")
    a = ap.parse_args()

    carpeta = Path(a.carpeta)
    img_p = Path(a.imagen) if a.imagen else uno(carpeta / "limpieza_ij", ["*_clean_view.tif*", "*_clean_quant.tif*"])
    roi_p = Path(a.roiset) if a.roiset else uno(carpeta / "rois_ij", ["*_RoiSet.zip", "RoiSet.zip"])
    if img_p is None or roi_p is None:
        sys.exit(f"Falta algo en {carpeta}: imagen={img_p}, RoiSet={roi_p}")
    print("imagen:", img_p)
    print("roiset:", roi_p)

    st = tifffile.imread(img_p)
    if st.ndim == 2:
        st = st[None]
    n, H, W = st.shape
    rois = roifile.roiread(str(roi_p))
    rois = [rois] if isinstance(rois, roifile.ImagejRoi) else list(rois)
    cont = contornos(rois)
    print(f"{len(rois)} ROI sobre una imagen de {W} x {H} px, {n} frames")

    # paneles: (titulo, imagen media)
    if a.sin_temperatura:
        paneles = [("", st.mean(axis=0))]
    else:
        temp = temperatura_frames(carpeta, a.abf, n, a.canal_T, a.canal_ttl)
        ok = np.isfinite(temp)
        if not ok.any():
            sys.exit("No pude calcular la temperatura de los frames.")
        print(f"temperatura de los frames: {np.nanmin(temp):.1f} - {np.nanmax(temp):.1f} C")
        paneles = []
        for t in a.temps:
            objetivo = np.nanmax(temp) if t.lower() == "max" else float(t)
            d = np.where(ok, np.abs(temp - objetivo), np.inf)
            idx = np.argsort(d)[: a.n_frames]
            real = temp[idx].mean()
            aviso = "" if abs(real - objetivo) < 1.0 else f"  (AVISO: el registro no llega a {objetivo:.0f} C)"
            print(f"  panel {t}: {len(idx)} frames, T media {real:.1f} C{aviso}")
            paneles.append((f"{real:.0f} °C", st[idx].mean(axis=0)))

    todo = np.concatenate([p[1].ravel() for p in paneles])
    vmin, vmax = np.percentile(todo, [a.p_bajo, a.p_alto])  # misma escala en todos los paneles

    s = a.escala
    barra = 0 if a.sin_temperatura else 46            # alto de la barra de titulo, px de salida
    sep = 10
    Wp, Hp = W * s, H * s
    anchoT = len(paneles) * Wp + (len(paneles) - 1) * sep
    altoT = Hp + barra
    fig = plt.figure(figsize=(anchoT / 100, altoT / 100), dpi=100, facecolor="black")
    for i, (titulo, media) in enumerate(paneles):
        x0 = i * (Wp + sep)
        ax = fig.add_axes([x0 / anchoT, 0, Wp / anchoT, Hp / altoT])
        ax.imshow(media, cmap=a.cmap, vmin=vmin, vmax=vmax, interpolation="nearest")
        for k, co in enumerate(cont, 1):
            ax.plot(co[:, 0], co[:, 1], color=a.color, lw=a.grosor, solid_joinstyle="round")
            if a.numeros:
                ax.text(co[:, 0].mean(), co[:, 1].mean(), str(k), color="white", fontsize=6, ha="center", va="center")
        ax.set_xlim(-0.5, W - 0.5)
        ax.set_ylim(H - 0.5, -0.5)
        ax.axis("off")
        if titulo:
            fig.text((x0 + 14) / anchoT, 1 - 23 / altoT, titulo, color="white", fontsize=18, fontweight="bold", va="center")
    salida = Path(a.salida) if a.salida else Path.cwd() / f"rois_{carpeta.name}.png"
    fig.savefig(salida, dpi=100, facecolor="black")
    print("listo:", salida)


if __name__ == "__main__":
    main()
