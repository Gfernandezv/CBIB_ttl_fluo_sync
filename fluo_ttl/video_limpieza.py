#!/usr/bin/env python
"""Video lado a lado: stack crudo vs. stack limpio (Fiji), con LUT viridis.

Uso (desde cualquier carpeta):
    python video_limpieza.py "C:\\...\\Nov052026_26"
    python video_limpieza.py "C:\\...\\Nov052026_26" --salida limpieza_Nov052026_26.mp4

Busca solo en la carpeta de la muestra:
    crudo  = el .tif de la carpeta que NO es "_clean_" (si hay varios, usa --crudo)
    limpio = limpieza_ij/*_clean_quant.tif
O indica los archivos a mano:  --crudo RUTA.tif --limpio RUTA.tif

Requisitos (una vez):  pip install tifffile numpy matplotlib pillow imageio imageio-ffmpeg
Sin imageio-ffmpeg guarda un .gif en vez de .mp4.

Las dos mitades usan la MISMA escala de color (percentiles del stack crudo), asi
los picos brillantes del crudo saturan en amarillo y la deriva se nota respecto
a las lineas guia fijas. El stack limpio esta recortado a la region comun, por
eso es un poco mas pequeno; ambos se muestran a la misma altura.
"""
import argparse
import sys
from pathlib import Path

import numpy as np
import tifffile
from matplotlib import colormaps
from PIL import Image, ImageDraw, ImageFont


def buscar(carpeta: Path, crudo, limpio):
    if crudo is None:
        cands = [p for p in carpeta.glob("*.tif*") if "_clean_" not in p.name]
        if len(cands) != 1:
            sys.exit(f"Crudo: encontre {len(cands)} candidatos en {carpeta}; usa --crudo.\n"
                     + "\n".join(f"  {c.name}" for c in cands))
        crudo = cands[0]
    if limpio is None:
        cands = list((carpeta / "limpieza_ij").glob("*_clean_quant.tif*"))
        if len(cands) != 1:
            sys.exit(f"Limpio: encontre {len(cands)} candidatos en {carpeta / 'limpieza_ij'}; usa --limpio.")
        limpio = cands[0]
    return Path(crudo), Path(limpio)


def temperatura_frames(carpeta, abf, n, canal_T, canal_ttl):
    """Temperatura de cada frame = media del canal de temperatura durante su pulso TTL (frame k = pulso k).
    Devuelve un arreglo de n valores (NaN si no se puede)."""
    try:
        import pyabf
    except ImportError:
        print("AVISO: falta pyabf; sin temperatura.")
        return np.full(n, np.nan)
    if abf is None:
        abfs = list(Path(carpeta).glob("*.abf"))
        if len(abfs) != 1:
            print(f"AVISO: encontre {len(abfs)} archivos .abf en {carpeta}; sin temperatura (usa --abf).")
            return np.full(n, np.nan)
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


def fuente(tam):
    for nombre in ("arial.ttf", "DejaVuSans.ttf", "Helvetica.ttc", "Arial.ttf"):
        try:
            return ImageFont.truetype(nombre, tam)
        except OSError:
            pass
    return ImageFont.load_default()


def panel(frame, vmin, vmax, alto, cmap, etiqueta, fnt, guias="cruz"):
    x = np.clip((frame.astype(np.float32) - vmin) / (vmax - vmin), 0, 1)
    rgb = (cmap(x)[..., :3] * 255).astype(np.uint8)
    h, w = rgb.shape[:2]
    escala = alto / h
    im = Image.fromarray(rgb).resize((max(1, round(w * escala)), alto), Image.NEAREST)
    d = ImageDraw.Draw(im)
    W, H = im.size
    if guias in ("cruz", "vertical"):  # lineas guia fijas punteadas: la deriva se ve como movimiento respecto a ellas
        for y in range(0, H, 16):
            d.line([(W // 2, y), (W // 2, min(y + 8, H))], fill=(255, 255, 255), width=1)
    if guias in ("cruz", "horizontal"):
        for x in range(0, W, 16):
            d.line([(x, H // 2), (min(x + 8, W), H // 2)], fill=(255, 255, 255), width=1)
    d.rectangle([0, 0, im.size[0], 44], fill=(0, 0, 0))
    d.text((12, 6), etiqueta, fill=(255, 255, 255), font=fnt)
    return np.asarray(im)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("carpeta", nargs="?", help="carpeta de la muestra (con el stack crudo y limpieza_ij/)")
    ap.add_argument("--crudo")
    ap.add_argument("--limpio")
    ap.add_argument("--salida", default=None)
    ap.add_argument("--desde", type=int, default=1, help="primer frame (desde 1)")
    ap.add_argument("--hasta", type=int, default=None)
    ap.add_argument("--paso", type=int, default=1, help="1 = todos los frames")
    ap.add_argument("--fps", type=int, default=12)
    ap.add_argument("--alto", type=int, default=480, help="alto de cada panel en pixeles")
    ap.add_argument("--cmap", default="viridis")
    ap.add_argument("--p-bajo", type=float, default=1.0)
    ap.add_argument("--p-alto", type=float, default=99.7)
    ap.add_argument("--guias", default="cruz", choices=["cruz", "vertical", "horizontal", "ninguna"],
                    help="lineas guia punteadas (por defecto: cruz)")
    ap.add_argument("--abf", default=None, help="archivo abf (por defecto, el unico .abf de la carpeta)")
    ap.add_argument("--canal-T", type=int, default=0)
    ap.add_argument("--canal-ttl", type=int, default=1)
    a = ap.parse_args()

    carpeta = Path(a.carpeta) if a.carpeta else Path(".")
    if carpeta.is_file():  # si se pasa el .tif crudo en vez de la carpeta
        if a.crudo is None:
            a.crudo = carpeta
        carpeta = carpeta.parent
    crudo_p, limpio_p = buscar(carpeta, a.crudo, a.limpio)
    print("crudo :", crudo_p)
    print("limpio:", limpio_p)

    crudo = tifffile.imread(crudo_p)
    limpio = tifffile.imread(limpio_p)
    if crudo.ndim != 3 or limpio.ndim != 3:
        sys.exit(f"Se esperaban stacks (frames, y, x); formas {crudo.shape} y {limpio.shape}")
    n = min(len(crudo), len(limpio))
    if len(crudo) != len(limpio):
        print(f"AVISO: {len(crudo)} frames crudos vs {len(limpio)} limpios; uso los primeros {n}")
    ini = max(a.desde, 1) - 1
    fin = min(a.hasta or n, n)
    idx = list(range(ini, fin, max(a.paso, 1)))

    muestra = crudo[idx[:: max(1, len(idx) // 40)]]
    vmin, vmax = np.percentile(muestra, [a.p_bajo, a.p_alto])
    print(f"escala comun: {vmin:.0f} - {vmax:.0f}")

    temp = temperatura_frames(carpeta, a.abf, n, a.canal_T, a.canal_ttl)
    cmap = colormaps[a.cmap]
    fnt = fuente(26)
    fnt_pie = fuente(22)
    frames = []
    for i in idx:
        izq = panel(crudo[i], vmin, vmax, a.alto, cmap, "Raw", fnt, a.guias)
        der = panel(limpio[i], vmin, vmax, a.alto, cmap, "Clean", fnt, a.guias)
        sep = np.full((a.alto, 12, 3), 255, np.uint8)
        fila = np.concatenate([izq, sep, der], axis=1)
        pie = Image.new("RGB", (fila.shape[1], 36), (0, 0, 0))
        ImageDraw.Draw(pie).text((12, 5), f"frame {i + 1} / {n}   ·   " + (f"{temp[i]:.1f} °C" if np.isfinite(temp[i]) else "T n/d"),
                                 fill=(255, 255, 255), font=fnt_pie)
        frames.append(np.concatenate([fila, np.asarray(pie)], axis=0))
    # dimensiones pares (exigido por H.264)
    h, w = frames[0].shape[:2]
    frames = [f[: h - h % 2, : w - w % 2] for f in frames]

    # por defecto se guarda en la carpeta desde donde ejecutas (el disco de datos puede ser de solo lectura)
    salida = Path(a.salida) if a.salida else Path.cwd() / f"limpieza_{crudo_p.stem}.mp4"
    try:
        import imageio.v2 as iio
        with iio.get_writer(salida, fps=a.fps, codec="libx264", quality=8, macro_block_size=1) as wtr:
            for f in frames:
                wtr.append_data(f)
    except Exception as e:  # sin ffmpeg -> gif
        salida = salida.with_suffix(".gif")
        print(f"No pude escribir mp4 ({e.__class__.__name__}); guardo GIF: {salida}")
        ims = [Image.fromarray(f) for f in frames]
        ims[0].save(salida, save_all=True, append_images=ims[1:], duration=int(1000 / a.fps), loop=0)
    print("listo:", salida)


if __name__ == "__main__":
    main()
