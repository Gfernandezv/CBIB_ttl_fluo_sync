#!/usr/bin/env python
"""Esquema de la estructura de TRPM3 (PDB) coloreada por dominio, con los sitios de corte resaltados.

Uso:
    python estructura_trpm3.py 9B29                 # descarga la entrada de RCSB (necesita internet)
    python estructura_trpm3.py mi_estructura.cif    # o un archivo local .pdb / .cif
    python estructura_trpm3.py 9B29 --cadena A --elev 15 --azim 30 --salida ~/Desktop/trpm3.png

Dibuja la traza de los carbonos alfa de la cadena elegida (por defecto la primera) en colores por dominio y,
en gris tenue, las demas cadenas del tetramero. El eje de simetria se pone vertical.
Colores = los de la diapositiva:  N-terminal (verde claro), transmembrana (verde oscuro), tramo intermedio
(gris), C-terminal (verde claro) y sitios de corte 1227-1265 (naranjo).

AVISO: la numeracion depende de la especie y de la construccion de la entrada PDB, y los tramos desordenados no
aparecen en las estructuras cryo-EM. El script informa cuantos de los 7 sitios (1227, 1236, 1243, 1245, 1250,
1257, 1265) tienen coordenadas; si no hay ninguno, el tramo no esta resuelto en esa estructura.
Los limites de dominio son los de la estructura de conejo usada en la diapositiva; ajustalos con --dominios.

Requisitos (una vez):  pip install numpy matplotlib
"""
import argparse
import re
import sys
import urllib.request
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from mpl_toolkits.mplot3d.art3d import Line3DCollection  # noqa: F401  (activa la proyeccion 3d)

SITIOS = [1227, 1236, 1243, 1245, 1250, 1257, 1265]
# (nombre, desde, hasta, color)
DOMINIOS = [("N-terminal", 1, 747, "#A9CDB9"), ("enlace", 748, 847, "#C9D3CE"),
            ("transmembrana", 848, 1119, "#1B7F55"), ("tramo intermedio", 1120, 1350, "#9AA39C"),
            ("C-terminal", 1351, 99999, "#A9CDB9")]
NARANJA = "#C2410C"


def obtener(entrada):
    p = Path(entrada)
    if p.exists():
        return p.read_text(errors="ignore"), p.suffix.lower()
    pid = entrada.upper()
    if not re.fullmatch(r"[0-9][A-Z0-9]{3}", pid):
        sys.exit(f"No encuentro el archivo '{entrada}' y no parece un ID de PDB.")
    for ext, url in ((".pdb", f"https://files.rcsb.org/download/{pid}.pdb"), (".cif", f"https://files.rcsb.org/download/{pid}.cif")):
        try:
            print("descargando", url)
            with urllib.request.urlopen(url, timeout=60) as r:
                return r.read().decode("utf-8", "ignore"), ext
        except Exception as e:
            print("  no se pudo:", e)
    sys.exit("No pude descargar la entrada; bajala a mano de rcsb.org y pasa el archivo.")


def ca_pdb(texto):
    out = []
    for ln in texto.splitlines():
        if ln.startswith("ATOM") and ln[12:16].strip() == "CA" and ln[16] in " A":
            out.append((ln[21], int(ln[22:26]), float(ln[30:38]), float(ln[38:46]), float(ln[46:54])))
    return out


def ca_cif(texto):
    lines = texto.splitlines()
    cols, i = [], 0
    while i < len(lines):
        if lines[i].startswith("_atom_site."):
            while i < len(lines) and lines[i].startswith("_atom_site."):
                cols.append(lines[i].strip().split(".")[1]); i += 1
            break
        i += 1
    ix = {c: k for k, c in enumerate(cols)}
    need = ["label_atom_id", "auth_asym_id", "auth_seq_id", "Cartn_x", "Cartn_y", "Cartn_z"]
    if any(c not in ix for c in need):
        sys.exit("mmCIF sin las columnas esperadas.")
    out = []
    for ln in lines[i:]:
        if ln.startswith("#") or ln.startswith("loop_") or ln.startswith("_"):
            break
        f = ln.split()
        if len(f) < len(cols) or f[ix["label_atom_id"]] != "CA":
            continue
        if "label_alt_id" in ix and f[ix["label_alt_id"]] not in (".", "A"):
            continue
        if "group_PDB" in ix and f[ix["group_PDB"]] != "ATOM":
            continue
        try:
            out.append((f[ix["auth_asym_id"]], int(f[ix["auth_seq_id"]]), float(f[ix["Cartn_x"]]),
                        float(f[ix["Cartn_y"]]), float(f[ix["Cartn_z"]])))
        except ValueError:
            pass
    return out


def orientar(xyz):
    """Rota para que el eje de simetria (el que se distingue de los otros dos) quede vertical (z)."""
    c = xyz - xyz.mean(0)
    w, v = np.linalg.eigh(np.cov(c.T))
    dif = [abs(w[i] - np.mean(np.delete(w, i))) for i in range(3)]
    k = int(np.argmax(dif))
    rest = [i for i in range(3) if i != k]
    return v[:, rest + [k]], xyz.mean(0)


def color_de(res, dominios):
    if SITIOS[0] <= res <= SITIOS[-1]:
        return NARANJA
    for _, a, b, col in dominios:
        if a <= res <= b:
            return col
    return "#9AA39C"


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("entrada", help="ID de PDB (p. ej. 9B29) o archivo .pdb/.cif")
    ap.add_argument("--cadena", default=None, help="cadena a resaltar (por defecto la primera)")
    ap.add_argument("--elev", type=float, default=12)
    ap.add_argument("--azim", type=float, default=35)
    ap.add_argument("--salida", default=None)
    ap.add_argument("--dominios", default=None,
                    help="limites propios: 'nter=1-747,tm=848-1119,cter=1351-1732' (reemplaza los por defecto)")
    ap.add_argument("--sin-otras", action="store_true", help="no dibujar las demas cadenas")
    a = ap.parse_args()

    dominios = list(DOMINIOS)
    if a.dominios:
        d = dict(kv.split("=") for kv in a.dominios.split(","))
        g = {k: tuple(map(int, v.split("-"))) for k, v in d.items()}
        n, t, c = g.get("nter", (1, 747)), g.get("tm", (848, 1119)), g.get("cter", (1351, 99999))
        dominios = [("N-terminal", n[0], n[1], "#A9CDB9"), ("enlace", n[1] + 1, t[0] - 1, "#C9D3CE"),
                    ("transmembrana", t[0], t[1], "#1B7F55"), ("tramo intermedio", t[1] + 1, c[0] - 1, "#9AA39C"),
                    ("C-terminal", c[0], c[1], "#A9CDB9")]

    texto, ext = obtener(a.entrada)
    ca = ca_cif(texto) if ext in (".cif", ".mmcif") else ca_pdb(texto)
    if not ca:
        sys.exit("No encontre carbonos alfa en el archivo.")
    cadenas = {}
    for ch, r, x, y, z in ca:
        cadenas.setdefault(ch, []).append((r, x, y, z))
    print("cadenas:", {k: len(v) for k, v in cadenas.items()})
    sel = a.cadena or next(iter(cadenas))
    if sel not in cadenas:
        sys.exit(f"La cadena {sel} no existe; hay {list(cadenas)}")

    todo = np.array([[x, y, z] for v in cadenas.values() for _, x, y, z in v])
    R, mu = orientar(todo)
    res = np.array([r for r, *_ in cadenas[sel]])
    print(f"cadena {sel}: residuos {res.min()}-{res.max()} ({len(res)} con coordenadas)")
    en = [s for s in SITIOS if s in set(res.tolist())]
    print(f"sitios de corte con coordenadas: {en if en else 'ninguno'}  ({len(en)} de {len(SITIOS)})")
    if not en:
        print("  -> ese tramo no esta resuelto en esta estructura; el naranjo no aparecera.")

    fig = plt.figure(figsize=(6, 8), dpi=200)
    ax = fig.add_subplot(111, projection="3d")
    if not a.sin_otras:
        for ch, v in cadenas.items():
            if ch == sel:
                continue
            p = (np.array([[x, y, z] for _, x, y, z in v]) - mu) @ R
            ax.plot(p[:, 0], p[:, 1], p[:, 2], color="#CFD4D0", lw=0.5, alpha=0.8)
    v = cadenas[sel]
    p = (np.array([[x, y, z] for _, x, y, z in v]) - mu) @ R
    r = np.array([q[0] for q in v])
    segs, cols, lws = [], [], []
    for i in range(len(v) - 1):
        if r[i + 1] - r[i] != 1:  # tramo no resuelto: no unir
            continue
        segs.append([p[i], p[i + 1]])
        c = color_de(int(r[i]), dominios)
        cols.append(c)
        lws.append(3.2 if c == NARANJA else 1.6)
    ax.add_collection3d(Line3DCollection(segs, colors=cols, linewidths=lws))
    for s in en:
        q = p[np.where(r == s)[0][0]]
        ax.scatter(*q, color=NARANJA, s=24, depthshade=False)
    lim = np.abs(np.concatenate([p, (todo - mu) @ R])).max() * 0.75
    ax.set_xlim(-lim, lim); ax.set_ylim(-lim, lim); ax.set_zlim(-lim, lim)
    ax.set_box_aspect((1, 1, 1))
    ax.view_init(elev=a.elev, azim=a.azim)
    ax.set_axis_off()
    salida = Path(a.salida) if a.salida else Path.cwd() / f"trpm3_{Path(a.entrada).stem.upper()}.png"
    fig.savefig(salida, bbox_inches="tight", transparent=True)
    print("listo:", salida)


if __name__ == "__main__":
    main()
