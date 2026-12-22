"""
graficas.py
===========
Genera las figuras de la memoria a partir de los CSV que crea experimentos.py.

Uso (desde la carpeta del proyecto, para que pueda importar entorno.py):
    python -m pip install matplotlib        # solo la primera vez
    python graficas.py
    python graficas.py --dir resultados --out figuras

Entrada : <dir>/filas.csv y <dir>/curvas.csv
Salida  : <out>/fig1_curvas_aprendizaje.png
          <out>/fig2_matriz_generalizacion.png
          <out>/fig3_coste_entrenamiento.png
          <out>/fig4_radio_vision.png
          <out>/fig5_hiperparametros_episodios.png
          <out>/fig6_hiperparametros_pasos_optimo.png

Despues, sube las imagenes de <out>/ al chat para montar el Word.
"""
import argparse
import csv
import os
import sys
from collections import defaultdict

import matplotlib

matplotlib.use("Agg")  # no necesita ventana
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402

TIPOS = ["estatico", "astar", "qlearning"]
TIPO_ES = {"estatico": "Estático", "astar": "A*", "qlearning": "Q-learning"}
MAPA_ES = {"pequeno": "pequeño", "mediano": "mediano"}
GRID_ORDEN = ["alfa", "gamma", "epsilon_decay", "penal_timeout", "convergence"]
DEFAULTS = {"alfa": "0.3", "gamma": "0.99", "epsilon_decay": "0.9995",
            "penal_timeout": "50", "convergence": "greedy"}
ETQ_PARAM = {"alfa": "α (tasa de aprendizaje)", "gamma": "γ (factor de descuento)",
             "epsilon_decay": "Decaimiento de ε", "penal_timeout": "Penalización por timeout",
             "convergence": "Criterio de convergencia"}
C_DEF, C_OTRO = "#1f5fa8", "#9db8d9"
C_WIN, C_CAP = "#2e8b57", "#c0392b"

plt.rcParams.update({"font.size": 10, "axes.grid": True, "grid.alpha": 0.25,
                     "axes.spines.top": False, "axes.spines.right": False})


# ----------------------------------------------------------------------------
# Utilidades
# ----------------------------------------------------------------------------
def leer(ruta):
    with open(ruta, newline="", encoding="utf-8") as f:
        return list(csv.DictReader(f))


def num(x):
    try:
        return float(x)
    except (TypeError, ValueError):
        return None


def media_std(valores):
    v = [x for x in valores if x is not None]
    if not v:
        return np.nan, np.nan
    return float(np.mean(v)), (float(np.std(v, ddof=1)) if len(v) > 1 else 0.0)


def nombre_mapa(m):
    return MAPA_ES.get(m, m)


def unicos(filas, campo):
    vistos = []
    for r in filas:
        if r[campo] not in vistos:
            vistos.append(r[campo])
    return vistos


def guardar(fig, out, nombre):
    ruta = os.path.join(out, nombre)
    fig.savefig(ruta, dpi=200)
    plt.close(fig)
    print("  guardada:", ruta)


# ----------------------------------------------------------------------------
# Figura 1: curvas de aprendizaje
# ----------------------------------------------------------------------------
def fig_curvas(curvas, out, W, min_s, vic, der):
    mapas = unicos(curvas, "mapa")
    fig, axs = plt.subplots(1, len(mapas), figsize=(5.8 * len(mapas), 4.2),
                            squeeze=False, constrained_layout=True)
    for ax, mapa in zip(axs[0], mapas):
        por_semilla = defaultdict(list)
        for r in curvas:
            if r["mapa"] == mapa:
                por_semilla[r["seed"]].append((int(r["episodio"]), r["resultado"]))
        res = {s: [x[1] for x in sorted(v)] for s, v in por_semilla.items()}
        ms = min(min_s, len(res))
        nmax = max(len(h) for h in res.values()) // W
        xs, w_m, w_s, c_m, c_s = [], [], [], [], []
        for k in range(nmax):
            w, c = [], []
            for h in res.values():
                if len(h) >= (k + 1) * W:
                    seg = h[k * W:(k + 1) * W]
                    w.append(100.0 * sum(x == vic for x in seg) / W)
                    c.append(100.0 * sum(x == der for x in seg) / W)
            if len(w) >= ms:
                xs.append((k + 0.5) * W)
                m, s = media_std(w); w_m.append(m); w_s.append(s)
                m, s = media_std(c); c_m.append(m); c_s.append(s)
        xs, w_m, w_s, c_m, c_s = map(np.array, (xs, w_m, w_s, c_m, c_s))
        ax.plot(xs, w_m, color=C_WIN, marker="o", ms=3, label="Victoria")
        ax.fill_between(xs, np.clip(w_m - w_s, 0, 100), np.clip(w_m + w_s, 0, 100), color=C_WIN, alpha=0.2)
        ax.plot(xs, c_m, color=C_CAP, marker="o", ms=3, label="Captura")
        ax.fill_between(xs, np.clip(c_m - c_s, 0, 100), np.clip(c_m + c_s, 0, 100), color=C_CAP, alpha=0.2)
        ax.set_title(f"Mapa {nombre_mapa(mapa)} ({len(res)} semillas)")
        ax.set_xlabel(f"Episodio de entrenamiento (ventanas de {W})")
        ax.set_ylabel("% de episodios")
        ax.set_ylim(-2, 102)
        ax.legend(loc="best")
    fig.suptitle(f"Curvas de aprendizaje durante el entrenamiento (media ± desv. típica; "
                 f"ventanas con ≥ {min_s} semillas)", fontsize=10)
    guardar(fig, out, "fig1_curvas_aprendizaje.png")


# ----------------------------------------------------------------------------
# Figura 2: matriz de generalización cruzada
# ----------------------------------------------------------------------------
def fig_matriz(filas, out):
    e2 = [r for r in filas if r["exp"] == "E2"]
    mapas = unicos(e2, "mapa")
    fig, axs = plt.subplots(1, len(mapas), figsize=(4.8 * len(mapas), 4.3),
                            squeeze=False, constrained_layout=True)
    im = None
    for ax, mapa in zip(axs[0], mapas):
        M = np.zeros((3, 3))
        for i, tt in enumerate(TIPOS):
            for j, te in enumerate(TIPOS):
                vals = [num(r["win"]) for r in e2 if r["mapa"] == mapa
                        and r["guardia_train"] == tt and r["guardia_eval"] == te]
                m, s = media_std(vals)
                M[i, j] = m
                txt = f"{m:.0f}" + (f"\n±{s:.0f}" if s and s > 0 else "")
                ax.text(j, i, txt, ha="center", va="center", fontsize=11,
                        color="black", fontweight="bold" if i == j else "normal")
        im = ax.imshow(M, vmin=0, vmax=100, cmap="RdYlGn")
        ax.set_xticks(range(3)); ax.set_xticklabels([TIPO_ES[t] for t in TIPOS])
        ax.set_yticks(range(3)); ax.set_yticklabels([TIPO_ES[t] for t in TIPOS])
        ax.set_xlabel("Guardia de evaluación")
        ax.set_ylabel("Guardia de entrenamiento")
        ax.set_title(f"Mapa {nombre_mapa(mapa)}")
        ax.grid(False)
    fig.colorbar(im, ax=axs[0].tolist(), shrink=0.85, label="Tasa de victoria (%)")
    guardar(fig, out, "fig2_matriz_generalizacion.png")


# ----------------------------------------------------------------------------
# Figura 3: coste de entrenamiento segun el guardia
# ----------------------------------------------------------------------------
def fig_coste(filas, out):
    diag = [r for r in filas if r["exp"] == "E2" and r["guardia_train"] == r["guardia_eval"]]
    mapas = unicos(diag, "mapa")
    fig, axs = plt.subplots(1, 2, figsize=(10, 4.2), constrained_layout=True)
    colores = ["#8da0cb", "#66c2a5", "#fc8d62"]
    for ax, campo, yl in zip(axs, ["episodios", "estados"],
                             ["Episodios hasta convergencia", "Estados en la Q-table"]):
        ancho = 0.26
        for k, t in enumerate(TIPOS):
            ms, ss = [], []
            for mapa in mapas:
                m, s = media_std([num(r[campo]) for r in diag
                                  if r["mapa"] == mapa and r["guardia_train"] == t])
                ms.append(m); ss.append(s)
            ax.bar(np.arange(len(mapas)) + (k - 1) * ancho, ms, ancho, yerr=ss, capsize=3,
                   color=colores[k], label=TIPO_ES[t])
        ax.set_xticks(np.arange(len(mapas)))
        ax.set_xticklabels([nombre_mapa(m) for m in mapas])
        ax.set_ylabel(yl)
        ax.legend(title="Guardia")
    fig.suptitle("Coste de entrenamiento según el tipo de guardia (media ± desv. típica)", fontsize=10)
    guardar(fig, out, "fig3_coste_entrenamiento.png")


# ----------------------------------------------------------------------------
# Figura 4: radio de vision
# ----------------------------------------------------------------------------
def fig_radio(filas, out):
    e3 = [r for r in filas if r["exp"] == "E3"]
    radios = sorted({int(float(r["radio"])) for r in e3})
    mapa = nombre_mapa(e3[0]["mapa"])

    def stats(campo):
        m, s = [], []
        for rd in radios:
            a, b = media_std([num(r[campo]) for r in e3 if int(float(r["radio"])) == rd])
            m.append(a); s.append(b)
        return np.array(m), np.array(s)

    fig, axs = plt.subplots(1, 3, figsize=(14, 4), constrained_layout=True)
    m, s = stats("episodios")
    axs[0].errorbar(radios, m, yerr=s, marker="o", capsize=3, color=C_DEF)
    axs[0].set_ylabel("Episodios hasta convergencia")
    m, s = stats("pasos")
    axs[1].errorbar(radios, m, yerr=s, marker="o", capsize=3, color=C_DEF, label="Agente")
    opt, _ = stats("optimo")
    axs[1].plot(radios, opt, "k--", marker="s", label="Óptimo")
    axs[1].set_ylabel("Pasos hasta la meta")
    axs[1].legend()
    m, s = stats("estados")
    axs[2].errorbar(radios, m, yerr=s, marker="o", capsize=3, color=C_DEF)
    axs[2].set_ylabel("Estados en la Q-table")
    for ax in axs:
        ax.set_xlabel("Radio de visión de los guardias")
        ax.set_xticks(radios)
    fig.suptitle(f"Efecto del radio de visión (mapa {mapa}, guardias A*; media ± desv. típica)", fontsize=10)
    guardar(fig, out, "fig4_radio_vision.png")


# ----------------------------------------------------------------------------
# Figuras 5 y 6: hiperparametros
# ----------------------------------------------------------------------------
def fig_hiper(filas, out, campo, ylabel, nombre, titulo, linea1=False):
    e4 = [r for r in filas if r["exp"] == "E4"]
    params = [p for p in GRID_ORDEN if any(r["param"] == p for r in e4)]
    fig, axs = plt.subplots(2, 3, figsize=(13, 7), constrained_layout=True)
    axs = axs.ravel()
    rng = np.random.default_rng(0)
    for ax, p in zip(axs, params):
        rp = [r for r in e4 if r["param"] == p]
        valores = unicos(rp, "valor")
        for i, v in enumerate(valores):
            vals = [num(r[campo]) for r in rp if r["valor"] == v]
            m, s = media_std(vals)
            es_def = (v == DEFAULTS[p])
            ax.bar(i, m, yerr=s, capsize=4, color=C_DEF if es_def else C_OTRO,
                   edgecolor="black", linewidth=0.6)
            pts = [x for x in vals if x is not None]
            ax.scatter(i + rng.uniform(-0.12, 0.12, len(pts)), pts, s=14, color="black", zorder=3)
        ax.set_xticks(range(len(valores)))
        ax.set_xticklabels(valores)
        ax.set_title(ETQ_PARAM[p])
        ax.set_ylabel(ylabel)
        if linea1:
            ax.axhline(1.0, color="gray", ls="--", lw=1)
            ax.set_ylim(0.9, None)
    for ax in axs[len(params):]:
        ax.axis("off")
    axs[-1].text(0.02, 0.6, "Barra oscura: valor por defecto\nPuntos: semillas individuales\n"
                 "Barras de error: ± desv. típica", transform=axs[-1].transAxes, fontsize=10)
    fig.suptitle(titulo, fontsize=11)
    guardar(fig, out, nombre)


# ----------------------------------------------------------------------------
def main():
    ap = argparse.ArgumentParser(description="Figuras de la memoria")
    ap.add_argument("--dir", default="resultados", help="carpeta con filas.csv y curvas.csv")
    ap.add_argument("--out", default="figuras", help="carpeta de salida")
    ap.add_argument("--ventana", type=int, default=200, help="episodios por ventana en las curvas")
    ap.add_argument("--min-semillas", type=int, default=3, help="minimo de semillas por ventana en las curvas")
    ap.add_argument("--victoria", default=None, help="valor de VICTORIA tal como aparece en curvas.csv")
    ap.add_argument("--derrota", default=None, help="valor de DERROTA tal como aparece en curvas.csv")
    args = ap.parse_args()

    f_filas = os.path.join(args.dir, "filas.csv")
    f_curvas = os.path.join(args.dir, "curvas.csv")
    for f in (f_filas, f_curvas):
        if not os.path.exists(f):
            sys.exit(f"No encuentro {f}. Usa --dir para indicar la carpeta de resultados.")
    os.makedirs(args.out, exist_ok=True)

    filas = leer(f_filas)
    curvas = leer(f_curvas)

    vic, der = args.victoria, args.derrota
    if vic is None or der is None:
        try:
            from entorno import DERROTA, VICTORIA
            vic, der = str(VICTORIA), str(DERROTA)
        except Exception:  # noqa
            valores = sorted({r["resultado"] for r in curvas})
            sys.exit("No pude importar entorno.py (ejecuta desde la carpeta del proyecto) o usa\n"
                     "--victoria VALOR --derrota VALOR. Valores que aparecen en curvas.csv: "
                     f"{valores}")

    print("Generando figuras...")
    pasos = [
        ("curvas", lambda: fig_curvas(curvas, args.out, args.ventana, args.min_semillas, vic, der)),
        ("matriz", lambda: fig_matriz(filas, args.out)),
        ("coste", lambda: fig_coste(filas, args.out)),
        ("radio", lambda: fig_radio(filas, args.out)),
        ("hiper-episodios", lambda: fig_hiper(
            filas, args.out, "episodios", "Episodios hasta convergencia",
            "fig5_hiperparametros_episodios.png",
            "Hiperparámetros: episodios hasta convergencia (mapa pequeño, guardias A*)")),
        ("hiper-pasos", lambda: fig_hiper(
            filas, args.out, "ratio", "Pasos / óptimo",
            "fig6_hiperparametros_pasos_optimo.png",
            "Hiperparámetros: calidad del camino (mapa pequeño, guardias A*)", linea1=True)),
    ]
    for nombre, f in pasos:
        try:
            f()
        except Exception as e:  # noqa
            print(f"  [error] figura '{nombre}': {type(e).__name__}: {e}")
    print(f"\nListo. Sube las imágenes de la carpeta '{args.out}' al chat.")


if __name__ == "__main__":
    main()