"""
Experimento de coentrenamiento: infiltrado Q-learning contra guardias Q-learning.

  1. Resultado al acabar cada fase (guardias / infiltrado).
  2. Ablación: por ciclos o a la vez, y timeout como corte o con penalización.
  3. Cruce: infiltrados y guardias coentrenados contra rivales que no han visto.

Uso:
  python exp_coentrenamiento.py            # entrena lo que falte (en paralelo) y crea la figura
  python exp_coentrenamiento.py --figura   # solo rehace la figura y las tablas desde los CSV

Salida: resultados_coentrenamiento/*.csv y figuras/fig_coentrenamiento.png
Cada entrenamiento se guarda al acabar: si se corta, al relanzarlo sigue donde estaba.
Para repetirlo desde cero, borra resultados_coentrenamiento/.
"""
import argparse
import contextlib
import csv
import io
import os
import pickle
import random
from multiprocessing import Pool

import numpy as np

from coentrenamiento import coentrenar, evaluar
from ia_guardias import IA_GUARDIAS
from main import hay_solucion
from mapas import MAPAS
from q_learning_infiltrado import QLearningAgent

RADIO = 6
SEMILLAS = 5
CICLOS = 3
EPS_GUARDIAS, EPS_INFILTRADO = 600, 2400     # episodios de cada fase (ciclos de 3000)
PASOS = {"pequeno": 80, "mediano": 160}
EVAL_EPS, EVAL_PASOS = 100, 200
DIR_OUT = "resultados_coentrenamiento"
# nombre: (guardias congelados en la fase del infiltrado, penalización por timeout)
VARIANTES = {
    "ciclos_corte": (True, 0),               # la que usa coentrenamiento.py
    "ciclos_penal": (True, 50),
    "avez_corte": (False, 0),
    "avez_penal": (False, 50),
}


class InfiltradoPenal(QLearningAgent):
    """ Infiltrado que trata el timeout como final de partida y resta `penal`,
        igual que QLearningAgent.train(). """
    def __init__(self, max_steps, penal):
        super().__init__()
        self.max_steps, self.penal, self.t = max_steps, penal, 0

    def update(self, state, action, reward, next_state, done):
        self.t += 1
        if not done and self.t == self.max_steps:
            reward, done = reward - self.penal, True
        if done:
            self.t = 0
        return super().update(state, action, reward, next_state, done)


def crear_env(mapa, guardia=None):
    env = MAPAS[mapa]()
    env.set_view_radius(RADIO)
    env.set_guard_ai(guardia)
    return env


def enfrentar(env, infiltrado, guardia):
    """ (victorias, capturas, timeouts) en %, sin que aprenda nadie. """
    if not hasattr(guardia, "entrenando"):
        guardia.entrenando = False           # evaluar() lo usa; A* no lo tiene
    return [100 * x / EVAL_EPS for x in evaluar(env, infiltrado, guardia, EVAL_EPS, EVAL_PASOS)]


def pasos_victoria(env, infiltrado, guardia):
    """ Pasos de una partida greedy, o None si no gana. """
    env.set_guard_ai(guardia)
    camino, gana = infiltrado.greedy_path(env, EVAL_PASOS)
    return len(camino) - 1 if gana else None


def infiltrado_astar(mapa, semilla):
    """ Infiltrado entrenado contra A* (el mismo de experimentos_guardias.py, si está guardado). """
    ruta_inf = f"cache_infiltrados/inf_{mapa}_r{RADIO}_s{semilla}_e10000_p160.pkl"
    if os.path.exists(ruta_inf):
        with open(ruta_inf, "rb") as f:
            return pickle.load(f)
    inf = QLearningAgent()
    inf.train(crear_env(mapa, IA_GUARDIAS["astar"]()), num_eps=10000, max_steps=160, seed=semilla)
    return inf


def trabajo(args):
    mapa, variante, semilla = args
    congelar, penal = VARIANTES[variante]
    random.seed(semilla)
    np.random.seed(semilla)
    ms = PASOS[mapa]
    env = crear_env(mapa)
    inf = InfiltradoPenal(ms, penal) if penal else QLearningAgent()
    gua = IA_GUARDIAS["qlearning"]()
    fases, cruce, finales = [], [], []

    with contextlib.redirect_stdout(io.StringIO()):
        ep = 0
        for _ in range(CICLOS):
            for fase, n in (("guardias", EPS_GUARDIAS), ("infiltrado", EPS_INFILTRADO)):
                aprenden = fase == "guardias" or not congelar
                coentrenar(env, inf, gua, num_eps=n, max_steps=ms, parte_guardias=1 if aprenden else 0)
                ep += n
                fases.append([mapa, variante, semilla, ep, fase] + enfrentar(env, inf, gua))

        if variante == "ciclos_corte":
            pasos = pasos_victoria(env, inf, gua)
            finales.append([mapa, semilla, pasos, hay_solucion(env)])

            # rivales de referencia, entrenados como en los apartados 7.2 y 7.3
            inf_astar = infiltrado_astar(mapa, semilla)
            gua_ref = IA_GUARDIAS["qlearning"]()
            gua_ref.train(crear_env(mapa), inf_astar, num_eps=3000, max_steps=ms)
            rivales = {"astar": IA_GUARDIAS["astar"](), "azar": IA_GUARDIAS["qlearning"](),
                       "q_vs_astar": gua_ref, "coentrenados": gua}
            for ni, i in (("astar", inf_astar), ("coentrenado", inf)):
                for ng, g in rivales.items():
                    cruce.append([mapa, semilla, ni, ng] + enfrentar(env, i, g))
    return args, (fases, cruce, finales)


CABECERAS = {
    "fases": ["mapa", "variante", "semilla", "episodio", "fase", "victoria", "captura", "timeout"],
    "cruce": ["mapa", "semilla", "infiltrado", "guardias", "victoria", "captura", "timeout"],
    "finales": ["mapa", "semilla", "pasos", "optimo"],
}


def ruta(nombre):
    return os.path.join(DIR_OUT, nombre + ".csv")


def anadir(nombre, filas):
    with open(ruta(nombre), "a", encoding="utf-8", newline="") as f:
        csv.writer(f).writerows(filas)


def leer(nombre):
    with open(ruta(nombre), encoding="utf-8", newline="") as f:
        return list(csv.DictReader(f))


def fmt(vals, dec=1):
    v = [float(x) for x in vals if x not in ("", None)]
    if not v:
        return "-"
    return f"{np.mean(v):.{dec}f} ± {np.std(v, ddof=1) if len(v) > 1 else 0:.{dec}f}"


def tablas():
    fases, cruce, finales = leer("fases"), leer("cruce"), leer("finales")
    for variante in VARIANTES:
        print(f"\n[{variante}]")
        for mapa in PASOS:
            for ep in sorted({int(r["episodio"]) for r in fases}):
                rs = [r for r in fases if (r["mapa"], r["variante"], int(r["episodio"])) == (mapa, variante, ep)]
                print(f"  {mapa:<8} ep {ep:<5} {rs[0]['fase']:<11}",
                      *(f"{c} {fmt([r[c] for r in rs]):<14}" for c in ("victoria", "captura", "timeout")))
    print("\n[cruce]")
    for mapa in PASOS:
        for i in ("astar", "coentrenado"):
            for g in ("astar", "azar", "q_vs_astar", "coentrenados"):
                rs = [r for r in cruce if (r["mapa"], r["infiltrado"], r["guardias"]) == (mapa, i, g)]
                print(f"  {mapa:<8} infiltrado {i:<12} guardias {g:<13}",
                      *(f"{c} {fmt([r[c] for r in rs]):<14}" for c in ("victoria", "captura", "timeout")))
    print("\n[finales]")
    for r in finales:
        print(" ", *r.values())


def figura():
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    fases = [r for r in leer("fases") if r["variante"] == "ciclos_corte"]
    # el último valor desplaza un poco los puntos para que no se tapen
    series = [("victoria", "Victoria", "#3fae78", "o", 0), ("captura", "Captura", "#b02318", "s", -90),
              ("timeout", "Timeout", "#4a68a8", "^", 90)]
    fig, axs = plt.subplots(1, 2, figsize=(10.5, 4.2), sharey=True, constrained_layout=True)
    for ax, (mapa, nombre) in zip(axs, (("pequeno", "pequeño"), ("mediano", "mediano"))):
        ciclo = EPS_GUARDIAS + EPS_INFILTRADO
        for c in range(CICLOS):
            ax.axvspan(c * ciclo, c * ciclo + EPS_GUARDIAS, color="#e5e7eb", lw=0,
                       label="Aprenden también los guardias" if c == 0 else None)
        eps = sorted({int(r["episodio"]) for r in fases})
        for campo, etiqueta, color, marca, dx in series:
            vals = [[float(r[campo]) for r in fases if r["mapa"] == mapa and int(r["episodio"]) == e] for e in eps]
            ax.plot([e + dx for e in eps], [np.mean(v) for v in vals], marker=marca, ms=7, lw=2, color=color, label=etiqueta,
                    markeredgecolor="white", clip_on=False, zorder=3)
        ax.set_title(f"Mapa {nombre} (radio {RADIO}, {SEMILLAS} semillas)")
        ax.set_xlabel("Episodio de entrenamiento")
        ax.set_xlim(0, CICLOS * ciclo + 150)
        ax.set_ylim(-3, 103)
        ax.set_xticks(range(0, CICLOS * ciclo + 1, 1500))
        ax.grid(True, axis="y", alpha=0.25)
        ax.spines[["top", "right"]].set_visible(False)
    axs[0].set_ylabel("% de partidas de evaluación")
    fig.legend(*axs[0].get_legend_handles_labels(), loc="outside lower center", ncol=4, frameon=False)
    os.makedirs("figuras", exist_ok=True)
    fig.savefig("figuras/fig_coentrenamiento.png", dpi=200)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--figura", action="store_true", help="no entrena: usa los CSV guardados")
    ap.add_argument("--procesos", type=int, default=4)
    a = ap.parse_args()

    if not a.figura:
        os.makedirs(DIR_OUT, exist_ok=True)
        for k, cab in CABECERAS.items():
            if not os.path.exists(ruta(k)):
                anadir(k, [cab])
        hechos = {(r["mapa"], r["variante"], int(r["semilla"])) for r in leer("fases")}
        # primero los trabajos más largos, para repartir mejor
        trabajos = [(m, v, s) for m in ("mediano", "pequeno") for v in VARIANTES for s in range(SEMILLAS)]
        trabajos = [t for t in trabajos if t not in hechos]
        with Pool(a.procesos, maxtasksperchild=1) as pool:
            for n, (args, res) in enumerate(pool.imap_unordered(trabajo, trabajos), 1):
                for k, filas in reversed(list(zip(CABECERAS, res))):   # "fases" al final: marca el trabajo como hecho
                    anadir(k, filas)
                print(f"{n}/{len(trabajos)}", *args, flush=True)
    tablas()
    figura()


if __name__ == "__main__":
    main()
