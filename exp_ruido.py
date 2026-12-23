import os
import random
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

import salvaGuardar
from entorno import CONTINUA, VICTORIA, DERROTA
from mapas import MAPAS
from ia_guardias import IA_GUARDIAS
from q_learning_infiltrado import QLearningAgent

MAPAS_PROBAR = ["pequeno", "mediano"]
PROBS = [0.0, 0.02, 0.05, 0.10, 0.20]
RADIO = 6
SEMILLAS = 5
EVAL_EPS = 100
EVAL_MAX_STEPS = 200


def obtener_agente(mapa):
    ruta = f"saves/{mapa}_astar_r{RADIO}"
    if os.path.exists(ruta + ".pkl"):
        _, agent = salvaGuardar.recuperarObjeto(ruta)
        return agent

    print(f"No existe {ruta}.pkl, entrenando agente base sin ruido...")
    env = MAPAS[mapa]()
    env.set_view_radius(RADIO)
    env.set_guard_ai(IA_GUARDIAS["astar"]())
    env.set_prob_ruido(0.0)
    agent = QLearningAgent(alfa=0.3, gamma=0.99, epsilon=1.0, epsilon_min=0.05, epsilon_decay=0.9995)
    max_s = 80 if mapa == "pequeno" else 160
    _, n_ep, _, _ = agent.train(env, num_eps=5000, max_steps=max_s, convergence="greedy", seed=0)
    os.makedirs("saves", exist_ok=True)
    salvaGuardar.guardarObjeto((n_ep, agent), ruta)
    return agent


def fmt(vals, dec=1):
    v = [x for x in vals if x is not None]
    if not v:
        return "-"
    return f"{np.mean(v):.{dec}f} ± {np.std(v, ddof=1):.{dec}f}"


def main():
    resultados = {m: [] for m in MAPAS_PROBAR}

    print(f"\n{'Mapa':<10} {'Ruido':<7} {'Victoria %':<15} {'Captura %':<15} {'Timeout %':<15} {'Pasos':<15} {'Ruidos/ep':<12}")
    print("-" * 92)

    for mapa in MAPAS_PROBAR:
        agent = obtener_agente(mapa)
        env = MAPAS[mapa]()
        env.set_view_radius(RADIO)
        env.set_guard_ai(IA_GUARDIAS["astar"]())

        for prob in PROBS:
            env.set_prob_ruido(prob)
            wins, caps, tos, pasos_s, ruidos_s = [], [], [], [], []

            for seed in range(SEMILLAS):
                random.seed(seed)
                np.random.seed(seed)
                vic = cap = to = 0
                pasos_ep, ruidos_ep = [], []

                for _ in range(EVAL_EPS):
                    s = env.reset()
                    res, done = CONTINUA, False
                    n_ruidos = 0
                    for t in range(EVAL_MAX_STEPS):
                        s, _, done, res = env.step(agent.choose_action(s, greedy=True))
                        if env.ultimo_ruido is not None:
                            n_ruidos += 1
                        if done:
                            break
                    ruidos_ep.append(n_ruidos)
                    if done and res == VICTORIA:
                        vic += 1
                        pasos_ep.append(t + 1)
                    elif done and res == DERROTA:
                        cap += 1
                    else:
                        to += 1

                wins.append(100.0 * vic / EVAL_EPS)
                caps.append(100.0 * cap / EVAL_EPS)
                tos.append(100.0 * to / EVAL_EPS)
                pasos_s.append(float(np.mean(pasos_ep)) if pasos_ep else None)
                ruidos_s.append(float(np.mean(ruidos_ep)))

            print(f"{mapa:<10} {prob:<7.2f} {fmt(wins):<15} {fmt(caps):<15} {fmt(tos):<15} {fmt(pasos_s):<15} {fmt(ruidos_s):<12}")
            resultados[mapa].append((
                prob,
                np.mean(wins), np.std(wins, ddof=1),
                np.mean(caps), np.std(caps, ddof=1),
            ))

    # Generar gráfica
    os.makedirs("figuras", exist_ok=True)
    fig, axs = plt.subplots(1, len(MAPAS_PROBAR), figsize=(10.5, 4.2), constrained_layout=True)
    for ax, mapa in zip(axs, MAPAS_PROBAR):
        datos = resultados[mapa]
        xs = [d[0] for d in datos]
        ax.errorbar(xs, [d[1] for d in datos], yerr=[d[2] for d in datos],
                    marker="o", capsize=3, color="#2e8b57", label="Victoria %")
        ax.errorbar(xs, [d[3] for d in datos], yerr=[d[4] for d in datos],
                    marker="o", capsize=3, color="#c0392b", label="Captura %")
        ax.set_title(f"Mapa {mapa} (radio {RADIO}, 5 semillas)")
        ax.set_xlabel("Probabilidad de ruido por paso")
        ax.set_ylabel("% de episodios")
        ax.set_ylim(-5, 105)
        ax.grid(True, alpha=0.25)
        ax.legend()

    ruta_fig = "figuras/fig_ruido.png"
    fig.savefig(ruta_fig, dpi=200)
    print(f"\nGráfica guardada en: {ruta_fig}")

if __name__ == "__main__":
    main()