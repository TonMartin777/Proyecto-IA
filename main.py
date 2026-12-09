import os
import random
import salvaGuardar
from mapas import MAPAS
from ia_guardias import IA_GUARDIAS
from q_learning_infiltrado import QLearningAgent

class RandomAgent:
    def __init__(self, n_actions=5):
        self.n_actions = n_actions

    def choose_action(self, state, greedy=False):
        return random.randrange(self.n_actions)


def elegir_opcion(titulo, opciones):
    lista = list(opciones)
    print(f"\n{titulo}:")
    for i, op in enumerate(lista, 1):
        print(f"  {i}. {op}")
    sel = input(f"Elige [1-{len(lista)}] (Enter = 1): ").strip()
    idx = int(sel) - 1 if sel.isdigit() and 1 <= int(sel) <= len(lista) else 0
    return lista[idx]

def pedir_int(mensaje, defecto):
    val = input(f"{mensaje} (Enter = {defecto}): ").strip()
    return int(val) if val.isdigit() else defecto

def hay_solucion(env, T=300):
    # visión de cada instante, simulando solo a los guardias
    env.reset()
    vis = []
    for _ in range(T):
        env.update_enemy_patrols()
        vis.append(env.calculate_vision_cones())
    env.reset()

    frontier = {env.infiltrado.start}
    for t in range(T):
        nxt = set()
        for (x, y) in frontier:
            for dx, dy in env.ACCIONES.values():
                nx, ny = x + dx, y + dy
                if not (0 <= nx < env.width and 0 <= ny < env.height) or (nx, ny) in env.obstacles:
                    nx, ny = x, y                      # movimiento bloqueado: se queda
                if (nx, ny) in vis[t]:
                    continue                           # lo ven: captura
                if (nx, ny) == env.goal_pos:
                    return t + 1                       # nº mínimo de pasos
                nxt.add((nx, ny))
        frontier = nxt
    return None

if __name__ == "__main__":
    os.makedirs("saves", exist_ok=True)

    # Configuración
    mapa_nombre = elegir_opcion("Mapa", MAPAS.keys())
    guardia_nombre = elegir_opcion("IA de los guardias", IA_GUARDIAS.keys())
    infiltrado_nombre = elegir_opcion("IA del infiltrado", ["qlearning", "manual", "random"])
    radio = pedir_int("\nRadio de visión de los guardias", 6)

    env = MAPAS[mapa_nombre]()
    env.set_guard_ai(IA_GUARDIAS[guardia_nombre]())
    env.set_view_radius(radio)

    agent = None

    # Entrenamiento del infiltrado
    if infiltrado_nombre == "qlearning":
        nombre_save = f"saves/{mapa_nombre}_{guardia_nombre}_r{radio}"
        eps_total = 0

        if os.path.exists(nombre_save + ".pkl"):
            modo = elegir_opcion(
                f"Se encontró un agente guardado ({nombre_save}.pkl)",
                ["Cargar y simular directamente", "Cargar y seguir entrenando", "Entrenar desde cero"]
            )
            if modo != "Entrenar desde cero":
                eps_total, agent = salvaGuardar.recuperarObjeto(nombre_save)
                print(f"Agente cargado ({eps_total} episodios previos).")
            else:
                agent = QLearningAgent(alfa=0.3, gamma=0.99, epsilon=1.0, epsilon_min=0.05, epsilon_decay=0.999)
        else:
            modo = "Entrenar desde cero"
            agent = QLearningAgent(alfa=0.3, gamma=0.99, epsilon=1.0, epsilon_min=0.05, epsilon_decay=0.999)

        if modo != "Cargar y simular directamente":
            num_eps = pedir_int("Episodios a entrenar", 5000)
            max_steps = pedir_int("Máximo de pasos por episodio", 80)
            steps, n_ep, converged, wins = agent.train(
                env, num_eps=num_eps, max_steps=max_steps, convergence="greedy", seed=0
            )
            eps_total += n_ep
            salvaGuardar.guardarObjeto((eps_total, agent), nombre_save)
            print(f"Episodios totales: {eps_total} | Converge: {converged} | Victorias: {wins}")

        camino, win = agent.greedy_path(env, max_steps=200)
        print(f"Llega a la meta: {win} | Pasos: {len(camino) - 1} | Último estado: {camino[-1]}")

    elif infiltrado_nombre == "random":
        agent = RandomAgent()

    # Iniciar simulación
    env.run_simulation(agent)