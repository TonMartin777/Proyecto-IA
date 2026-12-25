""" 
Script principal.
Pregunta por consola el mapa, el tipo de guardias, quién controla al infiltrado
y el radio de visión; entrena lo que haga falta y abre la simulación.
"""
import os
import random
import sys
import salvaGuardar
from mapas import MAPAS
from ia_guardias import IA_GUARDIAS
from q_learning_infiltrado import QLearningAgent
from coentrenamiento import coentrenar, evaluar


class RandomAgent:
    """ Infiltrado que se mueve al azar (sirve como referencia para comparar). """
    
    def __init__(self, n_actions=5):
        self.n_actions = n_actions

    def choose_action(self, state, greedy=False):
        return random.randrange(self.n_actions)

def elegir_opcion(titulo, opciones):
    
    """ Muestra un menú numerado y devuelve la opción elegida. """
    lista = list(opciones)
    print(f"\n{titulo}:")
    for i, op in enumerate(lista, 1):
        print(f"  {i}. {op}")
    sel = input(f"Elige [1-{len(lista)}] (Enter = 1): ").strip()
    idx = int(sel) - 1 if sel.isdigit() and 1 <= int(sel) <= len(lista) else 0
    return lista[idx]


def pedir_int(mensaje, defecto):
    """ Pide un entero; si la entrada no es un número, usa el valor por defecto. """
    val = input(f"{mensaje} (Enter = {defecto}): ").strip()
    return int(val) if val.isdigit() else defecto

def pedir_float(mensaje, defecto):
    val = input(f"{mensaje} (Enter = {defecto}): ").strip()
    try:
        return float(val)
    except ValueError:
        return defecto

def hay_solucion(env, T=300):
    """ Comprueba si el mapa se puede superar en T pasos como máximo.
        Devuelve el número mínimo de pasos, o None si no hay solución.
        Supone que los guardias se mueven siempre igual. """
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

def preparar_coentrenamiento(env, mapa_nombre, radio):
    """ Carga o entrena a la vez al infiltrado y a los guardias. Se guardan juntos
        en un solo archivo, aparte de los entrenados por separado.
        Devuelve (guardia, infiltrado). """
    ruta = f"saves/coentrenado_{mapa_nombre}_r{radio}"
    modo = "Entrenar desde cero"
    if os.path.exists(ruta + ".pkl"):
        modo = elegir_opcion(f"Se encontró una pareja guardada ({ruta}.pkl)",
                             ["Usar tal cual", "Seguir entrenando", "Entrenar desde cero"])

    if modo == "Entrenar desde cero":
        eps_total, agent, guardia = 0, QLearningAgent(), IA_GUARDIAS["qlearning"]()
    else:
        eps_total, agent, guardia = salvaGuardar.recuperarObjeto(ruta)
        print(f"Pareja cargada ({eps_total} episodios previos).")

    if modo != "Usar tal cual":
        num_eps = pedir_int("Episodios a entrenar", 8000)
        max_steps = pedir_int("Máximo de pasos por episodio", 80)
        victorias = coentrenar(env, agent, guardia, num_eps=num_eps, max_steps=max_steps)
        eps_total += num_eps
        salvaGuardar.guardarObjeto((eps_total, agent, guardia), ruta)
        print(f"Episodios totales: {eps_total} | Victorias entrenando: {victorias}/{num_eps}")

    v, c, to = evaluar(env, agent, guardia, num_eps=100)
    print(f"Evaluación (100 partidas): {v} victorias, {c} capturas, {to} timeouts")
    return guardia, agent

if __name__ == "__main__":
    os.makedirs("saves", exist_ok=True)

    # Configuración
    mapa_nombre = elegir_opcion("Mapa", MAPAS.keys())
    guardia_nombre = elegir_opcion("IA de los guardias", IA_GUARDIAS.keys())
    infiltrado_nombre = elegir_opcion("IA del infiltrado", ["qlearning", "manual", "random"])
    radio = pedir_int("\nRadio de visión de los guardias", 6)

    env = MAPAS[mapa_nombre]()
    env.set_view_radius(radio)
    prob_ruido = pedir_float("Probabilidad de ruido del infiltrado [0.0 - 1.0]", 0.05)
    env.set_prob_ruido(prob_ruido)

    agent = None
    coentrenados = False
    if guardia_nombre == "qlearning" and infiltrado_nombre == "qlearning":
        coentrenados = elegir_opcion("Entrenamiento", ["Por separado", "Coentrenamiento"]) == "Coentrenamiento"

    if coentrenados:
        guardia, agent = preparar_coentrenamiento(env, mapa_nombre, radio)
    elif guardia_nombre == "qlearning":
        ruta_g = f"saves/guardias_{mapa_nombre}_r{radio}"
        if os.path.exists(ruta_g + ".pkl"):
            modo_g = elegir_opcion("Guardias guardados",
                                ["Usar tal cual", "Seguir entrenando", "Entrenar desde cero"])
        else:
            modo_g = "Entrenar desde cero"

        if modo_g == "Usar tal cual" or modo_g == "Seguir entrenando":
            guardia = salvaGuardar.recuperarObjeto(ruta_g)
        else:
            guardia = IA_GUARDIAS["qlearning"]()

        if modo_g != "Usar tal cual":
            ruta_inf = f"saves/{mapa_nombre}_astar_r{radio}"
            if not os.path.exists(ruta_inf + ".pkl"):
                sys.exit(f"Falta {ruta_inf}.pkl: entrena antes al infiltrado contra guardias A*.")
            _, inf = salvaGuardar.recuperarObjeto(ruta_inf)
            n = pedir_int("Episodios a entrenar los guardias", 3000)
            ms = pedir_int("Pasos máximos por episodio", 80)
            capturas = guardia.train(env, inf, num_eps=n, max_steps=ms)
            salvaGuardar.guardarObjeto(guardia, ruta_g)
            print(f"Capturas: {capturas}/{n}")

        guardia.entrenando = False
    else:
        guardia = IA_GUARDIAS[guardia_nombre]()
    env.set_guard_ai(guardia)

    # Entrenamiento del infiltrado
    if infiltrado_nombre == "qlearning" and not coentrenados:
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
                agent = QLearningAgent(alfa=0.3, gamma=0.99, epsilon=1.0, epsilon_min=0.05)
        else:
            modo = "Entrenar desde cero"
            agent = QLearningAgent(alfa=0.3, gamma=0.99, epsilon=1.0, epsilon_min=0.05)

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