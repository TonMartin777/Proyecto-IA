# main.py
from mapa import crear_mapa_pequeno
from q_learning_infiltrado import QLearningAgent
import salvaGuardar
from os import path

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
    env = crear_mapa_pequeno()
    env.set_view_radius(6)

    hay_sol = hay_solucion(env)
    print("Pasos mínimos con solución:", hay_sol)

    recuperar_agente, guardar_agente = True, True

    if recuperar_agente and path.exists("agent.pkl"):
        (eps_total, agent) = salvaGuardar.recuperarObjeto("agent")
    else:
        eps_total = 0
        agent = QLearningAgent(alfa=0.3, gamma=0.99, epsilon=1.0, epsilon_min=0.05, epsilon_decay=0.999) 

    # Limite de episodios nuevos
    num_eps_add = 5000
    steps, n_ep, converged, wins = agent.train(env, num_eps_add, max_steps = 80, convergence="greedy", seed=0)

    # Añadimos la cantidad de episodios nuevos ejecutados
    eps_total += n_ep

    if guardar_agente:
        salvaGuardar.guardarObjeto((eps_total, agent), "agent")

    print("Episodios:", eps_total, "| converge:", converged)
    print("Victorias:", wins)

    path, win = agent.greedy_path(env)
    print("Llega a la meta:", win, "| pasos:", len(path) - 1, "| último estado:", path[-1])

    env.run_simulation(agent)