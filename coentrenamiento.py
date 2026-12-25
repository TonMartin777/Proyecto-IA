"""
Coentrenamiento: el infiltrado y los guardias Q-learning aprenden en las mismas
partidas. El infiltrado aprende siempre; los guardias, solo al principio de cada ciclo.
Si aprenden siempre los dos, los guardias cambian de ruta antes de que el infiltrado
aprenda a superarlos, y este acaba dando vueltas sin llegar a la meta.
"""

from entorno import CONTINUA, VICTORIA, DERROTA


def evaluar(env, infiltrado, guardia, num_eps=20, max_steps=200):
    """ Juega partidas sin que aprenda ninguno de los dos.
        Devuelve el número de (victorias, capturas, timeouts). """
    entrenando = guardia.entrenando
    guardia.entrenando = False
    env.set_guard_ai(guardia)

    cuenta = {VICTORIA: 0, DERROTA: 0, CONTINUA: 0}
    for _ in range(num_eps):
        estado, resultado = env.reset(), CONTINUA
        for _ in range(max_steps):
            accion = infiltrado.choose_action(estado, greedy=True)
            estado, _, done, resultado = env.step(accion)
            if done:
                break
        cuenta[resultado] += 1

    guardia.entrenando = entrenando
    return cuenta[VICTORIA], cuenta[DERROTA], cuenta[CONTINUA]


def coentrenar(env, infiltrado, guardia, num_eps=8000, max_steps=80,
               eps_ciclo=3000, parte_guardias=0.2):
    """ Entrena a los dos agentes y devuelve las victorias del infiltrado.
        Divide el entrenamiento en ciclos de unos `eps_ciclo` episodios. En la primera
        parte de cada ciclo (`parte_guardias`) aprenden los dos; en el resto, los
        guardias quedan congelados y solo aprende el infiltrado.
        Un timeout solo corta la partida, sin castigo: el estado no incluye el tiempo,
        así que el castigo caería en la casilla donde estuviera, aunque fuera buena.
        Al acabar cada fase muestra una evaluación sin aprendizaje. """
    env.set_guard_ai(guardia)
    # ciclos completos, para terminar siempre con la fase del infiltrado
    ciclos = max(1, round(num_eps / eps_ciclo))
    victorias = 0

    def aprenden_guardias(ep):
        return ep * ciclos % num_eps < parte_guardias * num_eps

    for ep in range(num_eps):
        guardia.entrenando = aprenden_guardias(ep)
        estado, done = env.reset(), False

        for _ in range(max_steps):
            accion = infiltrado.choose_action(estado)
            # los guardias actualizan su Q-table dentro de step()
            siguiente, recompensa, done, resultado = env.step(accion)
            infiltrado.update(estado, accion, recompensa, siguiente, done)
            estado = siguiente
            if done:
                victorias += resultado == VICTORIA
                break

        if not done:    # en un timeout, step() no avisa a los guardias
            guardia.fin_episodio(env, CONTINUA)

        infiltrado.epsilon = max(infiltrado.epsilon_min,
                                 infiltrado.epsilon * infiltrado.epsilon_decay)

        if ep + 1 == num_eps or aprenden_guardias(ep + 1) != guardia.entrenando:
            fase = "guardias" if guardia.entrenando else "infiltrado"
            v, c, to = evaluar(env, infiltrado, guardia)
            print(f"Episodio {ep + 1}/{num_eps} | Tras la fase de {fase}: "
                  f"{v} victorias, {c} capturas, {to} timeouts")

    guardia.entrenando = False
    return victorias
