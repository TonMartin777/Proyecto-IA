import random
import numpy as np

from entorno import CONTINUA, VICTORIA, DERROTA

class QLearningAgent:
    # los valores habrá que cambiarlos
    # patience es el número de episodios que tiene que converger para considerar que ha convergido
    # delta es el valor mínimo de cambio en la Q-table para considerar que ha convergido
    def __init__(self, n_actions = 5, alfa = 0.3, gamma = 0.99, epsilon = 1.0, epsilon_min=0.05, epsilon_decay=0.9995, patience = 50, delta = 1e-2):
        self.n_actions = n_actions
        self.alfa = alfa
        self.gamma = gamma
        self.epsilon = epsilon
        self.epsilon_min = epsilon_min
        self.epsilon_decay = epsilon_decay
        self.patience = patience
        self.delta = delta
        self.q_table = {}

    # función que inicializa y crea una fila de la Q-table para un estado 
    # inicialización con ceros
    def q_row(self, state):
        if state not in self.q_table:
            self.q_table[state] = np.zeros(self.n_actions)
        return self.q_table[state]

    # función que elige una acción desde un estado dado
    # greedy será True si queremos que el agente elija la acción con mayor 
    # valor Q, y False si queremos que use un factor de aleatoriedad para elegir una acción
    def choose_action(self, state, greedy = False):
        row = self.q_row(state)
        # random.random() genera un número aleatorio entre 0 y 1, 
        # si es menor que epsilon, elegimos una acción aleatoria
        if not greedy and random.random() < self.epsilon:
            return random.randrange(self.n_actions)

        if greedy:
            return int(np.argmax(row))

        best = np.flatnonzero(row == row.max())
        return int(random.choice(best))

    # función que actualiza la Q-table usando la ecuación de Bellman
    def update(self, state, action, reward, next_state, done):
        row = self.q_row(state)
        if done:
            target = reward
        else:
            next_row = self.q_row(next_state)
            target = reward + self.gamma * next_row.max()
        
        old = row[action]
        row[action] = old + self.alfa*(target - old)

        return abs(row[action] - old)

    # función que sigue la política greedy todo el camino
    # devuelve el camino y TRUE si el resultado es victoria para el infiltrado
    # De nuevo, el valor del parámetro puede que hay que cambiarlo
    def greedy_path(self, env, max_steps = 100):
        state = env.reset()
        path, resultado = [state], CONTINUA # estado inicial

        for step in range(max_steps):
            action = self.choose_action(state, greedy = True)
            next_state, reward, done, resultado = env.step(action)
            path.append(next_state)
            state = next_state
            if done: break

        return path, resultado == VICTORIA

    # 
    # 
    def train(self, env, num_eps = 5000, max_steps = 100, convergence = "greedy", seed = None):
        """ 
        función que entrena al agente usando Q-learning \n
        Para evaluar la convergencia hay dos métodos: greedy y delta 
        """

        if convergence not in ("greedy", "delta"):
            raise ValueError("convergence debe ser 'greedy' o 'delta'")
        
        if seed is not None:
            random.seed(seed)

        steps_per_episode = []
        converged = False
        stable = 0 # número de episodios consecutivos que ha convergido
        last_path = None
        wins = 0

        for ep in range(num_eps):
            state = env.reset()
            max_delta = 0.0

            for t in range(max_steps):
                action = self.choose_action(state)
                next_state, reward, done, resultado = env.step(action)

                timeout = (not done) and t == max_steps - 1
                if timeout:
                    reward -= 50 

                max_delta = max(max_delta, self.update(state, action, reward, next_state, done or timeout))
                state = next_state
                if done:
                    if resultado == VICTORIA:
                        wins += 1
                    break
            

            steps_per_episode.append(t + 1)
            self.epsilon = max(self.epsilon_min, self.epsilon * self.epsilon_decay)

            # Muestra el progreso en terminal, para asegurarnos de que esta avanzando
            if (ep + 1) % 1000 == 0:
                print(f"Episodio {ep + 1}/{num_eps} | Victorias: {wins} | Epsilon: {self.epsilon:.3f}")

            # -- convergencia --
            if convergence == "delta":
                stable = stable + 1 if max_delta < self.delta else 0
            else:
                path, win = self.greedy_path(env, max_steps)
                if win and path == last_path:
                    stable = stable + 1
                else:
                    stable = 0
                last_path = path if win else None

            if stable >= self.patience:
                converged = True
                break

        return steps_per_episode, ep + 1, converged, wins