"""
IA's para los guardias.
"""

import heapq
import numpy as np
import random
from entorno import VICTORIA, DERROTA, CONTINUA


class GuardiaAStar:
    
    def heuristic(self, a, b):
        """ Distancia de Chebyshev. """
        return max(abs(a[0] - b[0]), abs(a[1] - b[1]))

    def astar(self, env, start, goal):
        """ Devuelve la ruta A*. Si y esta cacheada, devuelve la cache"""
        clave = (start, goal)
        if clave not in env._ruta_cache:
            env._ruta_cache[clave] = self.calcular_astar(env, start, goal)
        ruta = env._ruta_cache[clave]
        return None if ruta is None else list(ruta)
    
    def calcular_astar(self, env, start, goal):
        """ Algoritmo A* para buscar el camino más corto hasta un waypoint.
            Devuelve la lista de casillas, si ya está en el waypoint devuelve una 
            lista vacía y None si no hay camino. """
        if start == goal:
            return []

        def walkable(x, y):
            return 0 <= x < env.width and 0 <= y < env.height and (x, y) not in env.obstacles

        if not walkable(*goal):
            return None

        moves = [
            (1, 0, 1), (-1, 0, 1), (0, 1, 1), (0, -1, 1),
            (1, 1, 1), (1, -1, 1), (-1, 1, 1), (-1, -1, 1)
        ]
        open_heap = [(self.heuristic(start, goal), 0, start)]
        came_from, g_score, closed = {}, {start: 0}, set()

        while open_heap:
            _, g, current = heapq.heappop(open_heap)
            if current in closed:
                continue
            if current == goal:
                path = []
                while current != start:
                    path.append(current)
                    current = came_from[current]
                path.reverse()
                return path

            closed.add(current)
            cx, cy = current
            for dx, dy, cost in moves:
                nx, ny = cx + dx, cy + dy
                if not walkable(nx, ny) or (nx, ny) in closed:
                    continue
                if dx != 0 and dy != 0:
                    if not walkable(cx + dx, cy) or not walkable(cx, cy + dy):
                        continue
                new_g = g + cost
                if new_g < g_score.get((nx, ny), float('inf')):
                    g_score[(nx, ny)] = new_g
                    came_from[(nx, ny)] = current
                    heapq.heappush(open_heap, (new_g + self.heuristic((nx, ny), goal), new_g, (nx, ny)))
        return None

    
    def mover(self, enemy, env):
        """ Avanza al guardia; si hay ruido, todos acuden en modo alerta (x2). """
        if env.ultimo_ruido is not None:
            ruta_alerta = self.astar(env, enemy['pos'], env.ultimo_ruido)
            if ruta_alerta:
                enemy['path'] = ruta_alerta
                enemy['alerta'] = True

        route = enemy['patrol_route']
        path = enemy.setdefault('path', [])

        if not path and not route:
            enemy['alerta'] = False
            return

        if not path:
            enemy['alerta'] = False
            for _ in range(len(route)):
                if enemy['pos'] == route[enemy['patrol_index']]:
                    enemy['patrol_index'] = (enemy['patrol_index'] + 1) % len(route)
                new_path = self.astar(env, enemy['pos'], route[enemy['patrol_index']])
                if new_path:
                    enemy['path'] = path = new_path
                    break
                enemy['patrol_index'] = (enemy['patrol_index'] + 1) % len(route)

        if not path:
            return

        pasos = 2 if enemy.get('alerta', False) else 1
        for _ in range(pasos):
            if not path:
                enemy['alerta'] = False
                break
            next_x, next_y = path[0]
            ex, ey = enemy['pos']
            if 0 <= next_x < env.width and 0 <= next_y < env.height and (next_x, next_y) not in env.obstacles:
                path.pop(0)
                enemy['dir'] = (next_x - ex, next_y - ey)
                enemy['pos'] = (next_x, next_y)
            else:
                enemy['path'] = []
                enemy['alerta'] = False
                break


class GuardiaEstatico:
    """ Guardia estático. """
    def mover(self, enemy, env):
        pass


class GuardiaQLearning(GuardiaAStar):
    """ El q-learning escoge el waypoint destino. """

    def __init__(self, alfa=0.1, gamma=0.95, epsilon=1.0, epsilon_min=0.05,
                epsilon_decay=0.999, coste_paso=-0.1, entrenando=False):
        self.alfa = alfa
        self.gamma = gamma
        self.epsilon = epsilon
        self.epsilon_min = epsilon_min
        self.epsilon_decay = epsilon_decay
        self.coste_paso = coste_paso
        self.entrenando = entrenando
        self.q = {}
        self.wps = None

    
    def q_row(self, s):
        """ función para la inicialización del estado en la tabla a ceros """
        if s not in self.q:
            self.q[s] = np.zeros(len(self.wps))
        return self.q[s]

    
    def _init(self, enemy, env):
        """ función que construye la lista de waypoints, si el guardia no tiene
             uno asignado, le pone el más cercano a su posición inicial """
        if self.wps is None:
            self.wps = sorted({p for e in env.enemies for p in e['patrol_route']})
        if 'wp' not in enemy:    # waypoint más cercano a su posición inicial
            pos = enemy['pos']
            enemy['wp'] = min(range(len(self.wps)),
                              key=lambda i: env.manhattan(pos, self.wps[i]))
            enemy['pend'] = None

    
    def choose_action(self, s):
        """función de política de decisión"""
        row = self.q_row(s)
        if self.entrenando and random.random() < self.epsilon:
            return random.randrange(len(self.wps))
        return int(random.choice(np.flatnonzero(row == row.max())))

    
    def update(self, enemy, s_next, recompensa_final=0.0, done=False):
        """actualiza Q-table"""
        p = enemy.get('pend')
        if p is None or not self.entrenando:
            return
        R = p['R'] + recompensa_final
        if done:
            target = R
        else:
            target = R + self.gamma ** p['k'] * self.q_row(s_next).max()
        row = self.q_row(p['s'])
        row[p['a']] += self.alfa * (target - row[p['a']])

    """función para mover el guardia:
        - si no tiene ruta: no hace nada
        - si no tiene path: ha llegado al destino y elige un nuevo waypoint """
    def mover(self, enemy, env):
        if not enemy['patrol_route']:
            return                                   # guardia estático
        self._init(enemy, env)

        if not enemy.get('path'):                    # ha llegado: decide nuevo destino
            s = (enemy['id'], enemy['wp'])
            self.update(enemy, s)                    # cierra la decisión anterior
            a = self.choose_action(s)
            enemy['wp'] = a
            enemy['pend'] = {'s': s, 'a': a, 'R': 0.0, 'k': 0}
            enemy['path'] = self.astar(env, enemy['pos'], self.wps[a]) or []

        p = enemy['pend']
        p['R'] += self.coste_paso
        p['k'] += 1

        path = enemy['path']
        if not path:
            return
        nx, ny = path[0]
        ex, ey = enemy['pos']
        if (nx, ny) in env.obstacles:
            enemy['path'] = []
            return
        path.pop(0)
        enemy['dir'] = (nx - ex, ny - ey)
        enemy['pos'] = (nx, ny)

    
    def fin_episodio(self, env, resultado):
        """función que llama el entorno al acabar la partida"""

        # DERROTA = capturaron al infiltrado (bien para los guardias)
        r = {DERROTA: 100.0, VICTORIA: -100.0}.get(resultado, 0.0)
        for e in env.enemies:
            if e.get('pend') is not None:
                self.update(e, None, r, done=True)
                e['pend'] = None
        if self.entrenando:
            self.epsilon = max(self.epsilon_min, self.epsilon * self.epsilon_decay)

    
    def train(self, env, infiltrado, num_eps=3000, max_steps=80):
        """función para entrenar el agente"""
        
        self.entrenando = True
        env.set_guard_ai(self)
        capturas = 0
        for ep in range(num_eps):
            estado = env.reset()
            resultado = CONTINUA
            for _ in range(max_steps):
                accion = infiltrado.choose_action(estado, greedy=True)
                estado, _, done, resultado = env.step(accion)
                if done:
                    break
            if resultado == CONTINUA:          # timeout: cierra la decisión pendiente
                self.fin_episodio(env, CONTINUA)
            capturas += resultado == DERROTA
            if (ep + 1) % 500 == 0:
                print(f"Ep {ep+1}/{num_eps} | capturas: {capturas} | eps: {self.epsilon:.3f}")
        self.entrenando = False
        return capturas
    
IA_GUARDIAS = {
    "astar": GuardiaAStar,
    "estatico": GuardiaEstatico,
    "qlearning": GuardiaQLearning,
}