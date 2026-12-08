import pygame
import random
import sys
import math
import copy

from collections import deque
from infiltrado import Infiltrado

# --- CONFIGURACIÓN GRÁFICA ---
CELL_SIZE = 20  
COLS = 60       
ROWS = 30       
WIDTH = COLS * CELL_SIZE
HEIGHT = ROWS * CELL_SIZE

# Colores (R, G, B)
WHITE = (240, 240, 240)
BLACK = (40, 40, 40)
GRAY = (200, 200, 200)
BLUE = (50, 100, 255)
RED = (220, 50, 50)
YELLOW = (255, 215, 0)
VISION_COLOR = (0, 180, 150, 90) 

# Resultados del step
CONTINUA, VICTORIA, DERROTA = 2, 0, 1

class GameEnvironment:
    def __init__(self, width, height):
        self.width = width
        self.height = height
        self.infiltrado = None
        self.goal_pos = None
        self.obstacles = set()
        self.enemies = []
        self._enemigos_inicio = []
        self.vision_cells = set()  
        self._vision_cache = {}  
        self.view_radius = 18
        self.dist_bfs = {}

    def set_view_radius(self, radius):
        self.view_radius = radius
        self._vision_cache.clear()

    def set_agent(self, x, y):
        self.infiltrado = Infiltrado(x, y)

    def set_goal(self, x, y):
        self.goal_pos = (x, y)
        self._precalcular_bfs()

    def add_enemy(self, x, y, dx=0, dy=1, patrol_route=None):
        self.enemies.append({
            'pos': (x, y), 
            'dir': (dx, dy),
            'patrol_route': patrol_route if patrol_route else [],
            'patrol_index': 0
        })

    def add_obstacle_rect(self, start_x, start_y, width, height):
        for x in range(start_x, start_x + width):
            for y in range(start_y, start_y + height):
                self.obstacles.add((x, y))
        if self.goal_pos:
            self._precalcular_bfs()

    def _precalcular_bfs(self):
        self.dist_bfs = {self.goal_pos: 0}
        cola = deque([self.goal_pos])
        while cola:
            cx, cy = cola.popleft()
            d = self.dist_bfs[(cx, cy)]
            for dx, dy in [(0, -1), (0, 1), (-1, 0), (1, 0)]:
                nx, ny = cx + dx, cy + dy
                if 0 <= nx < self.width and 0 <= ny < self.height:
                    if (nx, ny) not in self.obstacles and (nx, ny) not in self.dist_bfs:
                        self.dist_bfs[(nx, ny)] = d + 1
                        cola.append((nx, ny))

    def guardar_inicio(self):
        self._enemigos_inicio = copy.deepcopy(self.enemies)

    def get_estado(self):
        x, y = self.infiltrado.pos
        return (x, y, tuple((e['pos'], e['dir']) for e in self.enemies))

    def reset(self):
        self.infiltrado.reset()
        self.enemies = copy.deepcopy(self._enemigos_inicio)
        self.vision_cells = self.calculate_vision_cones()
        return self.get_estado()

    
    def has_line_of_sight(self, x0, y0, x1, y1):
        dx = abs(x1 - x0)
        dy = abs(y1 - y0)
        sx = 1 if x0 < x1 else -1
        sy = 1 if y0 < y1 else -1
        err = dx - dy

        while True:
            if (x0, y0) in self.obstacles:
                return False
            if x0 == x1 and y0 == y1:
                break
            e2 = 2 * err
            if e2 > -dy:
                err -= dy
                x0 += sx
            if e2 < dx:
                err += dx
                y0 += sy
        return True

    def _compute_vision_cones(self):
        vision_cells = set()
        VIEW_RADIUS = self.view_radius
        FOV_ANGLE = math.radians(60) 
        HALF_FOV = FOV_ANGLE / 2

        for enemy in self.enemies:
            ex, ey = enemy['pos']
            dx, dy = enemy['dir']
            enemy_angle = math.atan2(dy, dx)

            for y in range(max(0, ey - VIEW_RADIUS), min(self.height, ey + VIEW_RADIUS + 1)):
                for x in range(max(0, ex - VIEW_RADIUS), min(self.width, ex + VIEW_RADIUS + 1)):
                    if x == ex and y == ey:
                        continue
                    
                    dist = math.hypot(x - ex, y - ey)
                    
                    # 1. Filtro inicial amplio por distancia máxima
                    if dist <= VIEW_RADIUS:
                        cell_angle = math.atan2(y - ey, x - ex)
                        angle_diff = abs(math.atan2(math.sin(cell_angle - enemy_angle), 
                                                    math.cos(cell_angle - enemy_angle)))
                        
                        # 2. Comprobar si está dentro del abanico angular
                        if angle_diff <= HALF_FOV:
                            
                            # 3. EL REDONDEO: Reducir el alcance efectivo en los bordes del cono.
                            # Si el ángulo se acerca al límite (HALF_FOV), el radio permitido es menor.
                            # math.cos( (angle_diff / HALF_FOV) * (math.pi / 2) ) crea una curva suave.
                            effective_radius = VIEW_RADIUS * math.cos((angle_diff / HALF_FOV) * (math.pi / 2))
                            
                            if dist <= effective_radius:
                                if self.has_line_of_sight(ex, ey, x, y):
                                    vision_cells.add((x, y))
        return vision_cells

    def calculate_vision_cones(self):
        key = tuple((e['pos'], e['dir']) for e in self.enemies)
        if key not in self._vision_cache:
            self._vision_cache[key] = self._compute_vision_cones()
        return self._vision_cache[key]

    def heuristic(self, a, b):
        #Distancia de Chebyshev
        return max(abs(a[0] - b[0]), abs(a[1] - b[1]))

    def astar(self, start, goal):
        # Devuelve la lista de celdas desde start (sin incluirla) hasta goal (incluida).
        # Devuelve None si no existe camino.
        import heapq

        if start == goal:
            return []

        # Un set permite comprobar muros en tiempo constante
        walls = set(self.obstacles)

        def walkable(x, y):
            return 0 <= x < self.width and 0 <= y < self.height and (x, y) not in walls

        if not walkable(*goal):
            return None

        # Movimientos posibles: (dx, dy, coste)
        moves = [
            (1, 0, 1), (-1, 0, 1), (0, 1, 1), (0, -1, 1),
            (1, 1, 1), (1, -1, 1),
            (-1, 1, 1), (-1, -1, 1)
        ]

        # Cola de prioridad con tuplas (f, g, celda): f = g + heurística
        open_heap = [(self.heuristic(start, goal), 0, start)]
        #Dicccionario para reconstruir el camino
        came_from = {}
        #Diccionario con el mejor coste conocido para llegar a una celda
        g_score = {start: 0}
        #Celdas exploradas del todo
        closed = set()

        while open_heap:
            _, g, current = heapq.heappop(open_heap)

            if current in closed:
                continue

            # Si llegamos a la meta, reconstruimos el camino hacia atrás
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

                # En diagonal, las dos celdas laterales deben estar libres
                # para no "cortar la esquina" de un muro
                if dx != 0 and dy != 0:
                    if not walkable(cx + dx, cy) or not walkable(cx, cy + dy):
                        continue

                new_g = g + cost
                if new_g < g_score.get((nx, ny), float('inf')):
                    g_score[(nx, ny)] = new_g
                    came_from[(nx, ny)] = current
                    heapq.heappush(open_heap, (new_g + self.heuristic((nx, ny), goal), new_g, (nx, ny)))

        return None

    def update_enemy_patrols(self):
        for enemy in self.enemies:
            if not enemy['patrol_route']:
                continue # Si no tiene ruta de patrulla, se queda quieto (puede rotar si se desea)

            route = enemy['patrol_route']

            # Camino pendiente calculado por A*, si no existe crea la clave del diccionario con un camino vacío
            path = enemy.setdefault('path', [])

            # Si no queda camino, se busca el siguiente punto de la ruta y se calcula con A*
            if not path:
                for _ in range(len(route)):
                    # Si el enemigo ya está en el punto destino, cambia al siguiente punto
                    if enemy['pos'] == route[enemy['patrol_index']]:
                        enemy['patrol_index'] = (enemy['patrol_index'] + 1) % len(route)

                    new_path = self.astar(enemy['pos'], route[enemy['patrol_index']])
                    if new_path:
                        enemy['path'] = path = new_path
                        break

                    # Si el punto es inalcanzable, se prueba con el siguiente de la ruta
                    enemy['patrol_index'] = (enemy['patrol_index'] + 1) % len(route)

            if not path:
                continue

            # Siguiente paso del camino
            next_x, next_y = path[0]
            ex, ey = enemy['pos']

            # Verificar que el paso sigue siendo válido; si no, se recalcula el camino en el próximo turno
            if 0 <= next_x < self.width and 0 <= next_y < self.height and (next_x, next_y) not in self.obstacles:
                path.pop(0)
                enemy['dir'] = (next_x - ex, next_y - ey) # La visión se alinea con el movimiento
                enemy['pos'] = (next_x, next_y)
            else:
                enemy['path'] = []


    def run_simulation(self, agent = None):
        pygame.init()
        ancho = self.width * CELL_SIZE
        alto = self.height * CELL_SIZE
        screen = pygame.display.set_mode((ancho, alto))
        titulo = "Simulador de Sigilo - Patrullas Dinámicas"
        pygame.display.set_caption(titulo)
        clock = pygame.time.Clock()
        vision_surface = pygame.Surface((ancho, alto), pygame.SRCALPHA)

        TECLAS = {pygame.K_UP: 0, pygame.K_DOWN: 1,
                pygame.K_LEFT: 2, pygame.K_RIGHT: 3,
                pygame.K_SPACE: 4}
        
        running = True
        self.vision_cells = self.calculate_vision_cones()  # Calcular la visión inicial de los enemigos
        resultado = CONTINUA  # Estado inicial del juego

        while running:

            for event in pygame.event.get():
                if event.type == pygame.QUIT:
                    running = False
                elif agent is None and event.type == pygame.KEYDOWN and event.key in TECLAS and resultado == CONTINUA:
                    _, _, _, resultado = self.step(TECLAS[event.key])

            if agent is not None and resultado == CONTINUA:
                accion = agent.choose_action(self.get_estado(), greedy=True)
                _, _, _, resultado = self.step(accion)
                pygame.time.wait(100)
            
            screen.fill(WHITE)
            vision_surface.fill((0, 0, 0, 0))
            
            # Dibujar cuadrícula y obstáculos gruesos
            for y in range(self.height):
                for x in range(self.width):
                    rect = pygame.Rect(x * CELL_SIZE, y * CELL_SIZE, CELL_SIZE, CELL_SIZE)
                    pygame.draw.rect(screen, (220, 220, 220), rect, 1)
                    if (x, y) in self.obstacles:
                        pygame.draw.rect(screen, BLACK, rect)
            
            # Dibujar Meta
            gx, gy = self.goal_pos
            pygame.draw.rect(screen, YELLOW, (gx * CELL_SIZE, gy * CELL_SIZE, CELL_SIZE, CELL_SIZE))
            
            # Dibujar Conos de Visión
            for vx, vy in self.vision_cells:
                rect = pygame.Rect(vx * CELL_SIZE, vy * CELL_SIZE, CELL_SIZE, CELL_SIZE)
                pygame.draw.rect(vision_surface, VISION_COLOR, rect)
            screen.blit(vision_surface, (0, 0))
            
            # Dibujar Enemigos
            for enemy in self.enemies:
                ex, ey = enemy['pos']
                cx, cy = ex * CELL_SIZE + CELL_SIZE // 2, ey * CELL_SIZE + CELL_SIZE // 2
                pygame.draw.circle(screen, RED, (cx, cy), CELL_SIZE // 2 - 2)
                dx, dy = enemy['dir']
                pygame.draw.line(screen, BLACK, (cx, cy), (cx + dx * (CELL_SIZE // 2), cy + dy * (CELL_SIZE // 2)), 3)

            # Dibujar Agente
            ax, ay = self.infiltrado.pos
            pygame.draw.circle(screen, BLUE, (ax * CELL_SIZE + CELL_SIZE // 2, ay * CELL_SIZE + CELL_SIZE // 2),
                           CELL_SIZE // 2 - 2)

            pygame.display.flip()

            #FIN PARTIDA
            if resultado != CONTINUA:
                if resultado == VICTORIA:
                    pygame.display.set_caption("¡VICTORIA! Reiniciando...")
                else:
                    pygame.display.set_caption("Capturado. Reiniciando...")
                pygame.time.wait(800)
                self.reset()
                pygame.display.set_caption(titulo)
                resultado = CONTINUA
                
            clock.tick(60)

        pygame.quit()
        sys.exit()

    ACCIONES = {0: (0, -1),  # Arriba
                    1: (0, 1), # Abajo
                    2: (-1, 0), # Izquierda
                    3: (1, 0),  # Derecha 
                    4: (0, 0)}  # Quedarse quieto
    
    def mover_infiltrado(self, accion):
        dx, dy = self.ACCIONES[accion]
        x, y = self.infiltrado.pos
        nx, ny = x + dx, y + dy
        if 0 <= nx < self.width and 0 <= ny < self.height and (nx, ny) not in self.obstacles:
            self.infiltrado.pos = (nx, ny)

    def manhattan(self, a, b):
        return abs(a[0] - b[0]) + abs(a[1] - b[1])
    

    def step(self, accion):
        d_antes = self.dist_bfs.get(self.infiltrado.pos, 999)
        self.mover_infiltrado(accion)
        d_despues = self.dist_bfs.get(self.infiltrado.pos, 999)
        self.update_enemy_patrols()
        self.vision_cells = self.calculate_vision_cones()

        if self.infiltrado.pos in self.vision_cells:
            self.infiltrado.capturado = True
            return self.get_estado(), -100, True, DERROTA
        if self.infiltrado.pos == self.goal_pos:
            return self.get_estado(), 100, True, VICTORIA

        #d_antes - d_despues permite tener una mejor idea de lo cerca que se está de 
        # la meta, aunque no es perfecto. Se puede ajustar el valor de recompensa según se desee.
        return self.get_estado(), -1 + (d_antes - d_despues), False, CONTINUA


def crear_mapa_mediano():
    env = GameEnvironment(COLS, ROWS)
    
    # --- CREACIÓN DEL ESCENARIO A GRAN ESCALA (60x30) ---
    env.add_obstacle_rect(5, 5, 15, 5)
    env.add_obstacle_rect(5, 15, 5, 10)
    env.add_obstacle_rect(25, 5, 10, 20)
    env.add_obstacle_rect(40, 10, 15, 5)
    env.add_obstacle_rect(45, 20, 5, 8)
    env.add_obstacle_rect(15, 20, 5, 5)
    
    env.set_agent(2, 2)
    env.set_goal(57, 27)
    
    # --- PATRULLAS ENEMIGAS ---
    # Patrulla horizontal de lado a lado
    env.add_enemy(22, 10, dx=0, dy=1, patrol_route=[(22, 10), (22, 25), (22, 10)])    
    
    # Patrulla a lo largo de un pasillo ancho
    env.add_enemy(48, 5, dx=-1, dy=0, patrol_route=[(48, 5), (38, 5), (48, 5)])  
    
    # Patrulla vertical entre edificios
    env.add_enemy(37, 15, dx=0, dy=-1, patrol_route=[(37, 15), (37, 28), (37, 15)]) 
    
    # Patrulla cerca de la zona final
    env.add_enemy(30, 27, dx=-1, dy=0, patrol_route=[(30, 27), (15, 27), (30, 27)]) 
    
    # Guardias estáticos (sin ruta, solo vigilan una dirección)
    env.add_enemy(8, 27, dx=1, dy=0)
    env.add_enemy(54, 22, dx=0, dy=1)

    env.guardar_inicio()

    return env

def crear_mapa_pequeno():
    env = GameEnvironment(20, 15)
    
    env.add_obstacle_rect(5, 3, 5, 3)
    env.add_obstacle_rect(8, 7, 5, 4)
    
    env.set_agent(2, 2)
    env.set_goal(15, 9)
    
    # --- PATRULLAS ---
    # Patrulla horizontal de lado a lado
    env.add_enemy(3, 3, dx=0, dy=1, patrol_route=[(3, 3), (3, 13)])    

    # Patrulla horizontal por la parte baja, bajo los muros
    env.add_enemy(3, 12, dx=1, dy=0, patrol_route=[(3, 12), (17, 12)])
    
    # Guardias estáticos (sin ruta)
    env.add_enemy(17, 4, dx=-1, dy=0)

    env.guardar_inicio()

    return env
