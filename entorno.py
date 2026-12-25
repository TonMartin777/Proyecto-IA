"""
Entorno: cuadrícula.
Un infiltrado debe llegar a un objetivo sin entrar en el campo de visión
de los guardias. El infiltrado se puede mover con teclado o dejar que lo
controle un agente.
"""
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

# Máximo de combinaciones de guardias guardadas en la caché de visión
MAX_VISION_CACHE = 10000

class GameEnvironment:
    """ Crea un entorno vacío. """
    def __init__(self, width, height):
        self.width = width
        self.height = height
        self.infiltrado = None
        self.goal_pos = None
        self.obstacles = set()
        self.enemies = []
        self._enemigos_inicio = []
        self.vision_cells = set()  
        self._vision_cache = {}      # Visión conjunta por combinación de guardias
        self._cono_cache = {}        # Cono de un guardia por (posición, dirección)
        self._ruta_cache = {}        # Ruta por un guardia por (start, finish)
        self.view_radius = 18
        self.dist_bfs = {}
        self.guard_ai = None
        self.pasos = 0
        self.prob_ruido = 0.0        # Probabilidad de hacer ruido al moverse
        self.ultimo_ruido = None     # Posición donde sonó el ruido este turno


    def set_view_radius(self, radius):
        """ Cambia el alcance de visión de los guardias. """
        self.view_radius = radius
        self._vision_cache.clear()
        self._cono_cache.clear()

    
    def set_guard_ai(self, guard_ai):
        """ Asigna la IA de los guardias. """
        self.guard_ai = guard_ai

    
    def set_agent(self, x, y):
        """ Coloca al infiltrado. """
        self.infiltrado = Infiltrado(x, y)

    def set_prob_ruido(self, prob_ruido):
        self.prob_ruido = max(0.0, min(1.0, prob_ruido))

    
    def set_goal(self, x, y):
        """ Coloca el objetivo y calcula las distancias hasta él. """
        self.goal_pos = (x, y)
        self._precalcular_bfs()

    """ Añade un guardia en (x,y) mirando hacia (dx, dy). """
    def add_enemy(self, x, y, dx=0, dy=1, patrol_route=None):
        """ Añade un guardia en (x,y) mirando hacia (dx, dy). """
        self.enemies.append({
            'id': len(self.enemies),
            'pos': (x, y), 
            'dir': (dx, dy),
            'patrol_route': patrol_route if patrol_route else [],
            'patrol_index': 0
        })

    
    def add_obstacle_rect(self, start_x, start_y, width, height):
        """ Añade una pared con esquina superior izquierda en (start_x, start_y). """
        for x in range(start_x, start_x + width):
            for y in range(start_y, start_y + height):
                self.obstacles.add((x, y))
        self._ruta_cache.clear()
        if self.goal_pos:
            self._precalcular_bfs()

    
    def _precalcular_bfs(self):
        """ BFS desde el objetivo. Calcula, para cada casilla alcanzable, el número
            mínimo de pasos hasta el objetivo rodeando los muros. """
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
        """ Guarda la configuración inicial de los guardias. """
        self._enemigos_inicio = copy.deepcopy(self.enemies)

 
    def get_estado(self):
        """ Devuelve lo que observa el infiltrado: (x, y, peligro_cerca, guardia_cerca).
            - peligro_cerca: 4 booleanos (arriba, abajo, izquierda, derecha) que
            indican si cada casilla vecina está vigilada.
            - guardia_cerca: dirección (-1, 0 o 1 en cada eje) hacia el guardia más
            próximo, o None si no hay ninguno a distancia Manhattan <= 10. """
        x, y = self.infiltrado.pos

        peligro_cerca = tuple(
            (x + dx, y + dy) in self.vision_cells
            for dx, dy in [(0, -1), (0, 1), (-1, 0), (1, 0)]
        )

        guardia_cerca = None
        min_dist = 11
        for e in self.enemies:
            ex, ey = e['pos']
            d = abs(ex - x) + abs(ey - y)
            if d < min_dist:
                min_dist = d
                dx = 0 if ex == x else (1 if ex > x else -1)
                dy = 0 if ey == y else (1 if ey > y else -1)
                guardia_cerca = (dx, dy)

        return (x, y, peligro_cerca, guardia_cerca)

   
    def reset(self):
        """ Reinicia el episodio y devuelve el estado inicial. """
        self.infiltrado.reset()
        self.ultimo_ruido = None
        self.pasos = 0
        #copia para no modificar la configuración inicial al correr el episodio
        self.enemies = copy.deepcopy(self._enemigos_inicio)
        self.vision_cells = self.calculate_vision_cones()
        return self.get_estado()


    def has_line_of_sight(self, x0, y0, x1, y1):
        """ Indica si el guardia puede ver una casilla o hay un muro. Para ello 
            traza una línea recta desde el guardia (x0, y0) hasta la casilla (x1, y1) 
            y la recorre casilla a casilla. Si alguna es un muro, devuelve False; 
            si llega al final sin chocar, devuelve True. """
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

    
    def _compute_cone(self, enemy):
        """ Calcula el conjunto de casillas que ve un guardia. """
        vision_cells = set()
        VIEW_RADIUS = self.view_radius
        FOV_ANGLE = math.radians(60) 
        HALF_FOV = FOV_ANGLE / 2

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
        """ Devuelve las casillas vigiladas por todos los guardias. Reutiliza el cono de
            cada guardia si ya estuvo en la misma posición y dirección, y la unión de
            todos si ya se dio la misma combinación. """
        key = tuple((e['pos'], e['dir']) for e in self.enemies)
        if key not in self._vision_cache:
            vision_cells = set()
            for e in self.enemies:
                clave = (e['pos'], e['dir'])
                if clave not in self._cono_cache:
                    self._cono_cache[clave] = self._compute_cone(e)
                vision_cells |= self._cono_cache[clave]
            if len(self._vision_cache) >= MAX_VISION_CACHE:   # evita llenar la RAM
                self._vision_cache.clear()
            self._vision_cache[key] = vision_cells
        return self._vision_cache[key]

    
    def update_enemy_patrols(self):
        """ Mueve cada guardia según la IA asignada. Sin IA, se quedan quietos. """
        if self.guard_ai is None:
            return
        for enemy in self.enemies:
            self.guard_ai.mover(enemy, self)

    
    def run_simulation(self, agent = None):
        """ Abre la ventana de pygame y ejecuta el bucle del juego. Sin agente se 
            juega con las flechas (espacio = esperar); con agente, este elige cada acción 
            automáticamente. """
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
        self.reset()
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
            
            if self.ultimo_ruido is not None:
                rx, ry = self.ultimo_ruido
                rcx = rx * CELL_SIZE + CELL_SIZE // 2
                rcy = ry * CELL_SIZE + CELL_SIZE // 2
                pygame.draw.circle(screen, (255, 140, 0), (rcx, rcy), CELL_SIZE, 2)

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
        """ Mueve al infiltrado si el destino está dentro del mapa y no es un muro. """
        dx, dy = self.ACCIONES[accion]
        x, y = self.infiltrado.pos
        nx, ny = x + dx, y + dy
        if 0 <= nx < self.width and 0 <= ny < self.height and (nx, ny) not in self.obstacles:
            self.infiltrado.pos = (nx, ny)

    
    def manhattan(self, a, b):
        """ Distancia Manhattan entre dos casillas. """
        return abs(a[0] - b[0]) + abs(a[1] - b[1])
    
    
    def step(self, accion):
        """ Avanza un turno. """
        d_antes = self.dist_bfs.get(self.infiltrado.pos, 999)
        self.mover_infiltrado(accion)
        d_despues = self.dist_bfs.get(self.infiltrado.pos, 999)

        # Comprobar si el infiltrado hace ruido al moverse
        if accion != 4 and self.prob_ruido > 0 and random.random() < self.prob_ruido:
            self.ultimo_ruido = self.infiltrado.pos
        else:
            self.ultimo_ruido = None

        self.update_enemy_patrols()
        self.vision_cells = self.calculate_vision_cones()
        self.pasos += 1

        if self.infiltrado.pos in self.vision_cells:
            self.infiltrado.capturado = True
            self._avisar_fin(DERROTA)
            return self.get_estado(), -100, True, DERROTA
        if self.infiltrado.pos == self.goal_pos:
            self._avisar_fin(VICTORIA)
            return self.get_estado(), 100, True, VICTORIA

        #d_antes - d_despues permite tener una mejor idea de lo cerca que se está de 
        # la meta, aunque no es perfecto. Se puede ajustar el valor de recompensa según se desee.
        return self.get_estado(), -0.5 + (d_antes - d_despues), False, CONTINUA

    
    def _avisar_fin(self, resultado):
        """ Notifica el final del episodio a la IA de los guardias, si lo admite. """
        if hasattr(self.guard_ai, 'fin_episodio'):
            self.guard_ai.fin_episodio(self, resultado)