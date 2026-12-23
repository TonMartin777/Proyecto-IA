""" Definición de los mapas del juego. """

from entorno import GameEnvironment, COLS, ROWS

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
    """ Mapa de 60x30 con seis muros, cuatro guardias móviles y dos estáticos. """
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

MAPAS = {
    "pequeno": crear_mapa_pequeno,
    "mediano": crear_mapa_mediano,
}