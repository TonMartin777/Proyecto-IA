import heapq

class GuardiaAStar:
    def heuristic(self, a, b):
        return max(abs(a[0] - b[0]), abs(a[1] - b[1]))

    def astar(self, env, start, goal):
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
        route = enemy['patrol_route']
        if not route:
            return
        path = enemy.setdefault('path', [])
        if not path:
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
        next_x, next_y = path[0]
        ex, ey = enemy['pos']
        if 0 <= next_x < env.width and 0 <= next_y < env.height and (next_x, next_y) not in env.obstacles:
            path.pop(0)
            enemy['dir'] = (next_x - ex, next_y - ey)
            enemy['pos'] = (next_x, next_y)
        else:
            enemy['path'] = []


class GuardiaEstatico:
    def mover(self, enemy, env):
        pass


IA_GUARDIAS = {
    "astar": GuardiaAStar,
    "estatico": GuardiaEstatico,
}