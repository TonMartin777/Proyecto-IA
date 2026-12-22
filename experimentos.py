"""
experimentos.py
===============
Ejecuta todas las pruebas del infiltrado Q-learning e imprime los resultados
por terminal (y los guarda en resultados/).

Experimentos:
  1. Baselines + curvas de aprendizaje: Q-learning vs agente aleatorio (guardias A*)
  2. Tipo de guardia + generalizacion cruzada: matriz 3x3 (entrenado en x evaluado en)
  3. Radio de vision (guardias A*), con comprobacion de solucionabilidad
  4. Hiperparametros y criterio de convergencia (guardias A*)

Uso:
  python experimentos.py --rapido                  # prueba de humo (minutos)
  python experimentos.py                           # todo, 5 semillas
  python experimentos.py --exp 1 3 --semillas 3    # solo algunos experimentos
  python experimentos.py --mapas <nombre> ...      # solo algunos mapas

Salida:
  resultados/resumen.txt   -> lo mismo que ves por terminal (pasame este archivo)
  resultados/filas.csv     -> una fila por (configuracion, semilla)
  resultados/curvas.csv    -> resultado de cada episodio de entrenamiento (exp. 1)
"""
import argparse
import contextlib
import csv
import io
import os
import random
import time
import traceback
from collections import defaultdict
import numpy as np

from entorno import CONTINUA, DERROTA, VICTORIA
from ia_guardias import IA_GUARDIAS, GuardiaQLearning
from mapas import MAPAS
from q_learning_infiltrado import QLearningAgent

# ----------------------------------------------------------------------------
# Configuracion
# ----------------------------------------------------------------------------
CFG = dict(
    num_eps=5000,         # episodios maximos de entrenamiento del infiltrado
    max_steps=80,         # pasos maximos por episodio de entrenamiento
    eval_eps=100,         # episodios de evaluacion (politica greedy)
    eval_max_steps=200,   # pasos maximos por episodio de evaluacion
    eps_guardias=3000,    # episodios de entrenamiento de los guardias Q-learning
)
HP_DEF = dict(alfa=0.3, gamma=0.99, epsilon=1.0, epsilon_min=0.05, epsilon_decay=0.9995)
HP_KEYS = {"alfa", "gamma", "epsilon_decay"}
PENAL_DEF = 50
TIPOS = ["estatico", "astar", "qlearning"]
GRID = {
    "alfa": [0.1, 0.3, 0.5],
    "gamma": [0.9, 0.95, 0.99],
    "epsilon_decay": [0.999, 0.9995, 0.9999],
    "penal_timeout": [0, 50, 100],
    "convergence": ["greedy", "delta"],
}
DIR_OUT = "resultados"
LOG = None
_CACHE = {}
_OPT = {}
CURVAS = []


def out(*args):
    """print + copia en resultados/resumen.txt"""
    s = " ".join(str(a) for a in args)
    print(s, flush=True)
    if LOG:
        LOG.write(s + "\n")
        LOG.flush()


# ----------------------------------------------------------------------------
# Utilidades
# ----------------------------------------------------------------------------
class RandomAgent:
    def __init__(self, n_actions=5):
        self.n_actions = n_actions

    def choose_action(self, state, greedy=False):
        return random.randrange(self.n_actions)


class AgenteRegistro(QLearningAgent):
    """Igual que QLearningAgent, pero su train() guarda el resultado y los pasos
    de cada episodio (para las curvas de aprendizaje) y permite cambiar la
    penalizacion por timeout (en el original esta fija a 50)."""

    def __init__(self, penal_timeout=PENAL_DEF, **kw):
        super().__init__(**kw)
        self.penal_timeout = penal_timeout
        self.historial = []
        self.pasos_ep = []

    def train(self, env, num_eps=5000, max_steps=100, convergence="greedy", seed=None):
        if convergence not in ("greedy", "delta"):
            raise ValueError("convergence debe ser 'greedy' o 'delta'")
        if seed is not None:
            random.seed(seed)

        steps_per_episode = []
        converged, stable, last_path, wins = False, 0, None, 0
        self.historial, self.pasos_ep = [], []

        for ep in range(num_eps):
            state = env.reset()
            max_delta = 0.0
            resultado, done = CONTINUA, False

            for t in range(max_steps):
                action = self.choose_action(state)
                next_state, reward, done, resultado = env.step(action)
                timeout = (not done) and t == max_steps - 1
                if timeout:
                    reward -= self.penal_timeout
                max_delta = max(max_delta, self.update(state, action, reward, next_state, done or timeout))
                state = next_state
                if done:
                    if resultado == VICTORIA:
                        wins += 1
                    break

            self.historial.append(resultado if done else CONTINUA)
            self.pasos_ep.append(t + 1)
            steps_per_episode.append(t + 1)
            self.epsilon = max(self.epsilon_min, self.epsilon * self.epsilon_decay)

            if convergence == "delta":
                stable = stable + 1 if max_delta < self.delta else 0
            else:
                path, win = self.greedy_path(env, max_steps)
                stable = stable + 1 if (win and path == last_path) else 0
                last_path = path if win else None

            if stable >= self.patience:
                converged = True
                break

        return steps_per_episode, ep + 1, converged, wins


def fijar_semilla(seed):
    random.seed(seed)
    np.random.seed(seed)


def crear_env(mapa, radio, guardia):
    env = MAPAS[mapa]()
    env.set_view_radius(radio)
    env.set_guard_ai(guardia)
    return env


def hay_solucion(env, T=300):
    """Copia de main.hay_solucion: nº minimo de pasos de un camino sin ser visto
    (None si no existe). Solo valido con guardias deterministas."""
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
                    nx, ny = x, y
                if (nx, ny) in vis[t]:
                    continue
                if (nx, ny) == env.goal_pos:
                    return t + 1
                nxt.add((nx, ny))
        frontier = nxt
    return None


def optimo(mapa, radio, tipo):
    clave = (mapa, radio, tipo)
    if clave not in _OPT:
        try:
            _OPT[clave] = hay_solucion(crear_env(mapa, radio, IA_GUARDIAS[tipo]()))
        except Exception as e:  # noqa
            out(f"  [aviso] hay_solucion fallo ({mapa}, r={radio}, {tipo}): {e}")
            _OPT[clave] = None
    return _OPT[clave]


# ----------------------------------------------------------------------------
# Entrenamiento / evaluacion (con cache para no repetir entrenamientos)
# ----------------------------------------------------------------------------
def get_guardia(mapa, radio, tipo, seed):
    if tipo == "qlearning":
        return get_guardia_q(mapa, radio, seed)
    return IA_GUARDIAS[tipo]()


def get_guardia_q(mapa, radio, seed):
    """Guardia Q-learning entrenado contra el infiltrado entrenado con guardias A*
    (mismo procedimiento que main.py)."""
    clave = ("guardiaQ", mapa, radio, seed)
    if clave in _CACHE:
        return _CACHE[clave]
    inf, _ = entrena(mapa, radio, "astar", seed)
    g = GuardiaQLearning()
    env = crear_env(mapa, radio, g)
    fijar_semilla(seed)
    t0 = time.time()
    with contextlib.redirect_stdout(io.StringIO()):
        capturas = g.train(env, inf, num_eps=CFG["eps_guardias"], max_steps=CFG["max_steps"])
    g.entrenando = False
    out(f"    guardia Q-learning entrenado ({mapa}, r={radio}, semilla {seed}): "
        f"{capturas}/{CFG['eps_guardias']} capturas en entrenamiento, {time.time() - t0:.0f}s")
    _CACHE[clave] = g
    return g


def entrena(mapa, radio, tipo, seed, hp=None, penal=PENAL_DEF, conv="greedy"):
    hp_full = {**HP_DEF, **(hp or {})}
    clave = (mapa, radio, tipo, seed, tuple(sorted(hp_full.items())), penal, conv)
    if clave in _CACHE:
        return _CACHE[clave]
    guardia = get_guardia(mapa, radio, tipo, seed)
    env = crear_env(mapa, radio, guardia)
    agent = AgenteRegistro(penal_timeout=penal, **hp_full)
    fijar_semilla(seed)
    t0 = time.time()
    _, n_ep, ok, _wins = agent.train(env, num_eps=CFG["num_eps"], max_steps=CFG["max_steps"],
                                     convergence=conv, seed=seed)
    info = dict(episodios=n_ep, conv=100.0 if ok else 0.0,
                estados=len(agent.q_table), tiempo=time.time() - t0)
    _CACHE[clave] = (agent, info)
    return agent, info


def evaluar(agent, env):
    n = CFG["eval_eps"]
    vic = cap = to = 0
    pasos = []
    for _ in range(n):
        s = env.reset()
        res, done = CONTINUA, False
        for t in range(CFG["eval_max_steps"]):
            s, _, done, res = env.step(agent.choose_action(s, greedy=True))
            if done:
                break
        if done and res == VICTORIA:
            vic += 1
            pasos.append(t + 1)
        elif done and res == DERROTA:
            cap += 1
        else:
            to += 1
    return dict(win=100.0 * vic / n, cap=100.0 * cap / n, to=100.0 * to / n,
                pasos=float(np.mean(pasos)) if pasos else None)


def evalua(agent, mapa, radio, tipo_eval, seed):
    guardia = get_guardia(mapa, radio, tipo_eval, seed)
    env = crear_env(mapa, radio, guardia)
    fijar_semilla(seed + 1000)
    return evaluar(agent, env)


def fila(etq, agente, mapa, radio, tg_train, tg_eval, seed, ev, info=None, opt=None, **extra):
    info = info or {}
    pasos = ev["pasos"]
    if tg_eval == "qlearning":
        sol = None
    else:
        sol = 100.0 if opt else 0.0
    r = dict(exp=etq, agente=agente, mapa=mapa, radio=radio, guardia_train=tg_train,
             guardia_eval=tg_eval, seed=seed, win=ev["win"], cap=ev["cap"], to=ev["to"],
             pasos=pasos, optimo=opt, solucionable=sol,
             ratio=(pasos / opt) if (pasos and opt) else None,
             episodios=info.get("episodios"), conv=info.get("conv"),
             estados=info.get("estados"), tiempo=info.get("tiempo"))
    r.update(extra)
    return r


# ----------------------------------------------------------------------------
# Impresion de tablas
# ----------------------------------------------------------------------------
COLS = [("win", "Victoria %", 1), ("cap", "Captura %", 1), ("to", "Timeout %", 1),
        ("pasos", "Pasos", 1), ("ratio", "Pasos/optimo", 2), ("episodios", "Episodios", 0),
        ("conv", "Converge %", 0), ("estados", "Estados Q", 0), ("tiempo", "Tiempo s", 1)]
COLS_RADIO = [("solucionable", "Solucionable %", 0), ("optimo", "Optimo", 0)] + COLS


def fmt(valores, dec=1):
    v = [x for x in valores if x is not None]
    if not v:
        return "-"
    m = float(np.mean(v))
    if len(v) == 1:
        return f"{m:.{dec}f}"
    return f"{m:.{dec}f}±{float(np.std(v, ddof=1)):.{dec}f}"


def imprimir_tabla(titulo, rows, claves, cols=COLS):
    out("\n" + "=" * 110)
    out(titulo)
    out("=" * 110)
    grupos = defaultdict(list)
    for r in rows:
        grupos[tuple(r[c] for c in claves)].append(r)
    if not grupos:
        out("(sin datos)")
        return
    head = list(claves) + [c[1] for c in cols] + ["n"]
    filas = []
    for k, rs in grupos.items():
        filas.append([str(x) for x in k] + [fmt([r.get(c) for r in rs], d) for c, _, d in cols]
                     + [str(len(rs))])
    anchos = [max(len(h), *(len(f[i]) for f in filas)) for i, h in enumerate(head)]
    out("  ".join(h.ljust(anchos[i]) for i, h in enumerate(head)))
    out("  ".join("-" * a for a in anchos))
    for f in filas:
        out("  ".join(x.ljust(anchos[i]) for i, x in enumerate(f)))
    out("(media±desviacion tipica muestral entre semillas; n = nº de semillas)")


def imprimir_matriz(titulo, rows, campo):
    out(f"\n{titulo}   [filas: guardia de ENTRENAMIENTO | columnas: guardia de EVALUACION]")
    ancho = 16
    out(" " * 14 + "".join(t.ljust(ancho) for t in TIPOS))
    for tt in TIPOS:
        linea = tt.ljust(14)
        for te in TIPOS:
            vs = [r[campo] for r in rows if r["guardia_train"] == tt and r["guardia_eval"] == te]
            linea += fmt(vs).ljust(ancho)
        out(linea)


def imprimir_curva(mapa, agentes):
    """Curva de aprendizaje agregada entre semillas (resultados DURANTE el
    entrenamiento, es decir, con exploracion epsilon-greedy)."""
    hist = [a.historial for a in agentes]
    pasos = [a.pasos_ep for a in agentes]
    min_len = min(len(h) for h in hist)
    W = max(25, min(250, min_len // 5))
    out(f"\nCurva de aprendizaje - mapa {mapa} (ventanas de {W} episodios, durante el entrenamiento)")
    out("Ventana (episodios)   Victoria %   Captura %   Pasos medios   nº semillas")
    nmax = max(len(h) for h in hist)
    for i in range(0, nmax - W + 1, W):
        w, c, p = [], [], []
        for h, ps in zip(hist, pasos):
            if len(h) >= i + W:
                seg = h[i:i + W]
                w.append(100.0 * sum(x == VICTORIA for x in seg) / W)
                c.append(100.0 * sum(x == DERROTA for x in seg) / W)
                p.append(float(np.mean(ps[i:i + W])))
        out(f"{i + 1:>6}-{i + W:<12} {fmt(w):<12} {fmt(c):<11} {fmt(p):<14} {len(w)}")


# ----------------------------------------------------------------------------
# Experimentos
# ----------------------------------------------------------------------------
def exp1(mapas, seeds, radio):
    out("\n\n########## EXPERIMENTO 1: baselines y curvas de aprendizaje (guardias A*) ##########")
    rows = []
    for mapa in mapas:
        opt = optimo(mapa, radio, "astar")
        out(f"\n[exp1] mapa={mapa} radio={radio} | optimo (hay_solucion) = {opt}")
        agentes = []
        for seed in seeds:
            agent, info = entrena(mapa, radio, "astar", seed)
            agentes.append(agent)
            ev = evalua(agent, mapa, radio, "astar", seed)
            rows.append(fila("E1", "Q-learning", mapa, radio, "astar", "astar", seed, ev, info, opt))
            fijar_semilla(seed)
            ev_r = evalua(RandomAgent(), mapa, radio, "astar", seed)
            rows.append(fila("E1", "Aleatorio", mapa, radio, "-", "astar", seed, ev_r, None, opt))
            for ep, (res, p) in enumerate(zip(agent.historial, agent.pasos_ep), 1):
                CURVAS.append(dict(mapa=mapa, radio=radio, seed=seed, episodio=ep,
                                   resultado=str(res), pasos=p))
            out(f"  semilla {seed}: win={ev['win']:.0f}% pasos={ev['pasos']} "
                f"episodios={info['episodios']} t={info['tiempo']:.0f}s")
        imprimir_curva(mapa, agentes)
    imprimir_tabla("EXP 1 - Q-learning vs aleatorio (evaluacion greedy contra A*)", rows, ["mapa", "agente"])
    return rows


def exp2(mapas, seeds, radio):
    out("\n\n########## EXPERIMENTO 2: tipo de guardia y generalizacion cruzada ##########")
    rows = []
    for mapa in mapas:
        out(f"\n[exp2] mapa={mapa} radio={radio}")
        for seed in seeds:
            for tt in TIPOS:
                agent, info = entrena(mapa, radio, tt, seed)
                for te in TIPOS:
                    ev = evalua(agent, mapa, radio, te, seed)
                    opt = optimo(mapa, radio, te) if te != "qlearning" else None
                    rows.append(fila("E2", "Q-learning", mapa, radio, tt, te, seed, ev,
                                     info if tt == te else None, opt))
            out(f"  semilla {seed} completada")
    for mapa in mapas:
        rm = [r for r in rows if r["mapa"] == mapa]
        out("\n" + "=" * 110)
        out(f"EXP 2 - mapa {mapa}")
        out("=" * 110)
        imprimir_matriz("Victoria %", rm, "win")
        imprimir_matriz("Captura %", rm, "cap")
        imprimir_matriz("Timeout %", rm, "to")
        imprimir_matriz("Pasos hasta la meta (victorias)", rm, "pasos")
    diag = [r for r in rows if r["guardia_train"] == r["guardia_eval"]]
    imprimir_tabla("EXP 2 - Coste de entrenamiento y rendimiento segun el guardia (entrenado = evaluado)",
                   diag, ["mapa", "guardia_train"])
    return rows


def exp3(mapa, seeds, radios):
    out("\n\n########## EXPERIMENTO 3: radio de vision (guardias A*) ##########")
    rows = []
    for radio in radios:
        opt = optimo(mapa, radio, "astar")
        out(f"\n[exp3] mapa={mapa} radio={radio} | optimo = {opt} "
            f"({'solucionable' if opt else 'SIN SOLUCION en T=300'})")
        for seed in seeds:
            agent, info = entrena(mapa, radio, "astar", seed)
            ev = evalua(agent, mapa, radio, "astar", seed)
            rows.append(fila("E3", "Q-learning", mapa, radio, "astar", "astar", seed, ev, info, opt))
            out(f"  semilla {seed}: win={ev['win']:.0f}% pasos={ev['pasos']}")
    imprimir_tabla(f"EXP 3 - Efecto del radio de vision (mapa {mapa})", rows, ["radio"], COLS_RADIO)
    return rows


def exp4(mapa, seeds, radio):
    out("\n\n########## EXPERIMENTO 4: hiperparametros y criterio de convergencia (guardias A*) ##########")
    rows = []
    opt = optimo(mapa, radio, "astar")
    for param, valores in GRID.items():
        for v in valores:
            out(f"\n[exp4] {param} = {v}")
            hp = {param: v} if param in HP_KEYS else {}
            penal = v if param == "penal_timeout" else PENAL_DEF
            conv = v if param == "convergence" else "greedy"
            for seed in seeds:
                agent, info = entrena(mapa, radio, "astar", seed, hp, penal, conv)
                ev = evalua(agent, mapa, radio, "astar", seed)
                rows.append(fila("E4", "Q-learning", mapa, radio, "astar", "astar", seed, ev, info, opt,
                                 param=param, valor=v))
                out(f"  semilla {seed}: win={ev['win']:.0f}% episodios={info['episodios']} "
                    f"conv={info['conv']:.0f}%")
    for param in GRID:
        imprimir_tabla(f"EXP 4 - {param} (mapa {mapa}, radio {radio}; por defecto: "
                       f"{HP_DEF.get(param, PENAL_DEF if param == 'penal_timeout' else 'greedy')})",
                       [r for r in rows if r["param"] == param], ["valor"])
    return rows


# ----------------------------------------------------------------------------
# Salida a CSV y main
# ----------------------------------------------------------------------------
def guardar_csv(nombre, filas):
    if not filas:
        return
    campos = []
    for f in filas:
        for k in f:
            if k not in campos:
                campos.append(k)
    with open(os.path.join(DIR_OUT, nombre), "w", newline="", encoding="utf-8") as fh:
        w = csv.DictWriter(fh, fieldnames=campos)
        w.writeheader()
        w.writerows(filas)


def main():
    global LOG, DIR_OUT
    ap = argparse.ArgumentParser(description="Experimentos del infiltrado Q-learning")
    ap.add_argument("--exp", nargs="+", type=int, default=[1, 2, 3, 4], choices=[1, 2, 3, 4])
    ap.add_argument("--mapas", nargs="+", default=None, help="mapas para los exp. 1 y 2 (por defecto, todos)")
    ap.add_argument("--mapa-principal", default=None, help="mapa para los exp. 3 y 4 (por defecto, el primero)")
    ap.add_argument("--semillas", type=int, default=5)
    ap.add_argument("--radio", type=int, default=6, help="radio de vision por defecto")
    ap.add_argument("--radios", nargs="+", type=int, default=[3, 4, 6, 8, 10])
    ap.add_argument("--rapido", action="store_true", help="prueba de humo: pocos episodios y 2 semillas")
    ap.add_argument("--max-steps", type=int, default=None, help="pasos maximos por episodio de entrenamiento")
    ap.add_argument("--episodios", type=int, default=None, help="episodios maximos de entrenamiento")
    ap.add_argument("--salida", default="resultados", help="carpeta de salida")
    args = ap.parse_args()

    if args.rapido:
        CFG.update(num_eps=1000, eps_guardias=300, eval_eps=30)
        args.semillas = min(args.semillas, 2)
    if args.max_steps:
        CFG["max_steps"] = args.max_steps
    if args.episodios:
        CFG["num_eps"] = args.episodios
    DIR_OUT = args.salida

    mapas = args.mapas or list(MAPAS.keys())
    for m in mapas + ([args.mapa_principal] if args.mapa_principal else []):
        if m not in MAPAS:
            raise SystemExit(f"Mapa desconocido: {m}. Disponibles: {list(MAPAS.keys())}")
    principal = args.mapa_principal or mapas[0]
    seeds = list(range(args.semillas))

    os.makedirs(DIR_OUT, exist_ok=True)
    LOG = open(os.path.join(DIR_OUT, "resumen.txt"), "w", encoding="utf-8")
    out("CONFIGURACION")
    out(f"  mapas (exp 1-2): {mapas} | mapa principal (exp 3-4): {principal}")
    out(f"  semillas: {len(seeds)} | radio por defecto: {args.radio} | radios (exp 3): {args.radios}")
    out(f"  entrenamiento: max {CFG['num_eps']} episodios x {CFG['max_steps']} pasos | "
        f"guardias Q: {CFG['eps_guardias']} episodios")
    out(f"  evaluacion: {CFG['eval_eps']} episodios greedy, max {CFG['eval_max_steps']} pasos")
    out(f"  hiperparametros por defecto: {HP_DEF} | penalizacion timeout: {PENAL_DEF} | patience: 50")

    todas = []
    t_total = time.time()
    plan = {
        1: lambda: exp1(mapas, seeds, args.radio),
        2: lambda: exp2(mapas, seeds, args.radio),
        3: lambda: exp3(principal, seeds, args.radios),
        4: lambda: exp4(principal, seeds, args.radio),
    }
    for n in sorted(args.exp):
        t0 = time.time()
        try:
            todas += plan[n]()
            out(f"\n[exp{n}] terminado en {time.time() - t0:.0f}s")
        except Exception:  # noqa
            out(f"\n[exp{n}] FALLO:\n{traceback.format_exc()}")
        guardar_csv("filas.csv", todas)
        guardar_csv("curvas.csv", CURVAS)

    out(f"\nListo en {(time.time() - t_total) / 60:.1f} min. Archivos en {DIR_OUT}/ "
        f"(resumen.txt, filas.csv, curvas.csv)")
    LOG.close()


if __name__ == "__main__":
    main()