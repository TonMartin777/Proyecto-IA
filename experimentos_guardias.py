"""
experimentos_guardias.py
========================
Ejecuta todas las pruebas del Q-learning de los GUARDIAS (GuardiaQLearning) y
guarda un fichero de resultados (resumen_guardias.txt) para redactar la memoria.

Debe estar en la misma carpeta que experimentos.py (reutiliza sus funciones),
entorno.py, mapas.py, ia_guardias.py y q_learning_infiltrado.py.

Protocolo (el de la pauta 5.3.2): los guardias se entrenan contra un infiltrado
YA entrenado (contra guardias A*), que juega con su politica greedy y no aprende.
Se evaluan en 100 episodios contra ese mismo infiltrado, con politica greedy.

Experimentos:
  1. Guardias Q-learning frente a referencias (estaticos, A*, Q-learning sin
     entrenar = waypoints al azar), con curva de aprendizaje de los guardias.
  2. Hiperparametros de los guardias (alfa, gamma, decaimiento de epsilon,
     coste por paso y nº de episodios de entrenamiento).
  3. Radio de vision (guardias entrenados con cada radio).
  4. Co-entrenamiento por rondas (infiltrado <-> guardias): ¿quien gana la
     carrera de adaptacion? ¿el infiltrado olvida a los guardias A*?

Uso:
  python experimentos_guardias.py --rapido                  # prueba de humo
  python experimentos_guardias.py                           # todo (5 semillas)
  python experimentos_guardias.py --exp 1 2 --semillas 3
  python experimentos_guardias.py --mapas pequeno --mapas-radio pequeno

Salida (carpeta --salida, por defecto resultados_guardias/):
  resumen_guardias.txt   -> lo que ves por terminal (pasame este archivo)
  filas_guardias.csv     -> una fila por (configuracion, semilla)
  curvas_guardias.csv    -> resultado de cada episodio de entrenamiento (exp. 1)
Los infiltrados entrenados se guardan en cache_infiltrados/ para no tener que
reentrenarlos si repites el script (usa --sin-cache para desactivarlo).
"""
import argparse
import os
import pickle
import time
import traceback

import experimentos as E
from entorno import CONTINUA, DERROTA, VICTORIA
from ia_guardias import IA_GUARDIAS, GuardiaQLearning

# ----------------------------------------------------------------------------
# Configuracion
# ----------------------------------------------------------------------------
# Parametros de la pauta 5.3.2
HPG_DEF = dict(alfa=0.1, gamma=0.95, epsilon=1.0, epsilon_min=0.05,
               epsilon_decay=0.999, coste_paso=-0.1)
CFG_G = dict(num_eps=3000, pasos=None)   # pasos=None -> 80 en 'pequeno', 160 en el resto
GRID_G = {
    "alfa": [0.05, 0.1, 0.3],
    "gamma": [0.9, 0.95, 0.99],
    "epsilon_decay": [0.99, 0.999, 0.9999],
    "coste_paso": [0.0, -0.1, -0.5],
    "num_eps": [500, 1500, 3000, 6000],
}
DEF_G = {"alfa": 0.1, "gamma": 0.95, "epsilon_decay": 0.999, "coste_paso": -0.1, "num_eps": 3000}
DIR_CACHE = "cache_infiltrados"
USE_CACHE = True
_CACHE = {}
CURVAS = []

COLS_G = [("cap", "Captura %", 1), ("inf_win", "Infiltrado gana %", 1), ("to", "Timeout %", 1),
          ("pasos_cap", "Pasos hasta captura", 1), ("cap_ini", "Capt. entren. inicio %", 1),
          ("cap_fin", "Capt. entren. final %", 1), ("estados", "Estados Q", 0),
          ("wps", "Waypoints", 0), ("tiempo", "Tiempo s", 1)]
COLS_G4 = [("g_cap", "G_r captura a I_(r-1) %", 1), ("i_win", "I_r gana a G_r %", 1),
           ("i_win_astar", "I_r gana a A* %", 1), ("i_ep", "Episodios I_r", 0),
           ("i_conv", "Converge I_r %", 0)]


def pasos_guardias(mapa):
    """Pasos maximos por episodio al entrenar los guardias."""
    if CFG_G["pasos"]:
        return CFG_G["pasos"]
    return 80 if mapa == "pequeno" else 160


# ----------------------------------------------------------------------------
# Infiltrado ya entrenado (contra A*), con cache en disco
# ----------------------------------------------------------------------------
def get_inf(mapa, radio, seed):
    ruta = os.path.join(DIR_CACHE, f"inf_{mapa}_r{radio}_s{seed}_e{E.CFG['num_eps']}_p{E.CFG['max_steps']}.pkl")
    if USE_CACHE and os.path.exists(ruta):
        with open(ruta, "rb") as f:
            return pickle.load(f)
    t0 = time.time()
    agent, info = E.entrena(mapa, radio, "astar", seed)
    E.out(f"    infiltrado entrenado vs A* ({mapa}, r={radio}, semilla {seed}): "
          f"{info['episodios']} episodios, {time.time() - t0:.0f}s")
    if USE_CACHE:
        os.makedirs(DIR_CACHE, exist_ok=True)
        with open(ruta, "wb") as f:
            pickle.dump(agent, f)
    return agent


def entrena_inf_contra(guardia, mapa, radio, seed):
    """Entrena un infiltrado NUEVO contra unos guardias dados (exp. 4)."""
    agent = E.AgenteRegistro(penal_timeout=E.PENAL_DEF, **E.HP_DEF)
    env = E.crear_env(mapa, radio, guardia)
    E.fijar_semilla(seed)
    _, n_ep, ok, _w = agent.train(env, num_eps=E.CFG["num_eps"], max_steps=E.CFG["max_steps"],
                                  convergence="greedy", seed=seed)
    return agent, n_ep, ok


# ----------------------------------------------------------------------------
# Entrenamiento y evaluacion de los guardias
# ----------------------------------------------------------------------------
def _entrenar_guardia(mapa, radio, seed, inf, hp, num_eps):
    """Replica GuardiaQLearning.train, pero guardando el resultado de cada episodio."""
    g = GuardiaQLearning(**hp)
    env = E.crear_env(mapa, radio, g)
    E.fijar_semilla(seed)
    pasos = pasos_guardias(mapa)
    t0 = time.time()
    g.entrenando = True
    hist = []
    for _ep in range(num_eps):
        estado = env.reset()
        res, done = CONTINUA, False
        for _t in range(pasos):
            estado, _r, done, res = env.step(inf.choose_action(estado, greedy=True))
            if done:
                break
        if res == CONTINUA:                    # timeout: cierra la decision pendiente
            g.fin_episodio(env, CONTINUA)
        hist.append(res)
    g.entrenando = False
    W = max(1, num_eps // 10)
    cap_ini = 100.0 * sum(x == DERROTA for x in hist[:W]) / W
    cap_fin = 100.0 * sum(x == DERROTA for x in hist[-W:]) / W
    info = dict(tiempo=time.time() - t0, estados=len(g.q), wps=len(g.wps) if g.wps else 0,
                cap_ini=cap_ini, cap_fin=cap_fin, hist=hist)
    return g, info


def entrena_guardia(mapa, radio, seed, hp=None, num_eps=None):
    hp_full = {**HPG_DEF, **(hp or {})}
    n = num_eps or CFG_G["num_eps"]
    clave = ("g", mapa, radio, seed, tuple(sorted(hp_full.items())), n)
    if clave not in _CACHE:
        inf = get_inf(mapa, radio, seed)
        _CACHE[clave] = _entrenar_guardia(mapa, radio, seed, inf, hp_full, n)
    return _CACHE[clave]


def duelo(inf, guardia, mapa, radio, seed):
    """Evalua un infiltrado frente a unos guardias (ambos con politica greedy)."""
    if hasattr(guardia, "entrenando"):
        guardia.entrenando = False
    env = E.crear_env(mapa, radio, guardia)
    E.fijar_semilla(seed + 2000)
    n = E.CFG["eval_eps"]
    cap = win = to = 0
    p_cap, p_win = [], []
    for _ in range(n):
        s = env.reset()
        res, done, t = CONTINUA, False, 0
        for t in range(E.CFG["eval_max_steps"]):
            s, _r, done, res = env.step(inf.choose_action(s, greedy=True))
            if done:
                break
        if done and res == DERROTA:
            cap += 1
            p_cap.append(t + 1)
        elif done and res == VICTORIA:
            win += 1
            p_win.append(t + 1)
        else:
            to += 1
    m = lambda v: (sum(v) / len(v)) if v else None  # noqa: E731
    return dict(cap=100.0 * cap / n, inf_win=100.0 * win / n, to=100.0 * to / n,
                pasos_cap=m(p_cap), pasos_win=m(p_win))


def fila_g(etq, mapa, radio, guardia, seed, ev, info=None, **extra):
    info = info or {}
    r = dict(exp=etq, mapa=mapa, radio=radio, guardia=guardia, seed=seed,
             cap=ev["cap"], inf_win=ev["inf_win"], to=ev["to"],
             pasos_cap=ev["pasos_cap"], pasos_win=ev["pasos_win"],
             cap_ini=info.get("cap_ini"), cap_fin=info.get("cap_fin"),
             estados=info.get("estados"), wps=info.get("wps"), tiempo=info.get("tiempo"))
    r.update(extra)
    return r


def imprimir_curva_g(mapa, hists, hp):
    n = min(len(h) for h in hists)
    W = max(25, n // 12)
    E.out(f"\nCurva de aprendizaje de los guardias - mapa {mapa} "
          f"(ventanas de {W} episodios, durante el entrenamiento, con exploracion)")
    E.out("Ventana (episodios)   Captura %     Infiltrado gana %   Timeout %     epsilon")
    for i in range(0, n - W + 1, W):
        caps, wins, tos = [], [], []
        for h in hists:
            seg = h[i:i + W]
            c = 100.0 * sum(x == DERROTA for x in seg) / W
            w = 100.0 * sum(x == VICTORIA for x in seg) / W
            caps.append(c); wins.append(w); tos.append(100.0 - c - w)
        eps = max(hp["epsilon_min"], hp["epsilon"] * hp["epsilon_decay"] ** (i + W))
        E.out(f"{i + 1:>6}-{i + W:<12} {E.fmt(caps):<13} {E.fmt(wins):<19} {E.fmt(tos):<13} {eps:.2f}")


# ----------------------------------------------------------------------------
# Experimentos
# ----------------------------------------------------------------------------
def exp1(mapas, seeds, radio):
    E.out("\n\n########## EXPERIMENTO G1: guardias Q-learning frente a referencias ##########")
    E.out("(todos evaluados contra el mismo infiltrado entrenado contra A*)")
    rows = []
    for mapa in mapas:
        E.out(f"\n[G1] mapa={mapa} radio={radio} | pasos de entrenamiento de los guardias: {pasos_guardias(mapa)}")
        hists = []
        for seed in seeds:
            inf = get_inf(mapa, radio, seed)
            for tipo in ("estatico", "astar"):
                ev = duelo(inf, IA_GUARDIAS[tipo](), mapa, radio, seed)
                rows.append(fila_g("G1", mapa, radio, tipo, seed, ev))
            ev = duelo(inf, GuardiaQLearning(), mapa, radio, seed)
            rows.append(fila_g("G1", mapa, radio, "qlearning sin entrenar", seed, ev))
            g, info = entrena_guardia(mapa, radio, seed)
            ev = duelo(inf, g, mapa, radio, seed)
            rows.append(fila_g("G1", mapa, radio, "qlearning entrenado", seed, ev, info))
            hists.append(info["hist"])
            for ep, res in enumerate(info["hist"], 1):
                CURVAS.append(dict(mapa=mapa, radio=radio, seed=seed, episodio=ep, resultado=str(res)))
            E.out(f"  semilla {seed}: captura={ev['cap']:.0f}% infiltrado gana={ev['inf_win']:.0f}% "
                  f"timeout={ev['to']:.0f}% | estados Q={info['estados']} t={info['tiempo']:.0f}s")
        imprimir_curva_g(mapa, hists, HPG_DEF)
    E.imprimir_tabla("G1 - Guardias evaluados contra el infiltrado entrenado con A* (Captura % = exito de los guardias)",
                     rows, ["mapa", "guardia"], COLS_G)
    return rows


def exp2(mapa, seeds, radio):
    E.out("\n\n########## EXPERIMENTO G2: hiperparametros de los guardias ##########")
    rows = []
    for param, valores in GRID_G.items():
        for v in valores:
            E.out(f"\n[G2] {param} = {v}")
            hp = {param: v} if param in HPG_DEF else {}
            n = v if param == "num_eps" else None
            for seed in seeds:
                inf = get_inf(mapa, radio, seed)
                g, info = entrena_guardia(mapa, radio, seed, hp, n)
                ev = duelo(inf, g, mapa, radio, seed)
                rows.append(fila_g("G2", mapa, radio, "qlearning entrenado", seed, ev, info,
                                   param=param, valor=v))
                E.out(f"  semilla {seed}: captura={ev['cap']:.0f}% infiltrado gana={ev['inf_win']:.0f}% "
                      f"timeout={ev['to']:.0f}%")
    for param in GRID_G:
        E.imprimir_tabla(f"G2 - {param} (mapa {mapa}, radio {radio}; por defecto: {DEF_G[param]})",
                         [r for r in rows if r["param"] == param], ["valor"], COLS_G)
    return rows


def exp3(mapas, seeds, radios):
    E.out("\n\n########## EXPERIMENTO G3: radio de vision ##########")
    rows = []
    for mapa in mapas:
        for radio in radios:
            E.out(f"\n[G3] mapa={mapa} radio={radio}")
            for seed in seeds:
                inf = get_inf(mapa, radio, seed)
                ev = duelo(inf, IA_GUARDIAS["astar"](), mapa, radio, seed)
                rows.append(fila_g("G3", mapa, radio, "astar", seed, ev))
                ev = duelo(inf, GuardiaQLearning(), mapa, radio, seed)
                rows.append(fila_g("G3", mapa, radio, "qlearning sin entrenar", seed, ev))
                g, info = entrena_guardia(mapa, radio, seed)
                ev = duelo(inf, g, mapa, radio, seed)
                rows.append(fila_g("G3", mapa, radio, "qlearning entrenado", seed, ev, info))
                E.out(f"  semilla {seed}: captura (entrenado)={ev['cap']:.0f}% infiltrado gana={ev['inf_win']:.0f}%")
    for mapa in mapas:
        E.imprimir_tabla(f"G3 - Efecto del radio de vision en los guardias (mapa {mapa})",
                         [r for r in rows if r["mapa"] == mapa], ["radio", "guardia"], COLS_G)
    return rows


def exp4(mapa, seeds, radio, rondas):
    E.out("\n\n########## EXPERIMENTO G4: co-entrenamiento por rondas ##########")
    E.out("Ronda 0: infiltrado I_0 entrenado contra A*. Ronda r: guardias G_r (nuevos) se entrenan "
          "contra I_(r-1); despues un infiltrado I_r (nuevo) se entrena contra G_r.")
    rows = []
    for seed in seeds:
        E.out(f"\n[G4] mapa={mapa} semilla {seed}")
        inf = get_inf(mapa, radio, seed)
        ev0 = duelo(inf, IA_GUARDIAS["astar"](), mapa, radio, seed)
        rows.append(dict(exp="G4", mapa=mapa, radio=radio, seed=seed, ronda=0, g_cap=None,
                         i_win=ev0["inf_win"], i_win_astar=ev0["inf_win"], i_ep=None, i_conv=None))
        for r in range(1, rondas + 1):
            g, _info = _entrenar_guardia(mapa, radio, seed + 100 * r, inf, HPG_DEF, CFG_G["num_eps"])
            ev_g = duelo(inf, g, mapa, radio, seed)                    # G_r contra I_(r-1)
            inf, n_ep, ok = entrena_inf_contra(g, mapa, radio, seed + 100 * r)
            ev_i = duelo(inf, g, mapa, radio, seed)                    # I_r contra G_r
            ev_a = duelo(inf, IA_GUARDIAS["astar"](), mapa, radio, seed)   # I_r contra A*
            rows.append(dict(exp="G4", mapa=mapa, radio=radio, seed=seed, ronda=r,
                             g_cap=ev_g["cap"], i_win=ev_i["inf_win"], i_win_astar=ev_a["inf_win"],
                             i_ep=n_ep, i_conv=100.0 if ok else 0.0))
            E.out(f"  ronda {r}: G_r captura a I_(r-1) {ev_g['cap']:.0f}% | I_r gana a G_r {ev_i['inf_win']:.0f}% "
                  f"| I_r gana a A* {ev_a['inf_win']:.0f}% | I_r: {n_ep} episodios")
    E.imprimir_tabla(f"G4 - Co-entrenamiento por rondas (mapa {mapa}, radio {radio})", rows, ["ronda"], COLS_G4)
    return rows


# ----------------------------------------------------------------------------
def main():
    global USE_CACHE, DIR_CACHE
    ap = argparse.ArgumentParser(description="Experimentos del Q-learning de los guardias")
    ap.add_argument("--exp", nargs="+", type=int, default=[1, 2, 3, 4], choices=[1, 2, 3, 4])
    ap.add_argument("--mapas", nargs="+", default=None, help="mapas del exp. 1 (por defecto, todos)")
    ap.add_argument("--mapa-principal", default=None, help="mapa de los exp. 2 y 4 (por defecto, el primero)")
    ap.add_argument("--mapas-radio", nargs="+", default=None, help="mapas del exp. 3 (por defecto, los de --mapas)")
    ap.add_argument("--semillas", type=int, default=5)
    ap.add_argument("--radio", type=int, default=6)
    ap.add_argument("--radios", nargs="+", type=int, default=[3, 4, 6, 8, 10])
    ap.add_argument("--rondas", type=int, default=3, help="rondas del exp. 4")
    ap.add_argument("--episodios", type=int, default=10000, help="max. episodios del infiltrado")
    ap.add_argument("--max-steps", type=int, default=160, help="pasos por episodio del infiltrado")
    ap.add_argument("--episodios-guardias", type=int, default=3000)
    ap.add_argument("--pasos-guardias", type=int, default=None,
                    help="pasos por episodio de los guardias (por defecto 80 en 'pequeno' y 160 en el resto)")
    ap.add_argument("--salida", default="resultados_guardias")
    ap.add_argument("--sin-cache", action="store_true", help="no guardar/cargar infiltrados en disco")
    ap.add_argument("--rapido", action="store_true", help="prueba de humo: pocos episodios y 2 semillas")
    args = ap.parse_args()

    E.CFG.update(num_eps=args.episodios, max_steps=args.max_steps, eval_eps=100, eval_max_steps=200)
    CFG_G.update(num_eps=args.episodios_guardias, pasos=args.pasos_guardias)
    if args.rapido:
        E.CFG.update(num_eps=1000, eval_eps=30)
        CFG_G["num_eps"] = 300
        GRID_G["num_eps"] = [100, 300, 600]
        args.semillas = min(args.semillas, 2)
        args.rondas = min(args.rondas, 2)
        DIR_CACHE = "cache_infiltrados_rapido"
    USE_CACHE = not args.sin_cache

    mapas = args.mapas or list(E.MAPAS.keys())
    principal = args.mapa_principal or mapas[0]
    mapas_radio = args.mapas_radio or mapas
    for m in mapas + mapas_radio + [principal]:
        if m not in E.MAPAS:
            raise SystemExit(f"Mapa desconocido: {m}. Disponibles: {list(E.MAPAS.keys())}")
    seeds = list(range(args.semillas))

    os.makedirs(args.salida, exist_ok=True)
    E.DIR_OUT = args.salida
    E.LOG = open(os.path.join(args.salida, "resumen_guardias.txt"), "w", encoding="utf-8")
    E.out("CONFIGURACION (guardias Q-learning)")
    E.out(f"  mapas (exp 1): {mapas} | mapa principal (exp 2 y 4): {principal} | mapas (exp 3): {mapas_radio}")
    E.out(f"  semillas: {len(seeds)} | radio por defecto: {args.radio} | radios (exp 3): {args.radios}")
    E.out(f"  infiltrado (ya entrenado contra A*): max {E.CFG['num_eps']} episodios x {E.CFG['max_steps']} pasos")
    E.out(f"  guardias: {CFG_G['num_eps']} episodios; pasos por episodio: "
          f"{ {m: pasos_guardias(m) for m in sorted(set(mapas + mapas_radio + [principal]))} }")
    E.out(f"  hiperparametros de los guardias: {HPG_DEF}")
    E.out(f"  evaluacion: {E.CFG['eval_eps']} episodios greedy, max {E.CFG['eval_max_steps']} pasos")
    E.out(f"  cache de infiltrados en disco: {USE_CACHE} ({DIR_CACHE}/)")

    todas = []
    t_total = time.time()
    plan = {
        1: lambda: exp1(mapas, seeds, args.radio),
        2: lambda: exp2(principal, seeds, args.radio),
        3: lambda: exp3(mapas_radio, seeds, args.radios),
        4: lambda: exp4(principal, seeds, args.radio, args.rondas),
    }
    for n in sorted(args.exp):
        t0 = time.time()
        try:
            todas += plan[n]()
            E.out(f"\n[G{n}] terminado en {time.time() - t0:.0f}s")
        except Exception:  # noqa
            E.out(f"\n[G{n}] FALLO:\n{traceback.format_exc()}")
        E.guardar_csv("filas_guardias.csv", todas)
        E.guardar_csv("curvas_guardias.csv", CURVAS)

    E.out(f"\nListo en {(time.time() - t_total) / 60:.1f} min. Archivos en {args.salida}/ "
          f"(resumen_guardias.txt, filas_guardias.csv, curvas_guardias.csv)")
    E.LOG.close()


if __name__ == "__main__":
    main()