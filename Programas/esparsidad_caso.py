"""
Jacobi de esparsidad logarítmica para UN caso de la tripartición con regiones iguales, pensado
para el clúster (sin gráficas). Usa como puntos de partida la base de Williamson y, si existen,
los resultados ya guardados del alg 1 (diag_off) y de la SVD en dos pasos (diag_dos_pasos).

Precisión: todo se hace en precisión arbitraria (mpmath, con los dígitos dps del caso).
  - La base de Williamson se toma de Resultados_diag_local (diag_local.diag_local_caso). Si no está
    guardada, diag_local la calcula desde la covarianza y la guarda allí. Los arranques del alg 1 y
    de la SVD en dos pasos se leen también en precisión arbitraria.
  - W̃ se guarda y se rota en precisión arbitraria: cada giro de dos filas (o columnas) se aplica con
    cos t y sin t de mpmath, de modo que W̃ sigue siendo ortogonal con dps dígitos.
  - Solo la BÚSQUEDA del ángulo t se hace en doble precisión, sobre una copia de W̃ redondeada entrada
    por entrada desde la de precisión arbitraria (cada entrada, aun de 1e-40, conserva sus 16 cifras
    relativas). Elegir t no exige más: cualquier t da una rotación ortogonal exacta, y el error de
    evaluar el costo en doble es del orden de 1e-16 × (entrada mayor), despreciable mientras
    ε ≥ 1e-12. Después de cada giro, la copia se vuelve a redondear desde la de precisión arbitraria,
    así que el error no se acumula.
  (La versión anterior trabajaba en doble precisión: la SVD de Williamson en doble mezclaba al azar
  los modos con acople κ < ~1e-8, porque λ = √(1-κ²) es 1 en doble, y todo lo que salía por debajo
  de ~1e-8 era ruido numérico. Sus resultados están en Resultados_esparsidad.)

Minimiza  C = Σ_ij log(1 + |W̃_ij| / ε)  sobre ortogonales locales, con rotaciones de a dos
(filas = a' de una región, columnas = b' de una región), continuación en ε de 1e-1 a ε_final.

Uso:  python3 esparsidad_caso.py gamma h N dps [--eps-final E] [--max-barridos K]
      p. ej.  python3 esparsidad_caso.py 0.5 1.0 198 100
Por defecto, ε_final se elige según el caso: la escala de fusión estimada con el conmutador
‖[G_B, G_C]‖/(‖G_B‖‖G_C‖), redondeada a una potencia de 10, entre 1e-12 y 1e-2 (grande cerca de la
línea crítica, pequeña en las fases con gap). Se guarda la W̃ al final de cada ε
(<prefijo>_esp_etapas.npz) para poder analizar después a otra escala.

Entrada:  Resultados_diag_local/dps<n>/<prefijo>_Mtilde.txt  (Williamson; si no está, se calcula
          con diag_local desde Resultados_covariance_matrix/dps<n>/anillo_par_N{N}_gamma{γ}_h{h}_M.txt)
          (opcional) Resultados_diag_off/dps<n>/<prefijo>_off_Mtilde.txt
          (opcional) Resultados_diag_dos_pasos/dps<n>/<prefijo>_dp_Mtilde.txt
Salida:   Resultados_esparsidad_mp/dps<n>/<prefijo>_esp_Wmp.txt   (W̃ final, precisión arbitraria)
          Resultados_esparsidad_mp/dps<n>/<prefijo>_esp_W.npy     (la misma, redondeada a doble)
          Resultados_esparsidad_mp/dps<n>/<prefijo>_esp_etapas.npz (W̃ al final de cada ε, redondeada)
          Resultados_esparsidad_mp/dps<n>/<prefijo>_esp_info.txt  (costos, picos por fila, clusters)
con <prefijo> = anillo_par_N{N}_gamma{γ}_h{h}_A{n}_B{n}_C{n}.

En el PC, para graficar un resultado:  python3 esparsidad_caso.py gamma h N dps --graficar
Requiere: numpy, mpmath y diag_local.py (y para --graficar, graf_matrix.py con plotly y kaleido).
"""
import argparse
import os
import sys
import time

import numpy as np
from mpmath import mp

PROGRAMAS = os.path.dirname(os.path.abspath(__file__))
if PROGRAMAS not in sys.path:
    sys.path.insert(0, PROGRAMAS)


def log(m):
    print(m, flush=True)


# ---------------------------------------------------------------------------
# Costo y rotaciones
# ---------------------------------------------------------------------------
def costo(X, eps):
    return float(np.log1p(np.abs(X) / eps).sum())


def mejor_angulo(r1, r2, eps):
    """Ángulo t en [0, π/2) que minimiza Σ φ(c r1 + s r2) + φ(−s r1 + c r2); devuelve (t, f(t), f(0))."""
    def f(ts):
        c, s = np.cos(ts)[:, None], np.sin(ts)[:, None]
        x = c * r1 + s * r2
        y = -s * r1 + c * r2
        return (np.log1p(np.abs(x) / eps) + np.log1p(np.abs(y) / eps)).sum(axis=1)
    ts = np.linspace(0, np.pi / 2, 64, endpoint=False)
    v = f(ts)
    t, paso = ts[np.argmin(v)], np.pi / 128
    for _ in range(4):
        ts = t + np.linspace(-paso, paso, 33)
        v = f(ts)
        t, paso = ts[np.argmin(v)], paso / 16
    return t, float(v.min()), float(f(np.array([0.0]))[0])


def redondear(Wm):
    """Copia en doble precisión, entrada por entrada, de una W̃ en precisión arbitraria."""
    return np.array([[float(x) for x in fila] for fila in Wm])


def barrido(Wm, Wd, regiones, eps, tol):
    """Un barrido sobre todos los pares de filas y de columnas de cada región.
    Wm: W̃ en precisión arbitraria (lista de filas de mpf), se rota exactamente.
    Wd: su copia redondeada (numpy), solo para buscar el ángulo; se actualiza desde Wm."""
    ganancia = 0.0
    N = len(Wm)
    for lado in ("filas", "columnas"):
        for R in regiones:
            for a in range(len(R)):
                for b in range(a + 1, len(R)):
                    i, j = R[a], R[b]
                    r1, r2 = (Wd[i], Wd[j]) if lado == "filas" else (Wd[:, i], Wd[:, j])
                    t, f_t, f_0 = mejor_angulo(r1, r2, eps)
                    if f_0 - f_t <= tol * max(f_0, 1e-300):
                        continue
                    c, s = mp.cos(t), mp.sin(t)              # c² + s² = 1 con dps dígitos
                    if lado == "filas":
                        Fi, Fj = Wm[i], Wm[j]
                        Wm[i] = [c * x + s * y for x, y in zip(Fi, Fj)]
                        Wm[j] = [c * y - s * x for x, y in zip(Fi, Fj)]
                        Wd[i] = [float(x) for x in Wm[i]]
                        Wd[j] = [float(x) for x in Wm[j]]
                    else:
                        for k in range(N):
                            fila = Wm[k]
                            x, y = fila[i], fila[j]
                            fila[i], fila[j] = c * x + s * y, c * y - s * x
                            Wd[k, i], Wd[k, j] = float(fila[i]), float(fila[j])
                    ganancia += f_0 - f_t
    return ganancia


def optimizar(W0, regiones, escala, max_barridos, tol=1e-10):
    """Continuación en ε. W0: W̃ inicial en precisión arbitraria (lista de filas de mpf).
    Devuelve (W̃ final en precisión arbitraria, lista de W̃ redondeadas al terminar cada ε)."""
    Wm = [list(fila) for fila in W0]
    Wd = redondear(Wm)
    etapas = []
    for eps in escala:
        t0 = time.time()
        for k in range(1, max_barridos + 1):
            g = barrido(Wm, Wd, regiones, eps, tol)
            if g <= 1e-9 * costo(Wd, eps):
                break
        etapas.append(Wd.copy())
        log(f"      ε = {eps:.0e}: costo {costo(Wd, eps):.4f}  ({k} barridos, {time.time() - t0:.0f} s)")
    return Wm, etapas


def error_ortogonal(Wm):
    """max |W̃ W̃ᵀ - 1| en precisión arbitraria, sobre las normas de las filas y los productos
    de filas consecutivas (comprobación barata)."""
    N = len(Wm)
    e = max(abs(mp.fsum(x * x for x in Wm[i]) - 1) for i in range(N))
    return max(e, max(abs(mp.fsum(x * y for x, y in zip(Wm[i], Wm[i + 1]))) for i in range(N - 1)))


def escala_fusion(W, n):
    """Estimación barata de la escala a la que los clusters se juntan: conmutador relativo
    ‖[G_B, G_C]‖ / (‖G_B‖ ‖G_C‖), con G_Y = W_AY W_AYᵀ (no depende de la base local)."""
    G = [W[:n, Y * n:(Y + 1) * n] @ W[:n, Y * n:(Y + 1) * n].T for Y in range(3)]
    den = np.linalg.norm(G[1]) * np.linalg.norm(G[2])
    return float(np.linalg.norm(G[1] @ G[2] - G[2] @ G[1]) / den) if den > 0 else 0.0


# ---------------------------------------------------------------------------
# Lectura de datos
# ---------------------------------------------------------------------------
def leer_matriz(archivo):
    return np.loadtxt(archivo)


def W_de_Mtilde_mp(Mt, n):
    """Igual que W_de_Mtilde, para una M~ de mpmath; devuelve una lista de filas de mpf."""
    N = 3 * n
    W = [[None] * N for _ in range(N)]
    for X in range(3):
        for Y in range(3):
            for i in range(n):
                for j in range(n):
                    W[X * n + i][Y * n + j] = Mt[2 * n * X + i, 2 * n * Y + n + j]
    return W


def W_de_Mtilde(Mt, n):
    """Mtilde en orden (a'_A | b'_A | a'_B | b'_B | a'_C | b'_C)  ->  W̃ (filas a', columnas b')."""
    N = 3 * n
    Wt = np.zeros((N, N))
    for X in range(3):
        for Y in range(3):
            Wt[X * n:(X + 1) * n, Y * n:(Y + 1) * n] = Mt[2 * n * X:2 * n * X + n,
                                                         2 * n * Y + n:2 * n * Y + 2 * n]
    return Wt


def williamson(W, regiones):
    N = W.shape[0]
    A, C = np.zeros((N, N)), np.zeros((N, N))
    for R in regiones:
        U, _, Vt = np.linalg.svd(W[np.ix_(R, R)])
        A[np.ix_(R, R)] = U.T
        C[np.ix_(R, R)] = Vt
    return A @ W @ C.T


# ---------------------------------------------------------------------------
# Análisis del resultado
# ---------------------------------------------------------------------------
def componentes(Wt, umbral):
    """Componentes conexas del grafo bipartito filas (a') – columnas (b') con |W̃| > umbral."""
    N = Wt.shape[0]
    padre = list(range(2 * N))

    def raiz(u):
        while padre[u] != u:
            padre[u] = padre[padre[u]]
            u = padre[u]
        return u
    for i, j in zip(*np.nonzero(np.abs(Wt) > umbral)):
        padre[raiz(N + j)] = raiz(i)
    comp = {}
    for u in range(2 * N):
        comp.setdefault(raiz(u), []).append(u)
    return list(comp.values())


def analizar(Wt, n, umbrales):
    N = 3 * n
    region = [i // n for i in range(N)]
    lineas = [f"ortogonalidad: {np.abs(Wt @ Wt.T - np.eye(N)).max():.1e}"]
    for u in umbrales:
        pf = (np.abs(Wt) > u).sum(axis=1)
        pc = (np.abs(Wt) > u).sum(axis=0)
        lineas.append(f"picos > {u:g}: filas con 1..6 picos {np.bincount(pf, minlength=8)[1:7].tolist()} "
                      f"(máx {pf.max()}); columnas {np.bincount(pc, minlength=8)[1:7].tolist()} (máx {pc.max()})")
    for u in umbrales:
        tipos = {}
        for comp in componentes(Wt, u):
            filas = [x for x in comp if x < N]
            cols = [x - N for x in comp if x >= N]
            regs = "".join(sorted({"ABC"[region[i]] for i in filas} | {"ABC"[region[j]] for j in cols}))
            clave = f"{len(filas) + len(cols)} en {regs}"
            tipos[clave] = tipos.get(clave, 0) + 1
            if (len(filas) == 3 and len(cols) == 3 and sorted(region[i] for i in filas) == [0, 1, 2]
                    and sorted(region[j] for j in cols) == [0, 1, 2]):
                Wb = Wt[np.ix_(sorted(filas, key=lambda i: region[i]), sorted(cols, key=lambda j: region[j]))]
                taus = [abs(Wb[i, j] ** 2 - Wb[j, i] ** 2) for i, j in ((0, 1), (1, 2), (2, 0))]
                sv = np.linalg.svd(Wb, compute_uv=False)
                lineas.append(f"   triplete ABC (umbral {u:g}): valores singulares {np.round(sv, 6).tolist()}, "
                              f"τ por corte {np.round(taus, 6).tolist()}")
        txt = ", ".join(f"{v} × ({k})" for k, v in sorted(tipos.items(), key=lambda x: int(x[0].split()[0])))
        lineas.append(f"clusters con umbral {u:g}: {txt}")
    return lineas


# ---------------------------------------------------------------------------
# Gráfica (solo en el PC)
# ---------------------------------------------------------------------------
def graficar(Wt, n, titulo, archivo_png, piso, k=10):
    import graf_matrix as mat
    N = 3 * n
    comps = componentes(Wt, piso)
    orden_c = {u: c for c, comp in enumerate(sorted(comps, key=lambda c: -len(c))) for u in comp}
    regiones = [list(range(r * n, (r + 1) * n)) for r in range(3)]
    filas, cols = [], []
    for R in regiones:
        filas += sorted(R, key=lambda i: (orden_c[i], -np.abs(Wt[i]).max()))
        cols += sorted(R, key=lambda j: (orden_c[N + j], -np.abs(Wt[:, j]).max()))
    Wo = Wt[np.ix_(filas, cols)]
    Wk, kk = mat.reducir(Wo, n, n, n, k)
    ef = [f"{m}: a'{'ABC'[r]} · c{orden_c[filas[r * n + m]]}" for r in range(3) for m in range(kk)]
    ec = [f"{m}: b'{'ABC'[r]} · c{orden_c[N + cols[r * n + m]]}" for r in range(3) for m in range(kk)]
    fig = mat.figura_reducida(Wk, kk, titulo=titulo, filas=ef, piso=piso)
    fig.update_xaxes(ticktext=ec, tickvals=list(range(3 * kk)), tickangle=-90)
    fig.update_layout(margin=dict(l=200, t=200), width=1050, height=980)
    fig.write_image(archivo_png, scale=1.5)
    return archivo_png


# ---------------------------------------------------------------------------
def main():
    p = argparse.ArgumentParser(description="Jacobi de esparsidad logarítmica para un caso.")
    p.add_argument("gamma", type=float)
    p.add_argument("h", type=float)
    p.add_argument("N", type=int)
    p.add_argument("dps", type=int)
    p.add_argument("--eps-final", type=float, default=None)
    p.add_argument("--max-barridos", type=int, default=60, help="máximo de barridos por valor de ε")
    p.add_argument("--graficar", action="store_true", help="solo graficar un resultado ya guardado (PC)")
    a = p.parse_args()
    if a.N % 3:
        raise SystemExit(f"N = {a.N} no es múltiplo de 3.")
    n = a.N // 3
    eps_final = a.eps_final
    base = f"anillo_par_N{a.N}_gamma{float(a.gamma)}_h{float(a.h)}"
    prefijo = f"{base}_A{n}_B{n}_C{n}"
    carpeta = os.path.join(PROGRAMAS, "Resultados_esparsidad_mp", f"dps{a.dps}")
    os.makedirs(carpeta, exist_ok=True)
    arch_W = os.path.join(carpeta, f"{prefijo}_esp_W.npy")
    arch_info = os.path.join(carpeta, f"{prefijo}_esp_info.txt")

    if a.graficar:
        Wt = np.load(arch_W)
        if eps_final is None:
            eps_final = float(np.load(arch_W.replace("_esp_W.npy", "_esp_etapas.npz"))["eps"][-1])
        os.makedirs(os.path.join(PROGRAMAS, "Resultados_matrices"), exist_ok=True)
        for piso, suf in ((1e-20, ""), (max(eps_final, 1e-4), "_piso")):
            png = os.path.join(PROGRAMAS, "Resultados_matrices", f"{prefijo}_dps{a.dps}_esparsidad{suf}.png")
            graficar(Wt, n, f"{base}: esparsidad log (ε final {eps_final:g})" + (f", piso {piso:g}" if suf else ""),
                     png, piso)
            log(f"guardada {png}")
        return

    if os.path.exists(arch_W) and os.path.exists(arch_info):
        log(f"{prefijo}: ya calculado en {carpeta}.")
        return
    import diag_local
    arch_M = os.path.join(PROGRAMAS, "Resultados_covariance_matrix", f"dps{a.dps}", f"{base}_M.txt")
    if not diag_local.ya_calculado(prefijo, "ABC", a.dps) and not os.path.exists(arch_M):
        log(f"No están ni la Williamson en Resultados_diag_local/dps{a.dps} ni la covarianza "
            f"{arch_M}; no hago nada.")
        return

    t_inicio = time.time()
    mp.dps = a.dps
    # Williamson en precisión arbitraria (la lee de Resultados_diag_local o la calcula y la guarda)
    Mt_w, _, _, _ = diag_local.diag_local_caso(a.gamma, a.h, a.N, n, n, a.dps, log=log)
    mp.dps = a.dps
    W_mp = W_de_Mtilde_mp(Mt_w, n)                    # W̃ de Williamson, precisión arbitraria
    W = redondear(W_mp)
    regiones = [list(range(r * n, (r + 1) * n)) for r in range(3)]
    # ε final: por defecto, la escala de fusión estimada (redondeada a potencia de 10 hacia abajo),
    # entre 1e-12 (precisión doble) y 1e-2. Cerca de la línea crítica sale grande; en las fases
    # con gap, pequeña.
    fusion = escala_fusion(W, n)          # no depende de la base local: sirve la de Williamson
    if eps_final is None:
        eps_final = 10.0 ** np.floor(np.log10(max(fusion, 1e-300)))
        eps_final = float(min(max(eps_final, 1e-12), 1e-2))
    log(f"=== γ={a.gamma}, h={a.h}, N={a.N} ({n}|{n}|{n}), dps={a.dps}; escala de fusión estimada "
        f"{fusion:.1e} -> ε final {eps_final:g} ===")
    escala = [10.0 ** (-k) for k in range(1, int(round(-np.log10(eps_final))) + 1)]

    arranques = [("Williamson", W_mp)]
    for nombre, carp, suf in (("alg 1", "Resultados_diag_off", "_off_Mtilde.txt"),
                              ("SVD dos pasos", "Resultados_diag_dos_pasos", "_dp_Mtilde.txt")):
        arch = os.path.join(PROGRAMAS, carp, f"dps{a.dps}", prefijo + suf)
        if os.path.exists(arch):
            arranques.append((nombre, W_de_Mtilde_mp(diag_local.leer_matriz(arch), n)))
        else:
            log(f"(no hay resultado de {nombre}: {os.path.basename(arch)})")

    resultados = []
    for nombre, W0 in arranques:
        c0 = costo(redondear(W0), eps_final)
        log(f"  arranque {nombre}: costo inicial {c0:.4f}")
        t0 = time.time()
        Wm, etapas = optimizar(W0, regiones, escala, a.max_barridos)
        c = costo(etapas[-1], eps_final)
        log(f"      costo final {c:.4f}  ({time.time() - t0:.0f} s)")
        resultados.append((c, nombre, c0, Wm, etapas))

    c, nombre, _, Wm, etapas = min(resultados, key=lambda r: r[0])
    Wt = etapas[-1]
    np.save(arch_W, Wt)
    diag_local.DPS = a.dps
    diag_local.guardar_matriz(arch_W.replace("_esp_W.npy", "_esp_Wmp.txt"), mp.matrix(Wm))
    # W̃ al final de cada ε (del mejor arranque), para analizar después a la escala que convenga
    np.savez_compressed(arch_W.replace("_esp_W.npy", "_esp_etapas.npz"),
                        eps=np.array(escala), **{f"W_{k}": Wk for k, Wk in enumerate(etapas)})
    umbrales = sorted({1e-1, 1e-2, 1e-4, eps_final}, reverse=True)
    with open(arch_info, "w", encoding="utf-8") as f:
        f.write(f"gamma: {a.gamma}\nh: {a.h}\nN: {a.N}\nn: {n}\ndps: {a.dps}\n"
                f"escala_fusion_estimada: {fusion:.3e}\neps_final: {eps_final:g}\n")
        for cc, nn, c0, _, _ in resultados:
            f.write(f"arranque {nn}: costo inicial {c0:.6f}, costo final {cc:.6f}\n")
        f.write(f"mejor arranque: {nombre}\n")
        f.write(f"error de ortogonalidad (precisión arbitraria): {mp.nstr(error_ortogonal(Wm), 3)}\n")
        for linea in analizar(Wt, n, umbrales):
            f.write(linea + "\n")
        f.write(f"segundos: {time.time() - t_inicio:.0f}\n")
    log(f"=== Terminado en {time.time() - t_inicio:.0f} s; mejor arranque: {nombre}. "
        f"Resultados en Resultados_esparsidad_mp/dps{a.dps}/ ===")
    for linea in analizar(Wt, n, umbrales):
        log("  " + linea)


if __name__ == "__main__":
    main()
