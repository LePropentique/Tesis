"""
Algoritmo del punto medio (Procrustes a mitad de camino / geodésica X(1/2)), sobre una covarianza
YA GUARDADA, y su W̃ reducida dibujada con graf_matrix.

    1. SVD de las dos familias: W_AB = U2 S2 V2^T (familia F2) y W_BA = U3 S3 V3^T (familia F3),
       en la base de los sitios, con diag_dos_pasos._svd (precisión arbitraria).
    2. Libertades: el orden (de mayor a menor) y los signos. Cada par (u3_k, v3_k) se invierte si
       u2_k·u3_k < 0, para que U2 y U3 queden lo más cerca posible; luego se ajusta para que
       det(U2^T U3) = det(V2^T V3) = +1.
    3. Geodésica X(t) = U2 R^t con R = U2^T U3, y Y(t) = V2 S^t con S = V2^T V3. R^(1/2) es la
       rotación de medio ángulo en cada plano de R (raiz_rotacion, real y ortogonal).
       X(1/2) equidista de U2 y U3: es la solución natural de ||Ω U2 - U3|| = ½ ||U2 - U3||.
    4. La misma U = X(t), V = Y(t) en las tres regiones: W̃_XY = U^T W_XY V (diag_dos_pasos._transformar).

Uso (en la carpeta Programas):
    py punto_medio.py                       caso por defecto: gamma=0.5, h=0.3, N=198, dps=70, k=10
    py punto_medio.py 0.5 0.3 198 70 10

Lee:      Resultados_covariance_matrix/dps<n>/anillo_par_N{N}_gamma{γ}_h{h}_M.txt
Escribe:  Resultados_punto_medio/dps<n>/<prefijo>_pm_t{0,0.5,1}_W.npy  y  <prefijo>_pm_info.txt
          Resultados_matrices/<prefijo>_dps<n>_pm_t{0,0.5,1}_W_reducida_k<k>.html y .png
          (t = 0: solo F2 diagonal; t = 0.5: punto medio; t = 1: solo F3 diagonal)
Requiere lo que ya usas: numpy, mpmath, plotly (y kaleido para el .png).
"""
import os
import sys
import time
import numpy as np
from mpmath import mp

import diag_local as diag
import diag_dos_pasos as dp
import graf_matrix as mat

PROGRAMAS = os.path.dirname(os.path.abspath(__file__))


def a_mp(L):
    return mp.matrix(L)


def a_listas(A):
    return [[A[i, j] for j in range(A.cols)] for i in range(A.rows)]


def det_signo(A):
    return 1 if mp.det(A) > 0 else -1


def norma(A):
    return mp.sqrt(mp.fsum(A[i, j] ** 2 for i in range(A.rows) for j in range(A.cols)))


def error_ortogonal(A):
    E = A.T * A - mp.eye(A.rows)
    return max(abs(E[i, j]) for i in range(A.rows) for j in range(A.cols))


def fijar_signos(U2, V2, U3, V3, s3, log):
    """Signos de los pares (u3_k, v3_k) para acercar U3 a U2, y det R = det S = +1."""
    n = U2.rows
    for k in range(n):
        if mp.fsum(U2[i, k] * U3[i, k] for i in range(n)) < 0:
            for i in range(n):
                U3[i, k] = -U3[i, k]
                V3[i, k] = -V3[i, k]
    dU = det_signo(U2.T * U3)
    dV = det_signo(V2.T * V3)
    if dU < 0 and dV < 0:
        # invertir el par (u3_k, v3_k) que menos se parece al de U2 cambia los dos signos
        k = min(range(n), key=lambda k: abs(mp.fsum(U2[i, k] * U3[i, k] for i in range(n))))
        for i in range(n):
            U3[i, k] = -U3[i, k]
            V3[i, k] = -V3[i, k]
        log(f"  par {k} de F3 invertido para que det R = det S = +1")
    elif dU != dV:
        # el producto de los dos signos no cambia al invertir pares: se invierte solo v3_k del
        # valor singular más pequeño, que cambia W_BA en 2 s_k
        k = n - 1
        lado = V3 if dV < 0 else U3
        for i in range(n):
            lado[i, k] = -lado[i, k]
        log(f"  det R y det S tenían signos distintos: se invirtió solo un vector del último par "
            f"(s = {mp.nstr(s3[k], 3)}, cambio en W_BA de {mp.nstr(2 * s3[k], 3)})")
    return U3, V3


def raiz_rotacion(R, log=print):
    """Raíz cuadrada REAL y ortogonal de una rotación R (det R = +1): la rotación de medio ángulo
    en cada plano. Con C = (R + R^T)/2 = Q diag(c) Q^T (c = cos φ en cada plano),
        R^(1/2) = (1 + R) (2(1 + C))^(-1/2)      en los planos con φ ≠ π,
    porque 1 + R = 2 cos(φ/2) R^(1/2) y 2 cos(φ/2) = sqrt(2(1 + cos φ)).
    En los planos con φ = π (R = -1 ahí) la geodésica más corta no es única: se toma una rotación
    de π/2 en pares de vectores propios (cualquier par da el mismo punto medio en distancia)."""
    n = R.rows
    C = (R + R.T) / 2
    c, Q = mp.eigsy(C)
    tol = mp.mpf(10) ** (-(mp.dps // 2))
    reg = [k for k in range(n) if c[k] + 1 > tol]
    pi_ = [k for k in range(n) if c[k] + 1 <= tol]
    G = mp.zeros(n, n)
    for k in reg:
        g = 1 / mp.sqrt(2 * (1 + c[k]))
        for i in range(n):
            for j in range(n):
                G[i, j] += g * Q[i, k] * Q[j, k]
    H = (mp.eye(n) + R) * G
    if pi_:
        log(f"  {len(pi_)} direcciones con ángulo π: se rotan π/2 por pares")
        for a, b in zip(pi_[0::2], pi_[1::2]):
            for i in range(n):
                for j in range(n):
                    H[i, j] += Q[i, b] * Q[j, a] - Q[i, a] * Q[j, b]
    E = H * H - R
    log(f"  comprobación: max|H² - R| = {mp.nstr(max(abs(E[i, j]) for i in range(n) for j in range(n)), 3)}, "
        f"error ortogonal {mp.nstr(error_ortogonal(H), 3)}")
    return H


def potencia(R, t, log=print):
    """R^t para t = 0, 1/2 o 1."""
    if t == 0:
        return mp.eye(R.rows)
    if t == 1:
        return R
    return raiz_rotacion(R, log)


def W_numpy(Tb, n):
    W = np.zeros((3 * n, 3 * n))
    for i, X in enumerate("ABC"):
        for j, Y in enumerate("ABC"):
            W[i * n:(i + 1) * n, j * n:(j + 1) * n] = np.array([[float(x) for x in fila] for fila in Tb[X + Y]])
    return W


def main():
    gamma, h, N, dps, k = 0.5, 1.0, 198, 100, 10
    if len(sys.argv) >= 5:
        gamma, h, N, dps = float(sys.argv[1]), float(sys.argv[2]), int(sys.argv[3]), int(sys.argv[4])
    if len(sys.argv) >= 6:
        k = int(sys.argv[5])
    n = N // 3
    mp.dps = dps
    diag.DPS = dps
    log = lambda m: print(m, flush=True)
    prefijo = f"anillo_par_N{N}_gamma{gamma}_h{h}_A{n}_B{n}_C{n}"
    t0 = time.time()

    log(f"Leyendo la covarianza γ={gamma}, h={h}, N={N}, dps={dps}...")
    M = diag.leer_covarianza(gamma, h, N, dps)
    W = [[M[i, N + j] for j in range(N)] for i in range(N)]       # W = M_ab en la base de sitios
    Wb = dp._bloques(W, n)

    log("SVD de W_AB (F2) y de W_BA (F3)...")
    U2, s2, V2 = (a_mp(x) if i != 1 else x for i, x in enumerate(dp._svd(Wb["AB"])))
    U3, s3, V3 = (a_mp(x) if i != 1 else x for i, x in enumerate(dp._svd(Wb["BA"])))
    U3, V3 = fijar_signos(U2, V2, U3, V3, s3, log)
    R, S = U2.T * U3, V2.T * V3
    log(f"  det R = {mp.nstr(mp.det(R), 6)}, det S = {mp.nstr(mp.det(S), 6)}; "
        f"||U2 - U3|| = {mp.nstr(norma(U2 - U3), 6)}, ||V2 - V3|| = {mp.nstr(norma(V2 - V3), 6)}")

    carpeta = os.path.join(PROGRAMAS, "Resultados_punto_medio", f"dps{dps}")
    os.makedirs(carpeta, exist_ok=True)
    nombres = {0: "solo F2 diagonal (t = 0)", 0.5: "punto medio (t = 1/2)", 1: "solo F3 diagonal (t = 1)"}
    info = [f"gamma: {gamma}", f"h: {h}", f"N: {N}", f"regiones: {n}|{n}|{n}", f"dps: {dps}",
            f"||U2 - U3|| = {mp.nstr(norma(U2 - U3), 10)},  ||V2 - V3|| = {mp.nstr(norma(V2 - V3), 10)}"]
    for t in (0, 0.5, 1):
        log(f"t = {t}: geodésica y transformación...")
        Rt, St = potencia(R, t, log), potencia(S, t, log)
        X, Y = U2 * Rt, V2 * St
        dX2, dX3 = norma(X - U2), norma(X - U3)
        Tb = dp._transformar(Wb, a_listas(X), a_listas(Y))
        j, por = dp.medir(Tb)
        linea = (f"t = {t}: j = {mp.nstr(j, 6)};  j_AB = {mp.nstr(por['AB'], 4)}, j_BA = {mp.nstr(por['BA'], 4)}; "
                 f"||X - U2|| = {mp.nstr(dX2, 6)}, ||X - U3|| = {mp.nstr(dX3, 6)}; "
                 f"error ortogonal de X: {mp.nstr(error_ortogonal(X), 3)}")
        log("  " + linea)
        info.append(linea)
        Wn = W_numpy(Tb, n)
        np.save(os.path.join(carpeta, f"{prefijo}_pm_t{t}_W.npy"), Wn)
        # la gráfica, con graf_matrix
        Wk, kk = mat.reducir_regiones(Wn, (n, n, n), k)
        titulo = (f"W̃ reducida, {nombres[t]}, j = {mp.nstr(j, 3)}<br>(γ={gamma}, h={h}, N={N}, "
                  f"A|B|C = {n}|{n}|{n}, dps={dps}, {kk} modos por región)")
        base = os.path.join(mat._salida(), f"{prefijo}_dps{dps}_pm_t{t}_W_reducida_k{kk}")
        mat.graficar_reducida(Wk, kk, archivo=base + ".html", titulo=titulo)
        try:
            mat.figura_reducida(Wk, kk, titulo=titulo).write_image(base + ".png", scale=2)
            log(f"  -> {os.path.relpath(base, PROGRAMAS)}.png y .html")
        except Exception as e:
            log(f"  -> {os.path.relpath(base, PROGRAMAS)}.html (no se pudo guardar el .png: {type(e).__name__})")
    with open(os.path.join(carpeta, f"{prefijo}_pm_info.txt"), "w", encoding="utf-8") as f:
        f.write("\n".join(info) + "\n")
    log(f"=== Terminado en {time.time() - t0:.0f} s. Resumen en Resultados_punto_medio/dps{dps}/{prefijo}_pm_info.txt ===")


if __name__ == "__main__":
    main()
