"""
poisson.py : solveurs de l'équation de Poisson (utilisés UNIQUEMENT par l'étape 3, pression)
==============================================================================================

PROBLÈME RÉSOLU
---------------
    laplacien(p) = b        sur les nœuds intérieurs,     dp/dn = 0 sur les parois

avec b = rho/dt * div (calculé dans pression.py). On discrétise le laplacien
par le stencil à 5 points (le même que schemas_espace.laplacian) :

    cx*(p[i+1,j] - 2 p[i,j] + p[i-1,j]) + cy*(p[i,j+1] - 2 p[i,j] + p[i,j-1]) = b[i,j]
    avec cx = 1/dx^2 et cy = 1/dy^2.

On isole p[i,j] pour obtenir la « mise à jour » d'un nœud :

    p_nouveau[i,j] = ( cx*(p[i+1,j] + p[i-1,j]) + cy*(p[i,j+1] + p[i,j-1]) - b[i,j] )
                     / ( 2*(cx + cy) )

Les trois méthodes ne diffèrent que par la façon d'appliquer cette formule :

    Jacobi        : on calcule TOUS les nouveaux p à partir des ANCIENS (tableau à part).
    Gauss-Seidel  : on écrase p au fur et à mesure, donc chaque nœud profite des
                    valeurs déjà mises à jour de ses voisins (en théorie ~2x moins
                    d'itérations que Jacobi ; mesuré ici : un peu moins).
    SOR           : Gauss-Seidel + « sur-relaxation » : on dépasse un peu la valeur
                    de Gauss-Seidel, p = (1-omega)*p_ancien + omega*p_GS. Avec un bon
                    omega (entre 1 et 2) c'est beaucoup plus rapide.
                    omega = 1 redonne exactement Gauss-Seidel.

MAILLAGE RAFFINÉ (par["raffiner_le_maillage"] = True)
-----------------------------------------------------
Les pas ne sont plus constants : en un nœud i, hm = x[i]-x[i-1], hp = x[i+1]-x[i].
Le stencil devient

    cxp*(p[i+1,j] - p[i,j]) + cxm*(p[i-1,j] - p[i,j]) + (idem en y) = b[i,j]
    cxp = 2 / (hp*(hm+hp))      cxm = 2 / (hm*(hm+hp))

et la mise à jour d'un nœud est

    p_nouveau[i,j] = ( cxp*p[i+1,j] + cxm*p[i-1,j] + cyp*p[i,j+1] + cym*p[i,j-1] - b[i,j] )
                     / ( cxp + cxm + cyp + cym )

Si hm = hp = dx, alors cxp = cxm = 1/dx^2 : on retrouve exactement la formule
du maillage uniforme. Les coefficients ne dépendent que de i (en x) et de j (en y) :
on les calcule UNE FOIS par appel de solveur (laplacian_coefficients).

STRUCTURE DU FICHIER
--------------------
    1. noyaux de calcul, maillage uniforme : step_jacobi, step_sor, residual_max
       noyaux de calcul, maillage raffiné   : step_jacobi_var, step_sor_var, residual_max_var
    2. une boucle d'itération commune : _iterate (arrêt, CL, historique), qui reçoit
       le balayage, le résidu et les coefficients à utiliser
    3. les solveurs : jacobi, sor (pas constants), jacobi_var, sor_var (pas variables)
    4. get_poisson_solver / solve_poisson : choisit le solveur selon
       par["poisson_solver"] ET par["raffiner_le_maillage"]

POUR AJOUTER UN SOLVEUR (gradient conjugué, red-black...) :
    écrire une fonction « sweep » (voir _sweep_jacobi), un solveur qui appelle
    _iterate avec ce sweep, et l'ajouter aux deux dictionnaires POISSON_SOLVERS
    et POISSON_SOLVERS_VAR.


CONVENTIONS (voir INTERFACES.md)
--------------------------------
- Tableaux de forme (nx, ny), p[i, j] <-> point (x[i], y[j]).
  (Attention : dans un script « meshgrid » par défaut, c'est l'inverse, p[j, i].)
- Seuls les nœuds intérieurs 1..n-2 sont calculés ; les nœuds de paroi sont fixés
  par conditions_limite.apply_bc_pressure, appelée à CHAQUE itération.
- Aucun argument n'est modifié : les solveurs travaillent sur une copie de p0.
- Interface publique : solve_poisson(b, p0, x, y, par). Les solveurs bas niveau
  jacobi / sor gardent (dx, dy), jacobi_var / sor_var prennent (x, y).
"""
import numpy as np

from conditions_limite import apply_bc_pressure

try:
    from numba import njit
except ImportError:                      # pas de numba : même code, en Python pur
    def njit(func):
        print("error import numba")
        return func


# Gauss-Seidel = SOR avec omega = 1 (définition mathématique, pas un réglage).
OMEGA_GAUSS_SEIDEL = 1.0


# ==========================================================================
# 1a. Noyaux de calcul, maillage uniforme (code d'origine, inchangé)
# ==========================================================================
@njit
def step_jacobi(p, p_new, b, cx, cy):
    """
    Un balayage de Jacobi : p_new[i,j] calculé à partir des valeurs de p.

    Arguments :
        p     : pression actuelle, (nx, ny), NON modifiée
        p_new : tableau (nx, ny) où l'on écrit le résultat (nœuds intérieurs)
        b     : second membre, (nx, ny)
        cx,cy : 1/dx^2 et 1/dy^2
    """
    nx, ny = p.shape
    inv_diag = 1.0 / (2.0 * (cx + cy))
    for i in range(1, nx - 1):
        for j in range(1, ny - 1):
            p_new[i, j] = ((p[i + 1, j] + p[i - 1, j]) * cx
                           + (p[i, j + 1] + p[i, j - 1]) * cy
                           - b[i, j]) * inv_diag


@njit
def step_sor(p, b, cx, cy, omega):
    """
    Un balayage de SOR, EN PLACE (omega = 1 : Gauss-Seidel).

    Arguments :
        p     : pression, (nx, ny), MODIFIÉE (nœuds intérieurs)
        b     : second membre, (nx, ny)
        cx,cy : 1/dx^2 et 1/dy^2
        omega : coefficient de sur-relaxation
    """
    nx, ny = p.shape
    inv_diag = 1.0 / (2.0 * (cx + cy))
    for i in range(1, nx - 1):
        for j in range(1, ny - 1):
            p_gs = ((p[i + 1, j] + p[i - 1, j]) * cx
                    + (p[i, j + 1] + p[i, j - 1]) * cy
                    - b[i, j]) * inv_diag
            p[i, j] = (1.0 - omega) * p[i, j] + omega * p_gs


@njit
def residual_max(p, b, cx, cy):
    """
    Résidu de l'équation : max sur les nœuds intérieurs de |laplacien(p) - b|.
    C'est « de combien p rate l'équation de Poisson » (0 = solution exacte).

    Retourne : float.
    """
    nx, ny = p.shape
    res = 0.0
    for i in range(1, nx - 1):
        for j in range(1, ny - 1):
            lap = (cx * (p[i + 1, j] - 2.0 * p[i, j] + p[i - 1, j])
                   + cy * (p[i, j + 1] - 2.0 * p[i, j] + p[i, j - 1]))
            r = abs(lap - b[i, j])
            if r > res:
                res = r
    return res


# ==========================================================================
# 1b. Noyaux de calcul, maillage raffiné (pas variables)
# ==========================================================================
@njit
def step_jacobi_var(p, p_new, b, cxp, cxm, cyp, cym):
    """
    Un balayage de Jacobi, maillage non uniforme.

    Arguments :
        p     : pression actuelle, (nx, ny), NON modifiée
        p_new : tableau (nx, ny) où l'on écrit le résultat (nœuds intérieurs)
        b     : second membre, (nx, ny)
        cxp, cxm : coefficients du voisin i+1 et i-1, shape (nx,)
        cyp, cym : coefficients du voisin j+1 et j-1, shape (ny,)
    """
    nx, ny = p.shape
    for i in range(1, nx - 1):
        for j in range(1, ny - 1):
            diag = cxp[i] + cxm[i] + cyp[j] + cym[j]
            p_new[i, j] = (cxp[i] * p[i + 1, j] + cxm[i] * p[i - 1, j]
                           + cyp[j] * p[i, j + 1] + cym[j] * p[i, j - 1]
                           - b[i, j]) / diag


@njit
def step_sor_var(p, b, cxp, cxm, cyp, cym, omega):
    """
    Un balayage de SOR EN PLACE, maillage non uniforme (omega = 1 : Gauss-Seidel).
    Mêmes arguments que step_jacobi_var, plus omega.
    """
    nx, ny = p.shape
    for i in range(1, nx - 1):
        for j in range(1, ny - 1):
            diag = cxp[i] + cxm[i] + cyp[j] + cym[j]
            p_gs = (cxp[i] * p[i + 1, j] + cxm[i] * p[i - 1, j]
                    + cyp[j] * p[i, j + 1] + cym[j] * p[i, j - 1]
                    - b[i, j]) / diag
            p[i, j] = (1.0 - omega) * p[i, j] + omega * p_gs


@njit
def residual_max_var(p, b, cxp, cxm, cyp, cym):
    """
    Résidu max sur les nœuds intérieurs de |laplacien(p) - b|, maillage non
    uniforme. Retourne : float.
    """
    nx, ny = p.shape
    res = 0.0
    for i in range(1, nx - 1):
        for j in range(1, ny - 1):
            lap = (cxp[i] * (p[i + 1, j] - p[i, j])
                   + cxm[i] * (p[i - 1, j] - p[i, j])
                   + cyp[j] * (p[i, j + 1] - p[i, j])
                   + cym[j] * (p[i, j - 1] - p[i, j]))
            r = abs(lap - b[i, j])
            if r > res:
                res = r
    return res


def laplacian_coefficients(x, y):
    """
    Coefficients du stencil de Poisson à pas variables (calculés une fois).

    En un nœud intérieur i, avec hm = x[i]-x[i-1] et hp = x[i+1]-x[i] :
        cxp[i] = 2 / (hp*(hm+hp))      (voisin i+1)
        cxm[i] = 2 / (hm*(hm+hp))      (voisin i-1)
    Idem en y avec j. Les valeurs aux nœuds de paroi (indices 0 et n-1) sont
    mises à 0 : elles ne sont jamais utilisées.

    Arguments :
        x : coordonnées des nœuds en x, shape (nx,)
        y : coordonnées des nœuds en y, shape (ny,)

    Retourne : (cxp, cxm, cyp, cym), shapes (nx,), (nx,), (ny,), (ny,).
    """
    def _coeffs(s):
        h = np.diff(s)                 # h[k] = s[k+1] - s[k]
        hm = h[:-1]                    # pas à gauche des nœuds 1..n-2
        hp = h[1:]                     # pas à droite des nœuds 1..n-2
        cp = np.zeros_like(s)
        cm = np.zeros_like(s)
        cp[1:-1] = 2.0 / (hp * (hm + hp))
        cm[1:-1] = 2.0 / (hm * (hm + hp))
        return cp, cm

    cxp, cxm = _coeffs(x)
    cyp, cym = _coeffs(y)
    return cxp, cxm, cyp, cym


# ==========================================================================
# 2. Boucle d'itération commune
# ==========================================================================
# Chaque balayage a la même signature : sweep(p, work, b, coeffs, omega).
# `coeffs` est un tuple : (cx, cy) en maillage uniforme,
# (cxp, cxm, cyp, cym) en maillage raffiné.
def _sweep_jacobi(p, work, b, coeffs, omega):
    """
    Un balayage de Jacobi, pas constants. Écrit dans `work`, puis échange les
    deux tableaux : le nouveau p devient `work`, l'ancien p devient le tableau
    de travail.

    Retourne : (p, work) mis à jour.
    """
    step_jacobi(p, work, b, *coeffs)
    return work, p


def _sweep_sor(p, work, b, coeffs, omega):
    """
    Un balayage de SOR, pas constants (en place ; `work` ne sert pas).

    Retourne : (p, work).
    """
    step_sor(p, b, *coeffs, omega)
    return p, work


def _sweep_jacobi_var(p, work, b, coeffs, omega):
    """Un balayage de Jacobi, pas variables. Retourne : (p, work) mis à jour."""
    step_jacobi_var(p, work, b, *coeffs)
    return work, p


def _sweep_sor_var(p, work, b, coeffs, omega):
    """Un balayage de SOR, pas variables (en place). Retourne : (p, work)."""
    step_sor_var(p, b, *coeffs, omega)
    return p, work


def _iterate(sweep, residual, coeffs, b, p0, tol, maxiter, omega, history):
    """
    Boucle commune : répète « balayage, CL de pression, calcul du résidu »
    jusqu'à convergence ou jusqu'à maxiter.

    Critère d'arrêt (RELATIF) :  max|laplacien(p) - b|  <=  tol * max|b|.
    On compare au « poids » du second membre pour que tol ait le même sens
    quelle que soit l'échelle de b (qui dépend de rho et de dt).

    Arguments :
        sweep    : fonction de balayage (_sweep_jacobi, _sweep_sor, et leurs
                   versions _var)
        residual : fonction de résidu (residual_max ou residual_max_var)
        coeffs   : tuple de coefficients du stencil : (cx, cy) ou
                   (cxp, cxm, cyp, cym), à passer tel quel à sweep et residual
        b        : second membre, (nx, ny)
        p0       : pression de départ, (nx, ny) (non modifiée)
        tol      : tolérance relative
        maxiter  : nombre maximal d'itérations
        omega    : coefficient de sur-relaxation (ignoré par Jacobi)
        history  : None, ou une liste dans laquelle on ajoute le résidu à chaque
                   itération (pour tracer la courbe de convergence)

    Retourne : (p, n_iter, res_poisson)
        p           : nouveau tableau (nx, ny)
        n_iter      : nombre d'itérations faites. n_iter == maxiter signifie
                      très probablement « pas convergé »
        res_poisson : résidu absolu final, max|laplacien(p) - b|
    """
    p = p0.copy()                 # on ne touche jamais à p0
    apply_bc_pressure(p)          # départ cohérent avec dp/dn = 0
    work = p.copy()               # tableau de travail (utile pour Jacobi)

    # Seuil d'arrêt ; eps évite un seuil nul si b = 0 (fluide au repos).
    res_target = tol * max(np.max(np.abs(b)), np.finfo(float).eps)

    res = residual(p, b, *coeffs)
    if history is not None:
        history.append(res)

    n_iter = 0
    while res > res_target and n_iter < maxiter:
        p, work = sweep(p, work, b, coeffs, omega)
        apply_bc_pressure(p)      # en place : dp/dn = 0 à chaque itération
        res = residual(p, b, *coeffs)
        n_iter += 1
        if history is not None:
            history.append(res)

    return p, n_iter, res


# ==========================================================================
# 3. Les solveurs
# ==========================================================================
def jacobi(b, p0, dx, dy, tol, maxiter, history=None):
    """
    Itérations de Jacobi pour laplacien(p) = b, MAILLAGE UNIFORME.

    Arguments :
        b       : second membre, (nx, ny)
        p0      : pression de départ, (nx, ny) (non modifiée)
        dx, dy  : pas d'espace
        tol     : tolérance relative sur le résidu (voir _iterate)
        maxiter : nombre maximal d'itérations
        history : optionnel, liste où l'on récolte le résidu de chaque itération

    Retourne : (p, n_iter, res_poisson)
    """
    coeffs = (1.0 / dx**2, 1.0 / dy**2)
    return _iterate(_sweep_jacobi, residual_max, coeffs, b, p0, tol, maxiter,
                    omega=None, history=history)


def sor(b, p0, dx, dy, tol, maxiter, omega, history=None):
    """
    Gauss-Seidel avec sur-relaxation (SOR) pour laplacien(p) = b, MAILLAGE UNIFORME.
    omega = 1 : Gauss-Seidel simple.

    Arguments :
        b       : second membre, (nx, ny)
        p0      : pression de départ, (nx, ny) (non modifiée)
        dx, dy  : pas d'espace
        tol     : tolérance relative sur le résidu (voir _iterate)
        maxiter : nombre maximal d'itérations
        omega   : coefficient de sur-relaxation, 0 < omega < 2
                  (voir optimal_omega pour une bonne valeur)
        history : optionnel, liste où l'on récolte le résidu de chaque itération

    Retourne : (p, n_iter, res_poisson)
    """
    coeffs = (1.0 / dx**2, 1.0 / dy**2)
    return _iterate(_sweep_sor, residual_max, coeffs, b, p0, tol, maxiter,
                    omega=omega, history=history)


def jacobi_var(b, p0, x, y, tol, maxiter, history=None):
    """
    Itérations de Jacobi pour laplacien(p) = b, MAILLAGE RAFFINÉ (pas variables).

    Arguments :
        b       : second membre, (nx, ny)
        p0      : pression de départ, (nx, ny) (non modifiée)
        x, y    : coordonnées des nœuds, shapes (nx,) et (ny,)
        tol     : tolérance relative sur le résidu (voir _iterate)
        maxiter : nombre maximal d'itérations
        history : optionnel, liste où l'on récolte le résidu de chaque itération

    Retourne : (p, n_iter, res_poisson)
    """
    coeffs = laplacian_coefficients(x, y)
    return _iterate(_sweep_jacobi_var, residual_max_var, coeffs, b, p0, tol,
                    maxiter, omega=None, history=history)


def sor_var(b, p0, x, y, tol, maxiter, omega, history=None):
    """
    SOR pour laplacien(p) = b, MAILLAGE RAFFINÉ (pas variables).
    omega = 1 : Gauss-Seidel simple.

    Arguments :
        b       : second membre, (nx, ny)
        p0      : pression de départ, (nx, ny) (non modifiée)
        x, y    : coordonnées des nœuds, shapes (nx,) et (ny,)
        tol     : tolérance relative sur le résidu (voir _iterate)
        maxiter : nombre maximal d'itérations
        omega   : coefficient de sur-relaxation, 0 < omega < 2. optimal_omega
                  n'est PAS valable ici (voir sa docstring) : à régler par essais.
        history : optionnel, liste où l'on récolte le résidu de chaque itération

    Retourne : (p, n_iter, res_poisson)
    """
    coeffs = laplacian_coefficients(x, y)
    return _iterate(_sweep_sor_var, residual_max_var, coeffs, b, p0, tol,
                    maxiter, omega=omega, history=history)


def optimal_omega(nx, ny, dx, dy):
    """
    Estimation du omega optimal de SOR pour le stencil à 5 points,
    MAILLAGE UNIFORME UNIQUEMENT.

    Formule classique : omega = 2 / (1 + sqrt(1 - rho_J^2)), où rho_J est le
    rayon spectral de Jacobi. Pour une grille carrée, cela donne
    omega = 2 / (1 + sin(pi/N)). Les conditions de Neumann ne sont pas
    exactement le cas de la formule (établie pour Dirichlet) : c'est une bonne
    valeur de départ, à affiner par essais autour de ce nombre.

    Sur maillage raffiné, la formule ne s'applique pas (les pas varient) : on
    règle omega par essais, en comparant n_iter pour quelques valeurs
    (par exemple entre 1.5 et 1.95).

    Arguments :
        nx, ny : nombre de nœuds en x et en y
        dx, dy : pas d'espace

    Retourne : float, entre 1 et 2.
    """
    cx = 1.0 / dx**2
    cy = 1.0 / dy**2
    rho_jacobi = (cx * np.cos(np.pi / (nx - 1)) + cy * np.cos(np.pi / (ny - 1))) / (cx + cy)
    return 2.0 / (1.0 + np.sqrt(1.0 - rho_jacobi**2))


# ==========================================================================
# 4. Choix du solveur à partir du .yml
# ==========================================================================
# Tous les « _solve_* » ont la MÊME signature (b, p0, x, y, par) : c'est ce qui
# permet à solve_poisson de ne pas se soucier du maillage. Les versions à pas
# constants en déduisent dx et dy de x et y.
def _solve_jacobi(b, p0, x, y, par):
    p, _, _ = jacobi(b, p0, x[1] - x[0], y[1] - y[0], par["tol"], par["maxiter"])
    return p


def _solve_gauss_seidel(b, p0, x, y, par):
    p, _, _ = sor(b, p0, x[1] - x[0], y[1] - y[0], par["tol"], par["maxiter"],
                  OMEGA_GAUSS_SEIDEL)
    return p


def _solve_sor(b, p0, x, y, par):
    p, _, _ = sor(b, p0, x[1] - x[0], y[1] - y[0], par["tol"], par["maxiter"],
                  par["omega"])
    return p


def _solve_jacobi_var(b, p0, x, y, par):
    p, _, _ = jacobi_var(b, p0, x, y, par["tol"], par["maxiter"])
    return p


def _solve_gauss_seidel_var(b, p0, x, y, par):
    p, _, _ = sor_var(b, p0, x, y, par["tol"], par["maxiter"], OMEGA_GAUSS_SEIDEL)
    return p


def _solve_sor_var(b, p0, x, y, par):
    p, _, _ = sor_var(b, p0, x, y, par["tol"], par["maxiter"], par["omega"])
    return p


POISSON_SOLVERS = {
    "jacobi": _solve_jacobi,
    "gauss_seidel": _solve_gauss_seidel,
    "sor": _solve_sor,
}

POISSON_SOLVERS_VAR = {
    "jacobi": _solve_jacobi_var,
    "gauss_seidel": _solve_gauss_seidel_var,
    "sor": _solve_sor_var,
}


def get_poisson_solver(nom_solveur: str, raffiner_le_maillage: bool = False):
    """
    Renvoie le solveur de Poisson choisi par son nom, de signature
    (b, p0, x, y, par) -> p.

    Si raffiner_le_maillage est False : version à pas constant.
    Sinon : version à pas variable.
    Lève ValueError si le nom est inconnu.
    """
    table = POISSON_SOLVERS_VAR if raffiner_le_maillage else POISSON_SOLVERS
    if nom_solveur not in table:
        raise ValueError(
            f"poisson_solver inconnu : '{nom_solveur}'. "
            f"Choix possibles : {list(table)}"
        )
    return table[nom_solveur]


def solve_poisson(b, p0, x, y, par):
    """
    Résout laplacien(p) = b avec le solveur choisi par par["poisson_solver"]
    ("jacobi", "gauss_seidel" ou "sor"), en version à pas constant ou à pas
    variable selon par["raffiner_le_maillage"]. Utilise aussi par["tol"],
    par["maxiter"] et, pour "sor", par["omega"].

    Arguments :
        b      : second membre, (nx, ny)
        p0     : pression de départ, (nx, ny) (non modifiée)
        x, y   : coordonnées des nœuds, shapes (nx,) et (ny,)
        par    : dictionnaire des paramètres

    Retourne : p, NOUVEAU tableau (nx, ny).

    Lève ValueError si le nom de solveur est inconnu.
    """
    raffiner = par.get("raffiner_le_maillage", False)
    solver = get_poisson_solver(par["poisson_solver"], raffiner)
    return solver(b, p0, x, y, par)