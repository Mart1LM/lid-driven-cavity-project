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


    Gauss-Seidel  : on écrase p au fur et à mesure, donc chaque nœud profite des
                    valeurs déjà mises à jour de ses voisins (en théorie ~2x moins
                    d'itérations que Jacobi ; mesuré ici : un peu moins).
    SOR           : Gauss-Seidel + « sur-relaxation » : on dépasse un peu la valeur
                    de Gauss-Seidel, p = (1-omega)*p_ancien + omega*p_GS. Avec un bon
                    omega (entre 1 et 2) c'est beaucoup plus rapide.
                    omega = 1 redonne exactement Gauss-Seidel.

# >>> MODIF MAILLAGE RAFFINÉ n°1 (docstring) ------------------------------------
MAILLAGE NON UNIFORME (clé « raffiner_le_maillage: true » du .yml)
------------------------------------------------------------------
Le maillage reste ORTHOGONAL (produit de deux maillages 1D x[i] et y[j]) mais
les pas varient d'un nœud à l'autre. Au nœud i, avec les pas locaux

    hm = x[i] - x[i-1]      hp = x[i+1] - x[i]

la dérivée seconde à 3 points sur pas variable s'écrit

    d2phi/dx2 (x_i) ~= 2/(hm+hp) * [ (phi[i+1]-phi[i])/hp - (phi[i]-phi[i-1])/hm ]
                     =  ax_m[i]*phi[i-1] - (ax_m[i]+ax_p[i])*phi[i] + ax_p[i]*phi[i+1]
    avec   ax_m[i] = 2 / (hm*(hm+hp))      ax_p[i] = 2 / (hp*(hm+hp))

(idem en y avec ay_m[j], ay_p[j]). Sur maillage uniforme, ax_m = ax_p = 1/dx^2 :
on retrouve exactement le stencil d'origine. La mise à jour d'un nœud devient

    p_nouveau[i,j] = ( ax_m[i]*p[i-1,j] + ax_p[i]*p[i+1,j]
                     + ay_m[j]*p[i,j-1] + ay_p[j]*p[i,j+1] - b[i,j] )
                     / ( ax_m[i] + ax_p[i] + ay_m[j] + ay_p[j] )

Ce stencil DOIT être celui de schemas_espace.laplacian_variable (sinon Poisson
résout un autre opérateur que celui que le reste du code utilise).
Les coefficients ne dépendent que de i (ou de j) : on les calcule une fois par
appel de solve_poisson (coût O(nx+ny), négligeable) et on les passe aux noyaux
numba sous forme de tableaux 1D.

Les formules d'origine (maillage uniforme) sont conservées TELLES QUELLES dans
les fonctions *_uniform. solve_poisson choisit entre *_uniform et *_variable
(seul endroit de ce fichier qui lit par["raffiner_le_maillage"], cf. INTERFACES
1b.3).
# <<< FIN MODIF n°1 -------------------------------------------------------------

STRUCTURE DU FICHIER
--------------------
    1. noyaux de calcul (boucles sur les nœuds) : step_jacobi, step_sor, residual_max
       (versions *_uniform d'origine + versions *_variable)
    2. une boucle d'itération commune : _iterate (arrêt, CL, historique)
    3. les solveurs : jacobi, sor  (versions *_uniform et *_variable)
    4. solve_poisson : choisit le solveur selon par["poisson_solver"]
       et le maillage selon par["raffiner_le_maillage"]

POUR AJOUTER UN SOLVEUR (gradient conjugué, red-black...) :
    écrire une fonction « sweep » (voir _sweep_jacobi_uniform), un solveur qui
    appelle _iterate avec ce sweep, et l'ajouter aux deux dictionnaires
    POISSON_SOLVERS_UNIFORM et POISSON_SOLVERS_VARIABLE.


CONVENTIONS (voir INTERFACES.md)
--------------------------------
- Tableaux de forme (nx, ny), p[i, j] <-> point (x[i], y[j]).
  (Attention : dans un script « meshgrid » par défaut, c'est l'inverse, p[j, i].)
- Seuls les nœuds intérieurs 1..n-2 sont calculés ; les nœuds de paroi sont fixés
  par conditions_limite.apply_bc_pressure, appelée à CHAQUE itération.
- Aucun argument n'est modifié : les solveurs travaillent sur une copie de p0.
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
# 1. Noyaux de calcul : une boucle sur les nœuds intérieurs
# ==========================================================================

# >>> MODIF n°2 : les trois noyaux d'origine sont RENOMMÉS en *_uniform (suffixe
# seul : le corps des fonctions est strictement inchangé), conformément à
# INTERFACES 1b.8 (« *_uniform = code d'origine, inchangé »).

#     step_sor    -> step_sor_uniform
#     residual_max-> residual_max_uniform


@njit
def step_sor_uniform(p, b, cx, cy, omega):
    """
    Un balayage de SOR, EN PLACE (omega = 1 : Gauss-Seidel). (Maillage UNIFORME.)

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
def residual_max_uniform(p, b, cx, cy):
    """
    Résidu de l'équation : max sur les nœuds intérieurs de |laplacien(p) - b|.
    C'est « de combien p rate l'équation de Poisson » (0 = solution exacte).
    (Maillage UNIFORME.)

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
# <<< FIN MODIF n°2


# >>> MODIF n°3 : coefficients du stencil à pas variable (couche Python, numpy).
def laplacian_coefficients(x):
    """
    Coefficients du stencil à 3 points de la dérivée seconde sur un maillage 1D
    à pas variable (voir MODIF n°1 pour la formule).

    Arguments :
        x : coordonnées des nœuds, tableau 1D (n,), strictement croissant

    Retourne : (a_minus, a_plus), deux tableaux 1D (n,)
        a_minus[i] = 2 / (hm*(hm+hp))   coefficient de phi[i-1]
        a_plus[i]  = 2 / (hp*(hm+hp))   coefficient de phi[i+1]
        avec hm = x[i]-x[i-1], hp = x[i+1]-x[i]. Nuls aux deux extrémités
        (les nœuds de paroi ne sont pas des inconnues, ces valeurs ne servent pas).
        Le coefficient du nœud central est -(a_minus + a_plus).
    """
    x = np.asarray(x, dtype=np.float64)
    h = np.diff(x)                       # h[i] = x[i+1] - x[i], taille n-1
    hm = h[:-1]                          # pas à gauche des nœuds 1..n-2
    hp = h[1:]                           # pas à droite des nœuds 1..n-2
    a_minus = np.zeros_like(x)
    a_plus = np.zeros_like(x)
    a_minus[1:-1] = 2.0 / (hm * (hm + hp))
    a_plus[1:-1] = 2.0 / (hp * (hm + hp))
    return a_minus, a_plus
# <<< FIN MODIF n°3


# >>> MODIF n°4 : noyaux numba pour pas variable. Même structure que les noyaux
# *_uniform ; seuls cx, cy (scalaires) sont remplacés par quatre tableaux 1D
# (ax_m[i], ax_p[i], ay_m[j], ay_p[j]) issus de laplacian_coefficients.

@njit
def step_sor_variable(p, b, ax_m, ax_p, ay_m, ay_p, omega):
    """
    Un balayage de SOR EN PLACE (omega = 1 : Gauss-Seidel), maillage NON uniforme.

    Arguments :
        p     : pression, (nx, ny), MODIFIÉE (nœuds intérieurs)
        b     : second membre, (nx, ny)
        ax_m, ax_p : coefficients en x, tableaux (nx,)  (laplacian_coefficients(x))
        ay_m, ay_p : coefficients en y, tableaux (ny,)  (laplacian_coefficients(y))
        omega : coefficient de sur-relaxation
    """
    nx, ny = p.shape
    for i in range(1, nx - 1):
        for j in range(1, ny - 1):
            diag = ax_m[i] + ax_p[i] + ay_m[j] + ay_p[j]
            p_gs = (ax_m[i] * p[i - 1, j] + ax_p[i] * p[i + 1, j]
                    + ay_m[j] * p[i, j - 1] + ay_p[j] * p[i, j + 1]
                    - b[i, j]) / diag
            p[i, j] = (1.0 - omega) * p[i, j] + omega * p_gs


@njit
def residual_max_variable(p, b, ax_m, ax_p, ay_m, ay_p):
    """
    Résidu max sur les nœuds intérieurs de |laplacien(p) - b|, maillage NON uniforme.
    Arguments : voir step_sor_variable.

    Retourne : float.
    """
    nx, ny = p.shape
    res = 0.0
    for i in range(1, nx - 1):
        for j in range(1, ny - 1):
            lap = (ax_m[i] * p[i - 1, j] - (ax_m[i] + ax_p[i]) * p[i, j]
                   + ax_p[i] * p[i + 1, j]
                   + ay_m[j] * p[i, j - 1] - (ay_m[j] + ay_p[j]) * p[i, j]
                   + ay_p[j] * p[i, j + 1])
            r = abs(lap - b[i, j])
            if r > res:
                res = r
    return res
# <<< FIN MODIF n°4


# ==========================================================================
# 2. Boucle d'itération commune
# ==========================================================================

# >>> MODIF n°5 : les « sweeps » reçoivent désormais `geom`, un TUPLE de
# coefficients géométriques, au lieu de (cx, cy) : geom = (cx, cy) en uniforme,
# geom = (ax_m, ax_p, ay_m, ay_p) en variable. Le tuple est dépaqueté (*geom)
# pour appeler le noyau. Un sweep par (méthode, maillage).

def _sweep_sor_uniform(p, work, b, geom, omega):
    """
    Un balayage de SOR (maillage uniforme, en place ; `work` ne sert pas).

    Arguments : geom = (cx, cy).
    Retourne : (p, work).
    """
    step_sor_uniform(p, b, *geom, omega)
    return p, work



def _sweep_sor_variable(p, work, b, geom, omega):
    """
    Un balayage de SOR (maillage non uniforme, en place ; `work` ne sert pas).

    Arguments : geom = (ax_m, ax_p, ay_m, ay_p).
    Retourne : (p, work).
    """
    step_sor_variable(p, b, *geom, omega)
    return p, work
# <<< FIN MODIF n°5


# >>> MODIF n°6 : _iterate ne calcule plus cx, cy lui-même et ne connaît plus
# dx, dy. Il reçoit `geom` (tuple de coefficients) et la fonction `residual`
# correspondant au maillage. Le reste de la boucle est INCHANGÉ.
#   avant : _iterate(sweep, b, p0, dx, dy, tol, maxiter, omega, history)
#   après : _iterate(sweep, residual, b, p0, geom, tol, maxiter, omega, history)
def _iterate(sweep, residual, b, p0, geom, tol, maxiter, omega, history):
    """
    Boucle commune : répète « balayage, CL de pression, calcul du résidu »
    jusqu'à convergence ou jusqu'à maxiter.

    Critère d'arrêt (RELATIF) :  max|laplacien(p) - b|  <=  tol * max|b|.
    On compare au « poids » du second membre pour que tol ait le même sens
    quelle que soit l'échelle de b (qui dépend de rho et de dt).

    Arguments :
        sweep    : fonction de balayage (_sweep_jacobi_* ou _sweep_sor_*)
        residual : fonction de résidu (residual_max_uniform ou _variable),
                   appelée residual(p, b, *geom)
        b        : second membre, (nx, ny)
        p0       : pression de départ, (nx, ny) (non modifiée)
        geom     : tuple de coefficients géométriques (cx, cy) ou
                   (ax_m, ax_p, ay_m, ay_p), transmis tels quels à sweep/residual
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

    res = residual(p, b, *geom)
    if history is not None:
        history.append(res)

    n_iter = 0
    while res > res_target and n_iter < maxiter:
        p, work = sweep(p, work, b, geom, omega)
        apply_bc_pressure(p)      # en place : dp/dn = 0 à chaque itération
        res = residual(p, b, *geom)
        n_iter += 1
        if history is not None:
            history.append(res)

    return p, n_iter, res
# <<< FIN MODIF n°6


# ==========================================================================
# 3. Les solveurs
# ==========================================================================

# >>> MODIF n°7 : sor -> sor_uniform (corps inchangé
# sauf l'appel à _iterate : cx, cy sont calculés ici, ils l'étaient avant dans
# _iterate). dx, dy restent des scalaires : autorisé pour les fonctions
# *_uniform (INTERFACES 1b.2). Ajout de jacobi_variable et sor_variable, qui
# reçoivent les tableaux x, y.



def sor_uniform(b, p0, dx, dy, tol, maxiter, omega, history=None):
    """
    Gauss-Seidel avec sur-relaxation (SOR) pour laplacien(p) = b
    (maillage UNIFORME). omega = 1 : Gauss-Seidel simple.

    Arguments :
        b       : second membre, (nx, ny)
        p0      : pression de départ, (nx, ny) (non modifiée)
        dx, dy  : pas d'espace (scalaires)
        tol     : tolérance relative sur le résidu (voir _iterate)
        maxiter : nombre maximal d'itérations
        omega   : coefficient de sur-relaxation, 0 < omega < 2
                  (voir optimal_omega pour une bonne valeur)
        history : optionnel, liste où l'on récolte le résidu de chaque itération

    Retourne : (p, n_iter, res_poisson)
    """
    geom = (1.0 / dx**2, 1.0 / dy**2)
    return _iterate(_sweep_sor_uniform, residual_max_uniform, b, p0, geom,
                    tol, maxiter, omega=omega, history=history)



def sor_variable(b, p0, x, y, tol, maxiter, omega, history=None):
    """
    SOR pour laplacien(p) = b sur maillage NON uniforme. omega = 1 : Gauss-Seidel.

    Arguments :
        b       : second membre, (nx, ny)
        p0      : pression de départ, (nx, ny) (non modifiée)
        x, y    : coordonnées des nœuds, tableaux 1D (nx,) et (ny,)
        tol     : tolérance relative sur le résidu (voir _iterate)
        maxiter : nombre maximal d'itérations
        omega   : coefficient de sur-relaxation, 0 < omega < 2.
                  ATTENTION : optimal_omega n'est valable qu'en maillage
                  uniforme ; sur maillage raffiné, régler omega par essais.
        history : optionnel, liste où l'on récolte le résidu de chaque itération

    Retourne : (p, n_iter, res_poisson)
    """
    geom = laplacian_coefficients(x) + laplacian_coefficients(y)
    return _iterate(_sweep_sor_variable, residual_max_variable, b, p0, geom,
                    tol, maxiter, omega=omega, history=history)
# <<< FIN MODIF n°7


def optimal_omega(nx, ny, dx, dy):
    """
    Estimation du omega optimal de SOR pour le stencil à 5 points.

    Formule classique : omega = 2 / (1 + sqrt(1 - rho_J^2)), où rho_J est le
    rayon spectral de Jacobi. Pour une grille carrée, cela donne
    omega = 2 / (1 + sin(pi/N)). Les conditions de Neumann ne sont pas
    exactement le cas de la formule (établie pour Dirichlet) : c'est une bonne
    valeur de départ, à affiner par essais autour de ce nombre.

    # >>> MODIF n°8 : fonction INCHANGÉE, commentaire ajouté seulement. Cette
    # formule suppose un maillage UNIFORME (dx, dy scalaires). Sur maillage
    # raffiné elle ne s'applique pas : prendre par["omega"] réglé par essais.
    # <<< FIN MODIF n°8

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

# >>> MODIF n°9 : un dictionnaire par type de maillage (même idée que
# SPACE_SCHEMES_UNIFORM / SPACE_SCHEMES_VARIABLE de schemas_espace).
# Les fonctions _solve_* reçoivent x, y (et non plus dx, dy). En uniforme, dx et
# dy sont retrouvés par x[1]-x[0] et y[1]-y[0] (INTERFACES 1b.2) : le calcul
# est donc identique au code d'origine.

def _solve_gauss_seidel_uniform(b, p0, x, y, par):
    p, _, _ = sor_uniform(b, p0, x[1] - x[0], y[1] - y[0],
                          par["tol"], par["maxiter"], OMEGA_GAUSS_SEIDEL)
    return p


def _solve_sor_uniform(b, p0, x, y, par):
    p, _, _ = sor_uniform(b, p0, x[1] - x[0], y[1] - y[0],
                          par["tol"], par["maxiter"], par["omega"])
    return p



def _solve_gauss_seidel_variable(b, p0, x, y, par):
    p, _, _ = sor_variable(b, p0, x, y, par["tol"], par["maxiter"],
                           OMEGA_GAUSS_SEIDEL)
    return p


def _solve_sor_variable(b, p0, x, y, par):
    p, _, _ = sor_variable(b, p0, x, y, par["tol"], par["maxiter"], par["omega"])
    return p


POISSON_SOLVERS_UNIFORM = {
    "gauss_seidel": _solve_gauss_seidel_uniform,
    "sor": _solve_sor_uniform,
}

POISSON_SOLVERS_VARIABLE = {
    "gauss_seidel": _solve_gauss_seidel_variable,
    "sor": _solve_sor_variable,
}


def solve_poisson(b, p0, x, y, par):
    """
    Résout laplacien(p) = b avec le solveur choisi par par["poisson_solver"]
    ("jacobi", "gauss_seidel" ou "sor"), sur maillage uniforme ou raffiné selon
    par["raffiner_le_maillage"]. Utilise aussi par["tol"], par["maxiter"]
    et, pour "sor", par["omega"].

    Arguments :
        b    : second membre, (nx, ny)
        p0   : pression de départ, (nx, ny) (non modifiée)
        x, y : coordonnées des nœuds, tableaux 1D (nx,) et (ny,)
               (avant : dx, dy scalaires)
        par  : dictionnaire des paramètres

    Retourne : p, NOUVEAU tableau (nx, ny).

    Lève ValueError si le nom de solveur est inconnu.

    Important (maillage raffiné) : pour que le système soit résoluble, b doit
    vérifier la condition de compatibilité PONDÉRÉE  sum(w_ij * b_ij) = 0 avec
    w_ij = (x[i+1]-x[i-1])/2 * (y[j+1]-y[j-1])/2. C'est pression.solve_pressure
    qui s'en charge (MODIF pression n°4).
    """
    name = par["poisson_solver"]
    # Seul endroit de poisson.py qui lit le booléen (INTERFACES 1b.3).
    solvers = (POISSON_SOLVERS_VARIABLE if par["raffiner_le_maillage"]
               else POISSON_SOLVERS_UNIFORM)
    if name not in solvers:
        raise ValueError(
            f"poisson_solver inconnu : '{name}'. "
            f"Choix possibles : {list(solvers)}"
        )
    return solvers[name](b, p0, x, y, par)
# <<< FIN MODIF n°9