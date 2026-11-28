"""
adi.py : diffusion par la méthode ADI (Alternating Direction Implicit)
======================================================================
Schéma de Peaceman-Rachford : d'ordre 2 en temps ET en espace, stable quel que soit dt.

PROBLÈME RÉSOLU (étape 2 du pas fractionné)
-------------------------------------------
    du/dt = nu * (d2u/dx2 + d2u/dy2)        et la même chose pour v

Un schéma implicite en 2D demanderait de résoudre un gros système à nx*ny inconnues.
L'ADI contourne cela en traitant UNE direction à la fois, ce qui ne donne que des
systèmes TRIDIAGONAUX (peu coûteux : algorithme de Thomas).

LE SCHÉMA : deux demi-pas de dt/2 (notations du cours, section 6.3 : a = nu)
-----------------------------------------------------------------------------
Notons Dxx et Dyy les différences finies centrées d'ordre 2 SANS le 1/dx^2 (resp. 1/dy^2) :
    Dxx phi = phi[i+1] - 2 phi[i] + phi[i-1]        Dyy phi = phi[j+1] - 2 phi[j] + phi[j-1]
et  Fo_x = nu*dt/dx^2,  Fo_y = nu*dt/dy^2  (donc (a dt/2) d2/dy2  <->  (Fo_y/2) Dyy).

    (1) demi-pas 1 : implicite en x, explicite en y             -> half_step_x
        phi_demi - (Fo_x/2) Dxx phi_demi = phi_n + (Fo_y/2) Dyy phi_n
    (2) demi-pas 2 : implicite en y, explicite en x             -> half_step_y
        phi_demi + (Fo_x/2) Dxx phi_demi = phi_n+1 - (Fo_y/2) Dyy phi_n+1
        (c'est l'équation (2) du cours ; elle équivaut à (1 - Fo_y/2 Dyy) phi_n+1 = (1 + Fo_x/2 Dxx) phi_demi)

Dans chaque demi-pas, le membre de droite est connu, et à gauche il reste, pour chaque
ligne (ou colonne) de la grille, un système tridiagonal indépendant des autres.
Ici Dxx et Dyy sont les opérateurs « à 3 points » ci-dessus (ce n'est pas
schemas_espace.laplacian, car l'ADI a besoin des deux directions séparément).

CONDITIONS AUX LIMITES (cours, section 6.3.4)
---------------------------------------------
Seuls les nœuds intérieurs sont inconnus ; les parois sont des valeurs imposées (Dirichlet)
fournies par conditions_limite.apply_bc_velocity. phi_n et phi_n+1 sont de vraies solutions :
on leur impose les parois à l'instant t, resp. t + dt. Mais phi_demi n'est PAS une solution
à un instant physique : ses parois doivent vérifier la relation obtenue en additionnant (1) et (2) :

    phi_demi = (phi_n + phi_n+1)/2 + (Fo_y/4) * (Dyy phi_n - Dyy phi_n+1)

(le terme en Dyy est un terme de paroi : dérivée seconde le long de la paroi). Deux cas,
comme dans le cours :
- paroi uniforme ou linéaire (Dyy = 0) : phi_demi = (phi_n + phi_n+1)/2 ;
- sinon, d'après le cours, utiliser (phi_n + phi_n+1)/2 ou phi_n seul introduit une erreur d'ordre 1.
set_intermediate_x_walls applique la relation complète (elle contient le cas particulier).
Elle s'applique aux parois PERPENDICULAIRES à la direction implicite du demi-pas 1, ici
x = 0 et x = Lx, et elle doit être imposée AVANT la résolution du demi-pas 1, car ce sont
les CL de cette résolution implicite. Les parois y = 0 et y = Ly sont, au demi-pas 2, les CL
du champ au temps n+1 (valeurs à t + dt) : aucun traitement spécial.
(Note sur le coefficient : la somme de (1) et (2) donne bien Fo_y/4, c'est-à-dire a dt/4 ;
c'est vérifié numériquement dans test_adi.py. Si la formule de votre cours affiche a dt/2,
vérifiez la présence d'un facteur 1/2 devant la parenthèse.)

ORDRE DES AXES : faut-il alterner ?
-----------------------------------
Non. Ici Dxx et Dyy commutent (grille rectangulaire, nu constant) : commencer par x ou par y
donne le MÊME résultat (écart ~1e-16, vérifié dans test_adi.py, y compris avec un couvercle
en rampe). Le « Alternating » de ADI désigne l'alternance des directions implicites
à l'intérieur d'un pas, pas d'un pas à l'autre. Alterner l'ordre à chaque pas n'a d'intérêt que
si les opérateurs ne commutent pas (coefficients variables, advection traitée implicitement...).

PROPRIÉTÉS
----------
- ordre 2 en temps et en espace ;
- inconditionnellement stable : plus de contrainte dt <= fourier * dx^2 / nu ;
- attention aux pas de temps énormes : les modes très rapides ne sont presque pas
  amortis, ce qui peut dégrader la précision si dt est très au-dessus de la limite explicite
  (je n'ai pas observé d'oscillation dans mes tests jusqu'à 100 fois la limite, mais
  vérifiez sur le cas réel, surtout près des coins du couvercle).

COMMENT L'UTILISER (3 réglages)
-------------------------------
1. diffusion.py : importer diffusion_adi et ajouter  "adi": diffusion_adi  à DIFFUSION_METHODS.
2. .yml : diffusion_method: adi
3. fonctions_diverses.compute_dt : en ADI, retirer la contrainte de Fourier (garder la
   contrainte advective cfl*dx/|u|max), voir INTERFACES section 7.
par["time_scheme"] est IGNORÉ pour la diffusion en ADI (le schéma est son propre schéma en temps).

CONVENTIONS (voir INTERFACES.md)
--------------------------------
- Tableaux (nx, ny), [i, j] <-> point (x[i], y[j]).
- Aucun argument n'est modifié : on renvoie de nouveaux tableaux.
"""
import numpy as np
from numba import njit
from conditions_limite import apply_bc_velocity


# ==========================================================================
# Résolution d'un système tridiagonal (algorithme de Thomas)
# ==========================================================================

@njit
def solve_tridiagonal(a, b, c, d):
    """
    Résout T x = d pour une matrice tridiagonale T à coefficients CONSTANTS :
    a sur la sous-diagonale, b sur la diagonale, c sur la sur-diagonale.

    L'algorithme de Thomas est une élimination de Gauss simplifiée : une passe
    « descendante » qui élimine la sous-diagonale, puis une remontée.

    Arguments :
        a, b, c : nombres (coefficients de la matrice)
        d       : tableau (m, k). Chaque COLONNE est un second membre : on résout
                  donc k systèmes de taille m en même temps (les k lignes de la grille).

    Retourne : x, tableau (m, k), solution de chaque système.
    """
    m = d.shape[0]
    c_prime = np.zeros(m)
    d_prime = np.zeros_like(d)

    # passe descendante
    c_prime[0] = c / b
    d_prime[0] = d[0] / b
    for i in range(1, m):
        denom = b - a * c_prime[i - 1]
        c_prime[i] = c / denom
        d_prime[i] = (d[i] - a * d_prime[i - 1]) / denom

    # remontée
    x = np.zeros_like(d)
    x[-1] = d_prime[-1]
    for i in range(m - 2, -1, -1):
        x[i] = d_prime[i] - c_prime[i] * x[i + 1]
    return x


# ==========================================================================
# Un demi-pas ADI
# ==========================================================================
@njit
def half_step_x(phi, Fo_x, Fo_y):
    """
    Demi-pas « implicite en x, explicite en y » :
        (1 - Fo_x/2 * Dxx) phi_new = (1 + Fo_y/2 * Dyy) phi        (nœuds intérieurs)

    Arguments :
        phi    : champ (nx, ny), parois déjà à la bonne valeur
        Fo_x, Fo_y : nu*dt/dx^2 et nu*dt/dy^2

    Retourne : nouveau tableau (nx, ny) ; les parois sont recopiées de phi.
    """
    inner = phi[1:-1, 1:-1]
    # membre de droite : phi + (Fo_y/2) * Dyy(phi)   (explicite en y)
    rhs = inner + 0.5 * Fo_y * (phi[1:-1, 2:] - 2.0 * inner + phi[1:-1, :-2])
    # les parois gauche/droite sont connues : leur contribution passe à droite
    rhs[0, :] += 0.5 * Fo_x * phi[0, 1:-1]
    rhs[-1, :] += 0.5 * Fo_x * phi[-1, 1:-1]

    new = phi.copy()
    new[1:-1, 1:-1] = solve_tridiagonal(-0.5 * Fo_x, 1.0 + Fo_x, -0.5 * Fo_x, rhs)
    return new

@njit
def half_step_y(phi, Fo_x, Fo_y):
    """
    Demi-pas « implicite en y, explicite en x » :
        (1 - Fo_y/2 * Dyy) phi_new = (1 + Fo_x/2 * Dxx) phi        (nœuds intérieurs)

    Astuce : c'est le demi-pas en x appliqué au tableau TRANSPOSÉ, en échangeant Fo_x et Fo_y.
    Arguments et retour : comme half_step_x.
    """
    return np.ascontiguousarray(half_step_x(phi.T, Fo_y, Fo_x).T)

@njit
def set_intermediate_x_walls(phi_half, phi_n, phi_np, Fo_y):
    """
    Impose, sur les parois x = 0 et x = Lx de phi_half, la valeur que doit avoir le champ
    intermédiaire (cours 6.3.4) :
        phi_demi = (phi_n + phi_n+1)/2 + (Fo_y/4) * (Dyy phi_n - Dyy phi_n+1)
    où Dyy est la dérivée seconde (sans 1/dy^2) LE LONG de la paroi, en y.
    Si la paroi est uniforme ou linéaire en y, ou ne change pas pendant dt (couvercle constant),
    le terme en Dyy est nul et on retrouve simplement la demi-somme.
    À appeler AVANT half_step_x : ces valeurs sont les CL de la résolution implicite en x.

    Arguments :
        phi_half : champ (nx, ny) dont on fixe les parois x ; MODIFIÉ en place (c'est notre copie)
        phi_n    : champ avec parois à l'instant t, tableau (nx, ny)
        phi_np   : champ avec parois à l'instant t + dt, tableau (nx, ny)
        Fo_y       : nu*dt/dy^2
    """
    change = phi_np - phi_n                                   # variation des parois pendant dt
    for i in (0, -1):                                         # paroi x = 0, puis x = Lx
        along_wall = change[i, 2:] - 2.0 * change[i, 1:-1] + change[i, :-2]    # Dyy le long de la paroi
        phi_half[i, 1:-1] = 0.5 * (phi_n[i, 1:-1] + phi_np[i, 1:-1]) - 0.25 * Fo_y * along_wall


# ==========================================================================
# Fonction appelée par diffusion.py
# ==========================================================================
def diffusion_adi(u_star, v_star, t, dt, dx, dy, par):
    """
    Étape 2 du pas fractionné par la méthode ADI (Peaceman-Rachford).
    Même signature que diffusion.diffusion_step.

    Arguments :
        u_star, v_star : vitesse après l'étape 1, tableaux (nx, ny)
        t              : instant au début du pas
        dt             : pas de temps
        dx, dy         : pas d'espace
        par            : dictionnaire des paramètres (utilise par["nu"] et, via
                         apply_bc_velocity, les paramètres du couvercle)

    Retourne : (u_2star, v_2star), NOUVEAUX tableaux (nx, ny).
        u_star et v_star ne sont pas modifiés.
    """
    Fo_x = par["nu"] * dt / dx**2
    Fo_y = par["nu"] * dt / dy**2

    # champs avec les parois à l'instant t, puis à l'instant t + dt
    u_n, v_n = u_star.copy(), v_star.copy()
    u_np, v_np = u_star.copy(), v_star.copy()
    apply_bc_velocity(u_n, v_n, t, par)
    apply_bc_velocity(u_np, v_np, t + dt, par)

    # --- demi-pas 1 : implicite en x ---
    # Les parois x = 0 et x = Lx du champ intermédiaire sont les CL de cette résolution
    # implicite : elles doivent donc être imposées AVANT de résoudre (formule du cours).
    # La partie explicite en y utilise le champ au temps n, parois à l'instant t.
    u_mid, v_mid = u_n.copy(), v_n.copy()
    set_intermediate_x_walls(u_mid, u_n, u_np, Fo_y)
    set_intermediate_x_walls(v_mid, v_n, v_np, Fo_y)
    u = half_step_x(u_mid, Fo_x, Fo_y)
    v = half_step_x(v_mid, Fo_x, Fo_y)

    # Parois y = 0 et y = Ly : valeurs à t + dt (champ au temps n+1). Ce ne sont pas des valeurs
    # du champ intermédiaire : elles servent de CL à la résolution implicite en y du demi-pas 2.
    for phi_half, phi_np in ((u, u_np), (v, v_np)):
        phi_half[:, 0] = phi_np[:, 0]
        phi_half[:, -1] = phi_np[:, -1]

    # --- demi-pas 2 : implicite en y ---
    u = half_step_y(u, Fo_x, Fo_y)
    v = half_step_y(v, Fo_x, Fo_y)

    apply_bc_velocity(u, v, t + dt, par)         # CL en fin de pas
    return u, v