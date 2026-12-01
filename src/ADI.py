"""
adi.py : diffusion par la méthode ADI (Alternating Direction Implicit)
======================================================================
Schéma de Peaceman-Rachford, tel que présenté dans le cours (chapitre 6, section 6.3) :
d'ordre 2 en temps ET en espace, inconditionnellement stable, et réduit à des systèmes
tridiagonaux 1D. Il approche le schéma de Crank-Nicolson.

PLAN DU FICHIER
---------------
  1. Le schéma (équations du cours)                    -> en-tête, ci-dessous
  2. Les conditions aux limites, dont le couvercle instationnaire -> en-tête, ci-dessous
  3. Le code : solve_tridiagonal, half_step_x, half_step_y,
               set_intermediate_walls, two_half_steps, adi_step, diffusion_adi
  4. [MODIF maillage raffiné] Section « Maillage raffiné » : second_diff_coeffs,
               half_step_x_variable, half_step_y_variable, set_intermediate_walls_variable,
               two_half_steps_variable, adi_step_variable (en tête de fichier : section 4)

1. LE SCHÉMA (cours 6.3 et 6.3.1)
=================================
Problème (étape 2 du pas fractionné) :   du/dt = a * (d2u/dx2 + d2u/dy2),   idem pour v   (a = nu)

Notations : Ax et Ay sont les dérivées secondes centrées d'ordre 2,
    (Ax phi)[i,j] = (phi[i+1,j] - 2 phi[i,j] + phi[i-1,j]) / dx^2,   idem Ay en y.
Nombres de Fourier :  Fo_x = a dt/dx^2  et  Fo_y = a dt/dy^2.
Dans le code, Dxx et Dyy sont les mêmes différences SANS le 1/dx^2 (resp. 1/dy^2), donc
(a dt/2) Ax = (Fo_x/2) Dxx.

    demi-pas 1 : implicite en x, explicite en y                -> half_step_x
        (I - a dt/2 Ax) phi_demi = (I + a dt/2 Ay) phi_n
        soit  -Fo_x/2 phi_demi[i-1,j] + (1+Fo_x) phi_demi[i,j] - Fo_x/2 phi_demi[i+1,j]
            =  Fo_y/2 phi_n[i,j-1]  + (1-Fo_y) phi_n[i,j]      + Fo_y/2 phi_n[i,j+1]
    demi-pas 2 : implicite en y, explicite en x                -> half_step_y
        (I - a dt/2 Ay) phi_n+1 = (I + a dt/2 Ax) phi_demi

Pour chaque ligne j (demi-pas 1) puis chaque colonne i (demi-pas 2) il reste un système
tridiagonal, résolu par l'algorithme de Thomas. Le cours boucle sur les lignes ; ici on résout
toutes les lignes EN MÊME TEMPS avec NumPy (solve_tridiagonal) : c'est le même calcul.

Alternance des directions (cours, remarque de 6.3.2) : « pour équilibrer les erreurs numériques
dans toutes les directions, la première direction implicite alterne entre x et y à chaque
itération ». diffusion_adi reçoit le numéro de pas n : n pair -> x d'abord, n impair -> y d'abord.
Le cas « y d'abord » est le MÊME code appliqué aux tableaux transposés (x et y échangés).

2. CONDITIONS AUX LIMITES (cours 6.3.4)
=======================================
Seuls les nœuds intérieurs sont inconnus. Les 4 parois sont des valeurs imposées (Dirichlet)
fournies par conditions_limite.apply_bc_velocity(u, v, t, par), qui peut dépendre du temps
(couvercle instationnaire U(t), y compris les coins). On utilise ces valeurs à deux instants :
    phi_n    : parois à l'instant t       (début du pas)
    phi_n+1  : parois à l'instant t + dt  (fin du pas)

Le champ intermédiaire phi_demi, lui, n'est PAS une solution à un instant physique. Pour savoir
quelles parois de phi_demi servent, regardons ce que chaque demi-pas utilise :

  Demi-pas 1 (implicite en x), sur les lignes j intérieures :
     - parois PERPENDICULAIRES à x (x = 0 et x = Lx) : ce sont les CL de la résolution
       implicite -> il faut des valeurs de phi_demi : formule de 6.3.4 (voir ci-dessous) ;
     - parois PERPENDICULAIRES à y (y = 0 et y = Ly, où se trouve le couvercle) : elles ne
       servent que dans le terme explicite (I + Fo_y/2 Dyy) phi_n, qui est écrit avec phi_n :
       on y met donc les valeurs à l'instant t. Aucune valeur de phi_demi n'est nécessaire.
  Demi-pas 2 (implicite en y), sur les colonnes i intérieures :
     - parois y = 0 et y = Ly : CL du champ phi_n+1 -> valeurs à t + dt ;
     - parois x = 0 et x = Lx : elles servent dans le terme explicite (I + Fo_x/2 Dxx) phi_demi :
       ce sont les valeurs de phi_demi du demi-pas 1 (formule de 6.3.4).

Donc, quand on commence par x, la formule de 6.3.4 s'applique aux parois x = 0 et x = Lx ; le
couvercle (y = Ly) est pris à t dans le demi-pas 1 et à t + dt dans le demi-pas 2.
Quand on commence par y (un pas sur deux, à cause de l'alternance), les rôles s'échangent : la
formule s'applique aux parois y = 0 et y = Ly, donc AU COUVERCLE, et les parois x sont prises à
t + dt. Les deux couples de parois sont donc traités avec la formule, un pas sur deux.

La formule de 6.3.4 (relation de sommation des deux demi-pas) :

    phi_demi(paroi) = (phi_n + phi_n+1)/2 + (a dt/4) * (d2phi/dy2|n - d2phi/dy2|n+1)      [x d'abord]

où d2/dy2 est la dérivée seconde LE LONG de la paroi (en y pour une paroi x = cste).
 - paroi uniforme ou linéaire le long d'elle-même : le terme en d2/dy2 est nul et
   phi_demi = (phi_n + phi_n+1)/2 ;
 - sinon, d'après le cours, utiliser (phi_n + phi_n+1)/2 ou phi_n seul introduit une erreur
   d'ordre 1 (non observée sur notre cavité, voir plus bas).
Cette relation est celle de set_intermediate_walls. Elle doit être imposée AVANT de résoudre le
demi-pas 1, car ces valeurs sont les CL de cette résolution.

Couvercle instationnaire U(t), cas par cas :
 - x d'abord : le couvercle entre par phi_n (à t) et phi_n+1 (à t + dt). Aux nœuds des parois
   latérales voisins du coin, le terme en d2/dy2 est non nul : les coins du couvercle ont la vitesse
   du couvercle (convention d'apply_bc_velocity), donc la paroi latérale n'est pas uniforme.
   Correction : -(Fo_y/4) * (U(t+dt) - U(t)), au seul nœud (0, ny-2) et (nx-1, ny-2).
 - y d'abord : la relation s'applique au couvercle lui-même. Il est uniforme en x, donc
   phi_demi(couvercle) = (U(t) + U(t+dt))/2 : la vitesse du couvercle à mi-pas (cas « uniforme »).
 - couvercle constant : tous ces termes sont nuls, aucun effet.
Les parois latérales et le fond sont au repos (u = v = 0). Pour la vitesse v, tout est nul.

Ce qu'on a mesuré (test_adi.py) : l'ordre en temps est 2 avec un couvercle en rampe ou oscillant,
que l'on commence par x ou par y, et les deux ordres donnent le même champ à 1e-16 près.

3. AUTRES POINTS DU COURS, VÉRIFIÉS DANS test_adi.py
----------------------------------------------------
 - 6.3.2 : ordre 2 en temps (et en espace) ; l'écart avec Crank-Nicolson décroît en dt^2 ;
 - 6.3.3 : stabilité inconditionnelle : sur un mode propre, phi_n+1 = sigma * phi_n avec
           sigma = (1 - a dt/2 kx'^2)(1 - a dt/2 ky'^2) / ((1 + a dt/2 kx'^2)(1 + a dt/2 ky'^2)),
           donc |sigma| <= 1 pour tout dt ;
 - 6.3.5 : la solution de Laplace discrète est un point fixe de l'ADI, quel que soit dt.

NOTES SUR LE COURS (à vérifier avec l'enseignant)
-------------------------------------------------
 - 6.3.4 : en sommant les deux équations, le coefficient est a dt/4 (et non a dt/2 comme imprimé) ;
   vérifié numériquement à 1e-16. La dérivée en y de la deuxième équation devrait être prise à n+1.
 - 6.3.1 : la deuxième étape (boucle sur i) résout des systèmes en y (le cours écrit « x »).
 - Non repris : l'ADI en 3D et l'ADI comme préconditionneur d'EDP elliptiques (sans objet ici).

COMMENT L'UTILISER (3 réglages)
-------------------------------
1. diffusion.py : "adi": diffusion_adi dans DIFFUSION_METHODS (déjà fait).
2. .yml : diffusion_method: adi
3. fonctions_diverses.compute_dt : en ADI, retirer la contrainte de Fourier (garder la
   contrainte advective cfl*dx/|u|max), voir INTERFACES section 7.
Le numéro de pas n est transmis par main (advance_one_step -> diffusion_step -> diffusion_adi).
par["time_scheme"] est IGNORÉ pour la diffusion en ADI (le schéma est son propre schéma en temps).

4. MAILLAGE RAFFINÉ (orthogonal non uniforme)   [MODIF maillage raffiné]
==============================================================================
Seule la différence seconde change. Au nœud i, avec hm = x[i]-x[i-1] et hp = x[i+1]-x[i] :
    (Ax phi)[i] = cm*phi[i-1] - (cm+cp)*phi[i] + cp*phi[i+1],
    cm = 2/(hm*(hm+hp)),   cp = 2/(hp*(hm+hp))
(formule des 3 points non uniformes ; si hm = hp = dx, cm = cp = 1/dx^2 : on retrouve le cas uniforme).
Le nombre de Fourier unique Fo devient, pour chaque nœud intérieur, un COUPLE (fm, fp) :
    fm = nu*dt*cm,   fp = nu*dt*cp          (tableaux de longueur n-2, un par nœud intérieur)
noté wx = (fxm, fxp) en x et wy = (fym, fyp) en y dans le code.
 - demi-pas implicite : la matrice reste tridiagonale, mais à coefficients VARIABLES :
       sous-diagonale -fm/2,  diagonale 1 + (fm+fp)/2,  sur-diagonale -fp/2
   (uniforme : -Fo/2, 1+Fo, -Fo/2). Le terme explicite est (fm*phi[j-1] - (fm+fp)*phi[j]
   + fp*phi[j+1])/2 dans l'autre direction.
 - parois intermédiaires (6.3.4) : en soustrayant les deux demi-pas, les termes en Ax s'annulent
   et il reste, quelle que soit la forme de Ay (uniforme ou non) :
       phi_demi = (phi_n + phi_n+1)/2 - (1/4) * (a dt Ay) (phi_n+1 - phi_n)
   où (a dt Ay) est l'opérateur non uniforme le long de la paroi. La formule du cours reste exacte.
 - l'aiguillage uniforme / raffiné se fait dans diffusion_adi (par["raffiner_le_maillage"]).
   Le code d'origine (maillage uniforme) n'est pas modifié : adi_step et les demi-pas d'origine
   gardent leur signature.

CONVENTIONS (voir INTERFACES.md)
--------------------------------
- Tableaux (nx, ny), [i, j] <-> point (x[i], y[j]).
- Aucun argument n'est modifié : on renvoie de nouveaux tableaux.
- [MODIF maillage raffiné] diffusion_adi reçoit x, y (tableaux 1D) et non plus dx, dy (INTERFACES 1b.2).
"""
import numpy as np

from conditions_limite import apply_bc_velocity


# ==========================================================================
# Résolution d'un système tridiagonal (algorithme de Thomas)
# ==========================================================================
def solve_tridiagonal(a, b, c, d):
    """
    Résout T x = d pour une matrice tridiagonale T :
    a sur la sous-diagonale, b sur la diagonale, c sur la sur-diagonale.
    [MODIF maillage raffiné] a, b, c peuvent être des NOMBRES (coefficients constants, maillage
    uniforme, comportement d'origine) ou des TABLEAUX de forme (m,) (maillage raffiné) :
    a[i], b[i], c[i] sont les coefficients de la ligne i (a[0] et c[m-1] ne servent pas).

    L'algorithme de Thomas est une élimination de Gauss simplifiée : une passe
    « descendante » qui élimine la sous-diagonale, puis une remontée.

    Arguments :
        a, b, c : nombres ou tableaux (m,) (coefficients de la matrice)
        d       : tableau (m, k). Chaque COLONNE est un second membre : on résout
                  donc k systèmes de taille m en même temps (les k lignes de la grille).

    Retourne : x, tableau (m, k), solution de chaque système.
    """
    m = d.shape[0]
    # [MODIF maillage raffiné] un nombre est étendu en tableau (m,) : même code pour les deux cas
    # (pour des nombres, le résultat est identique bit à bit à l'ancienne version).
    a, b, c = (np.broadcast_to(coef, (m,)) for coef in (a, b, c))
    c_prime = np.zeros(m)
    d_prime = np.zeros_like(d)

    # passe descendante
    c_prime[0] = c[0] / b[0]                      # [MODIF maillage raffiné] c[0], b[0] au lieu de c, b
    d_prime[0] = d[0] / b[0]
    for i in range(1, m):
        denom = b[i] - a[i] * c_prime[i - 1]      # [MODIF maillage raffiné] coefficients de la ligne i
        c_prime[i] = c[i] / denom
        d_prime[i] = (d[i] - a[i] * d_prime[i - 1]) / denom

    # remontée
    x = np.zeros_like(d)
    x[-1] = d_prime[-1]
    for i in range(m - 2, -1, -1):
        x[i] = d_prime[i] - c_prime[i] * x[i + 1]
    return x


# ==========================================================================
# Un demi-pas ADI (dans le « repère de travail » où la première direction implicite est x)
# ==========================================================================
def half_step_x(phi, fo_x, fo_y):
    """
    Demi-pas « implicite en x, explicite en y » (équation du cours, première étape) :
        (I - Fo_x/2 Dxx) phi_new = (I + Fo_y/2 Dyy) phi        (nœuds intérieurs)

    Arguments :
        phi        : champ (nx, ny). Ses parois y = 0 et y = Ly (couvercle) entrent dans le terme
                     explicite : elles doivent valoir leurs valeurs à l'instant t. Ses parois
                     x = 0 et x = Lx sont les CL de la résolution implicite : elles doivent valoir
                     les valeurs du champ intermédiaire (voir set_intermediate_walls).
        fo_x, fo_y : a*dt/dx^2 et a*dt/dy^2

    Retourne : nouveau tableau (nx, ny) ; les parois sont recopiées de phi.
    """
    inner = phi[1:-1, 1:-1]
    # membre de droite : phi + (Fo_y/2) * Dyy(phi)   (explicite en y, utilise les parois y de phi)
    rhs = inner + 0.5 * fo_y * (phi[1:-1, 2:] - 2.0 * inner + phi[1:-1, :-2])
    # les parois x = 0 et x = Lx sont connues : leur contribution passe au membre de droite
    rhs[0, :] += 0.5 * fo_x * phi[0, 1:-1]
    rhs[-1, :] += 0.5 * fo_x * phi[-1, 1:-1]

    new = phi.copy()
    new[1:-1, 1:-1] = solve_tridiagonal(-0.5 * fo_x, 1.0 + fo_x, -0.5 * fo_x, rhs)
    return new


def half_step_y(phi, fo_x, fo_y):
    """
    Demi-pas « implicite en y, explicite en x » (équation du cours, deuxième étape) :
        (I - Fo_y/2 Dyy) phi_new = (I + Fo_x/2 Dxx) phi        (nœuds intérieurs)

    Astuce : c'est le demi-pas en x appliqué au tableau TRANSPOSÉ, en échangeant Fo_x et Fo_y.
    Les parois y = 0 et y = Ly de phi sont ici les CL de la résolution implicite (valeurs à t + dt) ;
    ses parois x = 0 et x = Lx entrent dans le terme explicite (valeurs du champ intermédiaire).
    Arguments et retour : comme half_step_x.
    """
    return np.ascontiguousarray(half_step_x(phi.T, fo_y, fo_x).T)


# ==========================================================================
# Parois du champ intermédiaire (cours 6.3.4)
# ==========================================================================
def set_intermediate_walls(phi_half, phi_n, phi_np, fo_along):
    """
    Impose, sur les deux parois PERPENDICULAIRES à la première direction implicite (axe 0 des
    tableaux : x = 0 et x = Lx), la valeur que doit avoir le champ intermédiaire :

        phi_demi = (phi_n + phi_n+1)/2 + (Fo/4) * (D phi_n - D phi_n+1)

    où D est la différence seconde (sans 1/h^2) LE LONG de la paroi (axe 1) et Fo le nombre de
    Fourier dans cette direction (fo_along). Voir « 2. Conditions aux limites » en tête de fichier.
    Si la paroi est uniforme ou linéaire le long d'elle-même, ou ne change pas pendant dt
    (couvercle constant), le terme en D est nul et on retrouve la demi-somme.

    Cette fonction travaille toujours sur l'axe 0. Quand on commence par y, on l'appelle sur les
    tableaux transposés : elle traite alors les parois y = 0 et y = Ly, c'est-à-dire le couvercle.

    À appeler AVANT half_step_x : ces valeurs sont les CL de la résolution implicite en x.

    Arguments :
        phi_half : champ (nx, ny) dont on fixe les parois de l'axe 0 ; MODIFIÉ en place
                   (c'est notre copie de travail)
        phi_n    : champ avec les parois imposées à l'instant t, tableau (nx, ny)
        phi_np   : champ avec les parois imposées à l'instant t + dt, tableau (nx, ny)
        fo_along : nombre de Fourier dans la direction de la paroi (a*dt/dy^2 pour x = 0, x = Lx)
    """
    # variation de la paroi pendant le pas : nulle si les parois ne dépendent pas du temps
    change = phi_np - phi_n
    for i in (0, -1):                                         # première paroi, puis la dernière
        # différence seconde de cette variation le long de la paroi (axe 1)
        along_wall = change[i, 2:] - 2.0 * change[i, 1:-1] + change[i, :-2]
        phi_half[i, 1:-1] = 0.5 * (phi_n[i, 1:-1] + phi_np[i, 1:-1]) - 0.25 * fo_along * along_wall


# ==========================================================================
# Un pas ADI complet pour un champ
# ==========================================================================
def two_half_steps(phi_n, phi_np, fo_x, fo_y):
    """
    Un pas ADI complet pour UN champ, dans le repère de travail où la première direction
    implicite est « x » (axe 0). Pour commencer par y, adi_step passe les tableaux transposés.

    Arguments :
        phi_n, phi_np : le champ avec ses 4 parois imposées à l'instant t, resp. à t + dt (nx, ny)
        fo_x, fo_y    : a*dt/dx^2 et a*dt/dy^2 dans ce repère

    Retourne : nouveau tableau (nx, ny), le champ au temps n+1 (parois : celles de phi_np).
    """
    # --- demi-pas 1 : implicite en x ---
    # On part du champ au temps n : ses parois y (couvercle) sont à l'instant t, comme l'exige
    # le terme explicite (I + Fo_y/2 Dyy) phi_n.
    mid = phi_n.copy()
    # Parois x du champ intermédiaire : CL de la résolution implicite, imposées AVANT de résoudre.
    set_intermediate_walls(mid, phi_n, phi_np, fo_y)
    half = half_step_x(mid, fo_x, fo_y)

    # --- passage au demi-pas 2 ---
    # Parois y : valeurs à t + dt. Ce ne sont PAS des valeurs du champ intermédiaire (il n'en faut
    # pas, voir l'en-tête) : ce sont les CL de la résolution implicite en y, qui donne phi_n+1.
    half[:, 0] = phi_np[:, 0]
    half[:, -1] = phi_np[:, -1]

    # --- demi-pas 2 : implicite en y (le terme explicite en x utilise les parois x de `half`) ---
    return half_step_y(half, fo_x, fo_y)


# ==========================================================================
# [MODIF maillage raffiné] Maillage raffiné : versions « variables » des fonctions ci-dessus
# (section 4 de l'en-tête). Les fonctions d'origine ne sont PAS modifiées.
# ==========================================================================
def second_diff_coeffs(x):
    """
    Coefficients de la différence seconde non uniforme aux nœuds INTÉRIEURS d'un maillage 1D :
        (A phi)[i] = cm[i]*phi[i-1] - (cm[i]+cp[i])*phi[i] + cp[i]*phi[i+1]
    avec hm = x[i]-x[i-1], hp = x[i+1]-x[i], cm = 2/(hm(hm+hp)), cp = 2/(hp(hm+hp)).

    Argument : x, tableau (n,) des coordonnées des nœuds.
    Retourne : (cm, cp), deux tableaux (n-2,) (un coefficient par nœud intérieur).
    Si le maillage est uniforme, cm = cp = 1/dx^2.
    """
    h = np.diff(x)
    hm, hp = h[:-1], h[1:]
    return 2.0 / (hm * (hm + hp)), 2.0 / (hp * (hm + hp))


def half_step_x_variable(phi, wx, wy):
    """
    Comme half_step_x, sur maillage non uniforme.
        (I - (nu dt/2) Ax) phi_new = (I + (nu dt/2) Ay) phi        (nœuds intérieurs)

    Arguments :
        phi    : champ (nx, ny), mêmes conventions de parois que half_step_x
        wx, wy : couples (fm, fp) = (nu*dt*cm, nu*dt*cp), tableaux (nx-2,) pour wx et (ny-2,)
                 pour wy (remplacent les nombres de Fourier fo_x et fo_y)

    Retourne : nouveau tableau (nx, ny) ; les parois sont recopiées de phi.
    """
    fxm, fxp = wx
    fym, fyp = wy
    inner = phi[1:-1, 1:-1]
    # membre de droite : phi + (1/2)*(fym*phi[j-1] - (fym+fyp)*phi[j] + fyp*phi[j+1])
    # (fym, fyp dépendent de j : ils sont étalés le long de l'axe 1)
    rhs = inner + 0.5 * (fym[None, :] * phi[1:-1, :-2]
                         - (fym + fyp)[None, :] * inner
                         + fyp[None, :] * phi[1:-1, 2:])
    # parois x = 0 (nœud i = 1, coefficient fxm[0]) et x = Lx (nœud i = nx-2, coefficient fxp[-1])
    rhs[0, :] += 0.5 * fxm[0] * phi[0, 1:-1]
    rhs[-1, :] += 0.5 * fxp[-1] * phi[-1, 1:-1]

    new = phi.copy()
    new[1:-1, 1:-1] = solve_tridiagonal(-0.5 * fxm, 1.0 + 0.5 * (fxm + fxp), -0.5 * fxp, rhs)
    return new


def half_step_y_variable(phi, wx, wy):
    """
    Comme half_step_y, sur maillage non uniforme : demi-pas en x sur le tableau transposé,
    avec wx et wy échangés. Arguments et retour : comme half_step_x_variable.
    """
    return np.ascontiguousarray(half_step_x_variable(phi.T, wy, wx).T)


def set_intermediate_walls_variable(phi_half, phi_n, phi_np, w_along):
    """
    Comme set_intermediate_walls, sur maillage non uniforme (relation 6.3.4) :
        phi_demi = (phi_n + phi_n+1)/2 - (1/4) * (nu dt A_along)(phi_n+1 - phi_n)
    où A_along est la différence seconde non uniforme LE LONG de la paroi (axe 1).

    Arguments :
        phi_half, phi_n, phi_np : comme set_intermediate_walls (phi_half MODIFIÉ en place)
        w_along : couple (fm, fp) de la direction de la paroi (axe 1), tableaux (n_axe1 - 2,)
    """
    fam, fap = w_along
    
    change = phi_np - phi_n

    for i in (0, -1):
        # (nu dt A_along) appliqué à la variation de la paroi, nœuds intérieurs de la paroi
        along_wall = (fam * change[i, :-2]
                      - (fam + fap) * change[i, 1:-1]
                      + fap * change[i, 2:])
        phi_half[i, 1:-1] = 0.5 * (phi_n[i, 1:-1] + phi_np[i, 1:-1]) - 0.25 * along_wall
    

def two_half_steps_variable(phi_n, phi_np, wx, wy):
    """
    Comme two_half_steps, sur maillage non uniforme (première direction implicite : x, axe 0).
    Arguments : phi_n, phi_np comme two_half_steps ; wx, wy : couples (fm, fp) (voir half_step_x_variable).
    Retourne : nouveau tableau (nx, ny).
    """
    mid = phi_n.copy()
    set_intermediate_walls_variable(mid, phi_n, phi_np, wy)
    half = half_step_x_variable(mid, wx, wy)

    half[:, 0] = phi_np[:, 0]                    # parois y à t + dt (CL de l'implicite en y)
    half[:, -1] = phi_np[:, -1]

    return half_step_y_variable(half, wx, wy)


def adi_step_variable(u_star, v_star, t, dt, x, y, par, first_axis):
    """
    Comme adi_step, sur maillage non uniforme.

    Arguments : comme adi_step, mais x (nx,) et y (ny,) (coordonnées des nœuds) à la place de dx, dy.
    Retourne : (u_2star, v_2star), NOUVEAUX tableaux (nx, ny). Les arguments ne sont pas modifiés.
    Lève ValueError si first_axis n'est ni "x" ni "y".
    """
    if first_axis not in ("x", "y"):
        raise ValueError(f"first_axis doit valoir 'x' ou 'y', pas '{first_axis}'")
    # couples (fm, fp) = nu*dt*(cm, cp) : remplacent fo_x = nu*dt/dx^2 et fo_y = nu*dt/dy^2
    cxm, cxp = second_diff_coeffs(x)
    cym, cyp = second_diff_coeffs(y)
    nu_dt = par["nu"] * dt
    wx = (nu_dt * cxm, nu_dt * cxp)
    wy = (nu_dt * cym, nu_dt * cyp)

    # parois imposées à t puis à t + dt : identique à adi_step
    u_n, v_n = u_star.copy(), v_star.copy()
    u_np, v_np = u_star.copy(), v_star.copy()
    apply_bc_velocity(u_n, v_n, t, par)
    apply_bc_velocity(u_np, v_np, t + dt, par)

    new_fields = []
    for phi_n, phi_np in ((u_n, u_np), (v_n, v_np)):
        if first_axis == "x":
            new = two_half_steps_variable(phi_n, phi_np, wx, wy)
        else:
            # y d'abord : tableaux transposés, wx et wy échangés (comme dans adi_step)
            new = np.ascontiguousarray(two_half_steps_variable(phi_n.T, phi_np.T, wy, wx).T)
        new_fields.append(new)

    u, v = new_fields
    apply_bc_velocity(u, v, t + dt, par)         # parois propres en fin de pas
    return u, v


# ==========================================================================
# Fonctions appelées par diffusion.py
# ==========================================================================
def adi_step(u_star, v_star, t, dt, dx, dy, par, first_axis):
    """
    Un pas ADI (Peaceman-Rachford) avec la direction implicite initiale donnée.

    Arguments :
        u_star, v_star : vitesse après l'étape 1, tableaux (nx, ny)
        t, dt          : instant au début du pas, pas de temps
        dx, dy         : pas d'espace
        par            : dictionnaire des paramètres (utilise par["nu"] et, via
                         apply_bc_velocity, les paramètres du couvercle)
        first_axis     : "x" ou "y" : direction implicite du demi-pas 1

    Retourne : (u_2star, v_2star), NOUVEAUX tableaux (nx, ny). Les arguments ne sont pas modifiés.
    Lève ValueError si first_axis n'est ni "x" ni "y".
    """
    if first_axis not in ("x", "y"):
        raise ValueError(f"first_axis doit valoir 'x' ou 'y', pas '{first_axis}'")
    fo_x = par["nu"] * dt / dx**2
    fo_y = par["nu"] * dt / dy**2

    # Deux copies du champ, avec les 4 parois imposées à t (couvercle U(t)), puis à t + dt (U(t+dt)).
    # C'est ici que le couvercle instationnaire entre dans le schéma.
    u_n, v_n = u_star.copy(), v_star.copy()
    u_np, v_np = u_star.copy(), v_star.copy()
    apply_bc_velocity(u_n, v_n, t, par)
    apply_bc_velocity(u_np, v_np, t + dt, par)

    new_fields = []
    for phi_n, phi_np in ((u_n, u_np), (v_n, v_np)):
        if first_axis == "x":
            new = two_half_steps(phi_n, phi_np, fo_x, fo_y)
        else:
            # y d'abord : même code sur les tableaux transposés (x et y échangés, Fo aussi).
            # La formule de 6.3.4 s'applique alors aux parois y = 0 et y = Ly, donc au couvercle.
            new = np.ascontiguousarray(two_half_steps(phi_n.T, phi_np.T, fo_y, fo_x).T)
        new_fields.append(new)

    u, v = new_fields
    apply_bc_velocity(u, v, t + dt, par)         # parois propres en fin de pas
    return u, v


def diffusion_adi(u_star, v_star, t, dt, x, y, par, n=0):
    """
    Étape 2 du pas fractionné par la méthode ADI. Même signature que diffusion.diffusion_step.
    La direction implicite initiale alterne à chaque pas (cours, 6.3.2) : n pair -> x d'abord,
    n impair -> y d'abord.

    [MODIF maillage raffiné] Elle reçoit x, y (tableaux 1D) au lieu de dx, dy (INTERFACES 1b.2)
    et choisit la version uniforme ou raffinée (INTERFACES 1b.3 : c'est une des fonctions
    publiques autorisées à lire par["raffiner_le_maillage"]).

    Arguments :
        u_star, v_star : vitesse après l'étape 1, tableaux (nx, ny)
        t              : instant au début du pas (le couvercle est pris à t puis à t + dt)
        dt             : pas de temps
        x, y           : coordonnées des nœuds, tableaux (nx,) et (ny,)
        par            : dictionnaire des paramètres (voir adi_step ; lit aussi
                         par["raffiner_le_maillage"])
        n              : numéro du pas de temps (0, 1, 2...), transmis par main

    Retourne : (u_2star, v_2star), NOUVEAUX tableaux (nx, ny).
        u_star et v_star ne sont pas modifiés.
    """
    first_axis = "x" if n % 2 == 0 else "y"


    if par["raffiner_le_maillage"]:                                  # [MODIF maillage raffiné]
        return adi_step_variable(u_star, v_star, t, dt, x, y, par, first_axis)
    # maillage uniforme : code d'origine inchangé, avec dx, dy déduits de x, y (cf. INTERFACES 1b.2)
    return adi_step(u_star, v_star, t, dt, x[1] - x[0], y[1] - y[0], par, first_axis)
