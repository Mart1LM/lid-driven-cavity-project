import numpy as np
from numba import njit


@njit
def upwind1(phi, u, v, x, y):
    """
    Terme convectif udphi/dx + vdphi/dy, schema amont (upwind) d'ordre 1.

    La derivee est decentree du cote d'ou vient l'information : difference
    arriere si la vitesse locale est positive, avant sinon. Seuls les noeuds
    interieurs sont calcules.

    Parameters
    ----------
    phi : numpy.ndarray, shape (nx, ny)
        Champ transporte (u ou v).
    u : numpy.ndarray, shape (nx, ny)
        Composante x de la vitesse d'advection.
    v : numpy.ndarray, shape (nx, ny)
        Composante y de la vitesse d'advection.
    x : numpy.ndarray, shape (nx,)
        Coordonnees des noeuds en x.
    y : numpy.ndarray, shape (ny,)
        Coordonnees des noeuds en y.

    Returns
    -------
    phi_new: numpy.ndarray, shape (nx, ny)
        Valeur de u dphi/dx + v dphi/dy aux nouds interieurs, 0 sur les parois.
    """
    nx, ny = phi.shape
    phi_new = np.zeros((nx, ny))
    dx,dy=x[1] - x[0], y[1] - y[0]

    for i in range(1, nx - 1):
        for j in range(1, ny - 1):

            # Derivee en x : decentree selon le signe de u
            if u[i, j] > 0.0:
                dphi_dx = (phi[i, j] - phi[i - 1, j]) / dx
            else:
                dphi_dx = (phi[i + 1, j] - phi[i, j]) / dx

            # Derivee en y : decentree selon le signe de v
            if v[i, j] > 0.0:
                dphi_dy = (phi[i, j] - phi[i, j - 1]) / dy
            else:
                dphi_dy = (phi[i, j + 1] - phi[i, j]) / dy

            phi_new[i, j] = u[i, j] * dphi_dx + v[i, j] * dphi_dy

    return phi_new


@njit
def centered2(phi, u, v, x, y):
    """
    Differences centrees d'ordre 2.

    Instable avec Euler explicite : a utiliser avec RK2 au minimum.

    Parameters
    ----------
    phi : numpy.ndarray, shape (nx, ny)
        Champ transporte (u ou v).
    u : numpy.ndarray, shape (nx, ny)
        Composante x de la vitesse d'advection.
    v : numpy.ndarray, shape (nx, ny)
        Composante y de la vitesse d'advection.
    x : numpy.ndarray, shape (nx,)
           Coordonnees des noeuds en x.
    y : numpy.ndarray, shape (ny,)
           Coordonnees des noeuds en y.

    Returns 
    -------
    phi_new : numpy.ndarray, shape (nx, ny)
        Valeur de u·dphi/dx + v·dphi/dy aux nœuds interieurs, 0 sur les parois.
    """
    nx, ny = phi.shape
    phi_new = np.zeros((nx, ny))
    dx,dy=x[1] - x[0], y[1] - y[0]
    for i in range(1, nx - 1):
        for j in range(1, ny - 1):
            dphi_dx = (phi[i + 1, j] - phi[i - 1, j]) / (2.0 * dx)
            dphi_dy = (phi[i, j + 1] - phi[i, j - 1]) / (2.0 * dy)
            phi_new[i, j] = u[i, j] * dphi_dx + v[i, j] * dphi_dy

    return phi_new


SPACE_SCHEMES = {"upwind1": upwind1, "centered2": centered2}

@njit
def laplacian(phi, x, y):
    """
    Laplacien d'un champ, différences centrées d'ordre 2 à 3 points.

    laplacian[i, j] = (phi[i+1, j] - 2 phi[i, j] + phi[i-1, j]) / dx^2
                    + (phi[i, j+1] - 2 phi[i, j] + phi[i, j-1]) / dy^2

    Seuls les nœuds intérieurs sont calculés ; les nœuds de paroi restent
    à zéro. Ce schéma est fixe : il ne dépend pas du schéma d'advection.

    Parameters
    ----------
    phi : numpy.ndarray, shape (nx, ny)
        Champ à dériver (u ou v).
    x : float
        Pas d'espace en x.
    y : float
        Pas d'espace en y.

    Returns
    -------
    lapl : numpy.ndarray, shape (nx, ny)
        Laplacien aux nœuds intérieurs, 0 sur les parois.
    """
    nx, ny = phi.shape
    lapl = np.zeros((nx, ny))
    dx,dy=x[1] - x[0], y[1] - y[0]

    for i in range(1, nx - 1):
        for j in range(1, ny - 1):
            d2phi_dx2 = (phi[i + 1, j] - 2.0 * phi[i, j] + phi[i - 1, j]) / (dx * dx)
            d2phi_dy2 = (phi[i, j + 1] - 2.0 * phi[i, j] + phi[i, j - 1]) / (dy * dy)
            lapl[i, j] = d2phi_dx2 + d2phi_dy2

    return lapl


@njit
def derivative_x(phi, x):
    """
    Dérivée première en x, différences centrées d'ordre 2.

    dphi/dx[i, j] = (phi[i+1, j] - phi[i-1, j]) / (2 dx)

    Seuls les nœuds intérieurs sont calculés ; les nœuds de paroi restent à zéro.

    Parameters
    ----------
    phi : numpy.ndarray, shape (nx, ny)
        Champ à dériver (u, v ou p).
    dx : float
        Pas d'espace en x.

    Returns
    -------
    dphi_dx : numpy.ndarray, shape (nx, ny)
        Dérivée en x aux nœuds intérieurs, 0 sur les parois.
    """
    nx, ny = phi.shape
    dphi_dx = np.zeros((nx, ny))
    dx=x[1] - x[0]
    for i in range(1, nx - 1):
        for j in range(1, ny - 1):
            dphi_dx[i, j] = (phi[i + 1, j] - phi[i - 1, j]) / (2.0 * dx)

    return dphi_dx


@njit
def derivative_y(phi, y):
    """
    Dérivée première en y, différences centrées d'ordre 2.

    dphi/dy[i, j] = (phi[i, j+1] - phi[i, j-1]) / (2 dy)

    Seuls les nœuds intérieurs sont calculés ; les nœuds de paroi restent à zéro.

    Parameters
    ----------
    phi : numpy.ndarray, shape (nx, ny)
        Champ à dériver (u, v ou p).
    dy : float
        Pas d'espace en y.

    Returns
    -------
    dphi_dy : numpy.ndarray, shape (nx, ny)
        Dérivée en y aux nœuds intérieurs, 0 sur les parois.
    """
    nx, ny = phi.shape
    dphi_dy = np.zeros((nx, ny))
    dy=y[1] - y[0]

    for i in range(1, nx - 1):
        for j in range(1, ny - 1):
            dphi_dy[i, j] = (phi[i, j + 1] - phi[i, j - 1]) / (2.0 * dy)

    return dphi_dy


@njit
def divergence(u, v, x, y):
    """
    Divergence de la vitesse : du/dx + dv/dy, centrée d'ordre 2.

    Somme de derivative_x(u, dx) et derivative_y(v, dy). Nulle sur les
    nœuds de paroi.

    Parameters
    ----------
    u : numpy.ndarray, shape (nx, ny)
        Composante x de la vitesse.
    v : numpy.ndarray, shape (nx, ny)
        Composante y de la vitesse.
    dx : float
        Pas d'espace en x.
    dy : float
        Pas d'espace en y.

    Returns
    -------
    div : numpy.ndarray, shape (nx, ny)
        Divergence aux nœuds intérieurs, 0 sur les parois.
    """
    nx, ny = u.shape

    du_dx = derivative_x(u, x)
    dv_dy = derivative_y(v, y)
    div = np.zeros((nx, ny))

    for i in range(1, nx - 1):
        for j in range(1, ny - 1):
            div[i, j] = du_dx[i, j] + dv_dy[i, j]

    return div

# ----------------------------------------------------------------------
# Versions pour maillage non uniforme (raffiné aux parois).
# Elles reçoivent les tableaux x et y à la place de dx et dy, et utilisent
# les pas locaux hm = x[i] - x[i-1] et hp = x[i+1] - x[i].
# ----------------------------------------------------------------------

@njit
def upwind1_var(phi, u, v, x, y):
    """
    Terme convectif udphi/dx + vdphi/dy, schema amont (upwind) d'ordre 1,
    maillage non uniforme.

    La derivee est decentree du cote d'ou vient l'information : difference
    arriere si la vitesse locale est positive, avant sinon. Seuls les noeuds
    interieurs sont calcules.

    Parameters
    ----------
    phi : numpy.ndarray, shape (nx, ny)
        Champ transporte (u ou v).
    u : numpy.ndarray, shape (nx, ny)
        Composante x de la vitesse d'advection.
    v : numpy.ndarray, shape (nx, ny)
        Composante y de la vitesse d'advection.
    x : numpy.ndarray, shape (nx,)
        Coordonnees des noeuds en x.
    y : numpy.ndarray, shape (ny,)
        Coordonnees des noeuds en y.

    Returns
    -------
    phi_new: numpy.ndarray, shape (nx, ny)
        Valeur de u dphi/dx + v dphi/dy aux nouds interieurs, 0 sur les parois.
    """
    nx, ny = phi.shape
    phi_new = np.zeros((nx, ny))

    for i in range(1, nx - 1):
        hxm = x[i] - x[i - 1]
        hxp = x[i + 1] - x[i]
        for j in range(1, ny - 1):
            hym = y[j] - y[j - 1]
            hyp = y[j + 1] - y[j]

            # Derivee en x : decentree selon le signe de u
            if u[i, j] > 0.0:
                dphi_dx = (phi[i, j] - phi[i - 1, j]) / hxm
            else:
                dphi_dx = (phi[i + 1, j] - phi[i, j]) / hxp

            # Derivee en y : decentree selon le signe de v
            if v[i, j] > 0.0:
                dphi_dy = (phi[i, j] - phi[i, j - 1]) / hym
            else:
                dphi_dy = (phi[i, j + 1] - phi[i, j]) / hyp

            phi_new[i, j] = u[i, j] * dphi_dx + v[i, j] * dphi_dy

    return phi_new


@njit
def derivative_x_var(phi, x):
    """
    Dérivée première en x, différences centrées d'ordre 2 à pas variable.

    dphi/dx[i, j] = (hm² phi[i+1, j] - hp² phi[i-1, j]
                     + (hp² - hm²) phi[i, j]) / (hm hp (hm + hp))

    Se réduit à (phi[i+1, j] - phi[i-1, j]) / (2 h) si le maillage est
    uniforme. Seuls les nœuds intérieurs sont calculés ; les nœuds de paroi
    restent à zéro.

    Parameters
    ----------
    phi : numpy.ndarray, shape (nx, ny)
        Champ à dériver (u, v ou p).
    x : numpy.ndarray, shape (nx,)
        Coordonnées des nœuds en x.

    Returns
    -------
    dphi_dx : numpy.ndarray, shape (nx, ny)
        Dérivée en x aux nœuds intérieurs, 0 sur les parois.
    """
    nx, ny = phi.shape
    dphi_dx = np.zeros((nx, ny))

    for i in range(1, nx - 1):
        hm = x[i] - x[i - 1]
        hp = x[i + 1] - x[i]
        den = hm * hp * (hm + hp)
        for j in range(1, ny - 1):
            dphi_dx[i, j] = (hm * hm * phi[i + 1, j]
                             - hp * hp * phi[i - 1, j]
                             + (hp * hp - hm * hm) * phi[i, j]) / den

    return dphi_dx


@njit
def derivative_y_var(phi, y):
    """
    Dérivée première en y, différences centrées d'ordre 2 à pas variable.

    Même formule que derivative_x_var, avec hm = y[j] - y[j-1] et
    hp = y[j+1] - y[j]. Seuls les nœuds intérieurs sont calculés ; les nœuds
    de paroi restent à zéro.

    Parameters
    ----------
    phi : numpy.ndarray, shape (nx, ny)
        Champ à dériver (u, v ou p).
    y : numpy.ndarray, shape (ny,)
        Coordonnées des nœuds en y.

    Returns
    -------
    dphi_dy : numpy.ndarray, shape (nx, ny)
        Dérivée en y aux nœuds intérieurs, 0 sur les parois.
    """
    nx, ny = phi.shape
    dphi_dy = np.zeros((nx, ny))

    for j in range(1, ny - 1):
        hm = y[j] - y[j - 1]
        hp = y[j + 1] - y[j]
        den = hm * hp * (hm + hp)
        for i in range(1, nx - 1):
            dphi_dy[i, j] = (hm * hm * phi[i, j + 1]
                             - hp * hp * phi[i, j - 1]
                             + (hp * hp - hm * hm) * phi[i, j]) / den

    return dphi_dy


@njit
def centered2_var(phi, u, v, x, y):
    """
    Differences centrees d'ordre 2 a pas variable.

    Instable avec Euler explicite : a utiliser avec RK2 au minimum.

    Parameters
    ----------
    phi : numpy.ndarray, shape (nx, ny)
        Champ transporte (u ou v).
    u : numpy.ndarray, shape (nx, ny)
        Composante x de la vitesse d'advection.
    v : numpy.ndarray, shape (nx, ny)
        Composante y de la vitesse d'advection.
    x : numpy.ndarray, shape (nx,)
        Coordonnees des noeuds en x.
    y : numpy.ndarray, shape (ny,)
        Coordonnees des noeuds en y.

    Returns
    -------
    phi_new : numpy.ndarray, shape (nx, ny)
        Valeur de u·dphi/dx + v·dphi/dy aux nœuds interieurs, 0 sur les parois.
    """
    nx, ny = phi.shape
    dphi_dx = derivative_x_var(phi, x)
    dphi_dy = derivative_y_var(phi, y)
    phi_new = np.zeros((nx, ny))

    for i in range(1, nx - 1):
        for j in range(1, ny - 1):
            phi_new[i, j] = u[i, j] * dphi_dx[i, j] + v[i, j] * dphi_dy[i, j]

    return phi_new


@njit
def laplacian_var(phi, x, y):
    """
    Laplacien d'un champ, différences centrées à 3 points à pas variable.

    d2phi/dx2[i, j] = 2 (hm phi[i+1, j] - (hm + hp) phi[i, j]
                         + hp phi[i-1, j]) / (hm hp (hm + hp))

    Se réduit à (phi[i+1] - 2 phi[i] + phi[i-1]) / h² si le maillage est
    uniforme. Seuls les nœuds intérieurs sont calculés ; les nœuds de paroi
    restent à zéro. Ce schéma est fixe : il ne dépend pas du schéma
    d'advection.

    Parameters
    ----------
    phi : numpy.ndarray, shape (nx, ny)
        Champ à dériver (u ou v).
    x : numpy.ndarray, shape (nx,)
        Coordonnées des nœuds en x.
    y : numpy.ndarray, shape (ny,)
        Coordonnées des nœuds en y.

    Returns
    -------
    lapl : numpy.ndarray, shape (nx, ny)
        Laplacien aux nœuds intérieurs, 0 sur les parois.
    """
    nx, ny = phi.shape
    lapl = np.zeros((nx, ny))

    for i in range(1, nx - 1):
        hxm = x[i] - x[i - 1]
        hxp = x[i + 1] - x[i]
        denx = hxm * hxp * (hxm + hxp)
        for j in range(1, ny - 1):
            hym = y[j] - y[j - 1]
            hyp = y[j + 1] - y[j]
            deny = hym * hyp * (hym + hyp)

            d2phi_dx2 = 2.0 * (hxm * phi[i + 1, j] - (hxm + hxp) * phi[i, j]
                               + hxp * phi[i - 1, j]) / denx
            d2phi_dy2 = 2.0 * (hym * phi[i, j + 1] - (hym + hyp) * phi[i, j]
                               + hyp * phi[i, j - 1]) / deny
            lapl[i, j] = d2phi_dx2 + d2phi_dy2

    return lapl


@njit
def divergence_var(u, v, x, y):
    """
    Divergence de la vitesse : du/dx + dv/dy, centrée à pas variable.

    Somme de derivative_x_var(u, x) et derivative_y_var(v, y). Nulle sur les
    nœuds de paroi.

    Parameters
    ----------
    u : numpy.ndarray, shape (nx, ny)
        Composante x de la vitesse.
    v : numpy.ndarray, shape (nx, ny)
        Composante y de la vitesse.
    x : numpy.ndarray, shape (nx,)
        Coordonnées des nœuds en x.
    y : numpy.ndarray, shape (ny,)
        Coordonnées des nœuds en y.

    Returns
    -------
    div : numpy.ndarray, shape (nx, ny)
        Divergence aux nœuds intérieurs, 0 sur les parois.
    """
    nx, ny = u.shape
    du_dx = derivative_x_var(u, x)
    dv_dy = derivative_y_var(v, y)
    div = np.zeros((nx, ny))

    for i in range(1, nx - 1):
        for j in range(1, ny - 1):
            div[i, j] = du_dx[i, j] + dv_dy[i, j]

    return div


SPACE_SCHEMES_VAR = {"upwind1": upwind1_var, "centered2": centered2_var}

def get_space_scheme(nom_schema: str, raffiner_le_maillage: bool = False):
    """
    Renvoie le schéma d'advection spatial choisi par son nom.

    Si raffiner_le_maillage est False : version à pas constant (dx, dy).
    Sinon : version à pas variable (x, y).
    Lève ValueError si le nom est inconnu.
    """
    table = SPACE_SCHEMES_VAR if raffiner_le_maillage else SPACE_SCHEMES
    if nom_schema not in table:
        raise ValueError(f"Schema d'espace inconnu : {nom_schema}")
    return table[nom_schema]

def get_operators(raffiner_le_maillage: bool = False):
    """
    Renvoie (laplacian, derivative_x, derivative_y, divergence) :
    versions à pas variable si raffiner_le_maillage, sinon à pas constant.
    Pour la diffusion et la pression, pas pour l'advection.
    """
    if raffiner_le_maillage:
        return laplacian_var, derivative_x_var, derivative_y_var, divergence_var
    return laplacian, derivative_x, derivative_y, divergence
