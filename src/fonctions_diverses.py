"""
fonctions_diverses.py : boîte à outils (rien de la physique de l'écoulement ici).
 
Grille / champs : make_grid, init_fields
Pas de temps    : compute_dt
Diagnostics     : kinetic_energy, max_divergence, steady_residual
Validation      : ghia_reference, centerline_profiles
Tracés          : plot_velocity, plot_streamlines, plot_pressure, plot_history,
                  plot_ghia_comparison, plot_mesh
Sauvegardes     : save_fields, load_fields
 
Convention : tous les champs ont la forme (nx, ny) et [i, j] <-> point (x[i], y[j]).
"""
import os
import numpy as np
import matplotlib.pyplot as plt
from matplotlib.animation import FuncAnimation, PillowWriter
from numba import njit
 
# ----------------------------------------------------------------- grille et champs

def make_grid(par: dict):
    """Maillage uniforme ou raffiné, nœuds sur les parois : x[0] = 0, x[-1] = Lx.
    Si le maillage est uniforme, nœuds sur les parois : x[i] = i*dx, dx = Lx/(nx-1)

    Paramètres facultatifs dans par :
      "raffiner_le_maillage" (défaut False) : si False, maillage uniforme
      x[i] = i*dx, dx = Lx/(nx-1). Si True, maillage raffiné aux parois
      (étirement en tanh).
      "stretch_x", "stretch_y" (défaut 2.0) : intensité du raffinement
      (typiquement 1 à 3), utilisés seulement si raffiner_le_maillage = True.

    Retourne (x, y, dx, dy) avec x de forme (nx,) et y de forme (ny,).
    Si raffiné, dx et dy sont les plus petits pas (utiles pour dt : CFL,
    diffusion).
    """
    if not par.get("raffiner_le_maillage", False):
        # Maillage uniforme 
        x = np.linspace(0.0, par["Lx"], par["nx"])
        y = np.linspace(0.0, par["Ly"], par["ny"])
        return x, y, x[1] - x[0], y[1] - y[0]

    # Maillage raffiné aux deux parois
    def axis(L, n, beta):
        s = np.linspace(0.0, 1.0, n)
        s = 0.5 * (1.0 + np.tanh(beta * (2.0 * s - 1.0)) / np.tanh(beta))
        return L * s

    x = axis(par["Lx"], par["nx"], par.get("stretch_x", 2.0))
    y = axis(par["Ly"], par["ny"], par.get("stretch_y", 2.0))
    return x, y, np.diff(x).min(), np.diff(y).min()




def init_fields(nx: int, ny: int):
    """Fluide au repos : retourne trois tableaux (u, v, p) de zéros, de forme (nx, ny)."""
    return np.zeros((nx, ny)), np.zeros((nx, ny)), np.zeros((nx, ny))
 
 
# ----------------------------------------------------------------- pas de temps

def compute_dt(u: np.ndarray, v: np.ndarray, dx: float, dy: float, par: dict) -> float:
    """Plus grand pas de temps admissible (coefficients de sécurité cfl et fourier).
 
        dt_adv = cfl * min(dx / |u|max, dy / |v|max)        (toujours)
        dt_dif = fourier * min(dx, dy)^2 / nu               (seulement si diffusion explicite)
        dt     = min(dt_max, dt_adv, dt_dif)
 
    |u|max et |v|max sont pris au moins égaux à U0 : sinon dt serait infini à t = 0
    (fluide au repos) puis chuterait brutalement.
    """
    umax = max(np.abs(u).max(), par["U0"])
    vmax = max(np.abs(v).max(), par["U0"])
    dt = min(par["dt_max"], par["cfl"] * min(dx / umax, dy / vmax))
    if par["diffusion_method"] == "explicit":
        dt = min(dt, par["fourier"] * min(dx, dy) ** 2 / par["nu"])
    return float(dt)
 
 
# ----------------------------------------------------------------- diagnostics

def kinetic_energy(u: np.ndarray, v: np.ndarray, x: list, y : list) -> float:
    """Énergie cinétique 1/2 ∫∫ (u² + v²) dx dy, règle des trapèzes (maillage quelconque)."""
    e = 0.5 * (u**2 + v**2)
    return np.trapezoid(np.trapezoid(e, y, axis=1), x) 

def lid_power(u, x, y, U_lid, par, corner_frac=0.0):
    """Puissance injectée par le couvercle, par unité de profondeur :
    P = integrale rho*nu*(du/dy)|y=L * U_lid dx.
    - du/dy : différence décentrée d'ordre 2 avec les vrais pas (exacte pour un profil quadratique) ;
    - les 2 nœuds de coin sont toujours exclus (du/dy y est singulier) ; corner_frac = 0.02
      exclut en plus 2 % de Lx de chaque côté : domaine d'intégration identique quel que soit
      le maillage, à utiliser pour comparer un maillage uniforme et un maillage raffiné."""
    h1, h2 = y[-1] - y[-2], y[-2] - y[-3]
    dudy = ((2 * h1 + h2) / (h1 * (h1 + h2))) * u[:, -1] \
        - ((h1 + h2) / (h1 * h2)) * u[:, -2] + (h1 / (h2 * (h1 + h2))) * u[:, -3]
    f = par["rho"] * par["nu"] * dudy * U_lid
    cut = corner_frac * (x[-1] - x[0])
    keep = (x >= x[0] + cut) & (x <= x[-1] - cut)
    keep[0] = keep[-1] = False
    return float(np.trapezoid(f[keep], x=x[keep]))


def max_divergence(u: np.ndarray, v: np.ndarray, x: list, y : list,raffiner:bool) -> float:
    """Max de |div u| sur les nœuds intérieurs : mesure la qualité de la projection.
    Utilise schemas_espace.divergence (fichier d'un coéquipier)."""
    from schemas_espace import get_operators
    _, _, _, divergence = get_operators(raffiner)
    d = divergence(u, v, x, y)
    return float(np.abs(d[1:-1, 1:-1]).max())
 
@njit
def steady_residual(u: np.ndarray, u_new: np.ndarray, dt: float) -> float:
    """res_steady = max|u_new - u| / dt : tend vers 0 quand l'écoulement devient stationnaire."""
    return float(np.abs(u_new - u).max() / dt)
 
 
# ----------------------------------------------------------------- validation (Ghia)

def ghia_reference(Re: float, data_dir: str = "data") -> dict:
    """Lit les points de référence de Ghia, Ghia & Shin (1982).
 
    Fichiers attendus (à créer en recopiant les tableaux de l'article, 1 ligne d'en-tête) :
        data/ghia_u_Re100.csv   colonnes : y,u   (u sur la verticale x = Lx/2)
        data/ghia_v_Re100.csv   colonnes : x,v   (v sur l'horizontale y = Ly/2)
    Retourne {'y': ..., 'u': ..., 'x': ..., 'v': ...}. Lève FileNotFoundError si absents.
    """
    tag = f"Re{int(Re)}"
    fu = os.path.join(data_dir, f"ghia_u_{tag}.csv")
    fv = os.path.join(data_dir, f"ghia_v_{tag}.csv")
    for f in (fu, fv):
        if not os.path.exists(f):
            raise FileNotFoundError(f"Données de Ghia absentes : {f} (voir la docstring)")
    y, u = np.loadtxt(fu, delimiter=";", skiprows=0, unpack=True)
    x, v = np.loadtxt(fv, delimiter=";", skiprows=0, unpack=True)
    return {"y": y, "u": u, "x": x, "v": v}
 

def centerline_profiles(u: np.ndarray, v: np.ndarray, x: np.ndarray, y: np.ndarray):
    """Profils sur les lignes médianes, par interpolation linéaire entre nœuds.
 
    Retourne (y, u_c, x, v_c) avec u_c = u(x = Lx/2, y) et v_c = v(x, y = Ly/2).
    """
    def mid(field, axis):
        n = field.shape[axis]
        pos = 0.5 * (n - 1)
        i0 = int(np.floor(pos))
        i1 = min(i0 + 1, n - 1)
        w = pos - i0
        return (1 - w) * np.take(field, i0, axis=axis) + w * np.take(field, i1, axis=axis)
    return y, mid(u, 0), x, mid(v, 1)
 
 
# ----------------------------------------------------------------- tracés
def plot_velocity(u, v, x, y, path: str) -> None:
    """Carte de la norme de la vitesse + flèches (sous-échantillonnées)."""
    fig, ax = plt.subplots(figsize=(6, 5), constrained_layout=True)
    speed = np.sqrt(u ** 2 + v ** 2)
    im = ax.imshow(speed.T, origin="lower", extent=[x[0], x[-1], y[0], y[-1]], cmap="viridis")
    s = max(1, len(x) // 20)
    X, Y = np.meshgrid(x, y, indexing="ij")
    ax.quiver(X[::s, ::s], Y[::s, ::s], u[::s, ::s], v[::s, ::s], color="white", scale_units="xy")
    fig.colorbar(im, ax=ax, label="|vitesse| (m/s)")
    ax.set_xlabel("x (m)")
    ax.set_ylabel("y (m)")
    fig.savefig(path, dpi=150)
    plt.close(fig)

def resample_uniform(field, x, y, n_x=None, n_y=None):
    """
    Interpole linéairement un champ (nx, ny), défini sur un maillage non uniforme
    (x, y), vers une grille uniforme. Sert uniquement au tracé des lignes de
    courant (matplotlib.streamplot exige une grille régulière).

    Arguments :
        field    : champ, shape (nx, ny), field[i, j] <-> (x[i], y[j])
        x, y     : coordonnées des nœuds, shapes (nx,) et (ny,)
        n_x, n_y : nombre de points de la grille uniforme (défaut : nx, ny)

    Retourne : (x_u, y_u, field_u), field_u de shape (n_x, n_y).
    """
    n_x = n_x or len(x)
    n_y = n_y or len(y)
    x_u = np.linspace(x[0], x[-1], n_x)
    y_u = np.linspace(y[0], y[-1], n_y)

    tmp = np.empty((n_x, len(y)))          # interpolation en x, colonne par colonne
    for j in range(len(y)):
        tmp[:, j] = np.interp(x_u, x, field[:, j])
    out = np.empty((n_x, n_y))             # puis en y, ligne par ligne
    for i in range(n_x):
        out[i, :] = np.interp(y_u, y, tmp[i, :])
    return x_u, y_u, out
 
def plot_streamlines(u, v, x, y,raffiner,path: str) -> None:
    """Lignes de courant (streamplot attend des tableaux [y, x] : d'où les transposées)."""
    fig, ax = plt.subplots(figsize=(6, 5), constrained_layout=True)
    if not raffiner :
        ax.streamplot(x, y, u.T, v.T, color="tab:blue", density=1.5, linewidth=0.8)
    else: 
        x_u, y_u, u_u = resample_uniform(u, x, y)
        _,   _,   v_u = resample_uniform(v, x, y)
        ax.streamplot(x_u, y_u, u_u.T, v_u.T, color="tab:blue", density=1.5, linewidth=0.8)
    ax.set_xlabel("x (m)")
    ax.set_ylabel("y (m)")
    ax.set_xlim(x[0], x[-1])
    ax.set_ylim(y[0], y[-1])
    ax.set_aspect("equal")
    fig.savefig(path, dpi=150)
    plt.close(fig)
 
 
def plot_pressure(p, x, y, path: str) -> None:
    """Carte de pression."""
    fig, ax = plt.subplots(figsize=(6, 5), constrained_layout=True)
    cs = ax.contourf(x, y, p.T, levels=30, cmap="coolwarm")
    fig.colorbar(cs, ax=ax, label="p (Pa)")
    ax.set_xlabel("x (m)")
    ax.set_ylabel("y (m)")
    ax.set_aspect("equal")
    fig.savefig(path, dpi=150)
    plt.close(fig)
 
 
def plot_history(history: dict, path: str) -> None:
    """Évolution de res_steady, max|div| et de l'énergie cinétique.
 
    history : dict de listes avec les clés 't', 'res_steady', 'div_max', 'ke'.
    """
    fig, axes = plt.subplots(4, 1, figsize=(7, 8), sharex=True, constrained_layout=True)
    t = np.asarray(history["t"])
    floor = 1e-300                                    # évite log(0)
    axes[0].semilogy(t, np.maximum(history["res_steady"], floor))
    axes[0].set_ylabel("res_steady")
    axes[1].semilogy(t, np.maximum(history["div_max"], floor))
    axes[1].set_ylabel("max |div u|")
    axes[2].plot(t, history["ke"])
    axes[2].set_ylabel("énergie cinétique")
    axes[2].set_xlabel("t (s)")
    axes[3].plot(t, history["P"])
    axes[3].set_ylabel("puissance injectée par le couvercle")
    axes[3].set_xlabel("t (s)")
    for ax in axes:
        ax.grid(alpha=0.3)
    fig.savefig(path, dpi=150)
    plt.close(fig)
 
 
def plot_ghia_comparison(u, v, x, y, Re: float, path: str) -> None:
    """Profils médians calculés contre points de Ghia. Lève FileNotFoundError si pas de données."""
    ref = ghia_reference(Re)
    yc, uc, xc, vc = centerline_profiles(u, v, x, y)
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(11, 4.5), constrained_layout=True)
    ax1.plot(uc, yc, label="calcul")
    ax1.plot(ref["u"], ref["y"], "ro", label="Ghia et al. (1982)")
    ax1.set_xlabel("u (x = Lx/2)")
    ax1.set_ylabel("y")
    ax2.plot(xc, vc, label="calcul")
    ax2.plot(ref["x"], ref["v"], "ro", label="Ghia et al. (1982)")
    ax2.set_xlabel("x")
    ax2.set_ylabel("v (y = Ly/2)")
    for ax in (ax1, ax2):
        ax.grid(alpha=0.3)
        ax.legend()
    fig.suptitle(f"Re = {Re:g}")
    fig.savefig(path, dpi=150)
    plt.close(fig)

def plot_mesh(x, y, raffiner: bool, Re:float, path: str) -> None:
    """
    Trace le maillage de calcul et l'enregistre.

    Si raffiner = False : affiche un maillage uniforme.
    Si raffiner = True  : affiche le maillage raffiné aux parois.

    Arguments :
        x, y     : coordonnées des nœuds du maillage.
        raffiner : booléen indiquant si le maillage est raffiné.
        path     : chemin du fichier de sortie (.png).

    """
    

    if raffiner:
        fig, ax = plt.subplots(figsize=(6, 6), constrained_layout=True)
        ax.set_title(f"Re = {Re:g}")
   
        # Tracé des lignes du maillage
        for xi in x:
            ax.axvline(xi, color="tab:blue", linewidth=0.5)

        for yi in y:
            ax.axhline(yi, color="tab:blue", linewidth=0.5)

        ax.set_xlabel("x (m)")
        ax.set_ylabel("y (m)")
        ax.set_xlim(x[0], x[-1])
        ax.set_ylim(y[0], y[-1])
        ax.set_aspect("equal")

        fig.savefig(path, dpi=150)
        plt.close(fig)

        print(f"Maillage enregistré : {path}")
 
def plot_transient_animation(snapshots, x, y, path, fps=5):
    """
    Génère une animation GIF de l'évolution temporelle de l'écoulement.

    Chaque snapshot contient :
        t : instant de simulation
        u : champ de vitesse horizontale
        v : champ de vitesse verticale

    Visualisation :
        - norme de la vitesse en couleur
        - vecteurs vitesse en superposition
    """
    if len(snapshots) < 2:
        print("Animation ignorée : moins de deux snapshots.")
        return

    fig, ax = plt.subplots(figsize=(6, 5), constrained_layout=True)

    # Échelle de couleur commune à toutes les images
    vmax = max(
        np.sqrt(s["u"]**2 + s["v"]**2).max()
        for s in snapshots
    )
    vmax = max(vmax, 1e-12)

    s = max(1, len(x) // 20)
    X, Y = np.meshgrid(x, y, indexing="ij")

    # Premier instant
    first = snapshots[0]
    speed = np.sqrt(first["u"]**2 + first["v"]**2)

    im = ax.imshow(
        speed.T,
        origin="lower",
        extent=[x[0], x[-1], y[0], y[-1]],
        cmap="viridis",
        vmin=0,
        vmax=vmax,
        animated=False
    )

    quiver = ax.quiver(
        X[::s, ::s],
        Y[::s, ::s],
        first["u"][::s, ::s],
        first["v"][::s, ::s],
        color="white",
        scale_units="xy"
    )

    fig.colorbar(im, ax=ax, label="|vitesse| (m/s)")

    ax.set_xlabel("x (m)")
    ax.set_ylabel("y (m)")
    ax.set_aspect("equal")

    title = ax.set_title(f"Écoulement transitoire - t = {first['t']:.3f} s")

    def update(k):
        nonlocal quiver

        snap = snapshots[k]
        speed = np.sqrt(snap["u"]**2 + snap["v"]**2)

        im.set_data(speed.T)

        quiver.remove()
        quiver = ax.quiver(
            X[::s, ::s],
            Y[::s, ::s],
            snap["u"][::s, ::s],
            snap["v"][::s, ::s],
            color="white",
            scale_units="xy"
        )

        title.set_text(
            f"Écoulement transitoire - t = {snap['t']:.3f} s"
        )

        return im, quiver, title

    anim = FuncAnimation(
        fig,
        update,
        frames=len(snapshots),
        interval=1000 / fps,
        blit=False
    )

    anim.save(path, writer=PillowWriter(fps=fps))
    plt.close(fig)

    print(f"Animation enregistrée : {path}")

def resample_to_uniform(field, x, y, x_uniform, y_uniform):
    """
    Interpole un champ défini sur un maillage non uniforme
    vers un maillage uniforme.

    field : tableau de forme (nx, ny)
    """
    # Première interpolation suivant y
    temp = np.empty((len(x), len(y_uniform)))

    for i in range(len(x)):
        temp[i, :] = np.interp(
            y_uniform, y, field[i, :]
        )

    # Deuxième interpolation suivant x
    result = np.empty((len(x_uniform), len(y_uniform)))

    for j in range(len(y_uniform)):
        result[:, j] = np.interp(
            x_uniform, x, temp[:, j]
        )

    return result

def plot_transient_streamlines(snapshots, x, y, path, fps=5):
    """
    Génère une animation GIF des lignes de courant au cours du temps.
    Les champs sont interpolés sur un maillage uniforme pour
    être compatibles avec matplotlib.streamplot().
    """

    if len(snapshots) < 2:
        print("Animation des lignes de courant ignorée : "
              "moins de deux snapshots.")
        return

    fig, ax = plt.subplots(figsize=(6, 5), constrained_layout=True)

    # Maillage uniforme pour la visualisation
    x_uniform = np.linspace(x[0], x[-1], len(x))
    y_uniform = np.linspace(y[0], y[-1], len(y))

    # Interpolation des champs de vitesse
    snapshots_uniform = []

    for s in snapshots:
        u_uniform = resample_to_uniform(
            s["u"], x, y, x_uniform, y_uniform
        )
        v_uniform = resample_to_uniform(
            s["v"], x, y, x_uniform, y_uniform
        )

        snapshots_uniform.append({
            "t": s["t"],
            "u": u_uniform,
            "v": v_uniform
        })

    # Échelle de couleur commune à toutes les images
    vmax = max(
        np.sqrt(s["u"]**2 + s["v"]**2).max()
        for s in snapshots_uniform
    )
    vmax = max(vmax, 1e-12)

    # Initialisation du graphique
    def draw_frame(k):
        ax.clear()

        snap = snapshots_uniform[k]

        speed = np.sqrt(snap["u"]**2 + snap["v"]**2)

        # Fond coloré : norme de la vitesse
        im = ax.imshow(
            speed.T,
            origin="lower",
            extent=[
                x_uniform[0], x_uniform[-1],
                y_uniform[0], y_uniform[-1]
            ],
            cmap="viridis",
            vmin=0,
            vmax=vmax,
            aspect="equal"
        )

        # Lignes de courant
        ax.streamplot(
            x_uniform,
            y_uniform,
            snap["u"].T,
            snap["v"].T,
            color="white",
            density=1.5,
            linewidth=0.9,
            arrowsize=1
        )

        ax.set_xlabel("x (m)")
        ax.set_ylabel("y (m)")
        ax.set_xlim(x_uniform[0], x_uniform[-1])
        ax.set_ylim(y_uniform[0], y_uniform[-1])
        ax.set_aspect("equal")

        ax.set_title(
            f"Lignes de courant - t = {snap['t']:.3f} s"
        )

        return im

    # Animation
    anim = FuncAnimation(
        fig,
        draw_frame,
        frames=len(snapshots_uniform),
        interval=1000 / fps,
        blit=False,
        repeat=False
    )

    anim.save(
        path,
        writer=PillowWriter(fps=fps)
    )

    plt.close(fig)

    print(f"Animation des lignes de courant enregistrée : {path}")


 
# ----------------------------------------------------------------- sauvegardes
def save_fields(path: str, u, v, p, t: float, n: int) -> None:
    """Sauvegarde les champs et l'instant dans un fichier .npz."""
    np.savez(path, u=u, v=v, p=p, t=t, n=n)
 
 
def load_fields(path: str):
    """Relit un fichier écrit par save_fields. Retourne (u, v, p, t, n)."""
    d = np.load(path)
    return d["u"], d["v"], d["p"], float(d["t"]), int(d["n"])

