import numpy as np
import parametres
import conditions_limite as cl
import fonctions_diverses as fd
import schemas_espace as se
import advection, diffusion, pression

par = parametres.load_params("cases/campagne/Re5000_n129_dtref.yml")
x, y, dx, dy = fd.make_grid(par)
u, v, p = fd.init_fields(par["nx"], par["ny"])
t = 0.0
cl.apply_bc_velocity(u, v, t, par)
dt = fd.compute_dt(u, v, dx, dy, par)

for n in range(5):
    u_s, v_s = advection.advection_step(u, v, t, dt, dx, dy, par)
    u_2s, v_2s = diffusion.diffusion_step(u_s, v_s, t, dt, dx, dy, par)

    div_avant = se.divergence(u_2s, v_2s, dx, dy)
    b = par["rho"] / dt * div_avant
    u, v, p = pression.pressure_step(u_2s, v_2s, p, t, dt, dx, dy, par)
    div_apres = se.divergence(u, v, dx, dy)

    i, j = np.unravel_index(np.argmax(np.abs(div_apres)), div_apres.shape)
    t += dt
    print(f"pas {n}: max|div| avant = {np.abs(div_avant).max():.2e}, "
          f"après = {np.abs(div_apres).max():.2e}, max en (i, j) = ({i}, {j}), "
          f"grille {par['nx']}x{par['ny']}")
    print(f"        somme(b) = {b.sum():.2e}   somme(|b|) = {np.abs(b).sum():.2e}")