import numpy as np

import methods
import plots

if __name__ == "__main__":
    # used to be 1.5, convenience
    Ln = 1.6e-3  # m
    Lbase = 300e-6  # m
    Ltip = 220e-6  # m
    Llumen = 200e-6  # m
    Lbelow = 0.3e-3  # m
    Lside = 0.75e-3  # m
    Cap_l = Lside + Ltip / 2 + 0.2e-3  # m
    Cap_r = Lside + Ltip / 2 + 0.5e-3  # m

    Lx = Llumen + 2 * Lside
    Ly = Ln + Lbelow

    C0 = 1  # TODO: value, units

    rho = 1003.474  # kg / m^3
    mu = 1.090e-3  # Pas
    mu = 1.090e-8  # Pas
    D_N = 2.77e-10  # m^2 / s
    D_S = 2.67e-11  # m^2 / s
    k_S = 6.235e-14  # m^2
    eps = 0.638
    P_cap = 7.4e-8  # m / s

    dx = dy = 10e-6  # m
    t_max = 56 * 60  # s
    # dt = 1e-3  # s
    dt = 2e-5  # s
    dt = 2e-2  # s

    U_injs = [5.3e-6, 26.5e-6, 53.1e-6]  # m / s
    t_injs = [60, 12, 6]  # s

    x = np.arange(0, Lx + dx, dx)
    y = np.arange(0, Ly + dy, dy)
    t = np.arange(0, t_max + dt, dt)
    Nx = x.size - 1
    Ny = y.size - 1
    num_timesteps = t.size - 1
    # print(num_timesteps)
    # exit()

    uo = np.zeros((Nx + 1, Ny + 1))
    vo = np.zeros((Nx + 1, Ny + 1))

    C = np.zeros((Nx + 1, Ny + 1))

    # needle tip
    needle_tip = np.zeros((Nx + 1, Ny + 1), dtype=np.bool_)

    tip_l = round(Lside / dx)
    tip_r = round((Lside + Llumen) / dx)
    tip_y = -round(Lbelow / dy)
    needle_tip[tip_l:tip_r, tip_y] = True

    C[needle_tip] = C0

    # needle walls
    needle_wall = np.zeros((Nx + 1, Ny + 1), dtype=np.bool_)

    tip_dx = (Ltip - Llumen) / 2
    wall_l = round((Lside - tip_dx) / dx)
    wall_r = round((Lside + Llumen + tip_dx) / dx)
    needle_wall[wall_l:tip_l, tip_y] = True
    needle_wall[tip_r:wall_r, tip_y] = True
    slope = round(2 * Ln / (Lbase - Ltip))
    px_l = wall_l - 1
    px_r = wall_r
    py = tip_y % (Ny + 1)
    while py > 0:
        needle_wall[px_l, max(py - slope, 0) : py] = True
        needle_wall[px_r, max(py - slope, 0) : py] = True
        px_l -= 1
        px_r += 1
        py -= slope

    # print(needle_wall[wall_l - 2:wall_l + 2, tip_y-slope - 5:tip_y + 5].T)
    # print(needle_wall[wall_r - 2:wall_r + 2, tip_y-slope - 5:tip_y + 5].T)

    C[needle_wall] = C0 / 2  # TODO

    # lumen
    needle_lumen = np.zeros((Nx + 1, Ny + 1), dtype=np.bool_)

    needle_lumen[tip_l, :tip_y] = True
    needle_lumen[tip_r - 1, :tip_y] = True

    C[needle_lumen] = C0 / 2

    lumen_top = np.zeros((Nx + 1, Ny + 1), dtype=np.bool_)

    lumen_top[tip_l:tip_r, 0] = True

    C[lumen_top] = C0

    # capillary boundary
    capillary = np.zeros(Nx + 1, dtype=np.bool_)
    capillary[round(Cap_l / dx) : round(Cap_r / dx) + 1] = True
    outflow = ~capillary
    C[capillary, -1] = C0 * 3 / 4  # TODO

    plots.initial("cfd", x, y, C, Ln)

    for U_inj, t_inj in zip(U_injs, t_injs):
        u0 = np.zeros((Nx + 1, Ny + 1))
        v0 = np.zeros((Nx + 1, Ny + 1))
        v0[tip_l:tip_r, 0] = U_inj
        p0 = np.zeros((Nx + 1, Ny + 1))

        plots.plot_all("flow_0", x, y, u0, v0, Ln)

        # exit()

        u_t, v_t, p_t, t_t = methods.navier_stokes(
            tip_l, tip_r, tip_y, U_inj, t_inj, rho, mu, x, y, t
        )

        for u, v, p, s in zip(u_t, v_t, p_t, t_t):
            plots.plot_all(f"flow_{U_inj}_{s}", x, y, u, v, Ln)

        # exit()
