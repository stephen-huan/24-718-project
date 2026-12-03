import numpy as np

import methods
import plots

if __name__ == "__main__":
    Ln = 1.5e-3  # m
    Lbase = 300e-6  # m
    Ltip = 220e-6  # m
    Llumen = 200e-6  # m
    Lbelow = 0.3e-3  # m
    Lside = 0.75e-3  # m
    Cap_l = Lside + Ltip / 2 + 0.2e-3  # m
    Cap_r = Lside + Ltip / 2 + 0.5e-3  # m

    Lx = Llumen
    Ly = Ln

    C0 = 1  # TODO: value, units

    rho = 1003.474  # kg / m^3
    mu = 1.090e-3  # Pas
    D_N = 2.77e-10  # m^2 / s
    D_S = 2.67e-11  # m^2 / s
    k_S = 6.235e-14  # m^2
    eps = 0.638
    P_cap = 7.4e-8  # m / s

    dx = dy = 10e-6  # m
    t_max = 5 * 60  # s
    # dt = 1e-3  # s
    dt = 2e-5  # s
    dt = 5e-3  # s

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

    for U_inj, t_inj in zip(U_injs, t_injs):
        u_t, v_t, p_t, t_t = methods.navier_stokes(
            U_inj, t_inj, rho, mu, x, y, t
        )

        for u, v, p, s in zip(u_t, v_t, p_t, t_t):
            plots.plot_all(f"flow_{U_inj}_{s}", x, y, u, v, Ln)

        # exit()
