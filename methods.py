import numpy as np
from numba import jit


@jit
def navier_stokes(
    # u_bc_h,
    # u_bc_v,
    # v_bc_h,
    # v_bc_v,
    u0,
    v0,
    rho,
    mu,
    x,
    y,
    t,
):
    Nx = x.size - 1
    Ny = y.size - 1
    num_timesteps = t.size - 1
    dx = x[1]
    dy = y[1]
    dt = t[1]

    u_t = []
    v_t = []
    p_t = []
    t_t = []

    u = np.zeros((Nx + 1, Ny + 1))
    v = np.zeros((Nx + 1, Ny + 1))
    p = np.zeros((Nx + 1, Ny + 1))
    u_div = np.zeros((Nx + 1, Ny + 1))

    # u[:, 0] = u_bc_v[:, 0]
    # u[:, -1] = u_bc_v[:, 1]
    # u[0, 1:Nx] = u_bc_h[1:Nx, 0]
    # u[-1, 1:Nx] = u_bc_h[1:Nx, 1]

    for n in range(num_timesteps):
        # print(n)
        u_star = np.copy(u)
        v_star = np.copy(v)

        for i in range(1, Nx):
            for j in range(1, Ny):
                CFLx = u[i, j] * dt / dx
                CFLy = v[i, j] * dt / dy
                betax = mu * dt / dx**2
                betay = mu * dt / dy**2

                u_star[i, j] = u[i, j]
                # advection
                du_dx = (
                    u[i, j] - u[i - 1, j]
                    if u[i, j] > 0
                    else u[i + 1, j] - u[i, j]
                )
                u_star[i, j] -= CFLx * du_dx
                du_dy = (
                    u[i, j] - u[i, j - 1]
                    if v[i, j] > 0
                    else u[i, j + 1] - u[i, j]
                )
                u_star[i, j] -= CFLy * du_dy
                # diffusion
                u_star[i, j] += betax * (
                    u[i + 1, j] - 2 * u[i, j] + u[i - 1, j]
                )
                u_star[i, j] += betay * (
                    u[i, j + 1] - 2 * u[i, j] + u[i, j - 1]
                )

                v_star[i, j] = v[i, j]
                # advection
                dv_dx = (
                    v[i, j] - v[i - 1, j]
                    if u[i, j] > 0
                    else v[i + 1, j] - v[i, j]
                )
                v_star[i, j] -= CFLx * dv_dx
                dv_dy = (
                    v[i, j] - v[i, j - 1]
                    if v[i, j] > 0
                    else v[i, j + 1] - v[i, j]
                )
                v_star[i, j] -= CFLy * dv_dy
                # diffusion
                v_star[i, j] += betax * (
                    v[i + 1, j] - 2 * v[i, j] + v[i - 1, j]
                )
                v_star[i, j] += betay * (
                    v[i, j + 1] - 2 * v[i, j] + v[i, j - 1]
                )

                u_div[i, j] = du_dx / dx + dv_dy / dy

        p = sor(x, y, rho * u_div / dt, u, v, omega=1, tol=1e-5)

        u = u_star + dt * p / rho
        v = v_star + dt * p / rho

        if n == num_timesteps - 1:
            u_t.append(u)
            v_t.append(v)
            p_t.append(p)
            t_t.append(t[n + 1])

    return u_t, v_t, p_t, t_t
    # return u, v, p


@jit
def sor(
    x,
    y,
    f,
    u,
    v,
    # *,
    omega: float = 1,
    tol: float = 1e-5
):
    dx = x[1]
    dy = y[1]
    Nx = x.size - 1
    Ny = y.size - 1
    beta2 = np.square(x[1] / y[1])
    T = np.zeros((x.size, y.size))
    # if BC == 2:
    #     T = StreamFunctionBC(u, v, T, dx, dy)
    Ts = [np.copy(T)]
    T_old = T + tol + 1
    while np.max(np.abs(T - T_old)) > tol:
        T_old = np.copy(T)
        for i in range(1, Nx):
            for j in range(1, Ny):
                T[i, j] = (1 - omega) * T[i, j] + omega * (
                    T[i - 1, j]
                    + T[i + 1, j]
                    + beta2 * T[i, j - 1]
                    + beta2 * T[i, j + 1]
                    - x[1] * y[1] * f[i, j]
                ) / (2 + 2 * beta2)
        # if BC == 2:
        #     T = StreamFunctionBC(u, v, T, dx, dy)
        # else:
        #     T[:, 0] = 0
        #     T[:, -1] = 0
        #     T[0, :] = 0
        #     T[-1, :] = 0
        Ts.append(np.copy(T))
    return Ts[-1]
