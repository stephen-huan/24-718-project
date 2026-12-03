import numpy as np
from numba import jit


@jit
def navier_stokes(
    U_inj,
    t_inj,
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
    ustar_div = np.zeros((Nx + 1, Ny + 1))

    v[:, 0] = U_inj

    # use flux F(u) = u^2 / 2, dF/dx = u du/dx
    # https://www.math.umd.edu/~mariakc/burgers.pdf
    f = lambda u: u * u / 2
    CFLx = dt / dx
    CFLy = dt / dy
    betax = (mu / rho) * dt / dx**2
    betay = (mu / rho) * dt / dy**2

    for n in range(num_timesteps):
        u_star = np.zeros_like(u)
        v_star = np.zeros_like(v)
        v0 = U_inj if t[n] <= t_inj else 0

        # ADI/1-d Crank-Nicolson for diffusion

        u[:, 0] = 0
        v[:, 0] = v0
        u[+0, 1:] = 0
        u[-1, 1:] = 0
        v[+0, 1:] = 0
        v[-1, 1:] = 0

        # (x-direction implicit)

        b = np.zeros(Nx - 1)
        for j in range(1, Ny):
            b[:] = (
                betax * v[0:-2, j]
                + (1 - 2 * betax) * v[1:-1, j]
                + betax * v[2:, j]
            )

            e = np.ones(Nx - 1)
            v_star[1:Nx, j] = TDMA(
                -betax * e, (1 + 2 * betax) * e, -betax * e, b
            )

        u_star[:, 0] = 0
        v_star[:, 0] = v0
        u_star[+0, 1:] = 0
        u_star[-1, 1:] = 0
        v_star[+0, 1:] = 0
        v_star[-1, 1:] = 0

        # (y-direction implicit)

        b = np.zeros(Ny - 1)
        for i in range(1, Nx):
            b[:] = (
                betay * v_star[i, 0:-2]
                + (1 - 2 * betay) * v_star[i, 1:-1]
                + betay * v_star[i, 2:]
            )
            b[0] += betay * v0

            e = np.ones(Ny - 1)
            v_star[i, 1:Ny] = TDMA(
                -betay * e, (1 + 2 * betay) * e, -betay * e, b
            )

        u_star[:, 0] = 0
        v_star[:, 0] = v0
        u_star[+0, 1:] = 0
        u_star[-1, 1:] = 0
        v_star[+0, 1:] = 0
        v_star[-1, 1:] = 0

        for i in range(1, Nx):
            for j in range(1, Ny):
                u_star[i, j] = u[i, j]
                # advection
                du_dx = (
                    f(u[i, j]) - f(u[i - 1, j])
                    if u[i, j] >= 0
                    else f(u[i + 1, j]) - f(u[i, j])
                )
                u_star[i, j] -= CFLx * du_dx
                du_dy = (
                    u[i, j] - u[i, j - 1]
                    if v[i, j] > 0
                    else u[i, j + 1] - u[i, j]
                )
                u_star[i, j] -= CFLy * v[i, j] * du_dy
                # diffusion
                u_star[i, j] += betax * (
                    u[i + 1, j] - 2 * u[i, j] + u[i - 1, j]
                )
                u_star[i, j] += betay * (
                    u[i, j + 1] - 2 * u[i, j] + u[i, j - 1]
                )

                # v_star[i, j] = v[i, j]
                # advection
                dv_dx = (
                    v[i, j] - v[i - 1, j]
                    if u[i, j] > 0
                    else v[i + 1, j] - v[i, j]
                )
                v_star[i, j] -= CFLx * u[i, j] * dv_dx
                dv_dy = (
                    f(v[i, j]) - f(v[i, j - 1])
                    if v[i, j] >= 0
                    else f(v[i, j + 1]) - f(v[i, j])
                )
                v_star[i, j] -= CFLy * dv_dy
                # diffusion
                # v_star[i, j] += betax * (
                #     v[i + 1, j] - 2 * v[i, j] + v[i - 1, j]
                # )
                # v_star[i, j] += betay * (
                #     v[i, j + 1] - 2 * v[i, j] + v[i, j - 1]
                # )

                dustar_dx = (
                    f(u_star[i, j]) - f(u_star[i - 1, j])
                    if u_star[i, j] >= 0
                    else f(u_star[i + 1, j]) - f(u_star[i, j])
                )
                dvstar_dy = (
                    f(v_star[i, j]) - f(v_star[i, j - 1])
                    if v_star[i, j] >= 0
                    else f(v_star[i, j + 1]) - f(v_star[i, j])
                )
                ustar_div[i, j] = dustar_dx / dx + dvstar_dy / dy

        u_star[:, 0] = 0
        v_star[:, 0] = v0
        u_star[+0, 1:] = 0
        u_star[-1, 1:] = 0
        v_star[+0, 1:] = 0
        v_star[-1, 1:] = 0

        p = sor(x, y, rho * ustar_div / dt, p, omega=1.5, tol=2e-5)

        if n % 1_000 == 0:
            print(t[n], v_star[:, -2])

        u = u_star - dt * p / rho
        v = v_star - dt * p / rho

        u[:] = 0

        if n == num_timesteps - 1:
            u_t.append(u)
            v_t.append(v)
            p_t.append(p)
            t_t.append(t[n + 1])

        # PUT YOUR CODE HERE
        u_in = v_star[:, -2]

    return u_t, v_t, p_t, t_t
    # return u, v, p


@jit
def sor(
    x,
    y,
    f,
    p,
    # *,
    omega: float = 1,
    tol: float = 1e-5,
):
    dx = x[1]
    dy = y[1]
    Nx = x.size - 1
    Ny = y.size - 1
    beta2 = np.square(dx / dy)
    # T = np.zeros((x.size, y.size))
    T = np.copy(p)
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
                    - dx * dy * f[i, j]
                ) / (2 + 2 * beta2)
        T[:, 0] = 0
        T[:, -1] = 0
        T[0, :] = T[1, :]
        T[-1, :] = T[-2, :]
    return T


@jit
def TDMA(a, b, c, d):

    # b: diagonal of A
    # a: subdiagonal of A
    # c: superdiagonal of A
    # d: RHS vector

    n = a.size
    for i in range(1, n):
        w = a[i] / b[i - 1]
        b[i] -= w * c[i - 1]
        d[i] -= w * d[i - 1]
    x = np.zeros(n)
    x[-1] = d[-1] / b[-1]
    for i in range(n - 2, -1, -1):
        x[i] = (d[i] - c[i] * x[i + 1]) / b[i]
    return x
