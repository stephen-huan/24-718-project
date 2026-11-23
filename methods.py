import numpy as np
from numba import jit


def CavityFlow_SfV(
    u_bc_h,
    u_bc_v,
    v_bc_h,
    v_bc_v,
    nu,
    dt,
    dx,
    dy,
    Nx,
    Ny,
    num_timesteps,
    q,
    solverID,
    BC,
    U,
):
    psi_t = []  # you can use this to store psi at time points of interest
    w_t = []  # you can use this to store w at time points of interest
    u_t = []
    v_t = []

    # STEP 1: Initialize velocity field
    # ------------------------------------------------------
    u = np.zeros([Nx + 1, Ny + 1])
    v = np.zeros([Nx + 1, Ny + 1])

    u[:, 0] = u_bc_v[:, 0]
    u[:, -1] = u_bc_v[:, 1]
    u[0, 1:Nx] = u_bc_h[1:Nx, 0]
    u[-1, 1:Nx] = u_bc_h[1:Nx, 1]

    # STEP 2: Compute w on interior nodes
    # ------------------------------------------------------
    w = np.zeros([Nx + 1, Ny + 1])

    # ** add your code here **
    x = np.arange(Nx + 1) * dx
    y = np.arange(Ny + 1) * dy
    du_dy, _ = np.gradient(u, y, x)
    _, dv_dx = np.gradient(v, y, x)
    w[:, :] = dv_dx - du_dy

    # STEP 3: Compute psi on interior nodes
    # ------------------------------------------------------
    psi = np.zeros([Nx + 1, Ny + 1])

    psi = sor(x, y, -w, u, v, BC, omega=1, tol=1e-5)

    # STEP 4: Compute BCs for w
    # ------------------------------------------------------

    # ** add your code here **
    w[0, :] = -2 * (psi[1, :] - psi[0, :]) / dx**2
    w[:, 0] = -2 * (psi[:, 1] - psi[:, 0]) / dy**2
    w[-1, :] = -2 * (psi[-1, :] - psi[-2, :]) / dx**2
    w[:, -1] = -2 * (psi[:, -1] - psi[:, -2]) / dy**2 + 2 * U / dy

    w_ref = w.copy()

    # STEP 5 & 6: Solve
    # ------------------------------------------------------

    for n in range(num_timesteps):

        w = np.zeros([Nx + 1, Ny + 1])

        # STEP 5: Solve Vorticity Transport Equation, we provide the upwind scheme implementation for you
        upwind_x = 0.0
        upwind_y = 0.0

        for i in range(1, Nx):
            for j in range(1, Ny):

                if i > 1 & i < Nx & j < 1 & j < Ny:
                    u = (psi[i, j + 1] - psi[i, j - 1]) / 2.0 / dy
                    v = -(psi[i + 1, j] - psi[i - 1, j]) / 2.0 / dx

                    upwind_x = max(u, 0) * (
                        w_ref[i - 2, j]
                        - 3 * w_ref[i - 1, j]
                        + 3 * w_ref[i, j]
                        - w_ref[i + 1, j]
                    ) / (3 * dx) + min(u, 0) * (
                        -w_ref[i + 2, j]
                        + w_ref[i - 1, j]
                        - 3 * w_ref[i, j]
                        + 3 * w_ref[i + 1, j]
                    ) / (
                        3 * dx
                    )
                    upwind_y = max(v, 0) * (
                        w_ref[i, j - 2]
                        - 3 * w_ref[i, j - 1]
                        + 3 * w_ref[i, j]
                        - w_ref[i, j + 1]
                    ) / (3 * dy) + min(v, 0) * (
                        -w_ref[i, j + 2]
                        + w_ref[i, j - 1]
                        - 3 * w_ref[i, j]
                        + 3 * w_ref[i, j + 1]
                    ) / (
                        3 * dy
                    )

        # ** add your code here **

        w_ref = w.copy()

        # STEP 6: Solve Poisson Equation

        # ** add your code here **
        # you can call PoissonIterativeSolver dunction from HW5
        # (you may need adapt it to make it general to any Poisson
        # problem if you did not do that before)

        psi = sor(x, y, -w, u, v, BC, omega=1, tol=1e-5)

        # Compute velocity field

        # ** add your code here **
        u, v = np.gradient(psi, y, x)
        v = -v

        if n in [round(0.5 / dt), round(1.5 / dt), num_timesteps - 1]:
            w_t.append(w)
            psi_t.append(psi)
            u_t.append(u)
            v_t.append(v)

    return w_t, psi_t, u_t, v_t
    # return w, psi, u, v


@jit
def sor(
    x: np.ndarray,
    y: np.ndarray,
    f: np.ndarray,
    u,
    v,
    BC,
    *,
    omega: float = 1,
    tol: float = 1e-5
):
    dx = x[1]
    dy = y[1]
    Nx = x.size - 1
    Ny = y.size - 1
    beta2 = np.square(x[1] / y[1])
    T = np.zeros((x.size, y.size))
    if BC == 2:
        T = StreamFunctionBC(u, v, T, dx, dy)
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
        if BC == 2:
            T = StreamFunctionBC(u, v, T, dx, dy)
        else:
            T[:, 0] = 0
            T[:, -1] = 0
            T[0, :] = 0
            T[-1, :] = 0
        Ts.append(np.copy(T))
    return Ts[-1]
