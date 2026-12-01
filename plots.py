from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np

# You may add additional functions for ploting as you see fit


def initial(shortname, x, y, c, Ln):
    figures = Path("figures")
    figures.mkdir(exist_ok=True, parents=True)

    plt.contourf((x - np.median(x)) * 1e6, (y - Ln) * 1e6, c.T, cmap="inferno")
    plt.gca().yaxis.set_inverted(True)
    plt.xlabel(r"x [$\mu$m]")
    plt.ylabel(r"y [$\mu$m]")
    plt.title("Insulin Delivery Through a Hollow Microneedle")
    # plt.tight_layout()
    plt.savefig(figures / f"{shortname}_initial.png")
    plt.clf()


def VelocityField(shortname, x, y, u, v):
    figures = Path("figures")
    figures.mkdir(exist_ok=True, parents=True)

    xx, yy = np.meshgrid(x, y)

    plt.streamplot(
        xx,
        yy,
        u,
        v,
        color=np.sqrt(u * u + v * v),
        density=1.5,
        linewidth=1.5,
        cmap=plt.cm.viridis,
    )
    plt.colorbar(label="velocity [m/s]")
    plt.xlabel("x [m]", fontsize=14)
    plt.ylabel("y [m]", fontsize=14)
    plt.title("Streamlines", fontsize=14)
    plt.tick_params(labelsize=12)
    plt.ylim([0, 0.4])
    plt.xlim([0, 0.4])
    # plt.show()


# adapted from Rec2_Plotting.ipynb


def _axes(ax, figsize=(5.0, 4.2)):
    """Make a figure only if the caller did not supply an axes."""
    return (ax.figure, ax) if ax is not None else plt.subplots(figsize=figsize)


def finish(ax, x, y, title=None):
    """The house style: equal aspect, tight limits, labelled axes."""
    # ax.set_aspect("equal")
    ax.set_xlim(x[0], x[-1])
    ax.set_ylim(y[0], y[-1])
    ax.set_xlabel(r"$x$  [m]")
    ax.set_ylabel(r"$y$  [m]")
    ax.yaxis.set_inverted(True)
    if title:
        ax.set_title(title)


def plot_contour(
    X,
    Y,
    f,
    ax=None,
    *,
    clip=None,
    symmetric=False,
    cmap=None,
    label=None,
    title=None,
    **kw,
):
    """Filled contour plot of a scalar field."""
    fig, ax = _axes(ax)
    if symmetric:  # signed data -> centre on 0
        A = clip if clip is not None else np.abs(f).max()
        levels, cmap = np.linspace(-A, A, 41), cmap or "RdBu_r"
        extend = "both" if (f.min() < -A or f.max() > A) else "neither"
    else:
        hi = clip if clip is not None else f.max()
        levels, cmap = np.linspace(min(0, f.min()), hi, 41), cmap or "viridis"
        extend = "max" if f.max() > hi else "neither"

    levels = 16  # TODO
    cf = ax.contourf(X, Y, f.T, levels=levels, cmap=cmap, extend=extend, **kw)
    fig.colorbar(cf, ax=ax, shrink=0.9).set_label(label)
    finish(ax, X[0, :], Y[:, 0], title)
    return fig, ax


def plot_vectors(
    X,
    Y,
    u,
    v,
    ax=None,
    *,
    n_arrows=20,
    unit=False,
    clip=2.0,
    cmap="viridis",
    label=None,
    title=None,
):
    """Quiver plot, auto-subsampled and coloured by speed."""
    fig, ax = _axes(ax)
    sp = np.hypot(u, v)
    s = max(1, X.shape[0] // n_arrows)  # ~n_arrows whatever the grid
    sl = (slice(None, None, s), slice(None, None, s))
    uu, vv = (u / (sp + 1e-12), v / (sp + 1e-12)) if unit else (u, v)

    q = ax.quiver(
        X[sl],
        Y[sl],
        uu[sl].T,
        vv[sl].T,
        sp[sl].T,
        cmap=cmap,
        clim=(0, clip),
        scale=26 if unit else 15 * clip,
        width=0.004,
        pivot="mid",
    )
    fig.colorbar(q, ax=ax, shrink=0.9, extend="max").set_label(label)
    finish(ax, X[0, :], Y[:, 0], title)
    return fig, ax


def plot_streamlines(
    x,
    y,
    u,
    v,
    ax=None,
    *,
    density=1.2,
    clip=2.0,
    cmap="viridis",
    label=None,
    title=None,
):
    """Streamplot with line width and colour both driven by speed."""
    fig, ax = _axes(ax)
    sp = np.hypot(u, v)
    lw = 0.4 + 2.0 * np.clip(sp, 0, clip) / clip
    strm = ax.streamplot(
        x,
        y,
        u.T,
        v.T,
        density=density,
        color=sp.T,
        cmap=cmap,
        linewidth=lw.T,
        arrowsize=1.0,
        norm=plt.Normalize(0, clip),
    )
    fig.colorbar(strm.lines, ax=ax, shrink=0.9, extend="max").set_label(label)
    finish(ax, x, y, title)
    return fig, ax


def plot_all(shortname, x, y, u, v, Ln):
    figures = Path("figures")
    figures.mkdir(exist_ok=True, parents=True)

    x, y = (x - np.median(x)) * 1e6, (y - Ln) * 1e6,

    X, Y = np.meshgrid(x, y)
    speed = np.hypot(u, v)
    clip = np.max(speed)
    _, du_dy = np.gradient(u, x, y)
    dv_dx, _ = np.gradient(v, x, y)
    vorticity = dv_dx - du_dy
    # vorticity = w

    SPEED_LABEL = r"$|\mathbf{u}|$  [m s$^{-1}$]"

    fig, axes = plt.subplots(
        2, 2, figsize=(10.5, 8.5), constrained_layout=True
    )

    plot_streamlines(
        x,
        y,
        u,
        v,
        ax=axes[0, 0],
        clip=clip,
        label=SPEED_LABEL,
        title="(a) streamlines",
    )
    plot_contour(
        X,
        Y,
        speed,
        ax=axes[0, 1],
        clip=clip,
        cmap="magma",
        label=SPEED_LABEL,
        title="(b) velocity magnitude",
    )
    plot_vectors(
        X,
        Y,
        u,
        v,
        ax=axes[1, 0],
        clip=clip,
        unit=True,
        cmap="turbo",
        label=SPEED_LABEL,
        title="(c) velocity vectors",
    )
    plot_contour(
        X,
        Y,
        vorticity,
        ax=axes[1, 1],
        # clip=clip,
        symmetric=True,
        label=r"$\partial v/\partial x - \partial u/\partial y$ [s$^{-1}$]",
        title=r"(d) vorticity contours",
    )

    fig.suptitle("Lid-driven cavity flow\n", fontsize=14)

    # plt.tight_layout()
    plt.savefig(figures / f"{shortname}.png")
    plt.clf()
