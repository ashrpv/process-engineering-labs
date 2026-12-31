"""Figures for phase equilibrium and column calculations."""

import matplotlib.pyplot as plt
import numpy as np


def diagram(eq, title, *, column=None, path=None, efficiency=None, limits=None):
    """Equilibrium plot with optional operating lines or Rayleigh integral."""
    fig, ax = plt.subplots(figsize=(8, 3.7) if limits else (5.6, 4.5),
                           ncols=2 if limits else 1, layout="constrained")
    main = ax[0] if limits else ax
    grid = np.linspace(eq.x[0], eq.x[-1], 501)
    main.plot(grid, grid, "--", c=".6", lw=1)
    main.plot(grid, [eq(x) for x in grid], color="#175589", label="Равновесие")
    main.scatter(eq.x, eq.y, s=12, color="#175589")
    if column:
        xs = [column.xw, column.xf, column.xd]
        main.plot(xs, [column(x) for x in xs], c="#008169", label="Рабочие линии")
        if efficiency:
            main.plot(grid, [column.kinetic(x, eq, efficiency) for x in grid],
                      c="#7651a5", label="Кинетическая кривая")
        main.plot(*zip(*path), color="#c54b13", lw=1.3, label="Ступени")
    if limits:
        x = np.linspace(*limits, 301)
        z = [1/(eq(t)-t) for t in x]
        main.axvspan(*limits, color="#e99838", alpha=.18)
        ax[1].plot(x, z, c="#c54b13")
        ax[1].fill_between(x, 0, z, color="#e99838", alpha=.18)
        ax[1].set(xlabel="x", ylabel="1 / (y* − x)", title="Интеграл Рэлея")
        ax[1].grid(alpha=.2)
    main.set(xlabel="Мольная доля в жидкости x", ylabel="Мольная доля в паре y",
             title=title, xlim=(eq.x[0], eq.x[-1]),
             ylim=(min(eq.x[0], eq.y[0]), max(eq.x[-1], eq.y[-1])))
    main.grid(alpha=.2)
    main.legend(frameon=False, loc="lower right", fontsize=8)
    return fig
