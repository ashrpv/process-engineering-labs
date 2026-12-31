"""Equilibrium constructions for vapor–liquid contact and absorption."""

import matplotlib.pyplot as plt

from ..hydraulics.correlations import interpolate

BLUE, RED, GREEN = "#125b87", "#ba481f", "#198169"


def _axes(width=7):
    fig, ax = plt.subplots(figsize=(width, 4.4), layout="constrained")
    ax.spines[["top", "right"]].set_visible(False)
    ax.grid(alpha=.2)
    return fig, ax


def phase_gap(points, x, y, *, component, limits=None):
    """Show both concentration driving forces for desorption on an x–y diagram."""
    fig, ax = _axes(6.6)
    xe = interpolate(y, [(b, a) for a, b in points])
    ye = interpolate(x, points)
    ax.plot(*zip(*points), ".-", color=BLUE, lw=2, label="Равновесие")
    ax.plot([xe, x], [y, y], color=GREEN, lw=3, label=f"Δx = {x-xe:.2f}")
    ax.plot([x, x], [y, ye], color=RED, lw=3, label=f"Δy = {ye-y:.2f}")
    ax.scatter([x], [y], color="black", zorder=4, label="Начальный состав")
    ax.set(xlabel=f"{component} в жидкости, x", ylabel=f"{component} в паре, y")
    if limits:
        ax.set(xlim=limits[0], ylim=limits[1])
    ax.legend(frameon=False, loc="upper left")
    return fig


def column(line, equilibrium, *, slope=None, comparison=None, units="кмоль/кмоль"):
    """Working line, equilibrium samples and optional stages or exact curve."""
    fig, ax = _axes()
    ax.plot(*zip(*equilibrium), color=BLUE, lw=2.2, label="Равновесие")
    if comparison:
        ax.plot(*zip(*comparison), "--", color="#804d91", lw=2, label="Рауль без линеаризации")
    if slope is not None:
        path = line.staircase(slope)
        ax.plot(*zip(*path), color=GREEN, lw=1.6, label="Теоретические ступени")
        ax.plot([line.x_bottom, path[-1][0]], [line.y_bottom, path[-1][1]],
                ls="--", color=RED, lw=1.4)
        ax.axhline(line.y_bottom, color="0.35", ls=":", lw=1)
    else:
        for i in range(11):
            x = line.x_top + i*(line.x_bottom-line.x_top)/10
            ax.vlines(x, interpolate(x, equilibrium), line.gas(x),
                      color=GREEN, alpha=.7, label="Движущая сила" if i == 0 else None)
    ax.plot([line.x_top, line.x_bottom], [line.y_top, line.y_bottom], "o-",
            color=RED, lw=2.3, label="Рабочая линия")
    ax.set(xlabel=f"X, {units} растворителя",
           ylabel=f"Y, {units} инертного газа", xlim=(0, None), ylim=(0, None))
    ax.legend(frameon=False, loc="upper left", fontsize=9)
    return fig
