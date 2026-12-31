"""Figures for evaporator sizing and energy balances."""

import matplotlib.pyplot as plt

BLUE, RED = "#136889", "#bb4825"


def _panels():
    fig, axes = plt.subplots(1, 2, figsize=(9.4, 3.6), layout="constrained")
    for ax in axes:
        ax.spines[["right", "top"]].set_visible(False)
        ax.set_axisbelow(True)
        ax.grid(alpha=.2)
    return fig, axes


def sensitivity(ks, fractions, steam, k_given, targets):
    """Two independent checks of a proposed heat transfer coefficient."""
    fig, axes = _panels()
    series = ([100*x for x in fractions], steam)
    labels = ("Концентрация, % масс.", "Греющий пар, кг/ч")
    for ax, values, label, y in zip(axes, series, labels, targets):
        ax.plot(ks, values, lw=2.5, color=BLUE, label="Баланс")
        ax.axhline(y, ls="--", color=RED, label="Целевое значение")
        ax.axvline(k_given, ls=":", color="0.25", label="Исходный K")
        ax.set(xlabel="K, Вт/(м²·К)", ylabel=label)
        ax.legend(frameon=False, loc="upper left", fontsize=9)
    return fig


def boiling_lines(cases):
    """Show two local Dühring constructions, each with a readout point."""
    fig, axes = _panels()
    for ax, (title, line, temp) in zip(axes, cases):
        theta = line.reference(temp)
        ax.plot(*zip(line.first, line.second), color=BLUE, lw=2.5)
        ax.margins(.12)
        ax.plot(temp, theta, "o", color=RED)
        ax.vlines(temp, ax.get_ylim()[0], theta, ls="--", color=RED)
        ax.hlines(theta, ax.get_xlim()[0], temp, ls="--", color=RED)
        ax.set_title(f"{temp:.1f} °C ↔ {theta:.1f} °C", fontsize=11, loc="left")
        ax.set(xlabel=f"{title}, °C", ylabel="Вода, °C")
    return fig


def effects(rows):
    """Evaporation per effect and corresponding outlet mass fraction."""
    fig, axes = _panels()
    for ax, values, label in zip(axes, zip(*rows), ("Испарено, кг/ч", "Концентрация, % масс.")):
        scale = 1 if ax is axes[0] else 100
        x = range(1, len(values)+1)
        bars = ax.bar(x, [scale*y for y in values], width=.54, color=BLUE)
        ax.bar_label(bars, fmt="%.2f", padding=3)
        ax.set(xticks=list(x), xlabel="Номер корпуса", ylabel=label, ylim=(0, max(values)*scale*1.2))
    return fig


def cooling_balance(sensible, crystallization, evaporation):
    """Waterfall of cooling load in kW. Enter all three terms in W, positive."""
    fig, ax = plt.subplots(figsize=(8, 3.4), layout="constrained")
    a, b, c = sensible/1000, crystallization/1000, evaporation/1000
    values = [a, b, -c, a+b-c]
    bottoms = [0, a, a+b, 0]
    ax.bar(range(4), values, bottom=bottoms, color=[BLUE, BLUE, RED, "#197658"], width=.64)
    for i, (val, start) in enumerate(zip(values, bottoms)):
        ax.text(i, start+max(val, 0)+.025*(a+b), f"{val:+.1f}", ha="center")
        if i < 3:
            ax.hlines(start+val, i+.32, i+.68, color="0.45", ls="--")
    ax.spines[["right", "top"]].set_visible(False)
    ax.set_xticks(range(4), ["Охлаждение\nраствора", "Кристаллизация", "Испарение", "Отвод водой"])
    ax.set(ylabel="Мощность, кВт", ylim=(min(0, values[-1]), 1.15*(a+b)))
    return fig
