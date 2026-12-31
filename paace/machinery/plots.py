"""Shared Matplotlib views for machine curves and isentropic compression."""

from itertools import cycle

from matplotlib import pyplot as plt
from matplotlib.ticker import MaxNLocator

from ..hydraulics.constants import KGF_CM2_TO_PA

BLUE, GREEN, RUST = "#235585", "#00776b", "#af4b20"


def _axes(title, xlabel, ylabel):
    fig, ax = plt.subplots(figsize=(7.5, 4.3), layout="constrained")
    ax.set_title(title, loc="left", weight="bold", pad=12, fontsize=12)
    ax.set(xlabel=xlabel, ylabel=ylabel)
    ax.spines[["right", "top"]].set_visible(False)
    ax.grid(color="#dde4e8", lw=0.8)
    ax.set_axisbelow(True)
    return ax


def characteristics(curve, systems, title, xlabel, ylabel, machine):
    """Plot measurements and (static, k, point, label) systems in common units."""
    ax = _axes(title, xlabel, ylabel)
    ax.plot(*zip(*curve), "o-", color=BLUE, ms=5, lw=2, label=machine)
    xmax = curve[-1][0]
    flows = [xmax*i/200 for i in range(201)]
    for (static, k, (q, y), label), color in zip(systems, cycle((GREEN, RUST, "#6e4282"))):
        ax.plot(flows, [static+k*x*x for x in flows], color=color, lw=2, label=label)
        ax.plot([q, q], [0, y], "--", color=color, lw=1.1)
        ax.scatter(q, y, color=color, s=60, edgecolors="white", zorder=4)
        ax.annotate(f"{q:.1f}", (q, y), xytext=(6, 9), textcoords="offset points",
                    color=color, weight="bold", bbox=dict(fc="white", ec="none", pad=1))
    ax.set(xlim=(0, xmax*1.03), ylim=(0, 1.28*max(y for _, y in curve)))
    ax.legend(loc="lower left", framealpha=0.95)
    return ax


def ts_diagram(isobars, stages, title, *, limits, coolers=()):
    """Plot gas isobars and paired inlet/outlet states, plus any intercooling.

    limits is (min entropy, max entropy) in kJ/(kg K). State objects use SI.
    Supply one cooling isobar for each pair of successive stages.
    """
    if not stages or len(coolers) != len(stages)-1:
        raise ValueError("Check number of stages and cooling isobars")
    ax = _axes(title, "Удельная энтропия, кДж/(кг·К)", "Температура, К")
    for p, states in isobars.items():
        ax.plot([s.entropy/1000 for s in states], [s.temperature for s in states],
                color=BLUE, lw=1.6)
        visible = [s for s in states if limits[0] < s.entropy/1000 < limits[1]-0.04]
        if visible:
            s = visible[int(0.68*len(visible))] if len(stages) > 1 else visible[int(0.84*len(visible))]
            ax.annotate(f"{p/KGF_CM2_TO_PA:g} кгс/см²", (s.entropy/1000, s.temperature),
                        color=BLUE, ha="center", va="center", fontsize=9,
                        bbox=dict(fc="white", ec="none", pad=1))
    for i, (start, end) in enumerate(stages):
        x = start.entropy/1000
        ax.annotate("", (x, end.temperature), (x, start.temperature),
                    arrowprops=dict(arrowstyle="-|>", color=RUST, lw=2.3))
        for state, dy in [(start, -11), (end, 7)]:
            ax.scatter(x, state.temperature, s=38, color=RUST, edgecolors="white", zorder=4)
            ax.annotate(f"{state.temperature:.1f} К", (x, state.temperature),
                        xytext=(6, dy), textcoords="offset points", color=RUST, weight="bold",
                        bbox=dict(fc="white", ec="none", pad=1))
        if i:
            prev = stages[i-1][1]
            middle = [s for s in coolers[i-1] if start.entropy < s.entropy < prev.entropy]
            segment = [start, *middle, prev]
            ax.plot([s.entropy/1000 for s in segment], [s.temperature for s in segment],
                    color=GREEN, lw=2.5, ls="--", label="Промежуточное охлаждение" if i == 1 else None)
    ax.set_xlim(*limits)
    ax.yaxis.set_major_locator(MaxNLocator(7))
    ax.margins(y=0.10)
    if len(stages) > 1:
        ax.legend(loc="upper left")
    return ax
