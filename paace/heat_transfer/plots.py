"""Illustrations for steam cooling and thermal insulation."""

from ..hydraulics.constants import STANDARD_TEMPERATURE_K as T0
from ..machinery.diagrams import gas_isobar
from .phases import saturation


def steam_paths(high, low, inlet, floor):
    """Plot steam cooling with and without accessible condensation, Pa and °C.

    At the higher pressure, saturated steam follows only the horizontal path.
    Superheated steam first follows the vapor isobar. The low-pressure path
    stops at the temperature floor above its saturation temperature.
    """
    from CoolProp.CoolProp import PropsSI
    import matplotlib.pyplot as plt

    hi, lo = saturation(high), saturation(low)
    if not lo.temperature < floor <= hi.temperature < inlet < 373:
        raise ValueError("Require one accessible condensation temperature below inlet")

    fig, axes = plt.subplots(1, 2, figsize=(10, 4), width_ratios=(1.15, 1))
    temps = list(range(100, 374, 2)) + [373, 373.7, 373.9, 373.9459]
    for quality in (0, 1):
        entropy = PropsSI("S", "T", [t + T0 for t in temps], "Q", quality, "Water")
        for ax in axes:
            ax.plot(entropy/1000, temps, color="#8193a3", lw=1.3, ls="--")

    for ax in axes:
        ax.axhline(floor, color="#575c68", lw=1, ls=":")
        ax.set_xlabel("Удельная энтропия, кДж/(кг·К)")
        ax.grid(alpha=0.16)
    for pressure, end, color, label in [
        (high, hi.temperature, "#146980", "б · До насыщения"),
        (low, floor, "#aa481a", "в · Только охлаждение"),
    ]:
        path = gas_isobar("Water", pressure, T0+end+0.001, T0+inlet, 80)
        x = [p.entropy/1000 for p in path]
        y = [p.temperature-T0 for p in path]
        for ax in axes:
            ax.plot(x, y, color=color, lw=2, marker="o", markevery=[0, -1], ms=4, label=label)
            ax.annotate("", (x[32], y[32]), (x[43], y[43]),
                        arrowprops=dict(arrowstyle="->", color=color, lw=2))
    y = hi.temperature
    x1, x2 = hi.liquid_entropy/1000, hi.vapor_entropy/1000
    axes[0].plot([x1, x2], [y, y], "o-", color="#704a84", lw=2, ms=4)
    axes[0].annotate("", (x1, y), (x2, y),
                     arrowprops=dict(arrowstyle="->", color="#704a84", lw=2))
    axes[0].text((x1+x2)/2, y+10, f"а, б · Конденсация при {y:.1f} °C",
                 ha="center", color="#623b78", fontsize=9)
    axes[0].set(title="Переход в жидкость", ylabel="Температура, °C", ylim=(100, 388))
    axes[1].set(title="Участок перегрева", xlim=(x2-0.18, max(x)+0.13),
                ylim=(floor-25, inlet+30))
    axes[1].text(x2+0.21, floor-14, f"Предел {floor:g} °C", color="#575c68", fontsize=9)
    axes[1].legend(loc="upper left", fontsize=8)
    fig.tight_layout()
    return fig


def insulation_curve(hot, room, diameter, k, thickness):
    """Compare losses per metre with and without surface area change."""
    from math import pi
    import matplotlib.pyplot as plt

    from .exchange import pipe_loss, room_loss

    if min(thickness, k) <= 0:
        raise ValueError("Positive insulation thickness and conductivity required")
    x = [thickness*i/40 for i in range(81)]
    full = [pipe_loss(hot, room, diameter, [(s, k)])[1] for s in x]
    flat = [pi*diameter*room_loss(hot, room, s/k)[1] for s in x]
    mm = [s*1000 for s in x]
    fig, ax = plt.subplots(figsize=(8, 3.7))
    ax.axvline(mm[40], color="#727882", lw=.9, ls=":")
    for y, color, label, offset in [
        (full, "#146980", "Цилиндрическая стенка", 11),
        (flat, "#b24a1f", "Постоянная площадь", -16),
    ]:
        ax.plot(mm, y, label=label, color=color, lw=2)
        ax.scatter(mm[40], y[40], color=color, zorder=3)
        ax.annotate(f"{y[40]:.1f} Вт/м", (mm[40], y[40]), xytext=(6, offset),
                    textcoords="offset points", color=color, fontsize=9)
    ax.set(xlabel="Толщина изоляции, мм", ylabel="Теплопотери, Вт/м",
           xlim=(0, mm[-1]), ylim=(0, full[0]*1.05))
    ax.grid(alpha=.18)
    ax.legend(frameon=False)
    fig.tight_layout()
    return fig


def coolant_curve(pressures, rates, reference, markers):
    """Plot coolant demand against absolute pressure, Pa and kg/h.

    markers maps point indices to the pressure specifications being compared.
    """
    import matplotlib.pyplot as plt

    fig, ax = plt.subplots(figsize=(8, 3.6))
    ax.plot([p/1e6 for p in pressures], rates, color="#146980", lw=2)
    ax.axhline(reference, color="#725178", lw=1.5, ls="--", label=f"Ориентир {reference:g} кг/ч")
    for idx, label in markers.items():
        xy = pressures[idx]/1e6, rates[idx]
        ax.scatter(*xy, s=38, color="#aa481a", zorder=3)
        ax.annotate(f"{label} · {xy[1]:.1f} кг/ч", xy, xytext=(8, 14),
                    textcoords="offset points", color="#823810", fontsize=9)
    ax.set(xlabel="Абсолютное давление, МПа", ylabel="Расход воды, кг/ч")
    ax.grid(alpha=.18)
    ax.legend(frameon=False, loc="upper right")
    fig.tight_layout()
    return fig
