"""Calculated I–x process diagram in oblique coordinates."""

import matplotlib.pyplot as plt
import numpy as np

from .air import ps, loading, enthalpy


def ramzin(states, labels):
    """Plot states on the same isobar. Subtract the latent term for readability."""
    if len(labels) != len(states) or len(states) < 2:
        raise ValueError("Provide at least two labelled states")
    p = states[0].p
    if any(s.p != p for s in states):
        raise ValueError("A single chart requires constant pressure")
    xmax = max(s.x for s in states)*1.22
    fig, ax = plt.subplots(figsize=(7, 4.5), layout="constrained")
    x = np.linspace(0, xmax, 160)
    top = max(s.h-2493*s.x for s in states)*1.2
    for h in range(25, int(top+2493*xmax), 25):
        ax.plot(1000*x, h-2493*x, color=".87", lw=.7)
        if 0 < (h-6)/2493 < xmax:
            ax.text(1000*(h-6)/2493, 6, str(h), fontsize=8, color=".4")
    for rh, color in zip([.3, .7, 1], ["#91a7bb", "#147a8a", "#243d63"]):
        t = np.linspace(0, min(top, 95), 180)
        vals = [(loading(rh*ps(v),p), v) for v in t if rh*ps(v) < p]
        xs, ts = np.array(vals).T
        ax.plot(1000*xs, enthalpy(ts,xs)-2493*xs, color=color, label=f"φ = {rh:.0%}")
    a = [1000*s.x for s in states]
    b = [s.h-2493*s.x for s in states]
    ax.plot(a, b, "o-", color="#b34214", ms=5, lw=2)
    for i, label in enumerate(labels):
        ax.annotate(label,(a[i],b[i]),xytext=(4,6),textcoords="offset points")
    ax.set(xlim=(0, xmax*1000), ylim=(0,top), xlabel="x, г/кг сухого воздуха",
           ylabel="I − 2493x, кДж/кг", title="Диаграмма Рамзина. Наклонные прямые — I = const")
    ax.legend(loc="upper left", bbox_to_anchor=(1,1), frameon=False, fontsize=8)
    return fig
