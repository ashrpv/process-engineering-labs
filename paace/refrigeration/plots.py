"""Independent state diagrams computed from the EOS."""

import matplotlib.pyplot as plt
from matplotlib.ticker import FixedLocator, NullFormatter, StrMethodFormatter
import numpy as np
from CoolProp.CoolProp import PropsSI

from ..hydraulics.constants import KGF_CM2_TO_PA as AT
from .liquefaction import h, throttle


def ph_diagram(fluid, cycles):
    """Plot cycles labelled by name in a common log(p)–h plane."""
    fig, ax = plt.subplots(figsize=(6.3, 4), layout="constrained")
    lower = min(c.low for _,c in cycles)
    upper = min(.9999*PropsSI("pcrit", fluid), 1.4*max(c.high for _,c in cycles))
    p = np.geomspace(.9*lower, upper, 160)
    for quality in (0,1):
        ax.plot(PropsSI("H","P",p,"Q",quality,fluid)/1000,p/1e6,color=".5",lw=1)
    for idx, (name,c) in enumerate(cycles):
        p = np.geomspace(c.low,c.high,60)
        s = PropsSI("S","P",c.low,"H",c.h1*1000,fluid)
        hs = PropsSI("H","P",p,"S",s,fluid)/1000
        style = ["-", "--", ":"][idx % 3]
        line, = ax.plot(hs,p/1e6,ls=style,label=name)
        ax.plot([c.h2,c.h3,c.h3,c.h1], np.array([c.high,c.high,c.low,c.low])/1e6,
                marker="o",ms=3,ls=style,color=line.get_color())
    ax.set(xlabel="Энтальпия, кДж/кг",ylabel="Давление, МПа",yscale="log",title=fluid)
    ticks = [v for v in (.1,.15,.2,.3,.5,.75,1,1.5,2,3,4,5,6,7,8)
             if lower*.9 <= v*1e6 <= upper]
    ax.yaxis.set_major_locator(FixedLocator(ticks))
    ax.yaxis.set_major_formatter(StrMethodFormatter("{x:g}"))
    ax.yaxis.set_minor_formatter(NullFormatter())
    ax.grid(alpha=.2,which="both")
    ax.legend(frameon=False, loc="best")
    return fig


def air_throttles(inlets, low=AT):
    """Air T–s chart in the gas region. Inlets are (label, kelvin, Pa)."""
    fig, ax = plt.subplots(figsize=(6.6,4.4),layout="constrained")
    temperatures = np.linspace(min(throttle(t,p,low) for _,t,p in inlets)-8,
                               max(t for _,t,p in inlets)+12,140)
    for p in sorted({high for _,_,high in inlets} | {low}):
        entropy = PropsSI("S","P",p,"T",temperatures,"Air")/1000
        ax.plot(entropy,temperatures,color=".55",lw=1)
        ax.annotate(f"{p/AT:g} ат",(entropy[-1],temperatures[-1]),
                    xytext=(0,4), textcoords="offset points",ha="center",fontsize=9)
    for label,t,p in inlets:
        grid = np.geomspace(p,low,100)
        temperature, entropy = PropsSI(["T","S"],"P",grid,"H",h(t,p)*1000,"Air").T
        ax.plot(entropy/1000,temperature,marker="o",markevery=[0,-1],ms=4,label=label)
    ax.set(xlabel="Энтропия, кДж/(кг·К)",ylabel="T, К",ylim=(temperatures[0],temperatures[-1]+12))
    ax.legend(frameon=False,ncols=len(inlets),loc="center right")
    ax.grid(alpha=.18)
    return fig
