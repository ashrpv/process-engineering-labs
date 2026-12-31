"""Phase diagrams and equilibrium staircases."""

import numpy as np
from matplotlib import pyplot as plt

from .equilibrium import wet

BLUE, RED, GREEN = "#18558a", "#c34916", "#00816e"


def triangle(ax, ties, contacts=()):
    """Water at left, ether at right, acid at top. Contacts are wet masses."""
    vertices = np.array([[0,0],[.5,np.sqrt(3)/2],[1,0]])
    ax.plot(*vertices[[0,1,2,0]].T, color=".3")
    for i in range(3):
        for f in np.arange(.1,1,.1):
            segment = f*vertices[i]+(1-f)*np.delete(vertices,i,axis=0)
            ax.plot(*segment.T, lw=.5, color=".87")
        ax.text(*vertices[i], ["Вода  ", "Кислота", "  Эфир"][i],
                ha=["right","center","left"][i], va="bottom")
    points = []
    for t in ties.grid:
        x,z,y,big_z = ties(t)
        pair = np.array([wet(x,z), wet(y,big_z)])@vertices
        points.append(pair)
        ax.plot(*pair.T, lw=.8, color="#8c9ba9")
    for branch in np.transpose(points, (1,0,2)):
        ax.plot(*branch.T, "o-", color=BLUE, ms=3)
    for i, (r,e) in enumerate(contacts):
        color = [RED,GREEN][i % 2]
        a,m,b = [u/sum(u)@vertices for u in (r,r+e,e)]
        ax.plot(*np.array([a,b]).T, "o-", color=color, ms=4)
        ax.scatter(*m, marker="D", s=32, color=color, label=f"Смесь {i+1}")
    if contacts:
        ax.legend(loc="upper left", frameon=False, fontsize=8)
    ax.set_aspect("equal")
    ax.set(xlim=(-.13,1.13), ylim=(-.04,1))
    ax.axis("off")


def branches(ax, ties, chords=True):
    """Raffinate and extract branches with optional tie lines."""
    data = np.array([ties(t) for t in np.linspace(*ties.grid[[0,-1]],401)])
    ax.plot(*data[:,:2].T, c=GREEN, label="Рафинат")
    ax.plot(*data[:,2:].T, c=BLUE, label="Экстракт")
    for t in ties.grid:
        x,z,y,big_z = ties(t)
        if chords:
            ax.plot([x,y], [z,big_z], lw=.9, c=".7", zorder=0)
        ax.scatter([x,y], [z,big_z], c=[GREEN,BLUE], s=10)
    ax.set(xlabel="X, Y", ylabel="z, Z")
    ax.grid(alpha=.2)
    ax.legend(frameon=False, fontsize=8)


def xy(ax, ties, stages=(), diagonal=False, start=None):
    """Solvent-free diagram, (X_i,Y_i) joined by operating steps."""
    a = np.array([ties(t) for t in np.linspace(*ties.grid[[0,-1]],401)])
    ax.plot(a[:,0], a[:,2], color=BLUE, label="Равновесие")
    knots = np.array([ties(t) for t in ties.grid])
    ax.scatter(knots[:,0], knots[:,2], s=14, color=BLUE)
    if diagonal:
        ax.plot([0,1],[0,1],"--",color=".6",lw=1)
    if len(stages):
        path = [(stages[0][2] if start is None else start, stages[0][2])]
        for x,_,y,_ in stages:
            path.extend([(path[-1][0],y),(x,y)])
        ax.plot(*zip(*path), c=RED, lw=1.2, label="Ступени")
    ax.set(xlabel="X в рафинате", ylabel="Y в экстракте")
    ax.grid(alpha=.2)
    ax.legend(frameon=False, fontsize=8)


def stage_diagram(ties, stages, title, *, total=False, start=None):
    fig, axs = plt.subplots(1,2,figsize=(9,3.8),layout="constrained")
    branches(axs[0],ties,False)
    for i,(x,z,y,big_z) in enumerate(stages):
        axs[0].plot([x,y],[z,big_z], c=RED, lw=1)
        if i:
            axs[0].plot([stages[i-1][0],y],[stages[i-1][1],big_z],":",c=".4")
    xy(axs[1],ties,stages,diagonal=total, start=start)
    fig.suptitle(title)
    return fig
