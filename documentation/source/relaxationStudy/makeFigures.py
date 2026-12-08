#!/usr/bin/env python3
"""
Figures for relaxationStudy.tex (documentation/relaxationStudy.pdf).

    oneCorrector.png    heave and heave velocity, first second, of
                        floatRigidBody monolithic with one PIMPLE outer
                        corrector: unrelaxed (crashes), fluidRelaxation 0.4,
                        and the unrelaxed 3-corrector run
    stabilityModel.png  the one-degree-of-freedom added-mass model: error
                        factor per corrector against the relaxation factor
    history_*.png, error_vs_*.png
                        the timestep sweep, from
                        tutorials/plot_floatRigidBody_timestep.py

Run with a Python that has numpy and matplotlib, from this folder:
    python makeFigures.py
Needs the finished runs:
    - RELAXTEST_DIR (default ../../../../../../relaxTest, i.e. run/relaxTest
      next to moorFV): the one-corrector runs r1 and r0.4 made when
      fluidRelaxation was added (moorFV 88f3636)
    - tutorials/floatRigidBody_sweeps/outer/nOuter3/monolithic
    - tutorials/floatRigidBody_sweeps/timestep (./runTimestep)
"""

import os
import re
import runpy

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402

HERE = os.path.dirname(os.path.abspath(__file__))
FIGURES = os.path.join(HERE, "figures")
TUTORIALS = os.path.normpath(os.path.join(HERE, "..", "..", "..", "tutorials"))
RELAXTEST = os.environ.get(
    "RELAXTEST_DIR",
    os.path.normpath(os.path.join(TUTORIALS, "..", "..", "..", "..", "relaxTest")),
)
OUTER = os.path.join(TUTORIALS, "floatRigidBody_sweeps", "outer")

COLOURS = {"r1": "#eb6834", "r0.4": "#2a78d6", "ref": "0.35"}

NUMBER = r"[-+]?(?:\d+\.?\d*|\.\d+)(?:[eE][-+]?\d+)?"
VECTOR = r"\((" + NUMBER + r") (" + NUMBER + r") (" + NUMBER + r")\)"
STATE = re.compile(
    r"^beamFoamCoupled: centre of rotation " + VECTOR + r", velocity " + VECTOR
)


def read_states(log):
    """(time, heave, heave velocity) per time step, from the last
    beamFoamCoupled line of each step (the last outer corrector)"""
    rows, t, last = [], None, None
    with open(log, errors="replace") as f:
        for line in f:
            if line.startswith("Time = "):
                if last is not None:
                    rows.append(last)
                t, last = float(line.split()[2]), None
            else:
                m = STATE.match(line)
                if m and t is not None:
                    v = [float(x) for x in m.groups()]
                    last = (t, v[2], v[5])
    if last is not None:
        rows.append(last)
    return np.array(rows)


def style(ax):
    ax.grid(True, color="0.9", linewidth=0.6)
    ax.set_axisbelow(True)
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)


def one_corrector():
    runs = [
        ("ref", os.path.join(OUTER, "nOuter3", "monolithic", "log.interFoam"),
         "3 correctors, unrelaxed", ":", 2.0),
        ("r1", os.path.join(RELAXTEST, "r1", "log.interFoam"),
         "1 corrector, unrelaxed (fluidRelaxation 1)", "-", 1.4),
        ("r0.4", os.path.join(RELAXTEST, "r0.4", "log.interFoam"),
         "1 corrector, fluidRelaxation 0.4", "--", 1.4),
    ]
    fig, axes = plt.subplots(2, 1, figsize=(8, 5.5), sharex=True)
    for key, log, label, ls, lw in runs:
        s = read_states(log)
        s = s[s[:, 0] <= 1.0]
        for ax, col in zip(axes, (1, 2)):
            ax.plot(s[:, 0], s[:, col], color=COLOURS[key], linestyle=ls,
                    linewidth=lw, label=label)
        if key == "r1":
            axes[1].annotate(f"crashes at t = {s[-1, 0]:.3f} s", (s[-1, 0], 0.3),
                             xytext=(10, -8), textcoords="offset points",
                             fontsize=8, va="top")
    axes[0].set_ylabel("Heave (m)")
    axes[1].set_ylabel("Heave velocity (m/s)")
    axes[1].set_xlabel("Time (s)")
    axes[0].set_ylim(-2.5e-3, 1.5e-3)
    axes[1].set_ylim(-0.3, 0.3)
    axes[0].legend(fontsize=8, frameon=False, loc="lower left")
    for ax in axes:
        style(ax)
    fig.tight_layout()
    fig.savefig(os.path.join(FIGURES, "oneCorrector.png"), dpi=150,
                bbox_inches="tight")
    plt.close(fig)


def stability_model():
    r = np.linspace(0, 1.2, 241)
    fig, ax = plt.subplots(figsize=(7, 3.8))
    for ratio, ls in [(0.5, ":"), (1.6, "-"), (3.0, "--")]:
        g = np.abs(1 - r*(1 + ratio))
        ax.plot(r, g, color="#2a78d6" if ratio == 1.6 else "0.45",
                linestyle=ls, linewidth=1.6,
                label=rf"$m_a/m_b = {ratio:g}$" + (" (box estimate)" if ratio == 1.6 else ""))
    ax.axhline(1, color="#eb6834", linewidth=1)
    ax.text(1.19, 1.05, "unstable above", color="#eb6834", fontsize=8, ha="right")
    for rv in (0.4, 1.0):
        g = abs(1 - rv*2.6)
        ax.plot(rv, g, "o", color="#2a78d6", markersize=6)
        ax.annotate(f"r = {rv:g}: |g| = {g:.2f}", (rv, g), xytext=(10, 16),
                    textcoords="offset points", fontsize=8)
    ax.set_xlabel("Relaxation factor r")
    ax.set_ylabel(r"$|g| = |1 - r\,(1 + m_a/m_b)|$")
    ax.set_ylim(0, 2.2)
    ax.legend(fontsize=8, frameon=False, loc="upper left")
    style(ax)
    fig.tight_layout()
    fig.savefig(os.path.join(FIGURES, "stabilityModel.png"), dpi=150,
                bbox_inches="tight")
    plt.close(fig)


if __name__ == "__main__":
    os.makedirs(FIGURES, exist_ok=True)
    stability_model()
    one_corrector()
    os.environ["FIGURE_DIR"] = FIGURES
    runpy.run_path(os.path.join(TUTORIALS, "plot_floatRigidBody_timestep.py"),
                   run_name="__main__")
