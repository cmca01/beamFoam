#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Plots for the floatRigidBody_sweeps timestep sweep: coupling relaxation
(partitioned accelerationRelaxation, monolithic fluidRelaxation, both 0.4)
with 1, 2 and 3 PIMPLE outer correctors at maxCo 0.5, 0.25 and 0.1, and
unrelaxed 3-corrector runs (_r1). Every run is compared with the reference
summarise.TIMESTEP_REFERENCE (n3_Co0.1_r1 monolithic).

    1. For each case in HISTORY_CASES: surge and heave against time for
       partitioned, monolithic and the reference, and each coupling's
       difference from the reference. Shows whether a difference is a phase
       drift, an amplitude error or a growing oscillation.
    2. Largest heave difference from the reference for t >= T_SETTLED (over
       the reference heave amplitude, as in summarise.py) against maxCo, one
       panel per corrector setting.
    3. The same difference against run time (ExecutionTime).

Run from Spyder or from the beamFoam/tutorials directory once the sweep has
finished (floatRigidBody_sweeps/runTimestep). Uses the readers in
floatRigidBody_sweeps/summarise.py. Needs numpy and matplotlib.
"""

import os
import re
import sys

import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
import numpy as np


# =============================================================
# INPUT FILES
# =============================================================

SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
SWEEP_DIR = os.path.join(SCRIPT_DIR, "floatRigidBody_sweeps")
TIMESTEP_DIR = os.path.join(SWEEP_DIR, "timestep")

sys.path.insert(0, SWEEP_DIR)
import summarise  # noqa: E402  (floatRigidBody_sweeps/summarise.py)

COUPLINGS = ["partitioned", "monolithic"]

# Initial centre of mass of the box (base/constant/dynamicMeshDict)
CENTRE_OF_MASS = (0.5, 0.0)


# =============================================================
# USER SETTINGS
# =============================================================

SAVE_FIGURES = True
FIGURE_DIR = os.environ.get(
    "FIGURE_DIR",
    os.path.join(SCRIPT_DIR, "comparison_plots", "floatRigidBody_timestep"),
)

# Cases whose histories are plotted against the reference
HISTORY_CASES = ["n2_Co0.1", "n3_Co0.1", "n1_Co0.1"]

# Same colours as plot_floatRigidBody_sweeps.py
COLOURS = {"monolithic": "#2a78d6", "partitioned": "#eb6834"}
STYLES = {"monolithic": "-", "partitioned": "--"}
REFERENCE_COLOUR = "0.35"

# Corrector settings (label prefix, title, marker)
SETTINGS = [
    ("n1_", "1 corrector, r = 0.4", "o"),
    ("n2_", "2 correctors, r = 0.4", "s"),
    ("n3_", "3 correctors, r = 0.4", "^"),
    ("n3_r1", "3 correctors, no relaxation", "D"),
]


# =============================================================
# READ DATA
# =============================================================

def setting_of(label):
    if label.endswith("_r1"):
        return "n3_r1"
    return label[:3]


def max_co(label):
    return float(re.search(r"Co(\d+\.?\d*)", label).group(1))


def load_case(case):
    s = summarise.summarise_case(case)
    motion = np.array(s["motion"]).reshape(-1, 4)
    s["time"] = motion[:, 0]
    s["surge_history"] = motion[:, 1] - CENTRE_OF_MASS[0]
    s["heave_history"] = motion[:, 2] - CENTRE_OF_MASS[1]
    s["finished"] = s["log"]["status"] == "finished"
    return s


def load_sweep():
    cases = {}
    for label in sorted(os.listdir(TIMESTEP_DIR), key=summarise.label_value):
        for coupling in COUPLINGS:
            case = os.path.join(TIMESTEP_DIR, label, coupling)
            if os.path.isdir(case):
                cases[(label, coupling)] = load_case(case)
    return cases


print("Reading the timestep sweep (gzipped logs, takes a minute)...")
cases = load_sweep()
ref = cases[summarise.TIMESTEP_REFERENCE]

for s in cases.values():
    s["error"] = summarise.heave_difference(s["motion"], ref["motion"])/ref["heave"]


def save(fig, name):
    if SAVE_FIGURES:
        os.makedirs(FIGURE_DIR, exist_ok=True)
        path = os.path.join(FIGURE_DIR, name)
        fig.savefig(path, dpi=150, bbox_inches="tight")
        print("Wrote", path)


def style_axis(ax):
    ax.grid(True, color="0.9", linewidth=0.6)
    ax.set_axisbelow(True)
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)


# =============================================================
# 1. HISTORIES AGAINST THE REFERENCE
# =============================================================

for label in HISTORY_CASES:
    if not all((label, c) in cases for c in COUPLINGS):
        continue
    fig, axes = plt.subplots(4, 1, figsize=(9, 9), sharex=True)
    for row, key, name in [(0, "surge", "Surge"), (1, "heave", "Heave")]:
        ax, dax = axes[row], axes[row + 2]
        ax.plot(ref["time"], ref[key + "_history"], color=REFERENCE_COLOUR,
                linestyle=":", linewidth=2, label="reference (n3_Co0.1_r1 monolithic)")
        for coupling in COUPLINGS:
            s = cases[(label, coupling)]
            ax.plot(s["time"], s[key + "_history"], color=COLOURS[coupling],
                    linestyle=STYLES[coupling], linewidth=1.2, label=coupling)
            # Difference on the reference's samples
            diff = np.interp(ref["time"], s["time"], s[key + "_history"]) \
                - ref[key + "_history"]
            dax.plot(ref["time"], diff, color=COLOURS[coupling],
                     linestyle=STYLES[coupling], linewidth=1.2, label=coupling)
        ax.set_ylabel(f"{name} (m)")
        dax.set_ylabel(f"{name} − ref (m)")
        dax.axhline(0, color="0.6", linewidth=0.6)
        for a in (ax, dax):
            style_axis(a)
            a.axvline(summarise.T_SETTLED, color="0.75", linewidth=0.8)
    axes[0].legend(loc="lower left", fontsize=8, frameon=False, ncol=3)
    axes[-1].set_xlabel("Time (s)")
    p, m = cases[(label, "partitioned")], cases[(label, "monolithic")]
    fig.suptitle(
        f"{label}: surge and heave against the reference\n"
        f"heave difference (t ≥ {summarise.T_SETTLED:g} s, / ref amplitude): "
        f"partitioned {p['error']:.1%}, monolithic {m['error']:.1%}",
        fontsize=10,
    )
    fig.tight_layout()
    save(fig, f"history_{label}.png")


# =============================================================
# 2. ERROR AGAINST maxCo
# =============================================================

fig, axes = plt.subplots(1, len(SETTINGS), figsize=(13, 3.6), sharey=True)
for ax, (key, title, marker) in zip(axes, SETTINGS):
    for coupling in COUPLINGS:
        points = sorted(
            (max_co(label), s["error"]) for (label, c), s in cases.items()
            if c == coupling and setting_of(label) == key and s["finished"]
            and s is not ref
        )
        if points:
            x, y = zip(*points)
            ax.plot(x, y, color=COLOURS[coupling], linestyle=STYLES[coupling],
                    marker=marker, markersize=6, linewidth=1.5, label=coupling)
    ax.set_xscale("log")
    ax.set_yscale("log")
    ax.set_xticks([0.1, 0.25, 0.5])
    ax.set_xticklabels(["0.1", "0.25", "0.5"])
    ax.minorticks_off()
    ax.set_title(title, fontsize=10)
    ax.set_xlabel("maxCo (maxDeltaT 0.4, 1, 2 ms)")
    style_axis(ax)
axes[0].set_ylabel("Heave difference from reference\n(/ reference heave amplitude)")
axes[0].yaxis.set_major_formatter(plt.FuncFormatter(lambda v, _: f"{v:.1%}"))
axes[0].legend(fontsize=8, frameon=False)
axes[-1].text(0.1, cases[("n3_Co0.1_r1", "partitioned")]["error"],
              "  monolithic Co 0.1\n  is the reference", fontsize=7, va="top",
              color="0.4")
fig.tight_layout()
save(fig, "error_vs_maxCo.png")


# =============================================================
# 3. ERROR AGAINST COST
# =============================================================

fig, ax = plt.subplots(figsize=(7, 4.5))
for key, title, marker in SETTINGS:
    for coupling in COUPLINGS:
        points = [
            (s["log"]["runtime"], s["error"], label)
            for (label, c), s in cases.items()
            if c == coupling and setting_of(label) == key and s["finished"]
            and s is not ref
        ]
        if points:
            x, y, _ = zip(*points)
            ax.scatter(x, y, marker=marker, s=45, color=COLOURS[coupling],
                       edgecolor="white", linewidth=0.8, zorder=3)
ax.set_xscale("log")
ax.set_yscale("log")
ax.yaxis.set_major_formatter(plt.FuncFormatter(lambda v, _: f"{v:.1%}"))
ax.set_xlabel("Run time, ExecutionTime (s)")
ax.set_ylabel("Heave difference from reference\n(/ reference heave amplitude)")
style_axis(ax)
handles = [
    Line2D([], [], color=COLOURS[c], marker="o", linestyle="", label=c)
    for c in COUPLINGS
] + [
    Line2D([], [], color="0.4", marker=m, linestyle="", label=t)
    for _, t, m in SETTINGS
]
ax.legend(handles=handles, fontsize=8, frameon=False, loc="lower left")
ax.set_title("Accuracy against cost (each corrector setting at maxCo 0.5, 0.25, 0.1)",
             fontsize=10)
fig.tight_layout()
save(fig, "error_vs_runtime.png")

if not SAVE_FIGURES:
    plt.show()
