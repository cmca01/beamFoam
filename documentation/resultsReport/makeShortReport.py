#!/usr/bin/env python3
"""
Figures for the short results report (shortReport.tex): for each case only
the quantities that tell the story, and for each sweep the cost (Newton
iterations and execution time per time step) against the sweep value.

Uses the readers of makeFigures.py (same run folders, same cache). Writes
figures/short_*.pdf and generated/short_*.tex.

Usage: ~/venvs/opensees-env/bin/python makeShortReport.py [section ...]
"""

import math
import os
import re
import sys

import numpy as np

import makeFigures as mf
from makeFigures import (Run, TUT, FIG_DIR, GEN_DIR, MONO, PART, XYZ, line,
                         scale_axis, legend_below, figure_tex, tex, label_sort,
                         plt)


# =====================================================================
# Figures
# =====================================================================

def comp(d, key, j):
    """time and component j of d[key]; j may be 'auto' (largest range) or
    'norm'"""
    arr = d[key]
    t = d["force_t"] if key == "force" and "force_t" in d else d["t"]
    if j == "norm":
        return t, np.linalg.norm(arr, axis=1)
    return t, arr[:, j]


def auto_comp(runs, key):
    """the component of key with the largest range over the runs"""
    best, jbest = -1, 0
    for r in runs:
        d = r.load()
        if not d or key not in d:
            continue
        for j in range(3):
            rng = np.ptp(d[key][:, j]) if len(d[key]) else 0
            if rng > best:
                best, jbest = rng, j
    return jbest


def panels_figure(runs, panels, title, name, diff=None, height=2.0):
    """One column of panels; panels: (key, component, ylabel). With diff =
    (ref, other), each panel gets a right-hand twin: |other - ref| on a log
    axis."""
    have = [r for r in runs if r.load() is not None]
    ncol = 2 if diff else 1
    fig, axes = plt.subplots(len(panels), ncol,
                             figsize=(8.0, height*len(panels) + 1.0),
                             sharex=True, squeeze=False)
    for i, (key, j, ylabel) in enumerate(panels):
        ax = axes[i, 0]
        series = []
        for r in have:
            d = r.load()
            if key not in d:
                continue
            t, y = comp(d, key, j)
            line(ax, t, y, r)
            series.append((y, r.status == "finished"))
        scale_axis(ax, series)
        ax.set_ylabel(ylabel)
        if diff:
            ref, oth = diff
            a2 = axes[i, 1]
            dr, do = ref.load(), oth.load()
            if dr and do and key in dr and key in do:
                tr, yr = comp(dr, key, j)
                to, yo = comp(do, key, j)
                e = np.abs(yo - np.interp(to, tr, yr))
                # exact zeros (both runs wrote the same rounded value) would
                # draw as spikes to -infinity on the log axis: leave them out
                ok = e > 0
                a2.semilogy(to[ok], e[ok], ".", color="0.25", ms=1.2,
                            rasterized=True)
                if np.any(ok):
                    lo = max(1e-17, np.percentile(e[ok], 1))
                    a2.set_ylim(lo/3, e[ok].max()*3)
            a2.set_ylabel("|monolithic − partitioned|")
    for ax in axes[-1]:
        ax.set_xlabel("time [s]")
    fig.suptitle(title, fontsize=9)
    legend_below(fig, have)
    fig.tight_layout(rect=(0, 0.04 + 0.018*((len(have) + 1)//2), 1, 0.97))
    fig.savefig(os.path.join(FIG_DIR, name + ".pdf"))
    plt.close(fig)
    return name


def cost_bars(groups, title, name, xlabel=""):
    """groups: [(label, {coupling: Run})]. Bars: mean (and max) beam Newton
    iterations per step, execution time per step. Hatched bar: the run did
    not finish."""
    fig, axes = plt.subplots(1, 2, figsize=(8.0, 3.4))
    x = np.arange(len(groups))
    w = 0.38
    for k, coupling in enumerate(["partitioned", "monolithic"]):
        col = PART[0] if coupling == "partitioned" else MONO[0]
        for i, (_, runs) in enumerate(groups):
            r = runs.get(coupling)
            s = r.summary() if r else None
            if not s:
                continue
            xi = i + (k - 0.5)*w
            hatch = None if s["status"] == "finished" else "////"
            fc = col if hatch is None else "white"
            for ax, v in ((axes[0], s["newton_mean"]),
                          (axes[1], s["exec_step"]*1e3)):
                ax.bar(xi, v, w, color=fc, edgecolor=col, hatch=hatch, lw=0.8)
            axes[0].plot(xi, s["newton_max"], "_", color="k", ms=8, mew=1.2)
    for ax in axes:
        ax.set_xticks(x, [g[0] for g in groups], rotation=25, fontsize=6.5,
                      ha="right")
        if xlabel:
            ax.set_xlabel(xlabel)
        ax.set_yscale("log")
    axes[0].set_title("beam Newton iterations per time step\n"
                      "(bar: mean; black tick: maximum)")
    axes[1].set_title("execution time per time step [ms]")
    handles = [plt.Rectangle((0, 0), 1, 1, color=PART[0]),
               plt.Rectangle((0, 0), 1, 1, color=MONO[0]),
               plt.Rectangle((0, 0), 1, 1, fc="white", ec="0.3", hatch="////")]
    fig.legend(handles, ["partitioned", "monolithic", "did not finish"],
               loc="lower center", ncol=3, frameon=False, fontsize=7)
    fig.suptitle(title, fontsize=9)
    fig.tight_layout(rect=(0, 0.07, 1, 0.95))
    fig.savefig(os.path.join(FIG_DIR, name + ".pdf"))
    plt.close(fig)
    return name


def sweep_cost(groups, title, name, xlabel):
    """Newton iterations and execution time per step (top) and in total
    (bottom) against the sweep value. Filled markers: finished; open:
    crashed, and the totals cover only the time reached."""
    fig, axes = plt.subplots(2, 2, figsize=(8.0, 5.6), sharex=True)
    x = np.arange(len(groups))
    metrics = [("newton_mean", "beam Newton iterations per time step (mean)"),
               ("exec_step", "execution time per time step [ms]"),
               ("newton_total", "total beam Newton iterations"),
               ("exec", "total execution time [s]")]
    for ax, (key, lab) in zip(axes.ravel(), metrics):
        for k, coupling in enumerate(["partitioned", "monolithic"]):
            col = PART[0] if coupling == "partitioned" else MONO[0]
            xs, ys, done, mx = [], [], [], []
            for i, (_, runs) in enumerate(groups):
                r = runs.get(coupling)
                s = r.summary() if r else None
                if not s:
                    continue
                xs.append(i + (k - 0.5)*0.12)
                ys.append(s[key]*(1e3 if key == "exec_step" else 1))
                mx.append(s["newton_max"])
                done.append(s["status"] == "finished")
            xs, ys, done, mx = map(np.array, (xs, ys, done, mx))
            if not len(xs):
                continue
            ax.plot(xs, ys, color=col, lw=0.8, alpha=0.6)
            ax.plot(xs[done], ys[done], "o", color=col, ms=5,
                    label=f"{coupling}, finished")
            ax.plot(xs[~done], ys[~done], "o", mfc="white", mec=col, ms=5,
                    label=f"{coupling}, crashed")
            if key == "newton_mean":
                ax.plot(xs, mx, "_", color=col, ms=8, mew=1.2,
                        label=f"{coupling}, maximum")
        ax.set_yscale("log")
        ax.set_title(lab)
    for ax in axes[1]:
        ax.set_xticks(x, [g[0] for g in groups], rotation=30, fontsize=6.5)
        ax.set_xlabel(xlabel)
    axes[0, 0].legend(fontsize=6)
    fig.suptitle(title, fontsize=9)
    fig.tight_layout(rect=(0, 0, 1, 0.96))
    fig.savefig(os.path.join(FIG_DIR, name + ".pdf"))
    plt.close(fig)
    return name


def sweep_groups(root, sweep, code):
    sdir = os.path.join(TUT, root, sweep)
    groups = []
    for lab in label_sort([l for l in os.listdir(sdir)
                           if os.path.isdir(os.path.join(sdir, l))]):
        runs = {c: Run(os.path.join(root, sweep, lab, c), f"{lab}, {c}", c, code)
                for c in ("partitioned", "monolithic")
                if os.path.isdir(os.path.join(sdir, lab, c))}
        groups.append((lab, runs))
    return groups


def crashed_list(groups):
    out = []
    for lab, runs in groups:
        for c, r in runs.items():
            if r.status != "finished":
                out.append(f"{tex(lab)} {c} ({r.status} at {r.t_end:.3g}~s)")
    return "; ".join(out) if out else "none"


def write(name, parts):
    with open(os.path.join(GEN_DIR, name + ".tex"), "w") as f:
        f.write("\n".join(parts))
    print("wrote", name)


def pair(base, code="beamFoam", prefix="", style=0):
    return [Run(os.path.join(base, "partitioned"), prefix + "partitioned",
                "partitioned", code, style),
            Run(os.path.join(base, "monolithic"), prefix + "monolithic",
                "monolithic", code, style)]


SWEEP_CAPTION = ("Top: mean (circles) and maximum (ticks) beam Newton "
                 "iterations per time step, and execution time per time step "
                 "(total divided by the number of steps). Bottom: totals. "
                 "Open circles: the run crashed, so its totals cover only the "
                 "time it reached.")


# =====================================================================
# Sections
# =====================================================================

def section_rigidBodyEnd():
    root = "rigidBodyAndBeam/rigidBodyEnd"
    # case: (key, ylabel, component or 'auto')
    cases = [
        ("hangingMass", "disp", "displacement", 0),
        ("axialOscillation", "disp", "displacement", 0),
        ("pendulum", "disp", "displacement", "auto"),
        ("hangingBody", "rot", "rotation vector [rad]", "auto"),
        ("freeRotation", "omega", "angular velocity [rad/s]", "auto"),
        ("compoundPendulum", "rot", "rotation vector [rad]", "auto"),
    ]
    parts, groups = [], []
    for case, key, ylab, j in cases:
        runs = [Run(f"{root}/{case}", "partitioned", "partitioned", "beamFoam"),
                Run(f"{root}/monolithic/{case}", "monolithic", "monolithic",
                    "beamFoam", 1)]
        groups.append((case, {r.coupling: r for r in runs}))
        if j == "auto":
            j = auto_comp(runs, key)
        unit = " [m]" if key == "disp" else ""
        panels = [(key, j, f"{ylab.split(' [')[0]} {XYZ[j]}"
                   + (unit or " [" + ylab.split(" [")[1]))]
        if case in ("hangingMass", "hangingBody"):
            jf = auto_comp(runs, "force")
            panels.append(("force", jf, f"beam force on body {XYZ[jf]} [N]"))
        name = f"short_rbe_{case}"
        panels_figure(runs, panels, f"rigidBodyEnd {case}", name,
                      diff=(runs[0], runs[1]), height=1.9)
        parts.append(figure_tex([(name, f"rigidBodyEnd \\texttt{{{case}}}: "
                                  + ", ".join(p[2].replace("[", "(").replace("]", ")")
                                              for p in panels)
                                  + " of partitioned and monolithic (left; the "
                                  "lines lie on top of each other), and the "
                                  "absolute difference monolithic -- partitioned "
                                  "(right, log scale; points where the two are identical are left out).")]))
    parts.append(figure_tex([(cost_bars(groups, "rigidBodyEnd cases: cost",
                                        "short_rbe_cost"),
                              "rigidBodyEnd cases: cost of partitioned (coupling "
                              "iterated to $10^{-10}$) and monolithic.")]))
    write("short_rigidBodyEnd", parts)


def section_manipulator():
    root = "rigidFlexibleManipulator"
    bf = pair(f"{root}/beamFoam", prefix="beamFoam ")
    mv = [Run(f"{root}/moorFV/partitioned", "moorFV partitioned, 3 outer",
              "partitioned", "moorFV", 1),
          Run(f"{root}/moorFV/monolithic", "moorFV monolithic, 3 outer",
              "monolithic", "moorFV", 1),
          Run(f"{root}/moorFV/partitioned_residualControl",
              "moorFV partitioned, residualControl", "partitioned", "moorFV", 3),
          Run(f"{root}/moorFV/monolithic_residualControl",
              "moorFV monolithic, residualControl", "monolithic", "moorFV", 3)]
    runs = bf + mv
    have = [r for r in runs if r.load() and "W_right" in r.load()]
    fig, axes = plt.subplots(3, 1, figsize=(8.0, 7.0), sharex=True)
    for r in have:
        d = r.load()
        W = d["W_right"]
        line(axes[0], W[:, 0], W[:, 1], r)
        line(axes[1], W[:, 0], W[:, 2], r)
        line(axes[2], d["t"], d["omega"][:, 2], r)
    for ax in axes[:2]:
        ax.set_ylim(-2, 1.2)
    axes[2].set_ylim(9.5, 11.5)
    axes[0].set_ylabel("free end, horizontal [m]")
    axes[1].set_ylabel("free end, vertical [m]")
    axes[2].set_ylabel("crank angular velocity\n$\\omega_z$ [rad/s]")
    axes[2].set_xlabel("time [s]")
    fig.suptitle("Manipulator: free-end displacement and crank speed", fontsize=9)
    legend_below(fig, have)
    fig.tight_layout(rect=(0, 0.04 + 0.018*((len(have) + 1)//2), 1, 0.97))
    fig.savefig(os.path.join(FIG_DIR, "short_man_tip.pdf"))
    plt.close(fig)

    def g(lab, p, m):
        d = {}
        if p:
            d["partitioned"] = Run(f"{root}/{p}", lab, "partitioned",
                                   "beamFoam" if "beamFoam" in p else "moorFV")
        if m:
            d["monolithic"] = Run(f"{root}/{m}", lab, "monolithic",
                                  "beamFoam" if "beamFoam" in m else "moorFV")
        return (lab, d)
    groups = [g("beamFoam", "beamFoam/partitioned", "beamFoam/monolithic"),
              g("moorFV 1 outer", "moorFV/partitioned_nOuter1",
                "moorFV/monolithic_nOuter1"),
              g("moorFV 3 outer", "moorFV/partitioned", "moorFV/monolithic"),
              g("moorFV 20 outer", "moorFV/partitioned_nOuter20", None),
              g("moorFV residualControl", "moorFV/partitioned_residualControl",
                "moorFV/monolithic_residualControl")]
    parts = [figure_tex([
        ("short_man_tip", "Rigid-flexible manipulator: horizontal and vertical "
         "displacement of the link's free end (cf. Ibrahimbegovic \\& Mamouri "
         "2000, Fig.~11) and the crank's angular velocity, which starts at "
         "10~rad/s and should stay close to it. A partitioned run whose crank "
         "speeds up is gaining energy from the unconverged coupling."),
        (cost_bars(groups, "Manipulator: cost", "short_man_cost"),
         "Rigid-flexible manipulator: cost of every run. In moorFV the Newton "
         "iterations are summed over all PIMPLE outer correctors of the step.")])]
    write("short_manipulator", parts)


def section_whirl():
    root = "rigidBodyEndWhirl"
    runs = pair(f"{root}/animation")
    panels_figure(runs, [("omega", 0, "spin $\\omega_x$ [rad/s]"),
                         ("disp", 1, "body displacement y [m]")],
                  "Whirl base case", "short_whirl_base", diff=(runs[0], runs[1]))
    parts = [figure_tex([("short_whirl_base",
                          "Whirl base case: the body's spin about the rod axis "
                          "$\\omega_x$, rising towards $M/c$, and its sideways "
                          "displacement $y$ as the rod tip whirls (left); "
                          "absolute difference monolithic -- partitioned "
                          "(right).")])]
    for sweep, xl in (("moment", "applied moment label"),
                      ("stiffness", "EI relative to base")):
        groups = sweep_groups(root, sweep, "beamFoam")
        name = f"short_whirl_{sweep}"
        sweep_cost(groups, f"Whirl, {sweep} sweep: cost", name, xl)
        parts.append(f"\\subsubsection*{{Sweep: {sweep}}}\n")
        parts.append(figure_tex([(name, f"Whirl, {sweep} sweep. {SWEEP_CAPTION} "
                                  f"Runs that did not finish: "
                                  f"{crashed_list(groups)}.")]))
    write("short_whirl", parts)


def section_twist():
    root = "rigidBodyEndTwist"
    runs = pair(f"{root}/animation")
    panels_figure(runs, [("rot", 0, "twist: rotation vector x [rad]"),
                         ("omega", 0, "angular velocity $\\omega_x$ [rad/s]")],
                  "Twist base case (beamFoam)", "short_twist_base",
                  diff=(runs[0], runs[1]))
    final = runs[1].load()["rot"][-1, 0]
    parts = [figure_tex([("short_twist_base",
                          "Twist base case (beamFoam, \\texttt{animation} runs, "
                          "$M = 205.14$~N\\,m): rotation vector $x$ (the twist "
                          "about the rod axis), which settles on the static "
                          f"twist ({final:.3f}~rad), and the angular velocity "
                          "$\\omega_x$ (left); absolute difference monolithic -- "
                          "partitioned (right).")])]
    for sweep, xl in (("moment", "static twist M L/(G Ip) [rad]"),
                      ("stiffness", "G relative to base")):
        groups = sweep_groups(root, sweep, "beamFoam")
        name = f"short_twist_{sweep}"
        sweep_cost(groups, f"Twist, {sweep} sweep: cost", name, xl)
        parts.append(f"\\subsubsection*{{Sweep: {sweep}}}\n")
        parts.append(figure_tex([(name, f"Twist (beamFoam), {sweep} sweep. "
                                  f"{SWEEP_CAPTION} Runs that did not finish: "
                                  f"{crashed_list(groups)}.")]))

    # moorFV: twist against theory
    m = f"{root}/moorFV"
    mruns = [Run(f"{m}/partitioned", "partitioned, 3 outer", "partitioned",
                 "moorFV", 0),
             Run(f"{m}/monolithic", "monolithic, 3 outer", "monolithic",
                 "moorFV", 0),
             Run(f"{m}/partitioned_residualControl",
                 "partitioned, residualControl", "partitioned", "moorFV", 3),
             Run(f"{m}/monolithic_residualControl", "monolithic, residualControl",
                 "monolithic", "moorFV", 3)]
    omega0, omega = 7.86, 39.3
    try:
        sys.path.insert(0, os.path.join(TUT, root, "moorFV"))
        import compare
        omega0, omega = compare.theory()
    except Exception:
        pass
    amp = omega0/omega
    have = [r for r in mruns if r.load() and "rot" in r.load()]
    fig, axes = plt.subplots(2, 1, figsize=(8.0, 5.2), sharex=True)
    tt = np.linspace(0, 0.5, 2000)
    axes[0].plot(tt, amp*np.sin(omega*tt), color="0.2", lw=2.4, alpha=0.3)
    axes[1].plot(tt, omega0*np.cos(omega*tt), color="0.2", lw=2.4, alpha=0.3)
    for r in have:
        d = r.load()
        line(axes[0], d["t"], d["rot"][:, 0], r)
        line(axes[1], d["t"], d["omega"][:, 0], r)
    axes[0].set_ylabel("twist: Euler angle x [rad]")
    axes[1].set_ylabel("angular velocity $\\omega_x$ [rad/s]")
    axes[1].set_xlabel("time [s]")
    axes[0].set_ylim(-3*amp, 3*amp)
    axes[1].set_ylim(-3*omega0, 3*omega0)
    fig.suptitle("Twist in moorFV: against the free torsional oscillation (grey)",
                 fontsize=9)
    legend_below(fig, have)
    fig.tight_layout(rect=(0, 0.04 + 0.018*((len(have) + 1)//2), 1, 0.97))
    fig.savefig(os.path.join(FIG_DIR, "short_twm.pdf"))
    plt.close(fig)

    def g(lab, p, mo):
        d = {}
        if p:
            d["partitioned"] = Run(f"{m}/{p}", lab, "partitioned", "moorFV")
        if mo:
            d["monolithic"] = Run(f"{m}/{mo}", lab, "monolithic", "moorFV")
        return (lab, d)
    groups = [g("1 outer", "partitioned_nOuter1", "monolithic_nOuter1"),
              g("3 outer", "partitioned", "monolithic"),
              g("8 outer (0.25 s)", "partitioned_nOuter8", None),
              g("20 outer (0.25 s)", "partitioned_nOuter20", None),
              g("residualControl", "partitioned_residualControl",
                "monolithic_residualControl")]
    parts.append("\\subsection{moorFV}\n")
    parts.append(figure_tex([
        ("short_twm", "Twist in moorFV: twist about the rod axis ($x$ Euler "
         f"angle) and $\\omega_x$ against the theory $({omega0:.3g}/"
         f"{omega:.3g})\\sin\\omega t$ and ${omega0:.3g}\\cos\\omega t$ (grey)."),
        (cost_bars(groups, "Twist in moorFV: cost", "short_twm_cost"),
         "Twist in moorFV: cost per time step for each PIMPLE setting. Newton "
         "iterations are summed over the outer correctors of the step.")]))
    write("short_twist", parts)


def section_float():
    root = "floatRigidBody_sweeps"
    o, rs = f"{root}/outer", f"{root}/residual"
    runs = [Run(f"{o}/nOuter3/partitioned", "partitioned, 3 outer",
                "partitioned", "moorFV", 0),
            Run(f"{o}/nOuter3/monolithic", "monolithic, 3 outer",
                "monolithic", "moorFV", 0),
            Run(f"{rs}/nOuter100/partitioned", "partitioned, residualControl "
                "abs. tol.", "partitioned", "moorFV", 3),
            Run(f"{rs}/nOuter100/monolithic", "monolithic, residualControl "
                "abs. tol.", "monolithic", "moorFV", 3)]
    have = [r for r in runs if r.load() is not None]
    fig, axes = plt.subplots(3, 1, figsize=(8.0, 6.8), sharex=True)
    for r in have:
        d = r.load()
        line(axes[0], d["t"], d["disp"][:, 2], r)
        line(axes[1], d["t"], d["rot"][:, 1], r)
        if "axial" in d:
            line(axes[2], d["axial"][:, 0], d["axial"][:, 3], r)
    for ax, lab in zip(axes, ["heave z [m]", "pitch (Euler y) [rad]",
                              "line axial force\nat the box [N]"]):
        ax.set_ylabel(lab)
    axes[-1].set_xlabel("time [s]")
    fig.suptitle("floatRigidBody: heave, pitch and line force", fontsize=9)
    legend_below(fig, have)
    fig.tight_layout(rect=(0, 0.04 + 0.018*((len(have) + 1)//2), 1, 0.97))
    fig.savefig(os.path.join(FIG_DIR, "short_float_motion.pdf"))
    plt.close(fig)

    def g(lab, base):
        return (lab, {c: Run(f"{base}/{c}", lab, c, "moorFV")
                      for c in ("partitioned", "monolithic")})
    groups = [g("1 outer", f"{o}/nOuter1"), g("2 outer", f"{o}/nOuter2"),
              g("3 outer", f"{o}/nOuter3"),
              g("residualControl relTol 0.1", f"{rs}/relTol0.1"),
              g("residualControl abs. tol.", f"{rs}/nOuter100")]
    parts = [figure_tex([
        ("short_float_motion", "floatRigidBody: heave and pitch of the box and "
         "the axial force in the line at the box, with 3 fixed PIMPLE outer "
         "correctors and with residualControl (absolute tolerance, up to 100 "
         "correctors)."),
        (cost_bars(groups, "floatRigidBody: cost of the PIMPLE settings",
                   "short_float_cost"),
         "floatRigidBody: cost per time step for each PIMPLE setting (current "
         "build). Monolithic with one corrector crashes at 0.34~s.")])]
    for sweep, xl in (("stiffness", "line E relative to base"),
                      ("period", "wave period [s]")):
        groups = sweep_groups(root, sweep, "moorFV")
        name = f"short_float_{sweep}"
        sweep_cost(groups, f"floatRigidBody, {sweep} sweep: cost", name, xl)
        parts.append(f"\\subsubsection*{{Sweep: {sweep}}}\n")
        parts.append(figure_tex([(name, f"floatRigidBody, {sweep} sweep "
                                  f"(30 October build). {SWEEP_CAPTION} Runs that "
                                  f"did not finish: {crashed_list(groups)}.")]))
    write("short_float", parts)


SECTIONS = {
    "rigidBodyEnd": section_rigidBodyEnd,
    "manipulator": section_manipulator,
    "whirl": section_whirl,
    "twist": section_twist,
    "float": section_float,
}

if __name__ == "__main__":
    for key in sys.argv[1:] or SECTIONS:
        SECTIONS[key]()
