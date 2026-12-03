#!/usr/bin/env python3
"""
Figures and tables for the results report (resultsReport.tex): every
monolithic-vs-partitioned test case, in the paper's order.

Reads the run folders under ../../tutorials (nothing is run) and writes
    figures/*.pdf          the figures
    generated/*.tex        one LaTeX fragment per report section (figures,
                           captions and tables), \\input by resultsReport.tex

Parsed logs are cached in cache/ (keyed on file size and time), so a re-run
only re-reads logs that changed.

Usage: ~/venvs/opensees-env/bin/python makeFigures.py   (numpy, matplotlib)
"""

import math
import os
import pickle
import re
import sys

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402

HERE = os.path.dirname(os.path.abspath(__file__))
TUT = os.path.normpath(os.path.join(HERE, "..", "..", "tutorials"))
FIG_DIR = os.path.join(HERE, "figures")
GEN_DIR = os.path.join(HERE, "generated")
CACHE_DIR = os.path.join(HERE, "cache")
for d in (FIG_DIR, GEN_DIR, CACHE_DIR):
    os.makedirs(d, exist_ok=True)

plt.rcParams.update({
    "font.size": 8, "axes.titlesize": 8, "axes.labelsize": 8,
    "legend.fontsize": 6.5, "xtick.labelsize": 7, "ytick.labelsize": 7,
    "lines.linewidth": 1.0, "axes.grid": True, "grid.alpha": 0.3,
    "savefig.dpi": 200,
})

MONO = ["#1f5fbf", "#5fa8e8", "#0b2e66", "#8fc1f0", "#2a9d8f"]
PART = ["#e0631a", "#f2a27e", "#9c3a08", "#d4a017", "#c2185b"]
DASHES = ["-", (0, (5, 2)), (0, (1, 1)), (0, (6, 2, 1, 2)), (0, (3, 1, 1, 1, 1, 1))]
XYZ = ["x", "y", "z"]
RASTER_N = 1500


# =====================================================================
# Readers
# =====================================================================

def read_columns(path, min_cols=2):
    """Numeric rows of a whitespace table, the last row for each time.
    Returns an (n, ncol) array sorted by time, or None."""
    if not os.path.isfile(path):
        return None
    rows = {}
    with open(path, errors="replace") as f:
        for line in f:
            if not line.strip() or line.lstrip()[0] in "#T":
                continue
            try:
                vals = [float(v) for v in line.split()]
            except ValueError:
                continue
            if len(vals) >= min_cols:
                rows[vals[0]] = vals
    if not rows:
        return None
    n = min(len(r) for r in rows.values())
    return np.array([rows[t][:n] for t in sorted(rows)])


def read_sixdof(path):
    """time, centreOfRotation, centreOfMass, Euler XYZ, velocity, omega"""
    if not os.path.isfile(path):
        return None
    rows = {}
    with open(path, errors="replace") as f:
        for line in f:
            if line.startswith("#"):
                continue
            vecs = re.findall(r"\(([^)]*)\)", line)
            if len(vecs) < 5:
                continue
            try:
                t = float(line.split()[0])
                rows[t] = [t] + [float(v) for vec in vecs[:5] for v in vec.split()]
            except ValueError:
                continue
    if not rows:
        return None
    return np.array([rows[t] for t in sorted(rows)])


def cached(path, parser):
    if not os.path.isfile(path):
        return None
    st = os.stat(path)
    key = re.sub(r"[^A-Za-z0-9]+", "_", os.path.relpath(path, TUT))
    cfile = os.path.join(CACHE_DIR, key + ".pkl")
    stamp = (st.st_size, int(st.st_mtime))
    if os.path.isfile(cfile):
        with open(cfile, "rb") as f:
            saved = pickle.load(f)
        if saved["stamp"] == stamp:
            return saved["data"]
    data = parser(path)
    with open(cfile, "wb") as f:
        pickle.dump({"stamp": stamp, "data": data}, f)
    return data


CONVERGED = re.compile(r"^\s*(\d+): (Converged|Failed)")
PASSES = re.compile(r"beam solves (\d+)\s*$")


def parse_log(path):
    """Per time step: time, cumulative ExecutionTime, beam Newton iterations,
    PIMPLE outer correctors, partitioned coupling passes; run status."""
    interfoam = path.endswith("log.interFoam")
    offset = 1 if interfoam else 0  # interFoam numbers Newton rows from 0
    t, ex, newton, outer, passes = [], [], [], [], []
    status = "running"
    with open(path, errors="replace") as f:
        for line in f:
            if line.startswith("Time = "):
                try:
                    t.append(float(line.split()[2]))
                except (IndexError, ValueError):
                    continue
                ex.append(math.nan)
                newton.append(0)
                outer.append(0)
                passes.append(0)
            elif not t:
                continue
            elif line.startswith("ExecutionTime"):
                ex[-1] = float(line.split()[2])
            elif line.startswith("PIMPLE: iteration"):
                outer[-1] += 1
            elif line.startswith("End"):
                status = "finished"
            elif "FOAM FATAL" in line or line.startswith("#0 ") or "sigFpe" in line:
                status = "crashed"
            else:
                m = CONVERGED.match(line)
                if m:
                    newton[-1] += int(m.group(1)) + offset
                    continue
                m = PASSES.search(line)
                if m:
                    passes[-1] = int(m.group(1))
    if status == "running" and not is_running(path):
        status = "stopped"
    return {"t": np.array(t), "exec": np.array(ex), "newton": np.array(newton),
            "outer": np.array(outer), "passes": np.array(passes), "status": status}


def is_running(log):
    """A run counts as running if its log changed in the last 10 minutes."""
    import time
    return time.time() - os.stat(log).st_mtime < 600


# =====================================================================
# A run
# =====================================================================

class Run:
    def __init__(self, path, label, coupling, code, style=0, note=""):
        self.path = os.path.join(TUT, path)
        self.rel = path
        self.label = label
        self.coupling = coupling
        self.code = code
        self.style = style
        self.note = note
        self.d = None

    @property
    def colour(self):
        return (MONO if self.coupling == "monolithic" else PART)[self.style % 5]

    @property
    def dash(self):
        return DASHES[self.style % 5]

    def load(self):
        if self.d is not None:
            return self.d
        d = {}
        pp = os.path.join(self.path, "postProcessing")
        log = os.path.join(self.path, "log.beamFoam" if self.code == "beamFoam"
                           else "log.interFoam")
        d["log"] = cached(log, parse_log)
        if d["log"] is None:
            self.d = None
            return None

        if self.code == "beamFoam":
            r = read_columns(os.path.join(pp, "rigidBodyEnd", "0", "rigidBodyEnd.dat"))
            if r is not None and len(r):
                d["t"] = r[:, 0]
                d["disp"], d["vel"], d["acc"] = r[:, 1:4], r[:, 4:7], r[:, 7:10]
                d["force"] = r[:, 10:13]
                # Rotation vector log(Q) jumps by 2 pi when the angle passes
                # pi: unwrap it component by component
                d["rot"], d["omega"] = np.unwrap(r[:, 17:20], axis=0), r[:, 20:23]
                d["torque"] = r[:, 23:26]
                d["moment"] = r[:, 26:29]
                d["attach"] = r[:, 14:17]
        else:
            s = read_sixdof(os.path.join(pp, "sixDoF_History", "0",
                                         "sixDoFRigidBodyStateFvBeam.dat"))
            if s is not None and len(s) > 2:
                d["t"] = s[:, 0]
                d["disp"] = s[:, 4:7] - s[0, 4:7]
                d["rot"] = np.unwrap(s[:, 7:10], axis=0)
                d["vel"] = s[:, 10:13]
                d["omega"] = s[:, 13:16]
                d["acc"] = np.gradient(d["vel"], d["t"], axis=0)
            for name in ("forcebeam", "forcebeamone"):
                f = read_columns(os.path.join(pp, "0", name + ".dat"))
                if f is not None:
                    d["force_t"], d["force"] = f[:, 0], f[:, 1:4]
            for name in ("axialForcebeam", "axialForcebeamone"):
                f = read_columns(os.path.join(pp, "0", name + ".dat"))
                if f is not None:
                    d["axial"] = f
        for side in ("left", "right"):
            f = read_columns(os.path.join(pp, "0", f"beamForcesMoments_{side}.dat"))
            if f is not None:
                d["QM_" + side] = f
            f = read_columns(os.path.join(pp, "0", f"beamDisplacements_{side}.dat"))
            if f is not None:
                d["W_" + side] = f
        it = read_columns(os.path.join(pp, "0", "beamSolverIterations.dat"))
        d["iters"] = it
        self.d = d
        return d

    @property
    def status(self):
        d = self.load()
        return d["log"]["status"] if d else "not run"

    @property
    def t_end(self):
        d = self.load()
        return d["log"]["t"][-1] if d and len(d["log"]["t"]) else math.nan

    def legend(self):
        s = self.label
        st = self.status
        if st == "crashed":
            s += f" (crashed at {self.t_end:.3g} s)"
        elif st in ("running", "stopped"):
            s += f" ({st} at {self.t_end:.3g} s)"
        return s

    # ---- efficiency series, per time step
    def eff(self):
        d = self.load()
        lg = d["log"]
        e = {"t": lg["t"], "exec_cum": lg["exec"]}
        ex = lg["exec"]
        step = np.diff(np.concatenate([[0.0], ex]))
        e["exec_step"] = step
        if d.get("iters") is not None and len(d["iters"]):
            it = d["iters"]
            e["it_t"] = it[:, 0]
            e["newton"] = it[:, 3]
            e["outer"] = it[:, 1]
            e["passes"] = it[:, 2]
        else:
            e["it_t"] = lg["t"]
            e["newton"] = lg["newton"].astype(float)
            e["outer"] = (lg["outer"] if self.code != "beamFoam"
                          else np.ones_like(lg["t"])).astype(float)
            e["passes"] = (np.maximum(lg["passes"], 1)
                           if self.coupling == "partitioned" else
                           np.ones_like(lg["t"])).astype(float)
        e["newton_cum"] = np.cumsum(e["newton"])
        e["dt"] = np.diff(np.concatenate([[0.0], lg["t"]]))
        return e

    def summary(self):
        d = self.load()
        if d is None:
            return None
        e = self.eff()
        n = len(e["t"])
        ex = e["exec_cum"]
        total_ex = ex[np.isfinite(ex)][-1] if np.any(np.isfinite(ex)) else math.nan
        return {
            "status": self.status, "t": self.t_end, "steps": n,
            "newton_total": e["newton"].sum(),
            "newton_mean": e["newton"].mean() if len(e["newton"]) else math.nan,
            "newton_max": e["newton"].max() if len(e["newton"]) else math.nan,
            "outer_mean": e["outer"].mean() if len(e["outer"]) else math.nan,
            "passes_mean": e["passes"].mean() if len(e["passes"]) else math.nan,
            "exec": total_ex,
            "exec_step": total_ex/n if n else math.nan,
        }


# =====================================================================
# Plot helpers
# =====================================================================

def line(ax, x, y, run, **kw):
    x = np.asarray(x)
    y = np.asarray(y)
    if len(x) == 0:
        return
    ax.plot(x, y, color=run.colour, linestyle=run.dash,
            rasterized=len(x) > RASTER_N, **kw)


def scale_axis(ax, series):
    """series: [(y, finished)]. If runs that did not finish reach far beyond
    the range of those that did, limit the axis to the finished runs and say
    so; if everything is zero, say that instead of drawing a flat line."""
    ys = [np.asarray(y, float) for y, _ in series if len(y)]
    if not ys:
        return
    if max(np.nanmax(np.abs(y)) if np.any(np.isfinite(y)) else 0 for y in ys) < 1e-12:
        ax.cla()
        ax.text(0.5, 0.5, "identically zero", transform=ax.transAxes,
                ha="center", va="center", color="0.5", fontsize=7)
        ax.set_yticks([])
        return "zero"
    good = [np.asarray(y, float) for y, ok in series if ok and len(y)]
    if not good or len(good) == len(ys):
        return
    lo = min(np.nanmin(y) for y in good)
    hi = max(np.nanmax(y) for y in good)
    alo = min(np.nanmin(y) for y in ys)
    ahi = max(np.nanmax(y) for y in ys)
    span = max(hi - lo, 1e-12*max(abs(hi), abs(lo), 1e-30))
    if alo < lo - span or ahi > hi + span:
        pad = 0.15*span
        ax.set_ylim(lo - pad, hi + pad)
        ax.text(0.99, 0.02, "runs that did not finish go off scale",
                transform=ax.transAxes, ha="right", va="bottom", fontsize=5.5,
                color="0.4")


def save(fig, name):
    fig.tight_layout(rect=(0, 0, 1, 0.97))
    path = os.path.join(FIG_DIR, name + ".pdf")
    fig.savefig(path)
    plt.close(fig)
    return name


def legend_below(fig, runs, ncol=2):
    handles = [plt.Line2D([], [], color=r.colour, linestyle=r.dash, lw=1.4)
               for r in runs]
    fig.legend(handles, [r.legend() for r in runs], loc="lower center",
               ncol=ncol, frameon=False, fontsize=7)


def grid_figure(runs, rows, title, name):
    """rows: (ylabel, key, cols, tkey). With tkey, the series is d[key][:, j]
    against d[tkey]; without, the file's own columns: time in column 0,
    components in cols. ylabel is a string (titles get x, y, z) or a list of
    panel titles."""
    have = [r for r in runs if r.load() is not None]

    def nonzero(row):
        ylabel, key, cols, tk = row
        for r in have:
            d = r.load()
            if key in d:
                arr = d[key][:, cols] if tk is None else d[key]
                if np.nanmax(np.abs(arr)) > 1e-12:
                    return True
        return False

    rows = [row for row in rows if nonzero(row)]
    if not rows:
        return None
    nrow = len(rows)
    fig, axes = plt.subplots(nrow, 3, figsize=(8.0, 1.85*nrow + 0.9),
                             sharex=True, squeeze=False)
    for i, (ylabel, key, cols, tk) in enumerate(rows):
        ncomp = len(cols) if cols is not None else 3
        for j in range(3):
            ax = axes[i, j]
            if j >= ncomp:
                ax.set_visible(False)
                continue
            series = []
            for r in have:
                d = r.load()
                if key not in d:
                    continue
                arr = d[key]
                if tk is None:
                    x, y = arr[:, 0], arr[:, cols[j]]
                else:
                    x = d[tk] if tk in d else d["t"]
                    y = arr[:, j]
                line(ax, x, y, r)
                series.append((y, r.status == "finished"))
            scale_axis(ax, series)
            if isinstance(ylabel, (list, tuple)):
                ax.set_title(ylabel[j])
            else:
                ax.set_title(f"{ylabel}, {XYZ[j]}")
    for j in range(3):
        axes[-1, j].set_xlabel("time [s]")
        axes[-1, j].xaxis.set_tick_params(labelbottom=True)
    fig.suptitle(title, fontsize=9)
    legend_below(fig, have)
    fig.tight_layout(rect=(0, 0.04 + 0.018*((len(have) + 1)//2), 1, 0.97))
    fig.savefig(os.path.join(FIG_DIR, name + ".pdf"))
    plt.close(fig)
    return name


def running_mean(y, n):
    if n <= 1 or len(y) < n:
        return y
    c = np.cumsum(np.insert(np.nan_to_num(y), 0, 0.0))
    out = (c[n:] - c[:-n])/n
    return np.concatenate([np.full(n - 1, np.nan), out])


def efficiency_figure(runs, title, name):
    have = [r for r in runs if r.load() is not None]
    if not have:
        return None
    fig, axes = plt.subplots(3, 2, figsize=(8.0, 7.6))
    ax = axes.ravel()
    variable_dt = False
    for r in have:
        e = r.eff()
        n = len(e["t"])
        w = max(5, n//40)
        ax[0].step(e["it_t"], e["newton"], where="post", color=r.colour,
                   linestyle=r.dash, rasterized=n > RASTER_N, lw=0.8)
        line(ax[1], e["it_t"], e["newton_cum"], r)
        line(ax[2], e["t"][1:], running_mean(e["exec_step"][1:], w)*1e3, r)
        line(ax[3], e["t"], e["exec_cum"], r)
        if r.code == "moorFV":
            ax[4].step(e["it_t"], e["outer"], where="post", color=r.colour,
                       linestyle=r.dash, rasterized=n > RASTER_N, lw=0.8)
        else:
            ax[4].step(e["it_t"], e["passes"], where="post", color=r.colour,
                       linestyle=r.dash, rasterized=n > RASTER_N, lw=0.8)
        if n > 2 and np.ptp(e["dt"][1:]) > 1e-12*max(e["dt"][1:].max(), 1e-30):
            variable_dt = True
        line(ax[5], e["t"], e["dt"]*1e3, r)
    ax[0].set_title("Beam Newton iterations per time step")
    ax[1].set_title("Cumulative beam Newton iterations")
    ax[2].set_title("Execution time per time step [ms] (running mean)")
    ax[2].set_ylim(bottom=0)
    ax[3].set_title("Cumulative execution time [s]")
    ax[4].set_title("PIMPLE outer correctors (moorFV) / coupling passes "
                    "(beamFoam) per step")
    ax[5].set_title("Time step size [ms]" + ("" if variable_dt else " (fixed)"))
    ax[5].ticklabel_format(axis="y", useOffset=False)
    ax[5].set_ylim(bottom=0)
    for a in ax[4:]:
        a.set_xlabel("time [s]")
    fig.suptitle(title, fontsize=9)
    legend_below(fig, have)
    fig.tight_layout(rect=(0, 0.04 + 0.018*((len(have) + 1)//2), 1, 0.97))
    fig.savefig(os.path.join(FIG_DIR, name + ".pdf"))
    plt.close(fig)
    return name


def difference_figure(runs, ref, title, name):
    """|run - ref| of displacement, velocity, rotation and beam force"""
    have = [r for r in runs if r.load() is not None and r is not ref]
    dref = ref.load()
    if not have or dref is None or "t" not in dref:
        return None
    keys = [("disp", "|displacement - ref| [m]", "t"),
            ("vel", "|velocity - ref| [m/s]", "t"),
            ("rot", "|rotation - ref| [rad]", "t"),
            ("omega", "|angular velocity - ref| [rad/s]", "t"),
            ("force", "|beam force on body - ref| [N]",
             "force_t" if "force_t" in dref else "t")]
    keys = [k for k in keys if k[0] in dref]
    fig, axes = plt.subplots(len(keys), 1, figsize=(8.0, 1.6*len(keys) + 1.0),
                             sharex=True, squeeze=False)
    for ax, (key, lab, tk) in zip(axes[:, 0], keys):
        tr = dref[tk]
        for r in have:
            d = r.load()
            if key not in d:
                continue
            tkr = "force_t" if (key == "force" and "force_t" in d) else "t"
            t = d[tkr]
            mask = (t >= tr[0]) & (t <= tr[-1])
            if mask.sum() < 2:
                continue
            refi = np.column_stack([np.interp(t[mask], tr, dref[key][:, k])
                                    for k in range(3)])
            err = np.linalg.norm(d[key][mask] - refi, axis=1)
            line(ax, t[mask], err + 1e-16, r)
        ax.set_yscale("log")
        ax.set_ylabel(lab, fontsize=7)
    axes[-1, 0].set_xlabel("time [s]")
    fig.suptitle(title + f"\nreference: {ref.label}", fontsize=9)
    legend_below(fig, have)
    fig.tight_layout(rect=(0, 0.04 + 0.018*((len(have) + 1)//2), 1, 0.96))
    fig.savefig(os.path.join(FIG_DIR, name + ".pdf"))
    plt.close(fig)
    return name


def state_figures(runs, title, name, ref=None):
    """All state figures for a group of runs; returns [(name, caption)]"""
    out = []
    moor = any(r.code == "moorFV" for r in runs)
    acc_note = (" moorFV accelerations are finite differences of the written "
                "velocity." if moor else "")
    f = grid_figure(runs, [
        ("displacement [m]", "disp", None, "t"),
        ("velocity [m/s]", "vel", None, "t"),
        ("acceleration [m/s²]", "acc", None, "t")],
        title + ": body translation", name + "_kin")
    if f:
        out.append((f, f"{title}: displacement, velocity and acceleration of the "
                    f"body's centre of mass, global x, y, z.{acc_note}"))
    rot_label = ("rotation (Euler XYZ) [rad]" if moor else
                 "rotation vector [rad]")
    f = grid_figure(runs, [
        (rot_label, "rot", None, "t"),
        ("angular velocity [rad/s]", "omega", None, "t")],
        title + ": body rotation", name + "_rot")
    if f:
        out.append((f, f"{title}: body rotation and angular velocity. "
                    + ("moorFV writes the orientation as XYZ Euler angles "
                       "(unwrapped); beamFoam as a rotation vector log(Q), "
                       "unwrapped component by component."
                       if moor else "Rotation vector log(Q), unwrapped "
                       "component by component.")))
    rows = [("beam force on body [N]", "force", None,
             "force_t" if moor else "t")]
    if not moor:
        rows.append(("torque on body about CoM [N m]", "torque", None, "t"))
    f = grid_figure(runs, rows, title + ": loads on the body", name + "_load")
    if f:
        out.append((f, f"{title}: force from the beam on the body"
                    + ("" if moor else
                       " and the torque about the centre of mass "
                       "(arm × beam force + beam end moment)") + "."))
    for side in ("left", "right"):
        key = "QM_" + side
        f = grid_figure(runs, [
            ("end force Q [N]", key, [1, 2, 3], None),
            ("end moment M [N m]", key, [4, 5, 6], None)],
            title + f": beam end force and moment, patch {side}",
            name + "_QM" + side)
        if f:
            out.append((f, f"{title}: end force Q and moment M of the beam at "
                        f"patch {side} (beamForcesMoments\\_{side}), global "
                        "components."))
    if any(r.load() and "axial" in r.load() for r in runs):
        f = grid_figure(runs, [
            (["anchor axial force [N]", "anchor shear force [N]"], "axial",
             [1, 2], None),
            (["attachment axial force [N]", "attachment shear force [N]"],
             "axial", [3, 4], None)],
            title + ": line end forces", name + "_axial")
        if f:
            out.append((f, f"{title}: axial force (along the line, positive in "
                        "tension) and shear-force magnitude at the anchor and at "
                        "the body attachment."))
    if ref is not None:
        f = difference_figure(runs, ref, title + ": differences", name + "_diff")
        if f:
            out.append((f, f"{title}: magnitude of the difference from "
                        f"{ref.label}, interpolated to each run's times "
                        "(log scale)."))
    f = efficiency_figure(runs, title + ": cost", name + "_eff")
    if f:
        out.append((f, f"{title}: cost per time step and in total. Newton "
                    "iterations are summed over every beam solve in the step "
                    "(all coupling passes or PIMPLE correctors). Execution time "
                    "per step is a running mean over 1/40 of the run (at least "
                    "5 steps), without the first step."))
    return out


# =====================================================================
# Sweep summaries
# =====================================================================

def sweep_figures(groups, title, name, xlabel):
    """groups: list of (label, {coupling: Run}) in sweep order"""
    out = []
    labels = [g[0] for g in groups]
    x = np.arange(len(groups))
    metrics = [
        ("newton_total", "total beam Newton iterations", True),
        ("newton_mean", "mean Newton iterations per step", False),
        ("newton_max", "max Newton iterations per step", False),
        ("exec", "execution time [s]", True),
        ("exec_step", "execution time per step [s]", True),
        ("t", "time reached [s]", False),
    ]
    fig, axes = plt.subplots(3, 2, figsize=(8.0, 7.8))
    for ax, (key, lab, logy) in zip(axes.ravel(), metrics):
        for k, coupling in enumerate(["partitioned", "monolithic"]):
            col = PART[0] if coupling == "partitioned" else MONO[0]
            xs, ys, done = [], [], []
            for i, (_, runs) in enumerate(groups):
                r = runs.get(coupling)
                s = r.summary() if r else None
                if not s:
                    continue
                xs.append(i + (k - 0.5)*0.12)
                ys.append(s[key])
                done.append(s["status"] == "finished")
            xs, ys, done = map(np.array, (xs, ys, done))
            if len(xs):
                ax.plot(xs, ys, color=col, lw=0.8, alpha=0.6)
                ax.plot(xs[done], ys[done], "o", color=col, ms=5,
                        label=f"{coupling} (finished)")
                ax.plot(xs[~done], ys[~done], "o", mfc="white", mec=col, ms=5,
                        label=f"{coupling} (crashed / not finished)")
        if logy:
            ax.set_yscale("log")
        ax.set_title(lab)
        ax.set_xticks(x, labels, rotation=30, fontsize=6.5)
        ax.set_xlabel(xlabel)
    axes[0, 0].legend(fontsize=6)
    fig.suptitle(title + ": cost across the sweep", fontsize=9)
    out.append((save(fig, name + "_sweepcost"),
                f"{title}: cost across the sweep. Filled markers: run finished; "
                "open markers: crashed or stopped early, so totals cover only the "
                "time reached (bottom right)."))

    # histories for all labels
    fig, axes = plt.subplots(2, 2, figsize=(8.0, 6.2), sharex=True)
    cmap = plt.get_cmap("viridis")
    for i, (lab, runs) in enumerate(groups):
        c = cmap(i/max(1, len(groups) - 1))
        for j, coupling in enumerate(["partitioned", "monolithic"]):
            r = runs.get(coupling)
            if not r or r.load() is None:
                continue
            e = r.eff()
            n = len(e["t"])
            axes[0, j].plot(e["t"], e["exec_cum"], color=c, lw=0.9,
                            rasterized=n > RASTER_N, label=lab)
            axes[1, j].plot(e["it_t"], e["newton_cum"], color=c, lw=0.9,
                            rasterized=n > RASTER_N, label=lab)
            axes[0, j].set_title(f"{coupling}: cumulative execution time [s]")
            axes[1, j].set_title(f"{coupling}: cumulative Newton iterations")
    for ax in axes[1]:
        ax.set_xlabel("time [s]")
    axes[0, 1].legend(fontsize=6, ncol=2)
    fig.suptitle(title + ": cumulative cost of every case", fontsize=9)
    out.append((save(fig, name + "_sweephist"),
                f"{title}: cumulative execution time and Newton iterations "
                "against simulated time, one line per case (colour). A line "
                "that stops early is a run that crashed or was stopped."))
    return out


def summary_table(runs, caption):
    rows = []
    for r in runs:
        s = r.summary()
        if s is None:
            rows.append(f"{tex(r.label)} & not run & & & & & & & \\\\")
            continue
        rows.append(
            f"{tex(r.label)} & {s['status']} & {s['t']:.4g} & {s['steps']} & "
            f"{s['outer_mean']:.2f} & {s['newton_mean']:.2f} & "
            f"{s['newton_max']:.0f} & {s['newton_total']:.0f} & "
            f"{s['exec']:.1f} \\\\")
    return (
        "\\begin{table}[H]\\centering\\scriptsize\n"
        f"\\caption{{{caption}}}\n"
        "\\begin{tabular}{p{5.2cm}lrrrrrrr}\\toprule\n"
        "Run & status & $t$ [s] & steps & outer/step & Newton/step & "
        "max & Newton total & exec [s] \\\\\\midrule\n"
        + "\n".join(rows) +
        "\n\\bottomrule\\end{tabular}\\end{table}\n")


def tex(s):
    return (s.replace("\\", "/").replace("_", "\\_").replace("%", "\\%")
            .replace("&", "\\&").replace("#", "\\#"))


def figure_tex(items):
    out = []
    for name, caption in items:
        out.append(
            "\\begin{figure}[H]\\centering\n"
            f"\\includegraphics[width=\\textwidth,height=0.86\\textheight,"
            f"keepaspectratio]{{figures/{name}.pdf}}\n"
            f"\\caption{{{caption}}}\n\\end{{figure}}\n")
    return "\n".join(out)


def write_section(name, parts):
    with open(os.path.join(GEN_DIR, name + ".tex"), "w") as f:
        f.write("\n".join(parts))
    print("wrote", name)


# =====================================================================
# The cases, in the paper's order
# =====================================================================

def pair(base, code="beamFoam", label_prefix="", styles=(0, 0)):
    return [Run(os.path.join(base, "partitioned"), label_prefix + "partitioned",
                "partitioned", code, styles[0]),
            Run(os.path.join(base, "monolithic"), label_prefix + "monolithic",
                "monolithic", code, styles[1])]


def section_rigidBodyEnd():
    parts = []
    root = "rigidBodyAndBeam/rigidBodyEnd"
    cases = ["hangingMass", "axialOscillation", "pendulum", "hangingBody",
             "freeRotation", "compoundPendulum"]
    allruns = []
    for case in cases:
        runs = [Run(f"{root}/{case}", f"{case}, partitioned", "partitioned",
                    "beamFoam"),
                Run(f"{root}/monolithic/{case}", f"{case}, monolithic",
                    "monolithic", "beamFoam")]
        allruns += runs
        parts.append(f"\\subsection{{{case}}}\n\\input{{text/rbe_{case}}}\n")
        parts.append(figure_tex(state_figures(runs, f"rigidBodyEnd {case}",
                                              f"rbe_{case}", ref=runs[0])))
        parts.append("\\clearpage\n")
    parts.insert(0, summary_table(allruns, "rigidBodyEnd cases: run summary "
                                  "(beamFoam only, partitioned = converged "
                                  "coupling iterations)."))
    write_section("rigidBodyEnd", parts)


def section_manipulator():
    parts = []
    root = "rigidFlexibleManipulator"
    bf = [Run(f"{root}/beamFoam/partitioned", "beamFoam partitioned",
              "partitioned", "beamFoam", 0),
          Run(f"{root}/beamFoam/monolithic", "beamFoam monolithic",
              "monolithic", "beamFoam", 0)]
    mv = [Run(f"{root}/moorFV/partitioned", "moorFV partitioned, 3 outer",
              "partitioned", "moorFV", 1),
          Run(f"{root}/moorFV/partitioned_nOuter20", "moorFV partitioned, 20 outer",
              "partitioned", "moorFV", 2),
          Run(f"{root}/moorFV/monolithic", "moorFV monolithic, 3 outer",
              "monolithic", "moorFV", 1)]
    rc = [Run(f"{root}/moorFV/partitioned_residualControl",
              "moorFV partitioned, residualControl", "partitioned", "moorFV", 3),
          Run(f"{root}/moorFV/monolithic_residualControl",
              "moorFV monolithic, residualControl", "monolithic", "moorFV", 3)]
    one = [Run(f"{root}/moorFV/partitioned_nOuter1", "moorFV partitioned, 1 outer",
               "partitioned", "moorFV", 4),
           Run(f"{root}/moorFV/monolithic_nOuter1", "moorFV monolithic, 1 outer",
               "monolithic", "moorFV", 4)]
    parts.append(summary_table(bf + mv + rc + one,
                               "Rigid-flexible manipulator: run summary."))
    parts.append(manipulator_tip(bf + mv + rc + one))
    groups = [
        ("beamFoam: partitioned and monolithic", bf, "man_bf", bf[1]),
        ("moorFV, fixed outer correctors (beamFoam monolithic as reference)",
         [bf[1]] + mv, "man_mv", bf[1]),
        ("moorFV, residualControl", [bf[1]] + rc, "man_rc", bf[1]),
        ("moorFV, one outer corrector", [bf[1]] + one, "man_one", bf[1]),
    ]
    for title, runs, name, ref in groups:
        parts.append(f"\\subsection{{{title}}}\n")
        parts.append(figure_tex(state_figures(runs, "Manipulator, " + title.split(" (")[0],
                                              name, ref=ref)))
        parts.append("\\clearpage\n")
    allr = bf + mv + rc + one
    parts.append("\\subsection{All runs: cost}\n")
    parts.append(figure_tex([(efficiency_figure(allr, "Manipulator: cost of all runs",
                                                "man_alleff"),
                              "Rigid-flexible manipulator: cost of every run.")]))
    write_section("manipulator", parts)


def manipulator_tip(runs):
    """Free-end displacement (the paper's Fig. 11) for every run"""
    have = [r for r in runs if r.load() and "W_right" in r.load()]
    fig, axes = plt.subplots(3, 1, figsize=(8.0, 7.5), sharex=True)
    for r in have:
        W = r.load()["W_right"]
        line(axes[0], W[:, 0], W[:, 1], r)
        line(axes[1], W[:, 0], W[:, 2], r)
        QM = r.load().get("QM_left")
        if QM is not None:
            line(axes[2], QM[:, 0], np.hypot(QM[:, 1], QM[:, 2]), r)
    axes[0].set_ylabel("free end, horizontal [m]")
    axes[1].set_ylabel("free end, vertical [m]")
    axes[2].set_ylabel("|joint force| [N]")
    axes[2].set_xlabel("time [s]")
    for ax in axes[:2]:
        ax.set_ylim(-2, 1.2)
    fig.suptitle("Manipulator: free-end displacement (cf. Ibrahimbegovic & "
                 "Mamouri 2000, Fig. 11) and joint force", fontsize=9)
    legend_below(fig, have)
    fig.tight_layout(rect=(0, 0.04 + 0.018*((len(have) + 1)//2), 1, 0.97))
    fig.savefig(os.path.join(FIG_DIR, "man_tip.pdf"))
    plt.close(fig)
    return figure_tex([("man_tip", "Rigid-flexible manipulator: horizontal and "
                        "vertical displacement of the link's free end, and the "
                        "magnitude of the joint force, for every run. Runs that "
                        "leave the plotted range have diverged.")])


def label_sort(labels):
    def key(s):
        m = re.search(r"[-+]?\d*\.?\d+(?:[eE][-+]?\d+)?", s)
        return float(m.group(0)) if m else math.inf
    return sorted(labels, key=key)


def sweep_section(root, sweeps, code, prefix, title, per_label_rows=None,
                  xlabels=None):
    parts = []
    for sweep in sweeps:
        sdir = os.path.join(TUT, root, sweep)
        if not os.path.isdir(sdir):
            continue
        labels = label_sort([l for l in os.listdir(sdir)
                             if os.path.isdir(os.path.join(sdir, l))])
        groups = []
        for lab in labels:
            runs = {c: Run(os.path.join(root, sweep, lab, c), f"{lab}, {c}", c, code)
                    for c in ("partitioned", "monolithic")
                    if os.path.isdir(os.path.join(sdir, lab, c))}
            groups.append((lab, runs))
        parts.append(f"\\subsubsection{{Sweep: {sweep}}}\n"
                     f"\\input{{text/{prefix}_{sweep}}}\n")
        parts.append(summary_table(
            [r for _, runs in groups for r in runs.values()],
            f"{title}, {sweep} sweep: run summary."))
        parts.append(figure_tex(sweep_figures(
            groups, f"{title}, {sweep} sweep", f"{prefix}_{sweep}",
            (xlabels or {}).get(sweep, sweep))))
        for lab, runs in groups:
            rl = [runs[c] for c in ("partitioned", "monolithic") if c in runs]
            items = per_label(rl, f"{title}, {sweep} {lab}",
                              f"{prefix}_{sweep}_{re.sub(r'[^A-Za-z0-9]', '', lab)}",
                              per_label_rows)
            parts.append(figure_tex(items))
        parts.append("\\clearpage\n")
    return parts


def per_label(runs, title, name, rows):
    out = []
    f = grid_figure(runs, rows, title, name)
    if f:
        out.append((f, f"{title}: partitioned and monolithic."))
    f = efficiency_figure(runs, title + ": cost", name + "_eff")
    if f:
        out.append((f, f"{title}: cost per step and cumulative."))
    return out


def section_whirl():
    root = "rigidBodyEndWhirl"
    parts = ["\\subsection{Base case (animation runs)}\n"]
    runs = pair(f"{root}/animation")
    parts.append(summary_table(runs, "Whirl base case: run summary."))
    parts.append(figure_tex(state_figures(runs, "Whirl base", "whirl_base",
                                          ref=runs[1])))
    parts.append("\\clearpage\n\\subsection{Sweeps}\n")
    rows = [("displacement [m]", "disp", None, "t"),
            ("angular velocity [rad/s]", "omega", None, "t"),
            ("beam force on body [N]", "force", None, "t")]
    parts += sweep_section(root, ["moment", "stiffness"], "beamFoam", "whirl",
                           "Whirl", rows,
                           {"moment": "applied moment M [N m]",
                            "stiffness": "EI relative to base"})
    write_section("whirl", parts)


def section_twist():
    root = "rigidBodyEndTwist"
    parts = ["\\subsection{beamFoam base case (animation runs)}\n"]
    runs = pair(f"{root}/animation")
    parts.append(summary_table(runs, "Twist (beamFoam) base case: run summary."))
    parts.append(figure_tex(state_figures(runs, "Twist base", "twist_base",
                                          ref=runs[1])))
    parts.append("\\clearpage\n\\subsection{beamFoam sweeps}\n")
    rows = [("rotation vector [rad]", "rot", None, "t"),
            ("angular velocity [rad/s]", "omega", None, "t"),
            ("torque on body about CoM [N m]", "torque", None, "t")]
    parts += sweep_section(root, ["moment", "stiffness"], "beamFoam", "twist",
                           "Twist", rows,
                           {"moment": "static twist M L/(G Ip) [rad]",
                            "stiffness": "G relative to base"})
    m = f"{root}/moorFV"
    p3 = Run(f"{m}/partitioned", "partitioned, 3 outer", "partitioned", "moorFV", 0)
    m3 = Run(f"{m}/monolithic", "monolithic, 3 outer", "monolithic", "moorFV", 0)
    prc = Run(f"{m}/partitioned_residualControl", "partitioned, residualControl",
              "partitioned", "moorFV", 3)
    mrc = Run(f"{m}/monolithic_residualControl", "monolithic, residualControl",
              "monolithic", "moorFV", 3)
    p1 = Run(f"{m}/partitioned_nOuter1", "partitioned, 1 outer", "partitioned",
             "moorFV", 4)
    m1 = Run(f"{m}/monolithic_nOuter1", "monolithic, 1 outer", "monolithic",
             "moorFV", 4)
    p8 = Run(f"{m}/partitioned_nOuter8", "partitioned, 8 outer (0.25 s)",
             "partitioned", "moorFV", 1)
    p20 = Run(f"{m}/partitioned_nOuter20", "partitioned, 20 outer (0.25 s)",
              "partitioned", "moorFV", 2)
    allm = [p3, m3, prc, mrc, p1, m1, p8, p20]
    parts.append("\\clearpage\n\\subsection{moorFV (welded, interFoam)}\n"
                 "\\input{text/twist_moorFV}\n")
    parts.append(summary_table(allm, "Twist in moorFV: run summary."))
    parts.append(twist_theory_figure(allm))
    for title, runs, name in [
            ("3 outer correctors", [p3, m3], "twm_3"),
            ("residualControl", [prc, mrc, m3], "twm_rc"),
            ("partitioned: number of outer correctors", [p1, p3, p8, p20, prc, m3],
             "twm_part"),
            ("monolithic: number of outer correctors", [m1, m3, mrc], "twm_mono")]:
        parts.append(f"\\subsubsection{{{title}}}\n")
        parts.append(figure_tex(state_figures(runs, "Twist moorFV, " + title, name,
                                              ref=m3)))
        parts.append("\\clearpage\n")
    write_section("twist", parts)


def twist_theory_figure(runs):
    """Twist against the free torsional oscillation (Omega0/omega) sin(omega t)"""
    omega0, omega = 7.86, 39.3
    try:
        sys.path.insert(0, os.path.join(TUT, "rigidBodyEndTwist", "moorFV"))
        import compare  # noqa: E402
        omega0, omega = compare.theory()
    except Exception:
        pass
    have = [r for r in runs if r.load() and "rot" in r.load()]
    fig, axes = plt.subplots(2, 1, figsize=(8.0, 6.0), sharex=True)
    tt = np.linspace(0, 0.5, 2000)
    amp = omega0/omega
    axes[0].plot(tt, amp*np.sin(omega*tt), color="0.2", lw=2.4, alpha=0.3)
    for r in have:
        d = r.load()
        line(axes[0], d["t"], d["rot"][:, 0], r)
        err = np.abs(d["rot"][:, 0] - amp*np.sin(omega*d["t"]))/amp
        line(axes[1], d["t"], err + 1e-16, r)
    axes[0].set_ylabel("twist about the rod axis [rad]")
    axes[1].set_ylabel("|twist - theory| / amplitude")
    axes[1].set_yscale("log")
    axes[1].set_xlabel("time [s]")
    axes[0].set_ylim(-3*amp, 3*amp)
    fig.suptitle("Twist in moorFV: twist against the free torsional oscillation "
                 f"(grey), amplitude {amp:.3g} rad, omega {omega:.3g} rad/s",
                 fontsize=9)
    legend_below(fig, have)
    fig.tight_layout(rect=(0, 0.04 + 0.018*((len(have) + 1)//2), 1, 0.97))
    fig.savefig(os.path.join(FIG_DIR, "twm_theory.pdf"))
    plt.close(fig)
    return figure_tex([("twm_theory", "Twist in moorFV: twist about the rod axis "
                        "against the theoretical free torsional oscillation "
                        "$(\\Omega_0/\\omega)\\sin\\omega t$ (grey), and the "
                        "deviation from it relative to the amplitude.")])


def section_float():
    root = "floatRigidBody_sweeps"
    parts = ["\\subsection{Base case (animation runs, 30 Oct build)}\n"
             "\\input{text/float_base}\n"]
    runs = pair(f"{root}/animation", code="moorFV")
    parts.append(summary_table(runs, "floatRigidBody base (animation): run summary."))
    parts.append(float_motion_figure(runs, "Float base", "float_base_motion"))
    parts.append(figure_tex(state_figures(runs, "floatRigidBody base", "float_base",
                                          ref=runs[1])))
    parts.append("\\clearpage\n")

    o = f"{root}/outer"
    outer = [Run(f"{o}/nOuter{n}/{c}", f"{c}, {n} outer", c, "moorFV", n - 1)
             for n in (1, 2, 3) for c in ("partitioned", "monolithic")]
    r = f"{root}/residual"
    resid = [Run(f"{r}/nOuter100/partitioned",
                 "partitioned, residualControl abs. tol.", "partitioned", "moorFV", 3),
             Run(f"{r}/nOuter100/monolithic",
                 "monolithic, residualControl abs. tol.", "monolithic", "moorFV", 3),
             Run(f"{r}/relTol0.1/partitioned",
                 "partitioned, residualControl relTol 0.1", "partitioned", "moorFV", 4),
             Run(f"{r}/relTol0.1/monolithic",
                 "monolithic, residualControl relTol 0.1", "monolithic", "moorFV", 4)]
    ref3 = outer[5]
    parts.append("\\subsection{PIMPLE outer correctors and residualControl "
                 "(current build)}\n\\input{text/float_outer}\n")
    parts.append(summary_table(outer + resid,
                               "floatRigidBody, outer-corrector and residualControl "
                               "runs: run summary."))
    for title, rl, name in [
            ("1, 2 and 3 outer correctors", outer, "float_outer"),
            ("residualControl (3 outer correctors for reference)",
             [outer[4], ref3] + resid, "float_resid"),
            ("monolithic: all PIMPLE settings",
             [outer[1], outer[3], ref3, resid[1], resid[3]], "float_mono"),
            ("partitioned: all PIMPLE settings",
             [outer[0], outer[2], outer[4], resid[0], resid[2], ref3],
             "float_part")]:
        parts.append(f"\\subsubsection{{{title}}}\n")
        parts.append(float_motion_figure(rl, "Float, " + title, name + "_motion"))
        parts.append(figure_tex(state_figures(rl, "Float, " + title, name, ref=ref3)))
        parts.append("\\clearpage\n")

    rows = [("displacement [m]", "disp", None, "t"),
            ("rotation (Euler XYZ) [rad]", "rot", None, "t"),
            (["anchor axial force [N]", "anchor shear [N]"], "axial", [1, 2], None),
            (["attachment axial force [N]", "attachment shear [N]"], "axial",
             [3, 4], None)]
    parts.append("\\subsection{Sweeps (30 Oct build)}\n")
    parts += sweep_section(root, ["stiffness", "period"], "moorFV", "float",
                           "floatRigidBody", rows,
                           {"stiffness": "line E relative to base",
                            "period": "wave period [s]"})
    write_section("float", parts)


def float_motion_figure(runs, title, name):
    """Surge, heave, pitch and line tension: the floatRigidBody headline plot"""
    have = [r for r in runs if r.load() and "disp" in r.load()]
    if not have:
        return ""
    fig, axes = plt.subplots(4, 1, figsize=(8.0, 8.4), sharex=True)
    series = [[], [], [], []]
    for r in have:
        d = r.load()
        ok = r.status == "finished"
        for k, y in enumerate([d["disp"][:, 0], d["disp"][:, 2], d["rot"][:, 1]]):
            line(axes[k], d["t"], y, r)
            series[k].append((y, ok))
        if "axial" in d:
            line(axes[3], d["axial"][:, 0], d["axial"][:, 3], r)
            series[3].append((d["axial"][:, 3], ok))
    for ax, s in zip(axes, series):
        scale_axis(ax, s)
    for ax, lab in zip(axes, ["surge [m]", "heave [m]", "pitch [rad]",
                              "line axial force at the box [N]"]):
        ax.set_ylabel(lab)
    axes[-1].set_xlabel("time [s]")
    fig.suptitle(title + ": box motion and line force", fontsize=9)
    legend_below(fig, have)
    fig.tight_layout(rect=(0, 0.04 + 0.018*((len(have) + 1)//2), 1, 0.97))
    fig.savefig(os.path.join(FIG_DIR, name + ".pdf"))
    plt.close(fig)
    return figure_tex([(name, f"{title}: surge (x) and heave (z) of the box's "
                        "centre of mass from its start, pitch (rotation about y), "
                        "and the axial force in the line at the box.")])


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
