#!/usr/bin/env python3
"""
generate_results.py -- builds every result table, figure and video for the
final presentation, saved as files.

Put this file in the SAME folder as map.py, target.py, ekf.py and drone.py
(it does not modify them), then run:

    python generate_results.py                  # 50 trials, everything
    python generate_results.py --trials 5 --no-video     # quick smoke test

Needs: numpy, matplotlib.  For .mp4 videos you also need ffmpeg: either on your
PATH, or simply `pip install imageio-ffmpeg` (the script finds it automatically).
Without either it falls back to lower-res .gif files.
To redo only the videos:  python generate_results.py --videos-only

Experiment design
  * 3 scenarios x {1 drone, 2 drones} x N trials.
  * Only the sensor noise is random.  In trial i drone 1 uses seed 1000+i and
    drone 2 uses seed 2000+i (independent streams).  The 1-drone run in trial i
    reuses drone 1's seed, so 1-vs-2 drones is a paired comparison.
  * Lost track = position error > 10 m for >= 2 s in a row.
  * Visibility  = % of time steps where >= 1 drone has LOS to the target.
    (The proposal's "acceptable distance range" is not used.)

Outputs (in --out, default ./results)
  trials.csv, summary.csv, summary.md, paired_comparison.csv
  figures/*.png, videos/*.mp4 (or .gif), slide_asset_map.txt
"""
import argparse
import csv
import os
import sys
import time
from multiprocessing import Pool, cpu_count

import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib import animation
from matplotlib.patches import Rectangle, FancyBboxPatch, Circle, Arc

HERE = os.path.dirname(os.path.abspath(__file__))
for p in (HERE, os.getcwd()):
    if p not in sys.path:
        sys.path.insert(0, p)

from map import Cell, Point, Grid2D          # noqa: E402
from target import Target                     # noqa: E402
from drone import Drone, DroneSim             # noqa: E402
import ekf as ekf_module                      # noqa: E402

# ----------------------------------------------------------------- config ---
DT = 0.1
TARGET_SPEED = 8.0
DRONE_SPEED = 10.0
REPLAN_INTERVAL = 5
STANDOFF = 5.0
LOST_ERR_M = 10.0          # lost track: error above this ...
LOST_DUR_S = 2.0           # ... for at least this long
SEPARATION_M = 0.3         # drones closer than this = "collision" (override: --separation)
SEED_BASE_1 = 1000         # drone 1 seed = 1000 + trial
SEED_BASE_2 = 2000         # drone 2 seed = 2000 + trial

C1, C2 = "#1f77b4", "#ff7f0e"   # colors: 1 drone, 2 drones
SCEN_NAMES = {1: "Scenario 1: 3x3 block grid",
              2: "Scenario 2: staggered blocks",
              3: "Scenario 3: corner districts"}


# -------------------------------------------------------------- scenarios ---
def build_scenario(sid):
    env = Grid2D(100, 100, 1.0)
    if sid == 1:
        wps = [(5, 5), (35, 5), (35, 65), (95, 65), (95, 95)]
        for bx in [10, 40, 70]:
            for by in [10, 40, 70]:
                env.add_structure(Cell(bx, by), 20, 20)
        d1, d2 = np.array([5.0, 65.0]), np.array([95.0, 85.0])
    elif sid == 2:
        wps = [(6, 6), (36, 6), (36, 33), (32, 33),
               (32, 63), (64, 63), (64, 94), (94, 94)]
        blocks = [(12, 12, 20, 16), (40, 12, 20, 16), (68, 12, 20, 16),
                  (12, 38, 16, 20), (36, 38, 28, 20), (72, 38, 16, 20),
                  (12, 68, 24, 20), (44, 68, 16, 20), (68, 68, 20, 20)]
        for bx, by, w, h in blocks:
            env.add_structure(Cell(bx, by), w, h)
        d1, d2 = np.array([6.0, 94.0]), np.array([94.0, 6.0])
    else:
        wps = [(6, 6), (6, 50), (37, 50), (37, 63), (63, 63),
               (63, 37), (94, 37), (94, 94), (50, 94)]
        blocks = [(12, 12, 20, 20), (68, 12, 20, 20), (12, 68, 20, 20),
                  (68, 68, 20, 20), (42, 42, 16, 16)]
        for bx, by, w, h in blocks:
            env.add_structure(Cell(bx, by), w, h)
        d1, d2 = np.array([50.0, 6.0]), np.array([6.0, 94.0])
    return dict(waypoints=wps, env=env, d1=d1, d2=d2)


# ---------------------------------------------------------------- metrics ---
def longest_run(mask):
    best = cur = 0
    for m in mask:
        cur = cur + 1 if m else 0
        best = max(best, cur)
    return best


def obstacle_clearance(env, pts):
    """Min distance from any point in pts (n,2) to any occupied grid cell."""
    occ = np.array(env.data).reshape(env.height, env.width) > 0.5
    rows, cols = np.nonzero(occ)
    res = env.resolution
    x0, y0 = cols * res, rows * res
    px, py = pts[:, 0:1], pts[:, 1:2]
    dx = np.maximum(np.maximum(x0[None, :] - px, 0.0), px - (x0[None, :] + res))
    dy = np.maximum(np.maximum(y0[None, :] - py, 0.0), py - (y0[None, :] + res))
    return float(np.hypot(dx, dy).min())


def los_series(env, drone_traj, traj):
    return np.array([env.has_los(Point(*drone_traj[i]), Point(*traj[i])) is True
                     for i in range(len(traj))])


def simulate(sid, n_drones, trial, keep_full=False, sep=SEPARATION_M):
    """Run one trial.  Returns a dict of metrics + arrays."""
    seed1, seed2 = SEED_BASE_1 + trial, SEED_BASE_2 + trial
    sc = build_scenario(sid)
    env = sc["env"]
    traj = Target(sc["waypoints"], TARGET_SPEED, DT).simulate_target()

    d1 = Drone(sc["d1"].copy(), DRONE_SPEED)
    d1.rng = np.random.default_rng(seed1)
    d2 = None
    if n_drones == 2:
        d2 = Drone(sc["d2"].copy(), DRONE_SPEED)
        d2.rng = np.random.default_rng(seed2)
    sim = DroneSim(d1, d2)

    # optionally log EKF position uncertainty (sqrt of trace of position P)
    cov_log = []
    orig_predict = ekf_module.EKF.predict
    if keep_full:
        def logging_predict(self):
            cov_log.append(float(np.sqrt(self.P[0, 0] + self.P[1, 1])))
            orig_predict(self)
        ekf_module.EKF.predict = logging_predict
    try:
        est = sim.run_sim(traj, env, REPLAN_INTERVAL, STANDOFF)
    finally:
        ekf_module.EKF.predict = orig_predict
    if keep_full:
        cov_log.append(float(np.sqrt(sim.ekf.P[0, 0] + sim.ekf.P[1, 1])))

    n = len(traj)
    err = np.linalg.norm(traj - est, axis=1)
    vis1 = los_series(env, d1.trajectory, traj)
    vis2 = los_series(env, d2.trajectory, traj) if d2 is not None else np.zeros(n, bool)
    vis = vis1 | vis2

    dt_min = float(min(np.linalg.norm(d.trajectory - traj, axis=1).min()
                       for d in (d1, d2) if d is not None))
    if d2 is not None:
        inter_series = np.linalg.norm(d1.trajectory - d2.trajectory, axis=1)
        inter = float(inter_series.min())
        inter_mean = float(inter_series.mean())
        inter_below = 100.0 * float(np.mean(inter_series < sep))
        inter_collision = bool(inter_series.min() < sep)
        inter_step = int(np.argmin(inter_series))
    else:
        inter_series = None
        inter = inter_mean = inter_below = np.nan
        inter_collision, inter_step = False, -1
    clear = min(obstacle_clearance(env, d.trajectory)
                for d in (d1, d2) if d is not None)
    lost_steps = int(round(LOST_DUR_S / DT))

    run = dict(
        sid=sid, n=n_drones, trial=trial, seed1=seed1,
        seed2=seed2 if d2 is not None else "",
        rmse=float(np.sqrt(np.mean(err ** 2))), max_err=float(err.max()),
        final_err=float(err[-1]), vis_pct=100.0 * float(vis.mean()),
        lost=bool(longest_run(err > LOST_ERR_M) >= lost_steps),
        longest_outage_s=longest_run(~vis) * DT,
        min_drone_target=dt_min, min_inter_drone=inter, obstacle_clearance=clear,
        mean_inter_drone=inter_mean, pct_time_below_sep=inter_below,
        inter_collision=inter_collision, inter_step=inter_step, inter_series=inter_series,
        traj=traj, est=est, err=err, vis=vis, vis1=vis1, vis2=vis2,
        d1=d1.trajectory, d2=d2.trajectory if d2 is not None else None,
    )
    if keep_full:
        run["planned1"] = d1.planned_trajectories
        run["planned2"] = d2.planned_trajectories if d2 is not None else None
        run["cov"] = np.array(cov_log)
    return run


def _worker(args):
    return simulate(*args)


# ------------------------------------------------------------ aggregation ---
def ms(vals):
    v = np.array(vals, dtype=float)
    return float(np.nanmean(v)), float(np.nanstd(v))


def fmt(vals, d=2):
    m, s = ms(vals)
    return f"{m:.{d}f} ± {s:.{d}f}"


def build_tables(groups, n_trials):
    header = ["Scenario", "Drones", "RMSE (m)", "Visibility (%)",
              "Lost-track (% of trials)", "Longest outage (s)",
              "Min drone-target (m)", "Min inter-drone (m)",
              "Obstacle clearance (m)"]
    rows = []
    for sid in (1, 2, 3):
        for n in (1, 2):
            g = groups[(sid, n)]
            rows.append([
                SCEN_NAMES[sid].split(":")[0], str(n),
                fmt([r["rmse"] for r in g]),
                fmt([r["vis_pct"] for r in g], 1),
                f"{100.0 * np.mean([r['lost'] for r in g]):.0f}%",
                fmt([r["longest_outage_s"] for r in g], 1),
                fmt([r["min_drone_target"] for r in g]),
                fmt([r["min_inter_drone"] for r in g]) if n == 2 else "—",
                fmt([r["obstacle_clearance"] for r in g]),
            ])
    return header, rows


def write_outputs(groups, out, n_trials):
    # per-trial csv
    cols = ["sid", "n", "trial", "seed1", "seed2", "rmse", "max_err", "final_err",
            "vis_pct", "lost", "longest_outage_s", "min_drone_target",
            "min_inter_drone", "mean_inter_drone", "pct_time_below_sep",
            "inter_collision", "obstacle_clearance"]
    with open(os.path.join(out, "trials.csv"), "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["scenario", "n_drones", "trial", "seed_drone1", "seed_drone2",
                    "rmse_m", "max_err_m", "final_err_m", "visibility_pct",
                    "lost_track", "longest_outage_s", "min_drone_target_m",
                    "min_inter_drone_m", "mean_inter_drone_m",
                    "pct_time_below_separation", "inter_drone_collision",
                    "obstacle_clearance_m"])
        for sid in (1, 2, 3):
            for n in (1, 2):
                for r in groups[(sid, n)]:
                    w.writerow([r[c] if not isinstance(r[c], float) else round(r[c], 4)
                                for c in cols])

    header, rows = build_tables(groups, n_trials)
    with open(os.path.join(out, "summary.csv"), "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(header)
        w.writerows(rows)
    with open(os.path.join(out, "summary.md"), "w") as f:
        f.write(f"Mean ± std over {n_trials} trials per row. Lost track = error > "
                f"{LOST_ERR_M:.0f} m for >= {LOST_DUR_S:.0f} s.\n\n")
        f.write("| " + " | ".join(header) + " |\n")
        f.write("|" + "---|" * len(header) + "\n")
        for r in rows:
            f.write("| " + " | ".join(r) + " |\n")

    # paired comparison (same trial index => same drone-1 noise seed)
    with open(os.path.join(out, "paired_comparison.csv"), "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["scenario", "mean_rmse_reduction_m (1 drone - 2 drones)",
                    "pct_trials_2drones_lower_rmse",
                    "mean_visibility_gain_pct_points",
                    "pct_trials_2drones_higher_visibility",
                    "lost_track_pct_1drone", "lost_track_pct_2drones"])
        for sid in (1, 2, 3):
            s, d = groups[(sid, 1)], groups[(sid, 2)]
            rs = np.array([r["rmse"] for r in s]); rd = np.array([r["rmse"] for r in d])
            vs = np.array([r["vis_pct"] for r in s]); vd = np.array([r["vis_pct"] for r in d])
            w.writerow([SCEN_NAMES[sid], round(float(np.mean(rs - rd)), 3),
                        round(100 * float(np.mean(rd < rs)), 1),
                        round(float(np.mean(vd - vs)), 2),
                        round(100 * float(np.mean(vd > vs)), 1),
                        round(100 * float(np.mean([r["lost"] for r in s])), 1),
                        round(100 * float(np.mean([r["lost"] for r in d])), 1)])
    return header, rows


# ---------------------------------------------------------------- plotting ---
def save(fig, path, dpi=150):
    fig.savefig(path, dpi=dpi, bbox_inches="tight", facecolor="white")
    plt.close(fig)
    print("  wrote", path)


def runs_of(mask):
    """(start, end) index pairs of consecutive True runs."""
    spans, start = [], None
    for i, m in enumerate(mask):
        if m and start is None:
            start = i
        elif not m and start is not None:
            spans.append((start, i)); start = None
    if start is not None:
        spans.append((start, len(mask)))
    return spans


def shade(ax, t, mask, color, alpha, label=None):
    first = True
    for a, b in runs_of(mask):
        ax.axvspan(t[a], t[min(b, len(t) - 1)], color=color, alpha=alpha,
                   label=label if first else None, lw=0)
        first = False


def occ_image(env):
    return np.array(env.data).reshape(env.height, env.width)


class Panel:
    """One map view of a run; call .update(frame) to draw a given time step."""

    def __init__(self, ax, env, run, title):
        self.r, self.ax = run, ax
        ax.imshow(occ_image(env), cmap="gray_r", origin="lower",
                  extent=[0, env.width, 0, env.height])
        ax.set_xlim(0, env.width); ax.set_ylim(0, env.height)
        ax.set_aspect("equal")
        ax.set_xlabel("X (m)"); ax.set_ylabel("Y (m)")
        ax.set_title(title, fontsize=12)
        self.two = run["n"] == 2
        self.t_trail, = ax.plot([], [], "r--", alpha=0.5, lw=1)
        self.e_trail, = ax.plot([], [], "m-", alpha=0.7, lw=1.2)
        self.p1, = ax.plot([], [], color="cyan", ls=":", lw=1.5)
        self.d1_trail, = ax.plot([], [], color="orange", ls="--", alpha=0.5)
        self.los = [ax.plot([], [], lw=1.8)[0]]
        self.t_dot, = ax.plot([], [], "ro", ms=8, label="Target")
        self.e_dot, = ax.plot([], [], "mo", ms=6, label="EKF estimate")
        self.d1_dot, = ax.plot([], [], "o", color="orange", ms=8, label="Drone 1")
        if self.two:
            self.p2, = ax.plot([], [], color="forestgreen", ls=":", lw=1.5)
            self.d2_trail, = ax.plot([], [], color="purple", ls="--", alpha=0.5)
            self.los.append(ax.plot([], [], lw=1.8)[0])
            self.d2_dot, = ax.plot([], [], "o", color="purple", ms=8, label="Drone 2")
        self.txt = ax.text(0.02, 0.97, "", transform=ax.transAxes, va="top",
                           fontsize=9, bbox=dict(fc="white", alpha=0.8, ec="none"))
        ax.legend(loc="lower right", fontsize=7, framealpha=0.85)

    def update(self, frame):
        r = self.r
        f = min(frame, len(r["traj"]) - 1)
        tx, ty = r["traj"][f]
        self.t_dot.set_data([tx], [ty]); self.t_trail.set_data(r["traj"][:f + 1, 0], r["traj"][:f + 1, 1])
        self.e_dot.set_data([r["est"][f, 0]], [r["est"][f, 1]])
        self.e_trail.set_data(r["est"][:f + 1, 0], r["est"][:f + 1, 1])
        drones = [(r["d1"], r["vis1"], self.d1_dot, self.d1_trail, self.p1, r.get("planned1"))]
        if self.two:
            drones.append((r["d2"], r["vis2"], self.d2_dot, self.d2_trail, self.p2, r.get("planned2")))
        for k, (dt_, vis, dot, trail, pline, planned) in enumerate(drones):
            dot.set_data([dt_[f, 0]], [dt_[f, 1]])
            trail.set_data(dt_[:f + 1, 0], dt_[:f + 1, 1])
            self.los[k].set_data([dt_[f, 0], tx], [dt_[f, 1], ty])
            self.los[k].set_color("limegreen" if vis[f] else "red")
            if planned is not None and len(planned[f]) > 0:
                pline.set_data(planned[f][:, 0], planned[f][:, 1])
            else:
                pline.set_data([], [])
        self.txt.set_text(f"t = {f * DT:4.1f} s    error = {r['err'][f]:.1f} m")
        return []


def key_frame(single):
    """Frame where the single drone's error is largest (good for callouts)."""
    return int(np.argmax(single["err"]))


def fig_scenario_maps(out):
    fig, axs = plt.subplots(1, 3, figsize=(15, 5.4))
    for ax, sid in zip(axs, (1, 2, 3)):
        sc = build_scenario(sid)
        ax.imshow(occ_image(sc["env"]), cmap="gray_r", origin="lower", extent=[0, 100, 0, 100])
        w = np.array(sc["waypoints"], dtype=float)
        ax.plot(w[:, 0], w[:, 1], "r--", lw=1.8, label="Target route")
        for a, b in zip(w[:-1], w[1:]):
            m = (a + b) / 2
            ax.annotate("", xy=m + (b - a) * 0.02, xytext=m - (b - a) * 0.02,
                        arrowprops=dict(arrowstyle="-|>", color="red", lw=1.5))
        ax.plot(*w[0], "s", color="red", ms=9, label="Target start")
        ax.plot(*sc["d1"], "o", color="orange", ms=10, label="Drone 1 start")
        ax.plot(*sc["d2"], "o", color="purple", ms=10, label="Drone 2 start")
        ax.set_title(SCEN_NAMES[sid]); ax.set_xlabel("X (m)"); ax.set_ylabel("Y (m)")
        ax.set_xlim(0, 100); ax.set_ylim(0, 100); ax.set_aspect("equal")
    axs[0].legend(loc="lower right", fontsize=7)
    save(fig, os.path.join(out, "figures", "scenario_maps.png"))


def fig_error_vs_time(groups, sid, out):
    s, d = groups[(sid, 1)], groups[(sid, 2)]
    t = np.arange(len(s[0]["err"])) * DT
    fig, axs = plt.subplots(2, 1, figsize=(9, 7), sharex=True)
    ax = axs[0]
    shade(ax, t, ~s[0]["vis"], "gray", 0.25, "1 drone: no LOS")
    shade(ax, t, ~d[0]["vis"], "red", 0.25, "2 drones: BOTH without LOS")
    ax.plot(t, s[0]["err"], color=C1, label="1 drone")
    ax.plot(t, d[0]["err"], color=C2, label="2 drones")
    ax.set_ylabel("Position error (m)")
    ax.set_title(f"{SCEN_NAMES[sid]} - trial 0 (shaded = target occluded)")
    ax.legend(fontsize=8)
    ax = axs[1]
    for g, c, lab in ((s, C1, "1 drone"), (d, C2, "2 drones")):
        E = np.array([r["err"] for r in g])
        mu, sd = E.mean(0), E.std(0)
        ax.plot(t, mu, color=c, label=f"{lab} (mean)")
        ax.fill_between(t, np.maximum(mu - sd, 0), mu + sd, color=c, alpha=0.2)
    ax.set_xlabel("Time (s)"); ax.set_ylabel("Position error (m)")
    ax.set_title(f"Mean ± 1 std over {len(s)} trials")
    ax.legend(fontsize=8)
    save(fig, os.path.join(out, "figures", f"error_vs_time_s{sid}.png"))


def grouped_bar(ax, groups, key, ylabel, title, pct=False):
    x = np.arange(3); w = 0.36
    for k, (n, c, lab) in enumerate(((1, C1, "1 drone"), (2, C2, "2 drones"))):
        vals, errs = [], []
        for sid in (1, 2, 3):
            g = groups[(sid, n)]
            if pct:
                vals.append(100 * np.mean([r[key] for r in g])); errs.append(0)
            else:
                m, s_ = ms([r[key] for r in g]); vals.append(m); errs.append(s_)
        bars = ax.bar(x + (k - 0.5) * w, vals, w, yerr=None if pct else errs,
                      capsize=4, color=c, label=lab)
        for b, v in zip(bars, vals):
            ax.text(b.get_x() + b.get_width() / 2, v, f"{v:.1f}" if v >= 10 else f"{v:.2f}",
                    ha="center", va="bottom", fontsize=8)
    ax.set_xticks(x); ax.set_xticklabels(["Scenario 1", "Scenario 2", "Scenario 3"])
    ax.set_ylabel(ylabel); ax.set_title(title); ax.legend(fontsize=8)


def fig_metric_bars(groups, out):
    specs = [("rmse", "RMSE (m)", "Tracking error (RMSE)", False, "rmse_bars.png"),
             ("vis_pct", "Visibility (%)", "Time with >= 1 drone seeing target", False, "visibility_bars.png"),
             ("lost", "Trials with lost track (%)", f"Lost-track rate (> {LOST_ERR_M:.0f} m for {LOST_DUR_S:.0f} s)", True, "lost_track_bars.png"),
             ("longest_outage_s", "Longest outage (s)", "Longest stretch with no LOS", False, "longest_outage_bars.png")]
    fig_all, axs = plt.subplots(2, 2, figsize=(11, 8))
    for ax, (key, yl, ti, pct, fn) in zip(axs.ravel(), specs):
        grouped_bar(ax, groups, key, yl, ti, pct)
        f1, a1 = plt.subplots(figsize=(6.5, 4.5))
        grouped_bar(a1, groups, key, yl, ti, pct)
        save(f1, os.path.join(out, "figures", fn))
    fig_all.tight_layout()
    save(fig_all, os.path.join(out, "figures", "metrics_overview.png"))


SEP_FOR_PLOTS = [SEPARATION_M]


def fig_inter_drone(groups, out):
    fig, axs = plt.subplots(1, 3, figsize=(13, 3.8), sharey=True)
    for ax, sid in zip(axs, (1, 2, 3)):
        v = [r["min_inter_drone"] for r in groups[(sid, 2)]]
        ax.hist(v, bins=12, color=C2, edgecolor="white")
        ax.axvline(0, color="k", lw=1)
        ax.axvline(SEP_FOR_PLOTS[0], color="red", ls="--", lw=1.2)
        ax.set_title(SCEN_NAMES[sid].split(":")[0] + f"  (min = {min(v):.1f} m)")
        ax.set_xlabel("Closest approach between the 2 drones (m)")
    axs[0].set_ylabel("Number of trials")
    fig.suptitle("Minimum inter-drone distance per trial (red = collision threshold; no avoidance implemented)", y=1.02)
    save(fig, os.path.join(out, "figures", "inter_drone_distance_hist.png"))


def write_inter_drone_summary(groups, out, n_trials, sep):
    header = ["Scenario", "Min separation (m), mean ± std", "Closest ever (m)",
              "Mean separation (m)", f"Time below {sep:g} m (%)",
              f"Trials with collision (< {sep:g} m)"]
    rows = []
    for sid in (1, 2, 3):
        g = groups[(sid, 2)]
        mins = [r["min_inter_drone"] for r in g]
        rows.append([SCEN_NAMES[sid].split(":")[0], fmt(mins), f"{min(mins):.2f}",
                     fmt([r["mean_inter_drone"] for r in g], 1),
                     fmt([r["pct_time_below_sep"] for r in g], 1),
                     f"{100.0 * np.mean([r['inter_collision'] for r in g]):.0f}%"])
    with open(os.path.join(out, "inter_drone_summary.csv"), "w", newline="") as f:
        w = csv.writer(f); w.writerow(header); w.writerows(rows)
    with open(os.path.join(out, "inter_drone_summary.md"), "w") as f:
        f.write(f"Two-drone runs only, {n_trials} trials per scenario. No inter-drone avoidance "
                f"is implemented; collision = closer than {sep:g} m at any step.\n\n")
        f.write("| " + " | ".join(header) + " |\n|" + "---|" * len(header) + "\n")
        for r in rows:
            f.write("| " + " | ".join(r) + " |\n")
    fig, ax = plt.subplots(figsize=(13, 2.6)); ax.axis("off")
    tb = ax.table(cellText=rows, colLabels=header, loc="center", cellLoc="center")
    tb.auto_set_font_size(False); tb.set_fontsize(10); tb.scale(1, 2.0)
    for j in range(len(header)):
        tb[0, j].set_facecolor("#333333"); tb[0, j].set_text_props(color="white", weight="bold")
    ax.set_title(f"Inter-drone separation (mean ± std over {n_trials} trials)", fontsize=10)
    save(fig, os.path.join(out, "figures", "inter_drone_summary_table.png"))


def fig_inter_drone_vs_time(groups, out, sep):
    fig, axs = plt.subplots(1, 3, figsize=(15, 4), sharey=True)
    for ax, sid in zip(axs, (1, 2, 3)):
        g = groups[(sid, 2)]
        t = np.arange(len(g[0]["inter_series"])) * DT
        A = np.array([r["inter_series"] for r in g])
        mu, sd = A.mean(0), A.std(0)
        ax.fill_between(t, np.maximum(mu - sd, 0), mu + sd, color=C2, alpha=0.25, label="mean ± 1 std")
        ax.plot(t, mu, color=C2, label="mean over trials")
        ax.plot(t, g[0]["inter_series"], color="k", lw=0.8, alpha=0.7, label="trial 0")
        ax.axhline(sep, color="red", ls="--", lw=1.2, label=f"collision threshold ({sep:g} m)")
        ax.set_title(SCEN_NAMES[sid].split(":")[0]); ax.set_xlabel("Time (s)"); ax.set_ylim(0, 30)
    axs[0].set_ylabel("Distance between drones (m)  [y-axis capped at 30 m]"); axs[0].legend(fontsize=8)
    fig.suptitle("Inter-drone distance over time", y=1.02)
    save(fig, os.path.join(out, "figures", "inter_drone_distance_vs_time.png"))


def fig_closest_approach(groups, out, sep, zoom=14):
    """Zoomed map at the closest inter-drone moment (worst trial) per scenario."""
    fig, axs = plt.subplots(1, 3, figsize=(15, 5.4))
    for ax, sid in zip(axs, (1, 2, 3)):
        g = groups[(sid, 2)]
        r = min(g, key=lambda x: x["min_inter_drone"])
        env = build_scenario(sid)["env"]
        p = Panel(ax, env, r, "")
        f = r["inter_step"]
        p.update(f)
        c = (r["d1"][f] + r["d2"][f]) / 2
        ax.set_xlim(c[0] - zoom, c[0] + zoom); ax.set_ylim(c[1] - zoom, c[1] + zoom)
        ax.set_title(f"{SCEN_NAMES[sid].split(':')[0]}: {r['min_inter_drone']:.2f} m apart\n"
                     f"(trial {r['trial']}, t = {f * DT:.1f} s)", fontsize=11)
        ax.texts[0].set_text("")
    fig.suptitle("Closest approach between the two drones (worst trial per scenario, zoomed)", y=1.0)
    fig.tight_layout()
    save(fig, os.path.join(out, "figures", "inter_drone_closest_approach.png"))


def fig_summary_table(header, rows, out, n_trials):
    fig, ax = plt.subplots(figsize=(15, 4.6))
    ax.axis("off")
    tb = ax.table(cellText=rows, colLabels=header, loc="center", cellLoc="center")
    tb.auto_set_font_size(False); tb.set_fontsize(9); tb.scale(1, 1.9)
    for j in range(len(header)):
        tb[0, j].set_facecolor("#333333"); tb[0, j].set_text_props(color="white", weight="bold")
    for i in range(1, len(rows) + 1):
        shade_c = "#f2f2f2" if ((i - 1) // 2) % 2 == 0 else "white"
        for j in range(len(header)):
            tb[i, j].set_facecolor(shade_c)
    ax.set_title(f"Mean ± std over {n_trials} trials per row", fontsize=10)
    save(fig, os.path.join(out, "figures", "summary_table.png"))


def fig_lost_track_definition(groups, out):
    r = groups[(1, 1)][0]
    t = np.arange(len(r["err"])) * DT
    steps = int(round(LOST_DUR_S / DT))
    fig, ax = plt.subplots(figsize=(8, 3.6))
    ax.plot(t, r["err"], color=C1)
    ax.axhline(LOST_ERR_M, color="k", ls="--", lw=1)
    ax.text(t[-1], LOST_ERR_M, f" {LOST_ERR_M:.0f} m", va="bottom", ha="right", fontsize=9)
    for a, b in runs_of(r["err"] > LOST_ERR_M):
        if b - a >= steps:
            ax.axvspan(t[a], t[b - 1], color="red", alpha=0.25, lw=0,
                       label=f"lost track (> {LOST_DUR_S:.0f} s above threshold)")
    h, l = ax.get_legend_handles_labels()
    ax.legend(dict(zip(l, h)).values(), dict(zip(l, h)).keys(), fontsize=8)
    ax.set_xlabel("Time (s)"); ax.set_ylabel("Position error (m)")
    ax.set_title("Lost-track definition (Scenario 1, 1 drone, trial 0)")
    save(fig, os.path.join(out, "figures", "lost_track_definition.png"))


def fig_ekf_uncertainty(groups, out):
    s, d = groups[(1, 1)][0], groups[(1, 2)][0]
    t = np.arange(len(s["err"])) * DT
    fig, ax = plt.subplots(figsize=(9, 4))
    shade(ax, t, ~s["vis"], "gray", 0.25, "1 drone: target occluded")
    ax.plot(t, s["cov"], color=C1, label="1 drone: EKF position uncertainty (σ)")
    ax.plot(t, d["cov"], color=C2, label="2 drones: EKF position uncertainty (σ)")
    ax.plot(t, s["err"], color=C1, ls=":", alpha=0.7, label="1 drone: actual error")
    ax.set_xlabel("Time (s)"); ax.set_ylabel("Meters")
    ax.set_title("Uncertainty grows while dead-reckoning, shrinks when LOS returns (Scenario 1)")
    ax.legend(fontsize=8)
    save(fig, os.path.join(out, "figures", "ekf_uncertainty.png"))


def fig_motivation(out):
    fig, axs = plt.subplots(1, 2, figsize=(11, 4.6))
    for ax, two in zip(axs, (False, True)):
        ax.set_xlim(0, 10); ax.set_ylim(0, 10); ax.set_aspect("equal"); ax.axis("off")
        ax.add_patch(Rectangle((4, 3), 2, 4, color="dimgray"))
        ax.text(5, 5, "building", color="white", ha="center", va="center", fontsize=9)
        ax.plot(9, 5, "ro", ms=14); ax.text(9, 4.1, "target", ha="center", fontsize=10)
        ax.plot(1, 5, "o", color="orange", ms=14)
        ax.text(1, 4.1, "drone 1" if two else "drone", ha="center", fontsize=10)
        ax.plot([1, 9], [5, 5], color="red", ls="--", lw=2)
        ax.text(2.6, 5.35, "blocked", color="red", fontsize=10)
        if two:
            ax.plot(5, 9, "o", color="purple", ms=14); ax.text(5, 9.5, "drone 2", ha="center", fontsize=10)
            ax.plot([5, 9], [9, 5], color="limegreen", lw=2.5)
            ax.text(7.7, 7.6, "clear LOS", color="green", fontsize=10)
            ax.set_title("Two drones: at least one usually has a view", fontsize=12)
        else:
            ax.set_title("One drone: occlusion = target lost", fontsize=12)
    save(fig, os.path.join(out, "figures", "motivation_schematic.png"))


def fig_coordination(out):
    fig, axs = plt.subplots(1, 2, figsize=(11, 5.2))
    R = STANDOFF
    for ax in axs:
        ax.set_xlim(-8, 8); ax.set_ylim(-8, 8); ax.set_aspect("equal"); ax.axis("off")
        ax.add_patch(Circle((0, 0), R, fill=False, ls="--", color="gray"))
        ax.plot(0, 0, "mo", ms=10); ax.text(0.4, 0.4, "EKF estimate", color="m", fontsize=9)
        ax.text(R * 0.72, R * 0.72 + 0.4, f"{R:.0f} m standoff ring", color="gray", fontsize=8)
    # panel A: geometry
    ax = axs[0]
    a1 = np.deg2rad(200); a2 = a1 + np.pi / 2
    p1 = R * np.array([np.cos(a1), np.sin(a1)]); p2 = R * np.array([np.cos(a2), np.sin(a2)])
    for p, c, lab in ((p1, "orange", "Drone 1\n(A* to estimate)"), (p2, "purple", "Drone 2\n(goal at +90°)")):
        ax.plot(*p, "o", color=c, ms=13); ax.plot([0, p[0]], [0, p[1]], color=c, lw=1.5)
        ax.text(p[0], p[1] - 1.4, lab, ha="center", fontsize=9)
    ax.add_patch(Arc((0, 0), 3.5, 3.5, theta1=np.rad2deg(a1), theta2=np.rad2deg(a2), color="k"))
    ax.text(-0.2, -2.6, "90°", fontsize=11, ha="center")
    ax.set_title("Coordination rule", fontsize=12)
    # panel B: why it helps
    ax = axs[1]
    ax.add_patch(Rectangle((-4.2, -2.5), 1.8, 5, color="dimgray"))
    ax.text(-3.3, 0, "building", color="white", rotation=90, ha="center", va="center", fontsize=9)
    q1, q2 = np.array([-R, 0.0]), np.array([0.0, -R])
    ax.plot(*q1, "o", color="orange", ms=13); ax.plot([q1[0], 0], [q1[1], 0], color="red", ls="--", lw=2)
    ax.text(q1[0] - 0.9, q1[1] - 1.7, "Drone 1:\nblocked", ha="center", fontsize=9, color="red")
    ax.plot(*q2, "o", color="purple", ms=13); ax.plot([q2[0], 0], [q2[1], 0], color="limegreen", lw=2.5)
    ax.text(q2[0], q2[1] - 1.2, "Drone 2: clear view", ha="center", fontsize=9, color="green")
    ax.set_title("A perpendicular view often avoids the same occluder", fontsize=12)
    save(fig, os.path.join(out, "figures", "coordination_diagram.png"))


def fig_architecture(out):
    fig, ax = plt.subplots(figsize=(13, 5.6))
    ax.set_xlim(0, 16); ax.set_ylim(0, 7); ax.axis("off")

    def box(x, y, w, h, text, fc):
        ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0.08", fc=fc, ec="k"))
        ax.text(x + w / 2, y + h / 2, text, ha="center", va="center", fontsize=10)

    def arrow(a, b, text=None, off=(0, 0.25)):
        ax.annotate("", xy=b, xytext=a, arrowprops=dict(arrowstyle="-|>", lw=1.8))
        if text:
            ax.text((a[0] + b[0]) / 2 + off[0], (a[1] + b[1]) / 2 + off[1], text, ha="center", fontsize=8.5)

    box(0.3, 4.6, 2.8, 1.5, "Target\n(true position,\nroutes along streets)", "#fde0dd")
    box(3.9, 4.6, 2.8, 1.5, "1. LOS check\n(ray tracing on\noccupancy grid)", "#deebf7")
    box(7.5, 4.6, 3.0, 1.5, "2. Sensor\nnoisy range + bearing\n(only if LOS)", "#deebf7")
    box(11.3, 4.6, 4.2, 1.5, "3. Shared EKF\npredict, then update\nwith each visible drone", "#e5f5e0")
    box(11.3, 1.0, 4.2, 1.5, "4. A* planner (each drone)\ngoal from EKF estimate\nreplan every 0.5 s", "#fff7bc")
    box(6.9, 1.0, 3.5, 1.5, "5. Drone motion\n10 m/s along path\n(x2 drones)", "#fff7bc")
    arrow((3.1, 5.35), (3.9, 5.35)); arrow((6.7, 5.35), (7.5, 5.35)); arrow((10.5, 5.35), (11.3, 5.35))
    arrow((13.4, 4.6), (13.4, 2.5), "estimate", off=(0.9, 0))
    arrow((11.3, 1.75), (10.4, 1.75))
    ax.annotate("", xy=(5.3, 4.6), xytext=(6.9, 1.75),
                arrowprops=dict(arrowstyle="-|>", lw=1.8, connectionstyle="arc3,rad=-0.25"))
    ax.text(4.4, 2.9, "new drone\npositions", ha="center", fontsize=8.5)
    ax.text(8, 0.3, "Repeats every Δt = 0.1 s.  Drones never see the true target position, only the sensor reading.",
            ha="center", fontsize=9, style="italic")
    save(fig, os.path.join(out, "figures", "architecture.png"))


# ------------------------------------------------------------------ videos ---
def setup_ffmpeg():
    """True if an ffmpeg writer is usable. Falls back to the pip package
    imageio-ffmpeg (pip install imageio-ffmpeg) when ffmpeg is not on PATH."""
    if animation.writers.is_available("ffmpeg"):
        return True
    try:
        import imageio_ffmpeg
        matplotlib.rcParams["animation.ffmpeg_path"] = imageio_ffmpeg.get_ffmpeg_exe()
    except Exception:
        return False
    return animation.writers.is_available("ffmpeg")


def render_videos(out, speed, groups, sids=(1, 2, 3)):
    if setup_ffmpeg():
        print("ffmpeg found: writing .mp4 files")
    else:
        print("WARNING: ffmpeg not found, writing low-res .gif files instead.\n"
              "         For .mp4: run  pip install imageio-ffmpeg  (or install ffmpeg) and rerun with --videos-only")
    for sid in sids:
        kf = make_video(sid, groups[(sid, 1)][0], groups[(sid, 2)][0], out, speed)
        print(f"  scenario {sid}: worst 1-drone moment at t = {kf * DT:.1f} s")


def make_video(sid, single, dual, out, speed):
    env = build_scenario(sid)["env"]
    fig, axs = plt.subplots(1, 2, figsize=(13, 6.6))
    ps = Panel(axs[0], env, single, "1 drone")
    pd_ = Panel(axs[1], env, dual, "2 drones")
    fig.suptitle(SCEN_NAMES[sid] + f"  (trial 0, {speed:g}x speed)", fontsize=13)
    fig.tight_layout()
    n = len(single["traj"])

    def anim(f):
        ps.update(f); pd_.update(f)
        return []

    ani = animation.FuncAnimation(fig, anim, frames=n, interval=1000 * DT / speed, blit=False)
    base = os.path.join(out, "videos", f"scenario_{sid}_side_by_side")
    fps = int(round(speed / DT))
    if animation.writers.is_available("ffmpeg"):
        path = base + ".mp4"
        ani.save(path, writer=animation.FFMpegWriter(fps=fps, bitrate=2400), dpi=100)
    else:
        path = base + ".gif"
        ani.save(path, writer=animation.PillowWriter(fps=min(fps, 20)), dpi=60)
    plt.close(fig)
    print("  wrote", path)

    # snapshot at the worst moment of the 1-drone run (for slide callouts)
    kf = key_frame(single)
    fig, axs = plt.subplots(1, 2, figsize=(13, 6.6))
    ps = Panel(axs[0], env, single, "1 drone"); pd_ = Panel(axs[1], env, dual, "2 drones")
    ps.update(kf); pd_.update(kf)
    fig.suptitle(SCEN_NAMES[sid] + f" - worst 1-drone moment (t = {kf * DT:.1f} s)", fontsize=13)
    fig.tight_layout()
    save(fig, os.path.join(out, "figures", f"scenario_{sid}_key_moment.png"))
    return kf


def title_still(dual, out):
    env = build_scenario(2)["env"]
    fig, ax = plt.subplots(figsize=(13.33, 7.5))
    p = Panel(ax, env, dual, "")
    p.update(int(0.6 * len(dual["traj"])))
    ax.set_title("")
    save(fig, os.path.join(out, "figures", "title_still.png"))


# -------------------------------------------------------------------- main ---
SLIDE_MAP = """\
SLIDE -> FILE(S)
 1  Title                  figures/title_still.png
 2  Motivation             figures/motivation_schematic.png
 3  Planned vs built       (build in slides: text columns; no generated file)
 4  Assumptions            (text only)
 5  System architecture    figures/architecture.png
 6  EKF / dead reckoning   figures/ekf_uncertainty.png
 7  Coordination           figures/coordination_diagram.png
 8  Setup and scenarios    figures/scenario_maps.png, figures/lost_track_definition.png
 9  Demonstrations         videos/scenario_{1,2,3}_side_by_side.mp4 (or .gif),
                           figures/scenario_{1,2,3}_key_moment.png (callout stills)
10  Metrics                figures/summary_table.png (or summary.md / summary.csv),
                           figures/error_vs_time_s{1,2,3}.png,
                           figures/inter_drone_distance_hist.png, figures/rmse_bars.png
10b Inter-drone (new)     figures/inter_drone_summary_table.png (or inter_drone_summary.md),
                           figures/inter_drone_distance_vs_time.png,
                           figures/inter_drone_closest_approach.png
11  Hypothesis vs results  figures/visibility_bars.png, figures/lost_track_bars.png,
                           figures/longest_outage_bars.png, figures/metrics_overview.png,
                           paired_comparison.csv
12  Limitations            (text only)
13  References             (text only)
Raw data: trials.csv (one row per trial).
"""


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--trials", type=int, default=50)
    ap.add_argument("--out", default="results")
    ap.add_argument("--workers", type=int, default=max(1, cpu_count() - 1))
    ap.add_argument("--separation", type=float, default=SEPARATION_M,
                    help="inter-drone collision threshold in meters")
    ap.add_argument("--no-video", action="store_true")
    ap.add_argument("--videos-only", action="store_true",
                    help="skip the 50-trial study; only re-render the videos and key-moment stills (trial 0)")
    ap.add_argument("--video-speed", type=float, default=2.0)
    args = ap.parse_args()

    out = args.out
    os.makedirs(os.path.join(out, "figures"), exist_ok=True)
    os.makedirs(os.path.join(out, "videos"), exist_ok=True)

    SEP_FOR_PLOTS[0] = args.separation
    if args.videos_only:
        print("Videos only: simulating trial 0 of each scenario...")
        groups = {}
        for sid in (1, 2, 3):
            for n in (1, 2):
                groups[(sid, n)] = [simulate(sid, n, 0, True, args.separation)]
        render_videos(out, args.video_speed, groups)
        print(f"Done. Videos in: {os.path.abspath(os.path.join(out, 'videos'))}")
        return

    tasks = [(sid, n, tr, tr == 0, args.separation) for sid in (1, 2, 3)
             for tr in range(args.trials) for n in (1, 2)]
    print(f"Running {len(tasks)} simulations ({args.trials} trials x 3 scenarios x 2 configs) "
          f"on {args.workers} worker(s)...")
    t0 = time.time()
    results = []
    if args.workers > 1:
        with Pool(args.workers) as pool:
            for i, r in enumerate(pool.imap_unordered(_worker, tasks, chunksize=1), 1):
                results.append(r)
                if i % 20 == 0 or i == len(tasks):
                    print(f"  {i}/{len(tasks)} done ({time.time() - t0:.0f}s)")
    else:
        for i, tk in enumerate(tasks, 1):
            results.append(_worker(tk))
            if i % 10 == 0 or i == len(tasks):
                print(f"  {i}/{len(tasks)} done ({time.time() - t0:.0f}s)")

    groups = {}
    for r in results:
        groups.setdefault((r["sid"], r["n"]), []).append(r)
    for k in groups:
        groups[k].sort(key=lambda r: r["trial"])

    print("Writing tables...")
    header, rows = write_outputs(groups, out, args.trials)

    print("Writing figures...")
    fig_summary_table(header, rows, out, args.trials)
    fig_scenario_maps(out)
    for sid in (1, 2, 3):
        fig_error_vs_time(groups, sid, out)
    fig_metric_bars(groups, out)
    fig_inter_drone(groups, out)
    write_inter_drone_summary(groups, out, args.trials, args.separation)
    fig_inter_drone_vs_time(groups, out, args.separation)
    fig_closest_approach(groups, out, args.separation)
    fig_lost_track_definition(groups, out)
    fig_ekf_uncertainty(groups, out)
    fig_motivation(out)
    fig_coordination(out)
    fig_architecture(out)
    title_still(groups[(2, 2)][0], out)

    if not args.no_video:
        print("Rendering videos (this is the slow part)...")
        render_videos(out, args.video_speed, groups)

    with open(os.path.join(out, "slide_asset_map.txt"), "w") as f:
        f.write(SLIDE_MAP)

    print("\n" + open(os.path.join(out, "summary.md")).read())
    print(open(os.path.join(out, "inter_drone_summary.md")).read())
    print(f"All outputs in: {os.path.abspath(out)}   (total {time.time() - t0:.0f}s)")


if __name__ == "__main__":
    main()