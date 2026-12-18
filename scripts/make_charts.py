"""Render the four benchmark figures into docs/figures/.

python scripts/make_charts.py
Reads data/{frontier_results_100,local_baselines_100,rwkv_100,lite_cdf_5104}.json and data/rwkv/loss_data.jsonl.
"""
import json
import math
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.lines import Line2D

D = Path("data")
OUT = Path("docs/figures")
OUT.mkdir(parents=True, exist_ok=True)

INK, MUTED, GRID, SURF = "#0b0b0b", "#52514e", "#e6e5e1", "#fcfcfb"
# One colour per entity, fixed across every chart (never repainted by rank).
COL = {
    "typical": "#9a998f", "stats": "#6b6a63", "lynxhorizon-1 lite": "#2a78d6",
    "lynxhorizon-1 flash": "#b3a9f0", "lynxhorizon-1 pro ep1": "#6250d6", "lynxhorizon-1 pro ep2": "#3d2fa0",
    "deepseek-v4.1-flash": "#1baf7a", "kimi-k3.1-pro": "#008300", "gpt-6-luna": "#e87ba4",
    "claude-sonnet-5.5": "#eb6834", "claude-opus-5.5": "#e34948",
}
STAGES = ["cold_start", "early", "mid", "late"]
N_TRAIN_STEPS, EPOCH_STEP = 6434, 3217
T_IN = 312

plt.rcParams.update({
    "figure.facecolor": SURF, "axes.facecolor": SURF, "savefig.facecolor": SURF,
    "font.family": "DejaVu Sans", "text.color": INK, "axes.labelcolor": MUTED,
    "xtick.color": MUTED, "ytick.color": MUTED, "axes.edgecolor": GRID,
    "axes.spines.top": False, "axes.spines.right": False, "axes.grid": True,
    "grid.color": GRID, "grid.linewidth": 0.7, "axes.axisbelow": True,
    "axes.titleweight": "bold", "axes.titlesize": 13, "axes.titlelocation": "left",
    "legend.frameon": False,
})


def load():
    fr = json.loads((D / "frontier_results_100.json").read_text(encoding="utf-8"))
    loc = json.loads((D / "local_baselines_100.json").read_text(encoding="utf-8"))
    rw = json.loads((D / "rwkv_100.json").read_text(encoding="utf-8"))
    res = {k: loc[k] for k in ("typical", "stats")}
    res["lynxhorizon-1 lite"] = loc["lite"]
    res["lynxhorizon-1 flash"] = rw["rwkv-0.4b"]
    res["lynxhorizon-1 pro ep1"] = rw["rwkv-1.5b-ep1"]
    res["lynxhorizon-1 pro ep2"] = rw["rwkv-1.5b-ep2"]
    for k, v in fr.items():
        res[k] = v
    return res


LINEAGE = ("Model lineage: lynxhorizon-1 lite derived from BGE-small + XGBoost; lynxhorizon-1 flash from RWKV-7 0.4B; "
           "lynxhorizon-1 pro from RWKV-7 1.5B.")


def finish(fig, name, title, sub):
    fig.suptitle(title, x=0.012, ha="left", fontsize=15, fontweight="bold", color=INK, y=0.995)
    fig.text(0.012, 0.935, sub, ha="left", fontsize=9.5, color=MUTED)
    fig.text(0.012, -0.015 if name.startswith(("2", "4")) else -0.2, LINEAGE, ha="left", fontsize=7.8, color=MUTED, style="italic")
    fig.savefig(OUT / name, dpi=200, bbox_inches="tight")
    plt.close(fig)
    print("wrote", OUT / name)


# --- 1. Inference-compute Pareto ------------------------------------------------------------
def flops_points(res):
    """(label, x_lo, x_hi, n) where x is FLOPs per query = 2*N_active*(T_in+T_out)."""
    pts = {}
    pts["lynxhorizon-1 lite"] = (1e10, 1e10)  # BGE-small (~33M) + tiny trees: ~1e10, a rounding error
    t_out_rwkv = 20
    pts["lynxhorizon-1 flash"] = (2 * 0.4e9 * (T_IN + t_out_rwkv),) * 2
    pts["lynxhorizon-1 pro ep1"] = pts["lynxhorizon-1 pro ep2"] = (2 * 1.5e9 * (T_IN + t_out_rwkv),) * 2
    out = lambda m: res[m]["avg_out_tokens"]  # measured output + thinking tokens per query
    pts["deepseek-v4.1-flash"] = ((2 * 8e9 * T_IN + 2 * 16e9 * out("deepseek-v4.1-flash")),) * 2
    pts["kimi-k3.1-pro"] = (2 * 104e9 * (T_IN + out("kimi-k3.1-pro")),) * 2
    for m, (lo, hi) in {"gpt-6-luna": (8e9, 30e9), "claude-sonnet-5.5": (30e9, 100e9),
                        "claude-opus-5.5": (100e9, 300e9)}.items():
        pts[m] = (2 * lo * (T_IN + out(m)), 2 * hi * (T_IN + out(m)))
    return pts


OFFS = {
    ("median_err_s", "lynxhorizon-1 flash"): (-10, -4, "right"), ("median_err_s", "lynxhorizon-1 pro ep1"): (10, -14, "left"),
    ("median_err_s", "claude-sonnet-5.5"): (-8, -20, "right"), ("median_err_s", "claude-opus-5.5"): (0, 14, "center"),
    ("median_err_s", "gpt-6-luna"): (0, -22, "center"), ("median_err_s", "deepseek-v4.1-flash"): (-8, 10, "right"),
    ("mae_s", "lynxhorizon-1 flash"): (-10, 6, "right"), ("mae_s", "lynxhorizon-1 pro ep1"): (0, 12, "center"),
    ("mae_s", "deepseek-v4.1-flash"): (-12, -20, "right"), ("mae_s", "claude-sonnet-5.5"): (0, -22, "center"),
    ("mae_s", "kimi-k3.1-pro"): (0, 12, "center"), ("mae_s", "gpt-6-luna"): (0, 12, "center"),
}


def pareto(res):
    pts = flops_points(res)
    fig, axes = plt.subplots(1, 2, figsize=(14, 5.6), sharex=True)
    for ax, (key, label) in zip(axes, (("median_err_s", "Median ETA error (s)"), ("mae_s", "Mean ETA error (s)"))):
        full = []
        for m, (lo, hi) in pts.items():
            r = res[m]
            y, n = r[key], r.get("n", 100)
            partial = n < 100
            c = COL[m]
            if hi > lo * 1.01:
                ax.plot([lo, hi], [y, y], color=c, lw=3, solid_capstyle="round", alpha=0.85, zorder=3)
                for xe in (lo, hi):
                    ax.plot([xe, xe], [y - 0.35, y + 0.35] if key == "median_err_s" else [y - 1.2, y + 1.2],
                            color=c, lw=1.6, zorder=3)
            xm = math.sqrt(lo * hi)
            ax.scatter([xm], [y], s=95, color=SURF if partial else c, edgecolor=c, linewidth=2,
                       zorder=5, marker="D" if hi > lo * 1.01 else "o")
            dx, dy, ha = OFFS.get((key, m), (0, 11, "center"))
            ax.annotate(m + (f" (n={n}, partial)" if partial else ""), (xm, y), xytext=(dx, dy),
                        textcoords="offset points", ha=ha, fontsize=8.5, color=INK)
            if not partial:
                full.append((xm, y))
        full.sort()
        front, best = [], math.inf
        for x, y in full:
            if y < best:
                front.append((x, y))
                best = y
        ax.step(*zip(*front), where="post", color=INK, lw=1.4, ls=(0, (5, 3)), zorder=2)
        ax.plot(*zip(*front), color=INK, lw=0, marker="o", ms=3, zorder=2)
        ax.set_xscale("log")
        ax.set_xlabel("Inference FLOPs per query  (2 x N_active x (T_in + T_out), log scale)")
        ax.set_ylabel(label + "  (lower is better)")
        ax.set_title("Median error" if key == "median_err_s" else "Mean error (tail-skewed)", fontsize=11)
        ax.margins(x=0.14, y=0.16)
    handles = [Line2D([], [], color=INK, lw=1.4, ls=(0, (5, 3)), label="Pareto frontier (full 100-row runs)"),
               Line2D([], [], color=MUTED, lw=3, label="Bar = est. active-param range (closed models)"),
               Line2D([], [], marker="D", color=MUTED, lw=0, label="Diamond = geometric midpoint of range"),
               Line2D([], [], marker="o", mfc=SURF, mec=MUTED, mew=2, lw=0, label="Hollow = partial run, not on frontier")]
    fig.legend(handles=handles, loc="lower center", ncol=4, fontsize=8.5, bbox_to_anchor=(0.5, -0.06))
    fig.text(0.012, -0.13,
             "T_in = 312 uncached trace tokens; T_out = measured output + thinking tokens per query. Full harness prompts (11k OpenCode, 68k Claude Code) "
             "are logged separately. Active params: lynxhorizon-1 lite ~1e10 FLOPs total; DeepSeek 8B in / 16B out; Kimi 104B; closed models are estimates "
             "(Luna 8-30B, Sonnet 30-100B, Opus 100-300B). typical/stats are lookups (~0 FLOPs) and are omitted. gemini-4-neon pending.",
             fontsize=7.6, color=MUTED, wrap=True)
    finish(fig, "1_pareto_compute_frontier.png", "The inference-compute frontier",
           "Accuracy vs FLOPs per query on the same 100-row stratified slice (seed 1). lynxhorizon-1 pro Ep1 and Ep2 are separate dots.")


# --- 2. Loss curve --------------------------------------------------------------------------
def loss_curve():
    loss = np.array([json.loads(l)["loss"] for l in (D / "rwkv/loss_data.jsonl").open(encoding="utf-8")])
    steps = np.arange(len(loss))
    k = 60
    sm = np.convolve(loss, np.ones(k) / k, mode="valid")
    fig, ax = plt.subplots(figsize=(10, 4.8))
    ax.plot(steps, loss, color=COL["lynxhorizon-1 pro ep1"], lw=0.6, alpha=0.25, label="per-step loss")
    ax.plot(steps[k - 1:], sm, color=COL["lynxhorizon-1 pro ep1"], lw=2.2, label=f"{k}-step rolling mean")
    ax.axvline(EPOCH_STEP, color=INK, lw=1.2, ls=(0, (5, 3)))
    ax.text(EPOCH_STEP + 60, 3.2, "Epoch 1 → Epoch 2", fontsize=9, color=INK, va="top")
    ax.scatter([0, len(loss) - 1], [loss[0], loss[-1]], color=COL["lynxhorizon-1 pro ep2"], zorder=5, s=40)
    ax.annotate(f"{loss[0]:.3f}", (0, loss[0]), xytext=(8, -4), textcoords="offset points", fontsize=9)
    ax.annotate(f"{loss[-1]:.3f}", (len(loss) - 1, loss[-1]), xytext=(-8, 14), textcoords="offset points",
                fontsize=9, ha="right")
    ax.set_xlabel("Training step")
    ax.set_ylabel("Cross-entropy loss")
    ax.set_xlim(0, N_TRAIN_STEPS * 1.03)
    ax.set_yscale("log")
    ax.set_ylim(0.1, 5)
    ax.set_yticks([0.1, 0.2, 0.5, 1, 2, 5])
    ax.set_yticklabels(["0.1", "0.2", "0.5", "1", "2", "5"])
    ax.legend(loc="upper right", fontsize=9)
    finish(fig, "2_lynxhorizon_pro_loss_curve.png", "lynxhorizon-1 pro training loss",
           f"{N_TRAIN_STEPS:,} steps over 2 epochs; loss falls from ~3.2 to ~0.14. Dashed line marks the epoch boundary.")


# --- 3. Error by stage ----------------------------------------------------------------------
def by_stage(res):
    groups = [("Open and local models", ["typical", "stats", "lynxhorizon-1 lite", "lynxhorizon-1 flash", "lynxhorizon-1 pro ep1", "lynxhorizon-1 pro ep2"]),
              ("Frontier CLIs (official harnesses)", ["deepseek-v4.1-flash", "kimi-k3.1-pro", "gpt-6-luna",
                                                      "claude-sonnet-5.5", "claude-opus-5.5"])]
    fig, axes = plt.subplots(1, 2, figsize=(15, 5.4), sharey=True, gridspec_kw={"width_ratios": [6, 5]})
    for ax, (title, models) in zip(axes, groups):
        w = 0.8 / len(models)
        for i, m in enumerate(models):
            vals = [res[m]["by_stage"].get(s, {}).get("mae_tokens", np.nan) for s in STAGES]
            partial = res[m].get("n", 100) < 100
            xs = np.arange(len(STAGES)) - 0.4 + w * (i + 0.5)
            ax.bar(xs, vals, w * 0.88, color=COL[m], hatch="///" if partial else None,
                   edgecolor=SURF if not partial else INK, linewidth=0.6,
                   label=m + (f" (n={res[m]['n']})" if partial else ""))
        ax.set_xticks(range(len(STAGES)))
        ax.set_xticklabels([f"{s}\n(n={res['lynxhorizon-1 lite']['by_stage'][s]['count']})" for s in STAGES])
        ax.set_title(title, fontsize=11)
        ax.legend(fontsize=8.2, ncol=3, loc="upper center", bbox_to_anchor=(0.5, -0.16))
        ax.grid(axis="x", visible=False)
    axes[0].set_ylabel("Mean absolute token error  (lower is better)")
    # Call out the early-turn win.
    e1 = res["lynxhorizon-1 pro ep1"]["by_stage"]["early"]["mae_tokens"]
    axes[0].annotate("lynxhorizon-1 pro ep1 leads\nthe local models on early turns", (1 - 0.4 + 0.8 / 6 * 4.5, e1),
                     xytext=(1.45, 5600), fontsize=8.5, color=INK, ha="center",
                     arrowprops=dict(arrowstyle="-", color=MUTED, lw=1))
    axes[1].text(0.5, -0.36, "Opus hatched = partial run (cold_start + early rows only)", transform=axes[1].transAxes,
                 fontsize=8, color=MUTED, va="top", ha="center")
    finish(fig, "3_error_by_turn_stage.png", "Error by turn stage",
           "Mean absolute error in remaining output tokens, by how far into the session the prediction is made (100-row stratified slice).")


# --- 4. CDF + coverage ----------------------------------------------------------------------
def cdf_cov():
    c = json.loads((D / "lite_cdf_5104.json").read_text(encoding="utf-8"))
    e = np.sort(np.array(c["errs_s"]))
    y = np.arange(1, len(e) + 1) / len(e)
    fig, (a1, a2) = plt.subplots(1, 2, figsize=(13, 5), gridspec_kw={"width_ratios": [2.2, 1]})
    a1.plot(np.maximum(e, 0.1), y * 100, color=COL["lynxhorizon-1 lite"], lw=2.4)
    for q, lab in ((50, "p50"), (75, "p75"), (90, "p90")):
        v = float(np.percentile(e, q))
        a1.plot([0.1, v], [q, q], color=MUTED, lw=0.9, ls=":")
        a1.plot([v, v], [0, q], color=MUTED, lw=0.9, ls=":")
        a1.scatter([v], [q], color=COL["lynxhorizon-1 lite"], s=45, zorder=5)
        a1.annotate(f"{lab}: {v:.1f}s", (v, q), xytext=(-8, -16) if q == 75 else (8, -14), ha="right" if q == 75 else "left", textcoords="offset points", fontsize=9)
    a1.axvline(float(e.mean()), color=COL["claude-opus-5.5"], lw=1.2, ls=(0, (5, 3)))
    a1.text(float(e.mean()) * 1.08, 30, f"mean {e.mean():.1f}s\n(dragged right by the tail)", fontsize=8.5,
            color=COL["claude-opus-5.5"])
    a1.set_xscale("log")
    a1.set_xlim(0.5, e.max() * 1.1)
    a1.set_ylim(0, 100)
    a1.set_xlabel("Absolute ETA error (s, log scale)")
    a1.set_ylabel("% of ticks with error ≤ x")
    a1.set_title("Error CDF: lynxhorizon-1 lite, 5,104 held-out ticks", fontsize=11)

    labels = ["ETA band\n[low, high] s", "Token band\n[low, high] tokens"]
    obs = [c["eta_band_coverage"] * 100, c["tok_band_coverage"] * 100]
    cols = [COL["lynxhorizon-1 lite"], COL["lynxhorizon-1 pro ep1"]]
    a2.bar(labels, obs, 0.55, color=cols)
    a2.axhline(60, color=INK, lw=1.2, ls=(0, (5, 3)))
    a2.text(-0.45, 61.5, "60% nominal", fontsize=8.5, ha="left")
    for i, v in enumerate(obs):
        a2.text(i, v + 1.5, f"{v:.1f}%", ha="center", fontsize=11, fontweight="bold")
    a2.set_ylim(0, 100)
    a2.set_ylabel("% of real outcomes inside the band")
    a2.set_title("Interval coverage", fontsize=11)
    a2.grid(axis="x", visible=False)
    finish(fig, "4_error_cdf_coverage.png", "lynxhorizon-1 lite: error tail and calibration",
           "Half of all ticks land within 24s; the 93s mean comes from a few long debugging spirals. Bands are under-covered vs the 60% target.")


def main():
    res = load()
    pareto(res)
    loss_curve()
    by_stage(res)
    cdf_cov()


if __name__ == "__main__":
    main()
