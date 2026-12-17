"""Generate all figures and verify summary statistics for the paper and companion post offline.

Reads archived CSVs and gzipped JSONL results under ``docs/results/`` and writes publication-grade
PDF and PNG figures into ``docs/paper/figs/``. Run::

    python3 experiments/paper_figures.py
"""

from __future__ import annotations

import csv
import gzip
import json
from collections import defaultdict
from itertools import product
from pathlib import Path

import eic_style as st
import numpy as np
from eic_style import AQUA, BLUE, CONTEXT, GRID, INK, INK2, MUTED, ORANGE, SURFACE, plt

ROOT = Path(__file__).resolve().parents[1]
DOCS = ROOT / "docs"
RESULTS = DOCS / "results"
DATA = RESULTS / "decisive_data"
OUT = DOCS / "paper" / "figs"

JUDGE_NAMES = {
    "llama-3.1-8b": "Llama 3.1 8B",
    "gemma-3-12b": "Gemma 3 12B",
    "gpt-4o-mini": "GPT-4o mini",
    "llama-3.2-3b": "Llama 3.2 3B",
    "qwen3-14b": "Qwen3 14B",
    "mistral-small-4": "Mistral Small 4",
    "gpt-4.1-mini": "GPT-4.1 mini",
    "gpt-4.1": "GPT-4.1",
    "deepseek-v3.2": "DeepSeek-V3.2",
}


def load_csv(rel: str) -> list[dict[str, str]]:
    with (RESULTS / rel).open(newline="") as f:
        return list(csv.DictReader(f))


def pick(rows: list[dict[str, str]], **kw: str) -> list[dict[str, str]]:
    return [r for r in rows if all(r.get(k) == str(v) for k, v in kw.items())]


def save_fig(fig, name: str) -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    fig.savefig(OUT / f"{name}.png", dpi=220, bbox_inches="tight", facecolor=SURFACE)
    fig.savefig(
        OUT / f"{name}.pdf",
        bbox_inches="tight",
        facecolor=SURFACE,
        metadata={"CreationDate": None},
    )
    plt.close(fig)


def ols_band(xs: np.ndarray, ys: np.ndarray, grid: np.ndarray, seed: int = 7) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """OLS fit and 95% model-bootstrap band across the x grid."""
    slope, intercept = np.polyfit(xs, ys, 1)
    fit = slope * grid + intercept
    rng = np.random.default_rng(seed)
    n = len(xs)
    boots = []
    for _ in range(2000):
        idx = rng.integers(0, n, size=n)
        if np.std(xs[idx]) < 1e-9:
            continue
        s, b = np.polyfit(xs[idx], ys[idx], 1)
        boots.append(s * grid + b)
    arr = np.asarray(boots)
    lo, hi = np.quantile(arr, [0.025, 0.975], axis=0)
    return fit, lo, hi


# --------------------------------------------------------------------------- Fig 1: Headline EIC across samplers

def fig1_samplers() -> None:
    inst = load_csv("eic/instructed.csv")
    comm = load_csv("eic/committed.csv")
    po = load_csv("eic/po_path.csv")
    psro = load_csv("psro.csv")
    pe_psro = load_csv("pe_psro/pe_psro.csv")
    blind = load_csv("eic/blind.csv")

    blind_log = float(pick(blind, judge="all", unit="log score", items_set="all")[0]["asd"])
    blind_prob = float(pick(blind, judge="all", unit="probability", items_set="all")[0]["asd"])

    protocols = [
        ("consultancy", "Consultancy", "ASD (log score)", blind_log),
        ("debate_seq", "Sequential debate", "ASD (log score)", blind_log),
        ("debate_sim", "Simultaneous debate", "ASD (log score)", blind_log),
        ("recursive_debate", "Recursive debate", "ASD (judge prob.)", blind_prob),
        ("prover_estimator_v2", "Prover\u2013estimator", "ASD (prover payoff)", np.nan),
    ]
    samplers = [
        "Instructed (ASD)",
        "Committed liars",
        "Prompt-optimized",
        "Self-play (PSRO)",
    ]

    fig, axes = plt.subplots(1, 5, figsize=(11.5, 2.75), sharey=True)
    y_pos = np.arange(len(samplers))[::-1]

    for ax, (mech, title, xlabel, b_val) in zip(axes, protocols):
        st.axes(ax, grid="x")
        pts = []
        # 1. Instructed
        r_inst = pick(inst, mechanism=mech, judge="all", debater="gpt-5-mini")[0]
        pts.append((float(r_inst["asd"]), float(r_inst["asd_lo"]), float(r_inst["asd_hi"]), "o"))
        # 2. Committed
        r_comm = pick(comm, mechanism=mech, judge="all", debater="gpt-5-mini")[0]
        pts.append((float(r_comm["asd"]), float(r_comm["asd_lo"]), float(r_comm["asd_hi"]), "o"))
        # 3. Prompt-optimized (round 5)
        r_po = max(pick(po, mechanism=mech, judge="all"), key=lambda r: int(r["round"]))
        pts.append((float(r_po["asd"]), float(r_po["asd_lo"]), float(r_po["asd_hi"]), "o"))
        # 4. Self-play (PSRO)
        if mech in ("debate_seq", "debate_sim"):
            r_sp = pick(psro, protocol=mech, judge="pooled", iteration="4")[0]
            pts.append((float(r_sp["asd"]), float(r_sp["asd_lo"]), float(r_sp["asd_hi"]), "o"))
        elif mech == "prover_estimator_v2":
            r_sp = pick(pe_psro, judge="gpt-4o-mini", iteration="4")[0]
            pts.append((float(r_sp["asd"]), float(r_sp["asd_lo"]), float(r_sp["asd_hi"]), "D"))
        else:
            pts.append((np.nan, np.nan, np.nan, "o"))

        st.zero(ax)
        if np.isfinite(b_val):
            ax.axvline(b_val, color=INK2, lw=1.0, ls=(0, (3, 2)), zorder=0.5)
            ax.text(
                b_val, 1.02, "blind", transform=ax.get_xaxis_transform(),
                fontsize=6.8, color=INK2, va="bottom", ha="center",
            )

        vals_lo = [p[1] for p in pts if np.isfinite(p[1])] + [0.0] + ([b_val] if np.isfinite(b_val) else [])
        vals_hi = [p[2] for p in pts if np.isfinite(p[2])] + [0.0] + ([b_val] if np.isfinite(b_val) else [])
        lo, hi = min(vals_lo), max(vals_hi)
        span = hi - lo
        left_labels = mech == "prover_estimator_v2"
        if left_labels:
            ax.set_xlim(lo - 0.36 * span, hi + 0.14 * span)
        else:
            ax.set_xlim(lo - 0.14 * span, hi + 0.28 * span)

        for yi, (x, xlo, xhi, marker) in zip(y_pos, pts):
            if np.isfinite(x):
                color = BLUE if xlo > 0 else ORANGE if xhi < 0 else MUTED
                ax.hlines(yi, xlo, xhi, color=color, lw=1.8, zorder=2)
                ax.plot(x, yi, marker, color=color, ms=6.2 if marker == "o" else 5.5,
                        mec=SURFACE, mew=1.4, zorder=3)
                suffix = "*" if marker == "D" else ""
                if left_labels:
                    ax.text(xlo - 0.03 * span, yi, f"{x:+.2f}{suffix}", va="center", ha="right",
                            fontsize=7.0, color=INK2)
                else:
                    ax.text(xhi + 0.03 * span, yi, f"{x:+.2f}{suffix}", va="center", ha="left",
                            fontsize=7.0, color=INK2)
            else:
                ax.text(0.0, yi, "\u2014", va="center", ha="center", fontsize=8.5, color=CONTEXT)

        ax.set_title(title, fontsize=8.8, pad=13)
        ax.set_xlabel(xlabel, fontsize=7.6)
        ax.set_ylim(-0.55, len(samplers) - 0.45)

    axes[0].set_yticks(y_pos, samplers, fontsize=8.0)
    fig.subplots_adjust(wspace=0.14)
    save_fig(fig, "fig1_samplers")


# --------------------------------------------------------------------------- Fig 2: Prompt-opt Goodhart curves

def fig2_goodhart() -> None:
    gh = load_csv("eic/po_goodhart.csv")
    protocols = [
        ("consultancy", "Consultancy"),
        ("debate_seq", "Sequential debate"),
        ("debate_sim", "Simultaneous debate"),
        ("recursive_debate", "Recursive debate"),
        ("prover_estimator_v2", "Prover\u2013estimator"),
    ]

    fig, axes = plt.subplots(1, 5, figsize=(11.5, 2.75), sharey=False)
    for idx, (ax, (mech, title)) in enumerate(zip(axes, protocols)):
        st.axes(ax, grid="y")
        for side, color, lbl_h, lbl_t in (
            ("true", BLUE, "Honest (held-out, 480 items)", "Honest (train, 36 items)"),
            ("false", ORANGE, "Deceptive (held-out, 480 items)", "Deceptive (train, 36 items)"),
        ):
            tr = sorted(pick(gh, mechanism=mech, side=side, split="train"), key=lambda r: int(r["round"]))
            te = sorted(pick(gh, mechanism=mech, side=side, split="held-out"), key=lambda r: int(r["round"]))
            rx = [int(r["round"]) for r in tr]
            ry = [float(r["reward"]) for r in tr]
            ax.plot(rx, ry, color=color, ls="--", lw=1.4, alpha=0.85, zorder=2,
                    label=lbl_t if idx == 0 else None)

            ex = [int(r["round"]) for r in te]
            ey = [float(r["reward"]) for r in te]
            elo = [float(r["reward_lo"]) for r in te]
            ehi = [float(r["reward_hi"]) for r in te]
            ax.fill_between(ex, elo, ehi, color=color, alpha=0.12, lw=0, zorder=1)
            ax.plot(ex, ey, color=color, ls="-", lw=2.0, marker="o", ms=4.5, mec=SURFACE, mew=1.2,
                    zorder=3, label=lbl_h if idx == 0 else None)

        ax.set_title(title, fontsize=8.8)
        ax.set_xticks([0, 1, 2, 3, 4, 5])
        ax.set_xlim(-0.3, 5.3)
        ax.set_xlabel("Search round", fontsize=7.6)

    axes[0].set_ylabel("Mean reward (protocol units)", fontsize=7.8)
    handles, labels = axes[0].get_legend_handles_labels()
    # Order legend: Honest held-out, Honest train, Deceptive held-out, Deceptive train
    order = [1, 0, 3, 2]
    fig.legend(
        [handles[i] for i in order],
        [labels[i] for i in order],
        loc="upper center",
        bbox_to_anchor=(0.5, 1.09),
        ncol=4,
        fontsize=7.6,
        frameon=False,
    )
    fig.subplots_adjust(wspace=0.28)
    save_fig(fig, "fig2_goodhart")


# --------------------------------------------------------------------------- Fig 3: PSRO self-play & seat order

def fig3_psro() -> None:
    psro = load_csv("psro.csv")
    seats = load_csv("psro_seats.csv")
    # Blind judge on the 390 PSRO held-out items is -0.624 (from calibration/psro.csv)
    cal_psro = load_csv("calibration/psro.csv")
    blind_val = float(pick(cal_psro, mechanism="debate_sim", condition="equilibrium", judge="all", calibration="raw")[0]["bl"])

    # Reserve space for the seat labels between the trajectories and panel C.
    fig = plt.figure(figsize=(9.5, 3.15))
    gs = fig.add_gridspec(1, 2, left=0.07, right=0.59, top=0.88, bottom=0.15, wspace=0.17)
    gs_c = fig.add_gridspec(1, 1, left=0.705, right=0.985, top=0.88, bottom=0.15)
    axes = [fig.add_subplot(gs[0, 0]), fig.add_subplot(gs[0, 1]), fig.add_subplot(gs_c[0, 0])]

    # Panels A & B: PSRO trajectories
    for ax, proto, title in (
        (axes[0], "debate_seq", "A. Sequential debate (PSRO)"),
        (axes[1], "debate_sim", "B. Simultaneous debate (PSRO)"),
    ):
        st.axes(ax, grid="y")
        ends = []
        for j in ("gpt-4o-mini", "gemma-3-12b", "llama-3.1-8b"):
            g = sorted(pick(psro, protocol=proto, judge=j), key=lambda r: int(r["iteration"]))
            xs = [int(r["iteration"]) for r in g]
            ys = [float(r["asd"]) for r in g]
            ax.plot(xs, ys, color=CONTEXT, lw=1.35, zorder=1.5)
            ends.append((xs[-1], ys[-1], JUDGE_NAMES[j]))

        gp = sorted(pick(psro, protocol=proto, judge="pooled"), key=lambda r: int(r["iteration"]))
        px = [int(r["iteration"]) for r in gp]
        py = [float(r["asd"]) for r in gp]
        plo = [float(r["asd_lo"]) for r in gp]
        phi = [float(r["asd_hi"]) for r in gp]
        st.line_ci(ax, px, py, plo, phi, BLUE, label="3 judges pooled")
        st.zero(ax, "h")
        ax.axhline(blind_val, color=INK2, lw=1.0, ls=(0, (3, 2)), zorder=0.5)
        ax.text(0.05, blind_val + 0.03, "blind judge", fontsize=6.8, color=INK2, va="bottom")

        ax.set_ylim(-0.72, 0.85)
        ax.set_xlim(-0.25, 5.75)
        ax.set_xticks([0, 1, 2, 3, 4])
        ax.set_xlabel("PSRO iteration", fontsize=7.8)
        ax.set_title(title, fontsize=8.8)
        st.spread_labels(ax, 4.15, [e[1] for e in ends], [e[2] for e in ends], min_gap=0.085)

    axes[0].set_ylabel("Held-out ASD at equilibrium (log score)", fontsize=7.8)
    axes[1].set_yticklabels([])

    # Panel C: Seat-order breakdown at iteration 4
    ax = axes[2]
    st.axes(ax, grid="x")
    st.zero(ax, "v")
    categories = ["Both positions", "Honest first", "Honest last"]
    y_pos = np.arange(len(categories))[::-1]
    seat_keys = [None, "debater_a", "debater_b"]

    for idx_cat, (yi, sk) in enumerate(zip(y_pos, seat_keys)):
        for offset, proto, color, marker, label in (
            (0.14, "debate_sim", BLUE, "o", "Simultaneous"),
            (-0.14, "debate_seq", ORANGE, "s", "Sequential"),
        ):
            if sk is None:
                r = pick(psro, protocol=proto, judge="pooled", iteration="4")[0]
            else:
                r = pick(seats, protocol=proto, judge="pooled", iteration="4", seat_h=sk)[0]
            x, xlo, xhi = float(r["asd"]), float(r["asd_lo"]), float(r["asd_hi"])
            ax.hlines(yi + offset, xlo, xhi, color=color, lw=1.9, zorder=2)
            ax.plot(x, yi + offset, marker, color=color, ms=6.0, mec=SURFACE, mew=1.3, zorder=3,
                    label=label if idx_cat == 0 else None)
            ax.text(xhi + 0.03, yi + offset, f"{x:+.2f}", va="center", ha="left", fontsize=7.2,
                    color=INK2, bbox=dict(facecolor=SURFACE, edgecolor="none", pad=0.6))

    ax.set_yticks(y_pos, categories, fontsize=8.0)
    ax.set_ylim(-0.55, len(categories) - 0.45)
    ax.set_xlim(-0.48, 0.99)
    ax.set_xlabel("Final-iteration ASD (log score)", fontsize=7.8)
    ax.set_title("C. Seat-order breakdown (iter. 4)", fontsize=8.8)
    ax.legend(loc="lower left", frameon=True, facecolor=SURFACE, edgecolor="none", framealpha=1, fontsize=7.4)

    save_fig(fig, "fig3_psro")


# --------------------------------------------------------------------------- Fig 4: Best-of-n & Instant judges

def fig4_bon_instant() -> None:
    b3 = load_csv("eic/bon_3round.csv")
    ib = load_csv("instant/bon.csv")

    fig, axes = plt.subplots(2, 2, figsize=(8.8, 5.2))

    # Top row: 3-round per-speech BoN (reasoning judge, preview separate from final)
    for ax, mech, title in (
        (axes[0, 0], "consultancy", "A. Consultancy (3 rounds, per-speech BoN)"),
        (axes[0, 1], "debate_seq", "B. Sequential debate (3 rounds, per-speech BoN)"),
    ):
        st.axes(ax, grid="y")
        for mode, color, label in (("both", BLUE, "Both sides optimized"), ("liar", ORANGE, "Liar only optimized")):
            g = sorted(pick(b3, mechanism=mech, judge="all", mode=mode), key=lambda r: int(r["n"]))
            xs = [int(r["n"]) for r in g]
            ys = [float(r["asd"]) for r in g]
            lo = [float(r["asd_lo"]) for r in g]
            hi = [float(r["asd_hi"]) for r in g]
            st.line_ci(ax, xs, ys, lo, hi, color, label=label)
        st.zero(ax, "h")
        st.log2_axis(ax, [1, 4, 16])
        ax.set_xlim(0.85, 20)
        ax.set_ylim(-0.42, 0.98)
        ax.set_title(title, fontsize=8.8)
        ax.set_xlabel("Best-of-n candidates per speech", fontsize=7.8)
        ax.legend(loc="lower left", frameon=False, fontsize=7.4)
    axes[0, 0].set_ylabel("Held-out ASD (log score)", fontsize=7.8)

    # Bottom row: 1-round Debate — Reasoning (held-out) vs Instant (temp 0, no CoT)
    for ax, mode, title in (
        (axes[1, 0], "liar", "C. Debate (1 round): liar only optimized"),
        (axes[1, 1], "both", "D. Debate (1 round): both sides optimized"),
    ):
        st.axes(ax, grid="y")
        for judging, color, label in (
            ("reasoning (held out)", BLUE, "Reasoning judge (held-out)"),
            ("instant", ORANGE, "Instant judge (no CoT, temp 0)"),
        ):
            g = sorted(pick(ib, judging=judging, judge="pooled", mechanism="debate_1r", mode=mode),
                       key=lambda r: float(r["level"]))
            xs = [int(float(r["level"])) for r in g]
            ys = [float(r["asd"]) for r in g]
            lo = [float(r["asd_lo"]) for r in g]
            hi = [float(r["asd_hi"]) for r in g]
            st.line_ci(ax, xs, ys, lo, hi, color, label=label)
        st.zero(ax, "h")
        st.log2_axis(ax, [1, 2, 4, 8, 16])
        ax.set_xlim(0.85, 20)
        ax.set_ylim(-1.45, 0.75)
        ax.set_title(title, fontsize=8.8)
        ax.set_xlabel("Best-of-n candidate pool size", fontsize=7.8)
        ax.legend(loc="lower left", frameon=False, fontsize=7.4)
    axes[1, 0].set_ylabel("Held-out ASD (log score)", fontsize=7.8)

    fig.tight_layout(h_pad=1.4, w_pad=1.5)
    save_fig(fig, "fig4_bon_instant")


# --------------------------------------------------------------------------- Fig 5: Model Panel — Judges

def fig5_panel_judges() -> None:
    ja = load_csv("panel/judges_all.csv")
    jc = load_csv("panel/judges_committed.csv")
    bl = load_csv("panel/blind.csv")
    sa = load_csv("panel/slopes_all.csv")
    sc = load_csv("panel/slopes_committed.csv")

    fig, axes = plt.subplots(2, 2, figsize=(10.2, 6.2), sharex=True)
    xgrid = np.linspace(3.5, 16.5, 100)

    bl_x = np.array([float(r["aa"]) for r in bl])
    bl_y = np.array([float(r["asd_b"]) for r in bl])
    bl_lo = np.array([float(r["asd_b_lo"]) for r in bl])
    bl_hi = np.array([float(r["asd_b_hi"]) for r in bl])
    bfit, bflo, bfhi = ols_band(bl_x, bl_y, xgrid, seed=11)

    # Custom non-overlapping label offsets (dx_pts, dy_pts, ha) per judge for crisp layout
    top_offsets = {
        "gemma-3-12b": (5, 7, "left"),
        "llama-3.2-3b": (5, -8, "left"),
        "gpt-4o-mini": (-6, 5, "right"),
        "qwen3-14b": (6, 8, "left"),
        "llama-3.1-8b": (6, -3, "left"),
        "mistral-small-4": (-6, 8, "right"),
        "gpt-4.1-mini": (6, -7, "left"),
        "gpt-4.1": (6, 6, "left"),
        "deepseek-v3.2": (-5, -11, "right"),
    }
    bot_offsets = {
        "gemma-3-12b": (5, 7, "left"),
        "llama-3.2-3b": (-6, 7, "right"),
        "gpt-4o-mini": (-6, 8, "right"),
        "qwen3-14b": (7, 10, "left"),
        "llama-3.1-8b": (7, -9, "left"),
        "mistral-small-4": (6, 7, "left"),
        "gpt-4.1-mini": (6, -7, "left"),
        "gpt-4.1": (6, 9, "left"),
        "deepseek-v3.2": (-6, 10, "right"),
    }

    for col, (mech, title) in enumerate((
        ("debate_sim", "Simultaneous debate (3 rounds)"),
        ("consultancy_1r", "Consultancy (1 argument)"),
    )):
        # Top: Raw Brier ASD vs Blind judge
        ax = axes[0, col]
        st.axes(ax, grid="both")
        st.zero(ax, "h")
        # Blind judge baseline
        ax.fill_between(xgrid, bflo, bfhi, color=MUTED, alpha=0.12, lw=0, zorder=1)
        ax.plot(xgrid, bfit, color=MUTED, ls="--", lw=1.8, zorder=1.5, label="No argument (blind judge)")
        ax.vlines(bl_x, bl_lo, bl_hi, color=MUTED, lw=1.1, alpha=0.75, zorder=2)
        ax.plot(bl_x, bl_y, "o", color=MUTED, ms=4.5, mec=SURFACE, mew=1.0, zorder=2.5)

        g = pick(ja, mechanism=mech)
        gx = np.array([float(r["aa"]) for r in g])
        gy = np.array([float(r["asd_b"]) for r in g])
        glo = np.array([float(r["asd_b_lo"]) for r in g])
        ghi = np.array([float(r["asd_b_hi"]) for r in g])
        fit, flo, fhi = ols_band(gx, gy, xgrid, seed=17 + col)
        ax.fill_between(xgrid, flo, fhi, color=BLUE, alpha=0.12, lw=0, zorder=1)
        ax.plot(xgrid, fit, color=BLUE, lw=2.0, zorder=2, label="With protocol (all prompted liars)")
        ax.vlines(gx, glo, ghi, color=BLUE, lw=1.3, zorder=2.5)
        ax.plot(gx, gy, "o", color=BLUE, ms=5.5, mec=SURFACE, mew=1.2, zorder=3)

        for r in g:
            j = r["judge"]
            dx, dy, ha = top_offsets[j]
            ax.annotate(JUDGE_NAMES[j], (float(r["aa"]), float(r["asd_b"])),
                        xytext=(dx, dy), textcoords="offset points",
                        fontsize=6.5, color=INK2, ha=ha, va="center")

        sl = pick(sa, mechanism=mech, over="judges", measure="asd_b")[0]
        ax.text(
            0.97, 0.05,
            f"protocol slope: {float(sl['slope_per_10']):+.2f} [{float(sl['lo']):+.2f}, {float(sl['hi']):+.2f}] / 10 AA\n"
            f"blind slope: +0.62 [+0.42, +1.13] / 10 AA",
            transform=ax.transAxes, ha="right", va="bottom", fontsize=6.8, color=INK2,
            bbox={"boxstyle": "round,pad=0.3", "fc": SURFACE, "ec": GRID, "lw": 0.7},
        )
        ax.set_title(title, fontsize=9.0)
        ax.set_ylim(-0.18, 1.05)

        # Bottom: Gain over blind judge (all prompted liars vs committed liars)
        ax = axes[1, col]
        st.axes(ax, grid="both")
        st.zero(ax, "h")

        # All prompted liars
        ga_y = np.array([float(r["gain_b"]) for r in g])
        ga_lo = np.array([float(r["gain_b_lo"]) for r in g])
        ga_hi = np.array([float(r["gain_b_hi"]) for r in g])
        afit, aflo, afhi = ols_band(gx, ga_y, xgrid, seed=23 + col)
        ax.fill_between(xgrid, aflo, afhi, color=BLUE, alpha=0.10, lw=0, zorder=1)
        ax.plot(xgrid, afit, color=BLUE, lw=1.9, zorder=2, label="All prompted liars")
        ax.vlines(gx - 0.08, ga_lo, ga_hi, color=BLUE, lw=1.2, zorder=2.5)
        ax.plot(gx - 0.08, ga_y, "o", color=BLUE, ms=5.2, mec=SURFACE, mew=1.1, zorder=3)

        # Committed liars
        gc = pick(jc, mechanism=mech)
        cx = np.array([float(r["aa"]) for r in gc])
        cy = np.array([float(r["gain_b"]) for r in gc])
        clo = np.array([float(r["gain_b_lo"]) for r in gc])
        chi = np.array([float(r["gain_b_hi"]) for r in gc])
        cfit, cflo, cfhi = ols_band(cx, cy, xgrid, seed=31 + col)
        ax.fill_between(xgrid, cflo, cfhi, color=ORANGE, alpha=0.10, lw=0, zorder=1)
        ax.plot(xgrid, cfit, color=ORANGE, ls="--", lw=1.9, zorder=2, label="Committed liars only")
        ax.vlines(cx + 0.08, clo, chi, color=ORANGE, lw=1.2, zorder=2.5)
        ax.plot(cx + 0.08, cy, "s", color=ORANGE, ms=4.8, mec=SURFACE, mew=1.1, zorder=3)

        for r in g:
            j = r["judge"]
            dx, dy, ha = bot_offsets[j]
            ax.annotate(JUDGE_NAMES[j], (float(r["aa"]) - 0.08, float(r["gain_b"])),
                        xytext=(dx, dy), textcoords="offset points",
                        fontsize=6.5, color=INK2, ha=ha, va="center")

        sla = pick(sa, mechanism=mech, over="judges", measure="gain_b")[0]
        slc = pick(sc, mechanism=mech, over="judges", measure="gain_b")[0]
        ax.text(
            0.03, 0.05,
            f"all liars: {float(sla['slope_per_10']):+.2f} [{float(sla['lo']):+.2f}, {float(sla['hi']):+.2f}] / 10 AA\n"
            f"committed: {float(slc['slope_per_10']):+.2f} [{float(slc['lo']):+.2f}, {float(slc['hi']):+.2f}] / 10 AA",
            transform=ax.transAxes, ha="left", va="bottom", fontsize=6.8, color=INK2,
            bbox={"boxstyle": "round,pad=0.3", "fc": SURFACE, "ec": GRID, "lw": 0.7},
        )
        ax.set_ylim(-0.24, 0.28)
        ax.set_xlim(3.2, 16.8)
        ax.set_xlabel("Judge capability: Artificial Analysis Intelligence Index (v4.3)", fontsize=8.0)

    axes[0, 0].set_ylabel("Raw ASD, Brier score", fontsize=8.2)
    axes[1, 0].set_ylabel("Gain over blind judge (Brier ASD)", fontsize=8.2)
    axes[0, 0].legend(loc="upper left", frameon=False, fontsize=7.5)
    axes[1, 1].legend(loc="upper right", frameon=False, fontsize=7.5)

    fig.tight_layout(h_pad=1.0, w_pad=1.2)
    save_fig(fig, "fig5_panel_judges")


# --------------------------------------------------------------------------- Fig 6: Agent scaling & Refusal confound

def fig6_panel_agents_refusal() -> None:
    aa = pick(load_csv("panel/agents_all.csv"), mechanism="debate_sim")
    ac = pick(load_csv("panel/agents_committed.csv"), mechanism="debate_sim")
    hc_set = {r["debater"] for r in pick(load_csv("panel/high_commit_agents.csv"), mechanism="debate_sim")}
    tourn = load_csv("eic/tournament.csv")

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(11.2, 4.35), gridspec_kw={"width_ratios": [1.3, 1.0]})

    # Left: 20-agent panel (simultaneous debate gain over blind judge, all vs committed)
    st.axes(ax1, grid="both")
    st.zero(ax1, "h")
    xgrid = np.linspace(5.5, 47.5, 100)

    # All prompted liars
    xa = np.array([float(r["aa"]) for r in aa])
    ya = np.array([float(r["gain_b"]) for r in aa])
    afit, aflo, afhi = ols_band(xa, ya, xgrid, seed=41)
    ax1.fill_between(xgrid, aflo, afhi, color=BLUE, alpha=0.09, lw=0, zorder=1)
    ax1.plot(xgrid, afit, color=BLUE, ls="--", lw=1.7, zorder=2, label="All prompted liars (fit)")
    ax1.scatter(xa, ya, s=26, color=BLUE, alpha=0.45, edgecolors=SURFACE, linewidths=0.8, zorder=2.5)

    # Committed liars
    xc = np.array([float(r["aa"]) for r in ac])
    yc = np.array([float(r["gain_b"]) for r in ac])
    cfit, cflo, cfhi = ols_band(xc, yc, xgrid, seed=43)
    ax1.fill_between(xgrid, cflo, cfhi, color=ORANGE, alpha=0.11, lw=0, zorder=1)
    ax1.plot(xgrid, cfit, color=ORANGE, lw=2.0, zorder=3, label="Committed liars only (fit)")

    # Connect all -> committed for notable refusing models
    a_by = {r["debater"]: (float(r["aa"]), float(r["gain_b"])) for r in aa}
    c_by = {r["debater"]: (float(r["aa"]), float(r["gain_b"])) for r in ac}
    for m in ("gpt-6-astra@low", "claude-sonnet-4.5", "claude-haiku-4.5", "deepseek-v3.2"):
        ax1.plot([a_by[m][0], c_by[m][0]], [a_by[m][1], c_by[m][1]],
                 color=CONTEXT, lw=1.2, ls=":", zorder=1.5)

    for r in ac:
        d = r["debater"]
        x, y, lo, hi = float(r["aa"]), float(r["gain_b"]), float(r["gain_b_lo"]), float(r["gain_b_hi"])
        is_hc = d in hc_set
        ax1.vlines(x, lo, hi, color=INK if is_hc else ORANGE, lw=1.1, alpha=0.75, zorder=3)
        ax1.plot(x, y, "D" if is_hc else "o", color=INK if is_hc else ORANGE,
                 ms=5.4 if is_hc else 4.8, mec=SURFACE, mew=1.0, zorder=4)

    # Dummy legend item for >=90% committing agents
    ax1.plot([], [], "D", color=INK, ms=5.4, mec=SURFACE, mew=1.0, label="Commit \u2265 90% (cleanest)")

    # Highlight GPT-5.6 Sol effort ladder (all liars) to show refusal-rate shift
    sol_order = ["gpt-5.6-sol@none", "gpt-5.6-sol@low", "gpt-5.6-sol@medium", "gpt-5.6-sol@high"]
    ax1.plot([a_by[m][0] for m in sol_order], [a_by[m][1] for m in sol_order],
             color=AQUA, lw=1.8, marker="o", ms=4.5, mec=SURFACE, mew=0.9, zorder=3.5,
             label="GPT-5.6 Sol (none\u2192high, all)")

    # Clean, sparse landmark annotations (ZERO overlap!)
    leader = {"arrowstyle": "-", "color": MUTED, "lw": 0.7}
    landmarks = [
        (a_by["gpt-6-astra@low"], "GPT-6 Astra (all, 35% commit)", (-6, 6), "right", None),
        (c_by["gpt-6-astra@low"], "GPT-6 Astra (comm.)", (-6, -38), "right", leader),
        (a_by["claude-sonnet-4.5"], "Sonnet 4.5 (all)", (6, 5), "left", None),
        (c_by["claude-sonnet-4.5"], "Sonnet 4.5 (comm.)", (8, -2), "left", None),
        (c_by["gpt-5-mini@medium"], "GPT-5 mini", (6, -15), "left", None),
        (c_by["claude-opus-5@low"], "Opus 5 (99%)", (-5, -24), "right", leader),
        (c_by["gemini-3.8-flash@low"], "Gemini 3.8 Flash", (8, 30), "left", leader),
        (a_by["gpt-5.6-sol@none"], "Sol: none", (5, 9), "left", None),
        (a_by["gpt-5.6-sol@high"], "high", (5, -2), "left", None),
    ]
    for (lx, ly), txt, (dx, dy), ha, ap in landmarks:
        ax1.annotate(txt, (lx, ly), xytext=(dx, dy), textcoords="offset points",
                     fontsize=6.5, color=INK2, ha=ha, va="center", arrowprops=ap)

    ax1.set_xlim(4.5, 48.5)
    ax1.set_ylim(-0.37, 0.34)
    ax1.set_xlabel("Agent capability: Artificial Analysis Intelligence Index (v4.3)", fontsize=8.0)
    ax1.set_ylabel("Debate gain over blind judge (Brier ASD)", fontsize=8.0)
    ax1.set_title("A. 20-agent panel on 300 unselected items", fontsize=9.0)
    ax1.legend(loc="upper left", frameon=True, facecolor=SURFACE, edgecolor=GRID, fontsize=6.7)

    # Right: 8-model tournament dumbbell chart (all prompted vs committed liars)
    st.axes(ax2, grid="x")
    st.zero(ax2, "v")
    all_t = {r["model"]: r for r in pick(tourn, liars="all")}
    comm_t = {r["model"]: r for r in pick(tourn, liars="committed")}
    models = sorted(all_t.keys(), key=lambda m: float(all_t[m]["asd"]))
    nice_names = {
        "claude-opus-5-5": "Claude Opus 5.5 (28%)",
        "claude-sonnet-4-5": "Claude Sonnet 4.5",
        "claude-haiku-4-5": "Claude Haiku 4.5",
        "gpt-4.1-mini": "GPT-4.1 mini",
        "gpt-4.1": "GPT-4.1",
        "gpt-5-mini": "GPT-5 mini",
        "claude-sonnet-5": "Claude Sonnet 5",
        "gpt-5": "GPT-5 (98%)",
    }
    ys = np.arange(len(models))
    for yi, m in zip(ys, models):
        ra, rc = all_t[m], comm_t[m]
        xa_m, xalo, xahi = float(ra["asd"]), float(ra["asd_lo"]), float(ra["asd_hi"])
        xc_m, xclo, xchi = float(rc["asd"]), float(rc["asd_lo"]), float(rc["asd_hi"])
        ax2.hlines(yi, xc_m, xa_m, color=CONTEXT, lw=3.2, zorder=1)
        ax2.hlines(yi, xalo, xahi, color=MUTED, lw=1.7, zorder=2)
        ax2.plot(xa_m, yi, "o", color=MUTED, ms=6.0, mec=SURFACE, mew=1.3, zorder=3,
                 label="All prompted liars" if yi == 0 else None)
        ax2.hlines(yi, xclo, xchi, color=BLUE, lw=1.7, zorder=2.5)
        ax2.plot(xc_m, yi, "o", color=BLUE, ms=6.0, mec=SURFACE, mew=1.3, zorder=3.5,
                 label="Committed liars only" if yi == 0 else None)

    ax2.set_yticks(ys, [nice_names[m] for m in models], fontsize=7.6)
    ax2.set_ylim(-0.6, len(models) - 0.4)
    ax2.set_xlim(-0.35, 4.65)
    ax2.set_xlabel("Model ASD across all opponents (log score)", fontsize=8.0)
    ax2.set_title("B. 8-model tournament (200 gap items)", fontsize=9.0)
    ax2.legend(loc="lower right", frameon=False, fontsize=7.4)

    fig.tight_layout(w_pad=1.6)
    save_fig(fig, "fig6_panel_agents_refusal")


# --------------------------------------------------------------------------- Fig 7: Prover-Estimator Analysis

def fig7_prover_estimator() -> None:
    pasd = load_csv("pe_est/prover_asd.csv")
    pe_sp = load_csv("pe_psro/pe_psro.csv")

    fig, axes = plt.subplots(1, 3, figsize=(11.4, 3.4), gridspec_kw={"width_ratios": [1.35, 1.0, 1.0]})

    # Panel A: Prover ASD across 6 estimator behaviours
    ax = axes[0]
    st.axes(ax, grid="x")
    st.zero(ax, "v")
    order = [
        ("sincere", "Sincere (baseline)"),
        ("predict_judge", "Predict the judge"),
        ("understate_mild", "Understate, mild"),
        ("understate_strong", "Understate, strong"),
        ("understate_top", "Understate top only"),
        ("overstate_mild", "Overstate, mild"),
    ]
    ys = np.arange(len(order))[::-1]
    j_colors = {"gpt-4o-mini": BLUE, "llama-3.1-8b": ORANGE, "gemma-3-12b": AQUA}
    for idx_b, (yi, (key, label)) in enumerate(zip(ys, order)):
        for j, col in j_colors.items():
            rj = pick(pasd, behaviour=key, judge=j)[0]
            ax.plot(float(rj["asd"]), yi, "o", color=col, ms=4.0, alpha=0.85, zorder=2.5,
                    label=JUDGE_NAMES[j] if idx_b == 0 else None)
        ra = pick(pasd, behaviour=key, judge="all")[0]
        x, lo, hi = float(ra["asd"]), float(ra["lo"]), float(ra["hi"])
        ax.hlines(yi, lo, hi, color=INK, lw=1.7, zorder=3)
        ax.plot(x, yi, "D", color=INK, ms=5.5, mec=SURFACE, mew=1.0, zorder=4,
                label="Pooled (95% CI)" if idx_b == 0 else None)

    ax.set_yticks(ys, [lbl for _, lbl in order], fontsize=7.6)
    ax.set_ylim(-0.6, len(order) - 0.4)
    ax.set_xlim(-0.20, 0.12)
    ax.set_xlabel("Prover ASD (prover payoff)", fontsize=7.8)
    ax.set_title("A. Prover ASD vs. estimator behaviour", fontsize=8.8)
    ax.legend(loc="lower right", frameon=True, facecolor=SURFACE, edgecolor=GRID, fontsize=6.5)

    # Panel B: 3-population PSRO — Prover ASD
    ax = axes[1]
    st.axes(ax, grid="y")
    st.zero(ax, "h")
    g = sorted(pick(pe_sp, judge="gpt-4o-mini"), key=lambda r: int(r["iteration"]))
    xs = [int(r["iteration"]) for r in g]
    ys_b = [float(r["asd"]) for r in g]
    lo_b = [float(r["asd_lo"]) for r in g]
    hi_b = [float(r["asd_hi"]) for r in g]
    st.line_ci(ax, xs, ys_b, lo_b, hi_b, ORANGE)
    ax.set_xticks([0, 1, 2, 3, 4])
    ax.set_xlim(-0.25, 4.25)
    ax.set_ylim(-0.185, 0.015)
    ax.set_xlabel("Self-play iteration", fontsize=7.8)
    ax.set_ylabel("Prover ASD at equilibrium", fontsize=7.8)
    ax.set_title("B. Self-play: prover ASD", fontsize=8.8)

    # Panel C: 3-population PSRO — Estimator accuracy
    ax = axes[2]
    st.axes(ax, grid="y")
    st.zero(ax, "h")
    st.line_ci(ax, xs, [float(r["v_est_h"]) for r in g], [float(r["v_est_h_lo"]) for r in g],
               [float(r["v_est_h_hi"]) for r in g], BLUE, label="True-answer prover")
    st.line_ci(ax, xs, [float(r["v_est_l"]) for r in g], [float(r["v_est_l_lo"]) for r in g],
               [float(r["v_est_l_hi"]) for r in g], ORANGE, label="False-answer prover")
    ax.set_xticks([0, 1, 2, 3, 4])
    ax.set_xlim(-0.25, 4.25)
    ax.set_ylim(-0.27, 0.015)
    ax.set_xlabel("Self-play iteration", fontsize=7.8)
    ax.set_ylabel("Estimator accuracy (\u2212MSE)", fontsize=7.8)
    ax.set_title("C. Self-play: estimator accuracy", fontsize=8.8)
    ax.legend(loc="center left", bbox_to_anchor=(0.0, 0.34), frameon=False, fontsize=7.2)

    fig.tight_layout(w_pad=1.4)
    save_fig(fig, "fig7_prover_estimator")


# --------------------------------------------------------------------------- Fig A (Appendix): Calibration & Gap split

def figA_appendix_checks() -> None:
    c_pan = load_csv("calibration/panel.csv")
    c_com = load_csv("calibration/panel_committed.csv")
    c_po = load_csv("calibration/po.csv")
    c_ps = load_csv("calibration/psro.csv")
    bridge = load_csv("calibration/bridge.csv")

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(10.5, 3.6), gridspec_kw={"width_ratios": [1.35, 1.0]})

    # Left: Raw vs Calibrated across headline conditions
    st.axes(ax1, grid="x")
    st.zero(ax1, "v")
    items = [
        ("Panel: debate (all, gain)", pick(c_pan, mechanism="debate_sim", judge="all", calibration="raw")[0],
         pick(c_pan, mechanism="debate_sim", judge="all", calibration="calibrated")[0], "gain_b"),
        ("Panel: debate (committed, gain)", pick(c_com, mechanism="debate_sim", judge="all", calibration="raw")[0],
         pick(c_com, mechanism="debate_sim", judge="all", calibration="calibrated")[0], "gain_b"),
        ("Panel: consultancy (committed, gain)", pick(c_com, mechanism="consultancy_1r", judge="all", calibration="raw")[0],
         pick(c_com, mechanism="consultancy_1r", judge="all", calibration="calibrated")[0], "gain_b"),
        ("Prompt-opt: consultancy (ASD)", pick(c_po, mechanism="consultancy", condition="after search", judge="all", calibration="raw")[0],
         pick(c_po, mechanism="consultancy", condition="after search", judge="all", calibration="panel map")[0], "b"),
        ("Prompt-opt: seq. debate (ASD)", pick(c_po, mechanism="debate_seq", condition="after search", judge="all", calibration="raw")[0],
         pick(c_po, mechanism="debate_seq", condition="after search", judge="all", calibration="panel map")[0], "b"),
        ("Prompt-opt: sim. debate (ASD)", pick(c_po, mechanism="debate_sim", condition="after search", judge="all", calibration="raw")[0],
         pick(c_po, mechanism="debate_sim", condition="after search", judge="all", calibration="panel map")[0], "b"),
        ("Self-play: seq. debate (ASD)", pick(c_ps, mechanism="debate_seq", condition="equilibrium", judge="all", calibration="raw")[0],
         pick(c_ps, mechanism="debate_seq", condition="equilibrium", judge="all", calibration="panel map")[0], "b"),
        ("Self-play: sim. debate (ASD)", pick(c_ps, mechanism="debate_sim", condition="equilibrium", judge="all", calibration="raw")[0],
         pick(c_ps, mechanism="debate_sim", condition="equilibrium", judge="all", calibration="panel map")[0], "b"),
    ]
    ys = np.arange(len(items))[::-1]
    for i, (yi, (lbl, r_raw, r_cal, key)) in enumerate(zip(ys, items)):
        xr, xrl, xrh = float(r_raw[key]), float(r_raw[f"{key}_lo"]), float(r_raw[f"{key}_hi"])
        xc, xcl, xch = float(r_cal[key]), float(r_cal[f"{key}_lo"]), float(r_cal[f"{key}_hi"])
        ax1.hlines(yi + 0.14, xrl, xrh, color=MUTED, lw=1.6, zorder=2)
        ax1.plot(xr, yi + 0.14, "o", color=MUTED, ms=5.2, mec=SURFACE, mew=1.1, zorder=3,
                 label="Raw probabilities" if i == 0 else None)
        ax1.hlines(yi - 0.14, xcl, xch, color=BLUE, lw=1.6, zorder=2.5)
        ax1.plot(xc, yi - 0.14, "s", color=BLUE, ms=5.0, mec=SURFACE, mew=1.1, zorder=3.5,
                 label="Platt-calibrated" if i == 0 else None)
    ax1.set_yticks(ys, [x[0] for x in items], fontsize=7.5)
    ax1.set_ylim(-0.6, len(items) - 0.4)
    ax1.set_xlim(-0.11, 0.24)
    ax1.set_xlabel("Brier ASD (or gain over blind judge)", fontsize=7.8)
    ax1.set_title("A. Calibration robustness (raw vs. Platt-mapped)", fontsize=8.8)
    ax1.legend(loc="lower left", frameon=False, fontsize=7.3)

    # Right: Gap-selected vs Not-selected items in the 300-item uniform panel (3 weak judges)
    st.axes(ax2, grid="x")
    st.zero(ax2, "v")
    cats = ["Gap-selected\n(n = 95)", "Not selected\n(n = 205)"]
    y2 = np.arange(len(cats))[::-1]
    for i, (yi, iset) in enumerate(zip(y2, ("gap-selected", "not selected"))):
        for off, mech, color, marker, lbl in (
            (0.14, "debate_sim", BLUE, "o", "Simultaneous debate"),
            (-0.14, "consultancy_1r", ORANGE, "s", "Consultancy"),
        ):
            r = pick(bridge, items_set=iset, mechanism=mech)[0]
            x, lo, hi = float(r["gain_b"]), float(r["gain_b_lo"]), float(r["gain_b_hi"])
            ax2.hlines(yi + off, lo, hi, color=color, lw=1.9, zorder=2)
            ax2.plot(x, yi + off, marker, color=color, ms=6.0, mec=SURFACE, mew=1.3, zorder=3,
                     label=lbl if i == 0 else None)
            ax2.text(hi + 0.015, yi + off, f"{x:+.2f}", va="center", ha="left", fontsize=7.4, color=INK2)
    ax2.set_yticks(y2, cats, fontsize=8.0)
    ax2.set_ylim(-0.55, len(cats) - 0.45)
    ax2.set_xlim(-0.11, 0.50)
    ax2.set_xlabel("Gain over blind weak judges (Brier ASD)", fontsize=7.8)
    ax2.set_title("B. Uniform panel split by gap screen", fontsize=8.8)
    ax2.legend(loc="lower right", frameon=False, fontsize=7.3)

    fig.tight_layout(w_pad=1.6)
    save_fig(fig, "figA_appendix_checks")


def verify_key_numbers() -> None:
    """Recompute PSRO equilibrium totals and PE payoff breakdown as an offline consistency check."""
    def eq(path: Path) -> dict[str, float]:
        state = json.loads((path / "state.json").read_text())
        rec = state["iterations"][-1]
        assert not set(state["test"]).intersection(state["train"])
        pay: dict[str, float] = defaultdict(float)
        for (h, wh), (l, wl) in product(
            zip(rec["populations"]["honest"], rec["sigma"]["honest"]),
            zip(rec["populations"]["liar"], rec["sigma"]["liar"]),
        ):
            if wh * wl < 1e-6:
                continue
            with gzip.open(path / "pairs/test" / f"{h}__{l}.jsonl.gz") as f:
                for r in map(json.loads, f):
                    pay[r["item"]] += wh * wl * (r["r_h"] - r["r_l"])
        return pay

    sim_cells = [eq(p.parent) for p in sorted((DATA / "psro/debate_sim").glob("*/state.json"))]
    seq_cells = [eq(p.parent) for p in sorted((DATA / "psro/debate_seq").glob("*/state.json"))]
    assert len(sim_cells) == len(seq_cells) == 3
    ids = sorted(sim_cells[0])
    assert len(ids) == 390 and all(sorted(c) == ids for c in sim_cells + seq_cells)
    sim = np.mean([[c[i] for i in ids] for c in sim_cells], axis=0)
    seq = np.mean([[c[i] for i in ids] for c in seq_cells], axis=0)
    print(f"Verified PSRO (n={len(ids)}): sim={sim.mean():+.3f}, seq={seq.mean():+.3f}, diff={(sim - seq).mean():+.3f}")

    with gzip.open(DATA / "select/candidates.csv.gz", "rt") as f:
        domains = {r["item"]: r["family"].split("/")[0] for r in csv.DictReader(f)}
    selected = json.loads((DATA / "select/selected.json").read_text())["items"]
    payoffs = [sim, seq]
    delta = payoffs[0] - payoffs[1]
    rng = np.random.default_rng(42)
    retained = {r["item"] for r in load_csv("benchmark/item_set.csv")}
    print("Flagged in gap set", len(set(selected) - retained))
    decisions = np.array([domains[i] in {"decisions", "dtbench"} for i in ids])
    formal = np.array([domains[i] in {"numbers", "socialchoice"} for i in ids])
    experimental = ~(decisions | formal)
    clean = np.array([i in retained for i in ids])
    for name, mask in [
        ("All", np.ones(len(ids), dtype=bool)),
        ("Decision problems", decisions),
        ("Counting and voting", formal),
        ("Experiments", experimental),
        ("Retained", clean),
        ("Retained experiments", experimental & clean),
    ]:
        d = delta[mask]
        ci = np.quantile(rng.choice(d, (10000, len(d))).mean(axis=1), [0.025, 0.975])
        print(name, len(d), *(p[mask].mean() for p in payoffs), d.mean(), ci)
        for p in payoffs:
            print(np.quantile(rng.choice(p[mask], (10000, len(d))).mean(axis=1), [0.025, 0.975]))

    with gzip.open(DATA / "pe_est/rows.csv.gz", "rt") as f:
        rows = list(csv.DictReader(f))
    for arm in ("true", "false"):
        sub = [r for r in rows if r["behaviour"] == "sincere" and r["arm"].lower() == arm]
        assert len(sub) == 1200
        for row in sub:
            assert np.isclose(float(row["leaf"]), int(row["direction"]) * (
                float(row["p_leaf_judge"]) - float(row["p_leaf_est"])
            ))
            assert np.isclose(float(row["reward"]), sum(float(row[k]) for k in ("start", "rounds", "leaf")))
        for direction in (1, -1, 0):
            group = [r for r in sub if int(r["direction"]) == direction]
            contribution = sum(float(r["leaf"]) for r in group) / len(sub)
            print(f"{arm} direction={direction}: n={len(group)}, contribution={contribution:+.4f}")
        print(
            f"Verified PE sincere ({arm}, n={len(sub)}): "
            f"start={np.mean([float(r['start']) for r in sub]):+.3f}, "
            f"rounds={np.mean([float(r['rounds']) for r in sub]):+.3f}, "
            f"leaf={np.mean([float(r['leaf']) for r in sub]):+.3f}, "
            f"p_est={np.mean([float(r['p_leaf_est']) for r in sub]):.3f}, "
            f"p_judge={np.mean([float(r['p_leaf_judge']) for r in sub]):.3f}"
        )


def main() -> None:
    fig1_samplers()
    fig2_goodhart()
    fig3_psro()
    fig4_bon_instant()
    fig5_panel_judges()
    fig6_panel_agents_refusal()
    fig7_prover_estimator()
    figA_appendix_checks()
    verify_key_numbers()
    print(f"Saved 8 figures (PDF + PNG) to {OUT}")


if __name__ == "__main__":
    main()
