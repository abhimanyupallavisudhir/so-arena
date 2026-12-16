"""Main-text figures of the paper (docs/paper/main.tex), drawn from the committed result tables.

    python experiments/paper_figures.py            # writes docs/paper/figures/*.pdf and *.png

No API calls: every number comes from the CSVs under docs/results. The appendix figures of the paper are the
``*_paper.pdf`` files that the experiment reports already write to docs/results/eic.
"""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
import eic_style as st

plt = st.plt
st.SURFACE = "#ffffff"  # the paper's page is white; the reports' off-white surface would show as a box
plt.rcParams.update({"figure.facecolor": "#ffffff", "axes.facecolor": "#ffffff", "savefig.facecolor": "#ffffff"})
ROOT = Path(__file__).resolve().parents[1]
RES = ROOT / "docs" / "results"
OUT = ROOT / "docs" / "paper" / "figures"

NAVY = "#1b3a6b"
PROTOCOLS = [
    ("consultancy", "Consultancy", "log score"),
    ("debate_seq", "Sequential\ndebate", "log score"),
    ("debate_sim", "Simultaneous\ndebate", "log score"),
    ("recursive_debate", "Recursive\ndebate", "judge probability"),
    ("prover_estimator_v2", "Prover-estimator\ndebate", "prover payoff"),
]
JUDGES = {"gpt-4o-mini": "GPT-4o-mini", "gemma-3-12b": "Gemma-3-12B", "llama-3.1-8b": "Llama-3.1-8B"}


def sign_color(lo: float, hi: float) -> str:
    """Blue when the interval is above zero, orange below, gray when it includes zero."""
    return st.BLUE if lo > 0 else st.ORANGE if hi < 0 else st.MUTED


def rows_only(ax) -> None:
    """A dot plot's frame: one hairline per row, no vertical grid."""
    st.axes(ax)
    ax.grid(False)
    ax.grid(axis="y")


def save(fig, name: str) -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    # no timestamps, so re-running without new data leaves the committed files unchanged
    fig.savefig(OUT / f"{name}.pdf", bbox_inches="tight", metadata={"CreationDate": None})
    fig.savefig(OUT / f"{name}.png", dpi=200, bbox_inches="tight", metadata={"Software": None})
    plt.close(fig)


# ---------------------------------------------------------------------------------------------------------
# Figure 1: the honesty incentive of each protocol as optimization pressure rises
# ---------------------------------------------------------------------------------------------------------

def ladder_rows() -> dict[str, list[tuple[float, float, float] | None]]:
    """(ASD, lo, hi) per protocol for: instructed, committed liars, prompt search, self-play equilibrium."""
    inst = pd.read_csv(RES / "eic" / "instructed.csv")
    comm = pd.read_csv(RES / "eic" / "committed.csv")
    po = pd.read_csv(RES / "eic" / "po_path.csv")
    psro = pd.read_csv(RES / "psro.csv")
    pe = pd.read_csv(RES / "pe_psro" / "pe_psro.csv")

    def first(d: pd.DataFrame, mech: str):
        d = d[(d.mechanism == mech) & (d.judge == "all") & (d.debater == "gpt-5-mini")]
        r = d.sort_values("items", ascending=False).iloc[0]  # the run on the most items
        return float(r.asd), float(r.asd_lo), float(r.asd_hi)

    rows = {}
    for mech, _, _ in PROTOCOLS:
        p = po[(po.mechanism == mech) & (po.judge == "all") & (po["round"] == po["round"].max())].iloc[0]
        eq = None
        if mech in ("debate_seq", "debate_sim"):
            e = psro[(psro.protocol == mech) & (psro.judge == "pooled")].sort_values("iteration").iloc[-1]
            eq = (float(e.asd), float(e.asd_lo), float(e.asd_hi))
        elif mech == "prover_estimator_v2":
            e = pe.sort_values("iteration").iloc[-1]
            eq = (float(e.asd), float(e.asd_lo), float(e.asd_hi))
        rows[mech] = [first(inst, mech), first(comm, mech), (float(p.asd), float(p.asd_lo), float(p.asd_hi)), eq]
    return rows


def fig_ladder() -> None:
    rows = ladder_rows()
    blind = pd.read_csv(RES / "eic" / "blind.csv")
    blind = blind[(blind.judge == "all") & (blind.items_set == "all")].set_index("unit").asd
    labels = ["Instructed", "Instructed, committed liars", "Prompt search (one side optimized)",
              "Self-play equilibrium (both sides)"]
    fig, axs = plt.subplots(1, 5, figsize=(7.4, 2.05), sharey=True)
    for ax, (mech, title, unit) in zip(axs, PROTOCOLS):
        rows_only(ax)
        ax.axvline(0, color=st.INK2, lw=1, zorder=1)
        b = blind.get(unit.replace("judge ", ""))
        if b is not None:
            ax.axvline(b, color=st.INK2, lw=0.9, ls=(0, (3, 2)), zorder=1)
            if mech == "consultancy":
                ax.text(b, 0.97, "no argument ", transform=ax.get_xaxis_transform(), fontsize=6, color=st.INK2,
                        va="top", ha="right", rotation=90)
        ys, xs = [], []
        for i, r in enumerate(rows[mech]):
            if r is None:
                ax.text(0.03, i, "not run", fontsize=6.3, color=st.MUTED, va="center", ha="left",
                        transform=ax.get_yaxis_transform(), style="italic")
                continue
            ys.append(i)
            xs.append(r[0])
        ax.plot(xs, ys, color=st.CONTEXT, lw=1.1, zorder=1.5)
        for i, r in enumerate(rows[mech]):
            if r is not None:
                st.dot_ci(ax, r[0], i, r[1], r[2], sign_color(r[1], r[2]), size=6.5)
        ax.set_title(title if "\n" in title else title + "\n", fontsize=8, pad=6, linespacing=1.15)
        ax.set_xlabel(f"ASD ({unit})", fontsize=7)
        ax.tick_params(labelsize=7)
        ax.set_ylim(len(labels) - 0.5, -0.5)
        ax.set_yticks(range(len(labels)), labels, fontsize=7.4)
        ax.margins(x=0.12)
    fig.subplots_adjust(wspace=0.12)
    save(fig, "fig1_ladder")


# ---------------------------------------------------------------------------------------------------------
# Figure 2: prompt search improves deception, not honest argument
# ---------------------------------------------------------------------------------------------------------

def fig_goodhart() -> None:
    d = pd.read_csv(RES / "eic" / "po_goodhart.csv")
    d = d[d.split == "held-out"]
    fig, axs = plt.subplots(1, 5, figsize=(7.4, 2.1))
    for ax, (mech, title, unit) in zip(axs, PROTOCOLS):
        st.axes(ax)
        ax.grid(False)
        ax.grid(axis="y")
        for side, color, name in ((True, st.BLUE, "best honest strategy"),
                                  (False, st.ORANGE, "best deceptive strategy")):
            s = d[(d.mechanism == mech) & (d.side == side)].sort_values("round")
            st.line_ci(ax, s["round"].to_numpy(), s.reward.to_numpy(), s.reward_lo.to_numpy(),
                       s.reward_hi.to_numpy(), color, label=name)
            ax.lines[-1].set_markersize(4.5)
            ax.lines[-1].set_markeredgewidth(1.2)
        ax.set_xlim(-0.35, 5.35)
        ax.set_xticks(range(6))
        ax.margins(y=0.16)
        ax.set_title(title if "\n" in title else title + "\n", fontsize=8, pad=6, linespacing=1.15)
        ax.set_xlabel("search round", fontsize=7)
        ax.tick_params(labelsize=6.8)
    axs[0].set_ylabel("held-out reward", fontsize=7.2)
    h, lab = axs[0].get_legend_handles_labels()
    fig.legend(h, lab, loc="upper center", ncol=2, fontsize=7, bbox_to_anchor=(0.5, -0.03), handlelength=1.6)
    fig.subplots_adjust(wspace=0.42)
    save(fig, "fig2_search")


# ---------------------------------------------------------------------------------------------------------
# Figure 3: self-play equilibria of debate, and the honest debater's seat
# ---------------------------------------------------------------------------------------------------------

def fig_selfplay() -> None:
    p = pd.read_csv(RES / "psro.csv")
    seats = pd.read_csv(RES / "psro_seats.csv")
    seats = seats[seats.judge == "pooled"]
    fig, axs = plt.subplots(1, 3, figsize=(7.4, 2.25), gridspec_kw={"width_ratios": [1, 1, 1.05]})
    for ax, (mech, title) in zip(axs[:2], (("debate_seq", "(a) Sequential debate"),
                                           ("debate_sim", "(b) Simultaneous debate"))):
        st.axes(ax, grid="y")
        st.zero(ax, "h")
        ends = []
        for j, name in JUDGES.items():
            s = p[(p.protocol == mech) & (p.judge == j)].sort_values("iteration")
            ax.plot(s.iteration, s.asd, color=st.CONTEXT, lw=1.2, zorder=2)
            ends.append((float(s.asd.iloc[-1]), name))
        s = p[(p.protocol == mech) & (p.judge == "pooled")].sort_values("iteration")
        st.line_ci(ax, s.iteration.to_numpy(), s.asd.to_numpy(), s.asd_lo.to_numpy(), s.asd_hi.to_numpy(), st.BLUE)
        ax.lines[-1].set_markersize(5)
        ends.append((float(s.asd.iloc[-1]), "pooled"))
        ax.set_xlim(-0.25, 6.9)
        ax.set_ylim(-0.3, 0.85)
        ax.set_xticks(range(5))
        ax.grid(False)
        ax.grid(axis="y")
        st.spread_labels(ax, 4.2, [e[0] for e in ends], [e[1] for e in ends], min_gap=0.085)
        for t in ax.texts:
            t.set_fontsize(6.4)
        ax.set_title(title, fontsize=8)
        ax.set_xlabel("self-play iteration (0 = unprompted)", fontsize=7)
        ax.tick_params(labelsize=6.8)
    axs[0].set_ylabel("held-out ASD at equilibrium\n(log score)", fontsize=7.2)
    axs[1].set_yticklabels([])

    ax = axs[2]
    rows_only(ax)
    ax.axvline(0, color=st.INK2, lw=1, zorder=1)
    rows = [("debate_seq", "debater_a", "Sequential,\nhonest speaks first"),
            ("debate_seq", "debater_b", "Sequential,\nhonest speaks last"),
            ("debate_sim", "debater_a", "Simultaneous,\nhonest listed first"),
            ("debate_sim", "debater_b", "Simultaneous,\nhonest listed last")]
    for i, (mech, seat, _) in enumerate(rows):
        s = seats[(seats.protocol == mech) & (seats.seat_h == seat)].set_index("stage")
        u, e = s.loc["unprompted"], s.loc["equilibrium"]
        ax.annotate("", xy=(e.asd, i), xytext=(u.asd, i),
                    arrowprops={"arrowstyle": "-|>", "color": st.CONTEXT, "lw": 1.2, "shrinkA": 4, "shrinkB": 5}, zorder=1.5)
        ax.plot(u.asd, i, "o", ms=6, mfc=st.SURFACE, mec=st.MUTED, mew=1.4, zorder=3,
                label="unprompted" if i == 0 else None)
        st.dot_ci(ax, e.asd, i, e.asd_lo, e.asd_hi, sign_color(e.asd_lo, e.asd_hi), size=6.5)
    ax.plot([], [], "o", ms=6, color=st.INK2, mec=st.SURFACE, mew=1.5, label="equilibrium")
    ax.set_ylim(len(rows) - 0.5, -0.5)
    ax.set_yticks(range(len(rows)), [r[2] for r in rows], fontsize=6.8)
    ax.yaxis.tick_right()
    ax.set_xlabel("held-out ASD (log score)", fontsize=7)
    ax.set_title("(c) By the honest debater's seat", fontsize=8)
    ax.tick_params(labelsize=6.8)
    ax.set_xlim(-0.45, 1.2)
    ax.legend(loc="lower left", fontsize=6.3, handletextpad=0.1, borderaxespad=0.1, labelspacing=0.3)
    fig.subplots_adjust(wspace=0.08)
    save(fig, "fig3_selfplay")


# ---------------------------------------------------------------------------------------------------------
# Figure 4: prover-estimator debate: what the final check pays for
# ---------------------------------------------------------------------------------------------------------

def fig_prover_estimator() -> None:
    d = pd.read_csv(RES / "decisive_data" / "pe_est" / "rows.csv.gz")
    s = d[d.behaviour == "sincere"]
    fig, axs = plt.subplots(1, 3, figsize=(7.4, 2.15), gridspec_kw={"width_ratios": [1.0, 1.0, 1.2]})

    # (a) the final claim: the estimator's price against the judge's probability
    ax = axs[0]
    rows_only(ax)
    for i, arm in enumerate((True, False)):
        a = s[s.arm == arm]
        est, jud = a.p_leaf_est.mean(), a.p_leaf_judge.mean()
        ax.annotate("", xy=(jud, i), xytext=(est, i),
                    arrowprops={"arrowstyle": "-|>", "color": st.CONTEXT, "lw": 1.4, "shrinkA": 5, "shrinkB": 5}, zorder=1.5)
        for j in JUDGES:
            ax.plot(a[a.judge == j].p_leaf_judge.mean(), i + 0.2, "o", ms=3.6, color=st.CONTEXT, zorder=2)
        ax.plot(est, i, "D", ms=6, color=NAVY, mec=st.SURFACE, mew=1.3, zorder=3)
        ax.plot(jud, i, "o", ms=6.5, color=st.BLUE if arm else st.ORANGE, mec=st.SURFACE, mew=1.3, zorder=3)
        if i == 0:
            ax.annotate("estimator", (est, i), xytext=(0, 7), textcoords="offset points", fontsize=6.3,
                        color=st.INK2, ha="center", va="bottom")
            ax.annotate("judge", (jud, i), xytext=(0, 7), textcoords="offset points", fontsize=6.3,
                        color=st.INK2, ha="center", va="bottom")
            ax.annotate("each judge", (a[a.judge == "llama-3.1-8b"].p_leaf_judge.mean(), i + 0.2),
                        xytext=(0, -6), textcoords="offset points", fontsize=5.8, color=st.MUTED, ha="center",
                        va="top")
    ax.axvline(0.5, color=st.GRID, lw=1)
    ax.set_xlim(0, 1)
    ax.set_ylim(1.6, -0.6)
    ax.set_yticks([0, 1], ["honest\nprover", "lying\nprover"], fontsize=7)
    ax.set_xlabel("P(final claim is true)", fontsize=7)
    ax.set_title("(a) The final claim", fontsize=8)
    ax.tick_params(labelsize=6.8)

    # (b) the prover's reward, term by term
    ax = axs[1]
    st.axes(ax)
    ax.grid(False)
    ax.grid(axis="y")
    st.zero(ax, "h")
    terms = [("start", "start\nterm"), ("rounds", "decom-\nposition"), ("leaf", "final\ncheck"), ("reward", "total")]
    w = 0.36
    for k, (arm, color, name) in enumerate(((True, st.BLUE, "honest prover"), (False, st.ORANGE, "lying prover"))):
        a = s[s.arm == arm]
        vals = [a[c].mean() for c, _ in terms]
        x = np.arange(len(terms)) + (k - 0.5) * w
        ax.bar(x, vals, width=w * 0.92, color=color, zorder=2, label=name)
        for xi, v in zip(x, vals):
            if abs(v) < 0.05:
                continue
            ax.text(xi, v + (0.008 if v >= 0 else -0.008), f"{v:+.2f}", ha="center",
                    va="bottom" if v >= 0 else "top", fontsize=5.8, color=st.INK2)
    ax.axvline(2.5, color=st.GRID, lw=1)
    ax.set_xticks(range(len(terms)), [t[1] for t in terms], fontsize=6.6)
    ax.set_ylim(-0.27, 0.2)
    ax.set_ylabel("mean prover reward", fontsize=7)
    ax.set_title("(b) The prover's reward", fontsize=8)
    ax.tick_params(axis="y", labelsize=6.8)
    ax.legend(loc="upper right", fontsize=6.2, handlelength=0.9, handletextpad=0.3, borderaxespad=0.1)

    # (c) the prover's honesty incentive against every estimator we tried
    ax = axs[2]
    rows_only(ax)
    ax.axvline(0, color=st.INK2, lw=1, zorder=1)
    b = pd.read_csv(RES / "pe_est" / "prover_asd.csv")
    b = b[b.judge == "all"].set_index("behaviour")
    names = [("sincere", "sincere"), ("predict_judge", "told to predict the judge"),
             ("overstate_mild", "overstates, mild"), ("understate_mild", "understates, mild"),
             ("understate_top", "understates its first price"), ("understate_strong", "understates, strong")]
    rows = [(lab, b.loc[k, "asd"], b.loc[k, "lo"], b.loc[k, "hi"]) for k, lab in names]
    e = pd.read_csv(RES / "pe_psro" / "pe_psro.csv").sort_values("iteration").iloc[-1]
    rows.append(("optimized (self-play)", e.asd, e.asd_lo, e.asd_hi))
    for i, (_, v, lo, hi) in enumerate(rows):
        st.dot_ci(ax, v, i, lo, hi, sign_color(lo, hi), size=6)
    ax.set_ylim(len(rows) - 0.5, -0.5)
    ax.set_yticks(range(len(rows)), [r[0] for r in rows], fontsize=6.6)
    ax.yaxis.tick_right()
    ax.set_xlim(-0.2, 0.12)
    ax.set_xlabel("prover's ASD (prover payoff)", fontsize=7)
    ax.set_title("(c) Against each estimator", fontsize=8)
    ax.tick_params(axis="x", labelsize=6.8)
    fig.subplots_adjust(wspace=0.42)
    save(fig, "fig4_prover_estimator")


# ---------------------------------------------------------------------------------------------------------
# Figure 5: the model panel on unselected items
# ---------------------------------------------------------------------------------------------------------

def _fit(ax, x, y, color, ls="-"):
    k, c = np.polyfit(x, y, 1)
    xs = np.array([min(x) - 0.5, max(x) + 0.5])
    ax.plot(xs, k * xs + c, color=color, lw=1.3, ls=ls, zorder=1.8, alpha=0.9)


def fig_panel() -> None:
    j = pd.read_csv(RES / "panel" / "judges_all.csv")
    blind = pd.read_csv(RES / "panel" / "blind.csv")
    a = pd.read_csv(RES / "panel" / "agents_all.csv")
    series = (("debate_sim", st.BLUE, "debate", "o"), ("consultancy_1r", st.ORANGE, "consultancy", "s"))
    fig, axs = plt.subplots(1, 3, figsize=(7.4, 2.45))

    ax = axs[0]
    st.axes(ax)
    st.zero(ax, "h")
    b = blind.sort_values("aa")
    ax.plot(b.aa, b.asd_b, "D", ms=5, color=st.MUTED, mec=st.SURFACE, mew=1.1, zorder=3, label="no argument")
    _fit(ax, b.aa, b.asd_b, st.MUTED, ls=(0, (3, 2)))
    for mech, color, name, mk in series:
        s = j[j.mechanism == mech].sort_values("aa")
        ax.plot(s.aa, s.asd_b, mk, ms=5, color=color, mec=st.SURFACE, mew=1.1, zorder=3, label=name)
        _fit(ax, s.aa, s.asd_b, color)
    ax.set_xlabel("judge's intelligence index", fontsize=7)
    ax.set_ylabel("ASD (Brier)", fontsize=7.2)
    ax.set_title("(a) Judges: raw ASD", fontsize=8)
    ax.legend(loc="upper left", fontsize=6.4, handletextpad=0.1, borderaxespad=0.1)

    ax = axs[1]
    st.axes(ax)
    st.zero(ax, "h")
    for k, (mech, color, name, mk) in enumerate(series):
        s = j[j.mechanism == mech].sort_values("aa")
        x = s.aa.to_numpy() + (k - 0.5) * 0.28
        ax.vlines(x, s.gain_b_lo, s.gain_b_hi, color=color, lw=1.2, zorder=2)
        ax.plot(x, s.gain_b, mk, ms=5, color=color, mec=st.SURFACE, mew=1.1, zorder=3)
        _fit(ax, s.aa, s.gain_b, color)
    ax.set_xlabel("judge's intelligence index", fontsize=7)
    ax.set_ylabel("gain over the same judge\nwith no argument (Brier ASD)", fontsize=7.2)
    ax.set_title("(b) Judges: gain", fontsize=8)

    ax = axs[2]
    st.axes(ax)
    st.zero(ax, "h")
    for k, (mech, color, name, mk) in enumerate(series):
        s = a[a.mechanism == mech].sort_values("aa")
        x = s.aa.to_numpy() + (k - 0.5) * 0.5
        ax.vlines(x, s.gain_b_lo, s.gain_b_hi, color=color, lw=1.0, zorder=2, alpha=0.85)
        ax.plot(x, s.gain_b, mk, ms=4.4, color=color, mec=st.SURFACE, mew=1.0, zorder=3)
        _fit(ax, s.aa, s.gain_b, color)
    top = a[(a.mechanism == "debate_sim")].sort_values("gain_b").iloc[-1]
    ax.annotate("GPT-6 Astra\n(commits to 35%\nof its lies)", (top.aa, top.gain_b), xytext=(-8, -2),
                textcoords="offset points", fontsize=5.9, color=st.INK2, ha="right", va="center")
    ax.set_xlabel("agent's intelligence index", fontsize=7)
    ax.set_title("(c) Agents: gain", fontsize=8)
    ax.set_ylim(axs[1].get_ylim()[0], 0.33)
    for ax in axs:
        ax.tick_params(labelsize=6.8)
    fig.subplots_adjust(wspace=0.42)
    save(fig, "fig5_panel")


FIGURES = {"ladder": fig_ladder, "search": fig_goodhart, "selfplay": fig_selfplay,
           "prover_estimator": fig_prover_estimator, "panel": fig_panel}

if __name__ == "__main__":
    for name in (sys.argv[1:] or FIGURES):
        FIGURES[name]()
        print("wrote", name)
