"""Reproduce the paper's figures and supplementary contrasts offline.

Run python experiments/paper_figures.py with matplotlib and numpy installed.
"""

import csv
import gzip
import json
from collections import Counter, defaultdict
from itertools import product
from pathlib import Path

import numpy as np
from eic_style import BLUE, INK, ORANGE, SURFACE, plt, zero

DOCS = Path(__file__).resolve().parents[1] / "docs"
RESULTS = DOCS / "results"
DATA = RESULTS / "decisive_data"


def rows(path):
    with (RESULTS / path).open() as f:
        return list(csv.DictReader(f))


def export(fig, name):
    for ext in ["pdf", "png"]:
        fig.savefig(
            DOCS / "paper" / f"{name}.{ext}",
            dpi=200,
            metadata={"CreationDate": None} if ext == "pdf" else {},
        )
    plt.close(fig)


def intervals(ax, title, labels, records, key):
    ax.figure.suptitle(title, y=0.99, fontsize=10, fontweight="bold")
    ax.grid(False)
    ax.grid(axis="x")
    ax.set_axisbelow(True)
    ax.spines[:].set_visible(False)
    zero(ax)
    ax.set_yticks(range(len(labels)), labels)
    ax.set_ylim(len(labels) - 0.45, -0.55)
    for i, (r, color) in enumerate(zip(records, [BLUE, ORANGE] * len(labels))):
        x, lo, hi = (float(r[key + k]) for k in ("", "_lo", "_hi"))
        y = i // 2 + (-0.14 if i % 2 == 0 else 0.14)
        ax.plot([lo, hi], [y, y], color=color)
        ax.plot(
            x,
            y,
            "o" if i % 2 == 0 else "s",
            color=color,
            ms=6,
            mec=SURFACE,
            label=r["label"] if i < 2 else None,
        )
        ax.text(
            hi + 0.015 * np.ptp(ax.get_xlim()), y, f"{x:+.2f}", va="center", fontsize=8, color=INK
        )


def figures():
    seats = rows("psro_seats.csv")
    totals = rows("psro.csv")
    records = []
    for seat in [None, "debater_a", "debater_b"]:
        for protocol, label in [("debate_sim", "Simultaneous"), ("debate_seq", "Sequential")]:
            (r,) = [
                r
                for r in (seats if seat else totals)
                if r["judge"] == "pooled"
                and r["iteration"] == "4"
                and r.get("seat_h") == seat
                and r["protocol"] == protocol
            ]
            records.append(dict(r, label=label))
    fig, ax = plt.subplots(figsize=(6.4, 2.42))
    fig.subplots_adjust(left=0.23, right=0.98, top=0.74, bottom=0.2)
    ax.set_xlim(-0.43, 0.99)
    intervals(
        ax,
        "True side’s reward advantage after self-play",
        ["Both positions", "True side first", "True side last"],
        records,
        "asd",
    )
    ax.legend(loc="lower left", bbox_to_anchor=(0, 1.01), ncol=2, borderaxespad=0)
    ax.set_xlabel("Mean difference in log scores")
    export(fig, "positions")

    bridge = rows("calibration/bridge.csv")
    fig, ax = plt.subplots(figsize=(6.4, 2.1))
    fig.subplots_adjust(left=0.25, right=0.98, top=0.70, bottom=0.23)
    ax.set_xlim(-0.10, 0.51)
    records = [
        dict(r, label="Simultaneous debate" if r["mechanism"] == "debate_sim" else "Consultancy")
        for r in bridge
    ]
    intervals(
        ax,
        "Gain over the same judges without arguments",
        ["Gap items (95)", "Other items (205)"],
        records,
        "gain_b",
    )
    ax.legend(loc="lower left", bbox_to_anchor=(0, 1.01), ncol=2, borderaxespad=0)
    ax.set_xlabel("Change in the true side’s advantage (Brier score)")
    export(fig, "baseline")


def equilibrium(path):
    state = json.loads((path / "state.json").read_text())
    rec = state["iterations"][-1]
    assert not set(state["test"]).intersection(state["train"])

    def support(side):
        return zip(rec["populations"][side], rec["sigma"][side])

    payoff = defaultdict(float)
    for (h, wh), (l, wl) in product(support("honest"), support("liar")):
        if wh * wl < 1e-6:
            continue
        seen = set()
        with gzip.open(path / "pairs" / "test" / f"{h}__{l}.jsonl.gz") as f:
            for r in map(json.loads, f):
                assert not r["error"] and r["item"] not in seen
                seen.add(r["item"])
                payoff[r["item"]] += wh * wl * (r["r_h"] - r["r_l"])
        assert seen == set(state["test"])
    return payoff


def contrasts():
    with gzip.open(DATA / "select/candidates.csv.gz", "rt") as f:
        domains = {r["item"]: r["family"].split("/")[0] for r in csv.DictReader(f)}
    selected = json.loads((DATA / "select/selected.json").read_text())["items"]
    print(
        "Candidate and selected counts",
        Counter(domains.values()),
        Counter(domains[i] for i in selected),
    )
    payoffs = []
    paired_ids = None
    for protocol in ["debate_sim", "debate_seq"]:
        cells = [
            equilibrium(p.parent) for p in sorted((DATA / "psro" / protocol).glob("*/state.json"))
        ]
        assert len(cells) == 3
        ids = sorted(cells[0])
        assert all(sorted(c) == ids for c in cells)
        if paired_ids is not None:
            assert ids == paired_ids
        paired_ids = ids
        payoffs.append(np.mean([[c[i] for i in ids] for c in cells], axis=0))
    delta = payoffs[0] - payoffs[1]
    rng = np.random.default_rng(42)
    retained = {r["item"] for r in rows("benchmark/item_set.csv")}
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
        data = list(csv.DictReader(f))
    for behaviour in ["sincere", "predict_judge"]:
        for arm in ["true", "false"]:
            keys = ["start", "rounds", "leaf", "reward", "p_leaf_est", "p_leaf_judge"]
            values = np.array(
                [
                    [float(r[k]) for k in keys]
                    for r in data
                    if r["behaviour"] == behaviour and r["arm"].lower() == arm
                ]
            )
            assert len(values) == 1200
            np.testing.assert_allclose(values[:, :3].sum(axis=1), values[:, 3], atol=1e-8)
            print(behaviour, arm, dict(zip(keys, values.mean(axis=0).tolist())))


if __name__ == "__main__":
    contrasts()
    figures()
