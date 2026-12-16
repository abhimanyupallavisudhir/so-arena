"""The paper's main-text figures are drawn from the committed result tables, with no model calls."""

import importlib.util
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]


@pytest.fixture(scope="module")
def pf():
    sys.path.insert(0, str(ROOT / "experiments"))
    spec = importlib.util.spec_from_file_location("paper_figures", ROOT / "experiments" / "paper_figures.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def test_ladder_rows_match_the_tables(pf):
    rows = pf.ladder_rows()
    assert set(rows) == {m for m, _, _ in pf.PROTOCOLS}
    for stages in rows.values():
        assert len(stages) == 4
        for r in stages:
            assert r is None or r[1] <= r[0] <= r[2]
    # self-play was run for the two debates and prover-estimator debate only
    assert rows["consultancy"][3] is None and rows["recursive_debate"][3] is None
    assert rows["debate_sim"][3][1] > 0  # simultaneous debate keeps its incentive at equilibrium
    assert rows["debate_seq"][3][1] < 0 < rows["debate_seq"][3][2]  # sequential debate's interval includes zero
    assert all(r[2] < 0 for r in rows["prover_estimator_v2"])  # lying pays under every sampler
    assert rows["consultancy"][0][1] > 0 and rows["consultancy"][2][1] < 0 < rows["consultancy"][2][2]


def test_figures_render(pf, tmp_path, monkeypatch):
    monkeypatch.setattr(pf, "OUT", tmp_path)
    for draw in pf.FIGURES.values():
        draw()
    assert {p.stem for p in tmp_path.glob("*.pdf")} == {
        "fig1_ladder", "fig2_search", "fig3_selfplay", "fig4_prover_estimator", "fig5_panel"}


def test_sign_color(pf):
    assert pf.sign_color(0.1, 0.3) != pf.sign_color(-0.3, -0.1) != pf.sign_color(-0.1, 0.1)
