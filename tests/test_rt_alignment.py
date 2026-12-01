import numpy as np
import pandas as pd
import pytest

from swaps.prepare_dict.prepare_dict import get_rt_im_range
from swaps.prepare_dict.rt_alignment import (
    RunRtOffsets,
    add_per_run_rt_windows,
    align_evidence_rt,
    fit_run_rt_offsets,
    per_run_rt_col,
    with_run_rt_window,
)
from swaps.utils.singleton_swaps_optimization import swaps_optimization_cfg

RUNS = ["R1", "R2", "R3", "R4"]


def _true_offset(run, rt):
    # R1 drifts late along the gradient, R4 early by a constant; mean over runs != 0
    return {"R1": 0.02 * (rt - 1.0), "R2": 0.0 * rt, "R3": 0.0 * rt, "R4": -0.05 + 0.0 * rt}[run]


def _centred_truth(rt):
    vals = np.array([_true_offset(r, rt) for r in RUNS])
    return dict(zip(RUNS, vals - vals.mean(axis=0)))


@pytest.fixture
def drift_evidence():
    rng = np.random.default_rng(0)
    rows = []
    for i, rt in enumerate(rng.uniform(1.0, 6.0, 1000)):
        for run in RUNS:
            rows.append({
                "Sequence": f"PEP{i}", "Modifications": "Unmodified", "Charge": 2,
                "Modified sequence": f"_PEP{i}_", "Raw file": run, "Type": "TIMS-MULTI-MSMS",
                "Score": 50.0, "Intensity": 1000.0,
                "Retention time": rt + _true_offset(run, rt) + rng.normal(0, 0.003),
                "Retention length": 0.1, "1/K0": 0.9, "1/K0 length": 0.02, "m/z": 500.0 + i,
            })
    return pd.DataFrame(rows)


def test_fit_recovers_centred_offsets(drift_evidence):
    off = fit_run_rt_offsets(drift_evidence, bin_width=0.25, min_runs=3)
    rt = np.linspace(1.5, 5.5, 9)
    truth = _centred_truth(rt)
    for run in RUNS:
        assert off.at(run, rt) == pytest.approx(truth[run], abs=0.006)


def test_offsets_mean_zero_across_runs(drift_evidence):
    off = fit_run_rt_offsets(drift_evidence)
    assert off.offsets.mean(axis=1).abs().max() < 1e-9


def test_match_rows_are_not_anchors(drift_evidence):
    base = fit_run_rt_offsets(drift_evidence)
    poisoned = drift_evidence.copy()
    bad = poisoned["Raw file"] == "R2"
    poisoned.loc[bad, "Type"] = "MULTI-MATCH"
    poisoned.loc[bad, "Retention time"] += 1.0
    off = fit_run_rt_offsets(poisoned)
    # R2 has no anchors left -> offset is whatever centring gives, but the
    # 1-min MATCH shift must not leak in
    assert off.offsets["R2"].abs().max() < 0.1
    assert off.at("R1", 5.0) - off.at("R3", 5.0) == pytest.approx(
        base.at("R1", 5.0) - base.at("R3", 5.0), abs=0.006
    )


def test_sparse_edge_bins_take_nearest_supported_offset(drift_evidence):
    base = fit_run_rt_offsets(drift_evidence)
    # a few early-eluting anchors with a wild R1 offset must not bend the curve
    extra = drift_evidence[drift_evidence.Sequence.isin(["PEP0", "PEP1", "PEP2"])].copy()
    extra["Sequence"] = extra["Sequence"] + "X"
    extra["Retention time"] = 0.2 + np.where(extra["Raw file"] == "R1", 0.3, 0.0)
    off = fit_run_rt_offsets(pd.concat([drift_evidence, extra], ignore_index=True))
    assert off.at("R1", 0.2) == pytest.approx(base.at("R1", 1.1), abs=0.01)


def test_too_few_shared_ids_gives_zero_offsets(drift_evidence):
    off = fit_run_rt_offsets(drift_evidence, min_runs=5)
    assert off.at("R1", np.array([2.0, 3.0])) == pytest.approx([0.0, 0.0])


def test_unknown_run_offset_is_zero(drift_evidence):
    off = fit_run_rt_offsets(drift_evidence)
    assert off.at("R9", [2.0]) == pytest.approx([0.0])


def test_align_evidence_collapses_cross_run_spread(drift_evidence):
    off = fit_run_rt_offsets(drift_evidence)
    aligned = align_evidence_rt(drift_evidence, off)
    spread = lambda df: df.groupby("Sequence")["Retention time"].agg(np.ptp).median()
    assert spread(aligned) < 0.3 * spread(drift_evidence)
    assert drift_evidence is not aligned


def test_consensus_windows_narrower_and_mapped_into_runs(drift_evidence):
    off = fit_run_rt_offsets(drift_evidence)
    raw = get_rt_im_range(drift_evidence)
    cons = get_rt_im_range(align_evidence_rt(drift_evidence, off))
    assert ((cons.RT_search_right - cons.RT_search_left) < (raw.RT_search_right - raw.RT_search_left)).mean() > 0.9

    out = add_per_run_rt_windows(cons, off, RUNS)
    for run in RUNS:
        for c in ["RT_search_left", "RT_search_center", "RT_search_right"]:
            assert out[f"{run}_{c}"].to_numpy() == pytest.approx(
                cons[c].to_numpy() + off.at(run, cons[c].to_numpy())
            )
    # the run's own window is centred on where the peptide elutes in that run
    obs = drift_evidence[drift_evidence["Raw file"] == "R1"].set_index("Sequence")["Retention time"]
    centre = out.set_index("Sequence")["R1_RT_search_center"].reindex(obs.index)
    assert (obs - centre).abs().median() < 0.01


def test_group_window_columns_get_per_run_versions():
    df = pd.DataFrame({
        "RT_search_left": [1.0], "RT_search_center": [1.5], "RT_search_right": [2.0],
        "GroupRT_search_left": [0.9], "GroupRT_search_right": [2.1],
    })
    off = RunRtOffsets(np.array([0.0, 10.0]), pd.DataFrame({"A": [0.1, 0.1]}))
    out = add_per_run_rt_windows(df, off, ["A"])
    assert out["A_GroupRT_search_left"].iloc[0] == pytest.approx(1.0)
    assert out["A_GroupRT_search_right"].iloc[0] == pytest.approx(2.2)
    assert "A_GroupIM_search_left" not in out.columns


def test_per_run_rt_col_falls_back_to_shared():
    df = pd.DataFrame({"RT_search_left": [1.0], "A_RT_search_left": [1.1]})
    assert per_run_rt_col(df, "A", "RT_search_left") == "A_RT_search_left"
    assert per_run_rt_col(df, "B", "RT_search_left") == "RT_search_left"


def test_with_run_rt_window_swaps_columns_without_mutating():
    df = pd.DataFrame({
        "RT_search_left": [1.0], "RT_search_center": [1.5], "RT_search_right": [2.0],
        "A_RT_search_left": [1.1], "A_RT_search_center": [1.6], "A_RT_search_right": [2.1],
    })
    out = with_run_rt_window(df, "A")
    assert out[["RT_search_left", "RT_search_center", "RT_search_right"]].iloc[0].tolist() == [1.1, 1.6, 2.1]
    assert df["RT_search_left"].iloc[0] == 1.0
    assert with_run_rt_window(df, "B") is df


def test_to_frame_long_table(drift_evidence):
    t = fit_run_rt_offsets(drift_evidence).to_frame()
    assert set(t.columns) == {"rt_consensus", "run", "offset_min"}
    assert set(t.run) == set(RUNS)


def test_rt_align_disabled_by_default():
    assert swaps_optimization_cfg.PREPARE_DICT.REF.RT_ALIGN.ENABLED is False
