import numpy as np
import pandas as pd
import pytest

from swaps.prepare_dict.prepare_dict import (
    _fit_enabled_run_offsets,
    dict_add_run_window_index,
    get_rt_im_range,
)
from swaps.prepare_dict.run_alignment import (
    IM_AXIS,
    RT_AXIS,
    RunOffsets,
    add_per_run_windows,
    align_evidence,
    fit_run_offsets,
    has_per_run_windows,
    per_run_col,
    with_run_windows,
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
    off = fit_run_offsets(drift_evidence, RT_AXIS, bin_width=0.25, min_runs=3)
    rt = np.linspace(1.5, 5.5, 9)
    truth = _centred_truth(rt)
    for run in RUNS:
        assert off.at(run, rt) == pytest.approx(truth[run], abs=0.006)


def test_offsets_mean_zero_across_runs(drift_evidence):
    off = fit_run_offsets(drift_evidence, RT_AXIS)
    assert off.offsets.mean(axis=1).abs().max() < 1e-9


def test_match_rows_are_not_anchors(drift_evidence):
    base = fit_run_offsets(drift_evidence, RT_AXIS)
    poisoned = drift_evidence.copy()
    bad = poisoned["Raw file"] == "R2"
    poisoned.loc[bad, "Type"] = "MULTI-MATCH"
    poisoned.loc[bad, "Retention time"] += 1.0
    off = fit_run_offsets(poisoned, RT_AXIS)
    # R2 has no anchors left -> offset is whatever centring gives, but the
    # 1-min MATCH shift must not leak in
    assert off.offsets["R2"].abs().max() < 0.1
    assert off.at("R1", 5.0) - off.at("R3", 5.0) == pytest.approx(
        base.at("R1", 5.0) - base.at("R3", 5.0), abs=0.006
    )


def test_sparse_edge_bins_take_nearest_supported_offset(drift_evidence):
    base = fit_run_offsets(drift_evidence, RT_AXIS)
    # a few early-eluting anchors with a wild R1 offset must not bend the curve
    extra = drift_evidence[drift_evidence.Sequence.isin(["PEP0", "PEP1", "PEP2"])].copy()
    extra["Sequence"] = extra["Sequence"] + "X"
    extra["Retention time"] = 0.2 + np.where(extra["Raw file"] == "R1", 0.3, 0.0)
    off = fit_run_offsets(pd.concat([drift_evidence, extra], ignore_index=True), RT_AXIS)
    assert off.at("R1", 0.2) == pytest.approx(base.at("R1", 1.1), abs=0.01)


def test_too_few_shared_ids_gives_zero_offsets(drift_evidence):
    off = fit_run_offsets(drift_evidence, RT_AXIS, min_runs=5)
    assert off.at("R1", np.array([2.0, 3.0])) == pytest.approx([0.0, 0.0])


def test_unknown_run_offset_is_zero(drift_evidence):
    off = fit_run_offsets(drift_evidence, RT_AXIS)
    assert off.at("R9", [2.0]) == pytest.approx([0.0])


def test_align_evidence_collapses_cross_run_spread(drift_evidence):
    off = fit_run_offsets(drift_evidence, RT_AXIS)
    aligned = align_evidence(drift_evidence, off)
    spread = lambda df: df.groupby("Sequence")["Retention time"].agg(np.ptp).median()
    assert spread(aligned) < 0.3 * spread(drift_evidence)
    assert drift_evidence is not aligned


def test_consensus_windows_narrower_and_mapped_into_runs(drift_evidence):
    off = fit_run_offsets(drift_evidence, RT_AXIS)
    raw = get_rt_im_range(drift_evidence)
    cons = get_rt_im_range(align_evidence(drift_evidence, off))
    assert ((cons.RT_search_right - cons.RT_search_left) < (raw.RT_search_right - raw.RT_search_left)).mean() > 0.9

    out = add_per_run_windows(cons, off, RUNS)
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
    off = RunOffsets(np.array([0.0, 10.0]), pd.DataFrame({"A": [0.1, 0.1]}))
    out = add_per_run_windows(df, off, ["A"])
    assert out["A_GroupRT_search_left"].iloc[0] == pytest.approx(1.0)
    assert out["A_GroupRT_search_right"].iloc[0] == pytest.approx(2.2)
    assert "A_GroupIM_search_left" not in out.columns


def test_per_run_rt_col_falls_back_to_shared():
    df = pd.DataFrame({"RT_search_left": [1.0], "A_RT_search_left": [1.1]})
    assert per_run_col(df, "A", "RT_search_left") == "A_RT_search_left"
    assert per_run_col(df, "B", "RT_search_left") == "RT_search_left"


def test_with_run_rt_window_swaps_columns_without_mutating():
    df = pd.DataFrame({
        "RT_search_left": [1.0], "RT_search_center": [1.5], "RT_search_right": [2.0],
        "A_RT_search_left": [1.1], "A_RT_search_center": [1.6], "A_RT_search_right": [2.1],
    })
    out = with_run_windows(df, "A")
    assert out[["RT_search_left", "RT_search_center", "RT_search_right"]].iloc[0].tolist() == [1.1, 1.6, 2.1]
    assert df["RT_search_left"].iloc[0] == 1.0
    assert with_run_windows(df, "B") is df


def test_to_frame_long_table(drift_evidence):
    t = fit_run_offsets(drift_evidence, RT_AXIS).to_frame()
    assert set(t.columns) == {"rt_consensus", "run", "offset"}
    assert set(t.run) == set(RUNS)


def test_rt_align_enabled_by_default():
    assert swaps_optimization_cfg.PREPARE_DICT.REF.RT_ALIGN.ENABLED is True


# --------------------------------------------------------------------- IM


def _true_im_offset(run, im):
    # mobility-calibration drift: scales with 1/K0 (R1 up, R4 down), RT-independent
    return {"R1": 0.004 * im, "R2": 0.0 * im, "R3": 0.0 * im, "R4": -0.003 * im}[run]


def _centred_im_truth(im):
    vals = np.array([_true_im_offset(r, im) for r in RUNS])
    return dict(zip(RUNS, vals - vals.mean(axis=0)))


@pytest.fixture
def im_drift_evidence():
    rng = np.random.default_rng(1)
    rows = []
    for i, (rt, im) in enumerate(zip(rng.uniform(1.0, 6.0, 1500), rng.uniform(0.7, 1.3, 1500))):
        for run in RUNS:
            rows.append({
                "Sequence": f"PEP{i}", "Modifications": "Unmodified", "Charge": 2,
                "Modified sequence": f"_PEP{i}_", "Raw file": run, "Type": "TIMS-MULTI-MSMS",
                "Score": 50.0, "Intensity": 1000.0,
                "Retention time": rt + rng.normal(0, 0.003), "Retention length": 0.1,
                "1/K0": im + _true_im_offset(run, im) + rng.normal(0, 0.0005),
                "1/K0 length": 0.02, "m/z": 500.0 + i,
            })
    return pd.DataFrame(rows)


def test_im_fit_recovers_centred_im_offsets(im_drift_evidence):
    off = fit_run_offsets(im_drift_evidence, IM_AXIS, bin_width=0.02)
    assert off.axis == "im"
    im = np.linspace(0.75, 1.25, 11)
    truth = _centred_im_truth(im)
    for run in RUNS:
        assert off.at(run, im) == pytest.approx(truth[run], abs=0.0004)


def test_im_alignment_leaves_rt_untouched(im_drift_evidence):
    off = fit_run_offsets(im_drift_evidence, IM_AXIS, bin_width=0.02)
    aligned = align_evidence(im_drift_evidence, off)
    pd.testing.assert_series_equal(aligned["Retention time"], im_drift_evidence["Retention time"])
    spread = lambda df: df.groupby("Sequence")["1/K0"].agg(np.ptp).median()
    assert spread(aligned) < 0.3 * spread(im_drift_evidence)


def test_per_run_im_windows_centred_on_run_im(im_drift_evidence):
    off = fit_run_offsets(im_drift_evidence, IM_AXIS, bin_width=0.02)
    cons = get_rt_im_range(align_evidence(im_drift_evidence, off))
    out = add_per_run_windows(cons, off, RUNS)
    assert "R1_IM_search_center" in out.columns and "R1_RT_search_center" not in out.columns
    obs = im_drift_evidence[im_drift_evidence["Raw file"] == "R4"].set_index("Sequence")["1/K0"]
    centre = out.set_index("Sequence")["R4_IM_search_center"].reindex(obs.index)
    shared = cons.set_index("Sequence")["IM_search_center"].reindex(obs.index)
    assert (obs - centre).abs().median() < 0.3 * (obs - shared).abs().median()


def test_group_im_window_columns_get_per_run_versions():
    df = pd.DataFrame({
        "IM_search_left": [0.9], "IM_search_center": [1.0], "IM_search_right": [1.1],
        "GroupIM_search_left": [0.85], "GroupIM_search_center": [1.0], "GroupIM_search_right": [1.15],
        "RT_search_left": [1.0],
    })
    off = RunOffsets(np.array([0.5, 1.5]), pd.DataFrame({"A": [0.01, 0.01]}), "im")
    out = add_per_run_windows(df, off, ["A"])
    for c in ["IM_search_left", "IM_search_center", "IM_search_right",
              "GroupIM_search_left", "GroupIM_search_center", "GroupIM_search_right"]:
        assert out[f"A_{c}"].iloc[0] == pytest.approx(df[c].iloc[0] + 0.01)
    assert "A_RT_search_left" not in out.columns


def test_with_run_windows_swaps_rt_and_im():
    df = pd.DataFrame({
        "RT_search_left": [1.0], "A_RT_search_left": [1.1],
        "IM_search_left": [0.9], "A_IM_search_left": [0.92],
    })
    out = with_run_windows(df, "A")
    assert out["RT_search_left"].iloc[0] == 1.1
    assert out["IM_search_left"].iloc[0] == 0.92


def test_has_per_run_windows():
    df = pd.DataFrame({"RT_search_left": [1.0], "A_RT_search_left": [1.1], "IM_search_left": [0.9]})
    assert has_per_run_windows(df, "A", RT_AXIS)
    assert not has_per_run_windows(df, "A", IM_AXIS)


def test_fit_enabled_run_offsets_follows_flags_and_writes(im_drift_evidence, tmp_path):
    ref = swaps_optimization_cfg.PREPARE_DICT.REF.clone()
    ref.defrost()
    ref.RT_ALIGN.ENABLED = ref.IM_ALIGN.ENABLED = False
    assert _fit_enabled_run_offsets(im_drift_evidence, ref, str(tmp_path)) == []
    ref.IM_ALIGN.ENABLED = True
    fitted = _fit_enabled_run_offsets(im_drift_evidence, ref, str(tmp_path))
    assert [o.axis for o in fitted] == ["im"]
    t = pd.read_parquet(tmp_path / "im_run_offsets.parquet")
    assert set(t.columns) == {"im_consensus", "run", "offset"}
    ref.RT_ALIGN.ENABLED = True
    assert [o.axis for o in _fit_enabled_run_offsets(im_drift_evidence, ref)] == ["rt", "im"]


def test_dict_add_run_window_index_uses_run_windows():
    mobility = pd.DataFrame({"mobility_values_index": np.arange(601), "mobility_values": np.linspace(0.7, 1.3, 601)})
    ms1 = pd.DataFrame({"MS1_frame_idx": np.arange(600), "Time_minute": np.linspace(0.0, 6.0, 600)})
    df = pd.DataFrame({
        "mz_rank": [0],
        "RT_search_left": [2.0], "RT_search_center": [2.5], "RT_search_right": [3.0],
        "IM_search_left": [0.9], "IM_search_center": [1.0], "IM_search_right": [1.1],
        "A_RT_search_left": [2.1], "A_RT_search_center": [2.6], "A_RT_search_right": [3.1],
        "A_IM_search_left": [0.95], "A_IM_search_center": [1.05], "A_IM_search_right": [1.15],
    })
    a = dict_add_run_window_index(df, mobility, ms1, "A")
    b = dict_add_run_window_index(df, mobility, ms1, "B")
    assert a["mobility_values_index_left_ref_A"].iloc[0] == 250
    assert b["mobility_values_index_left_ref_B"].iloc[0] == 200
    assert a["MS1_frame_idx_left_ref_A"].iloc[0] == b["MS1_frame_idx_left_ref_B"].iloc[0] + 10
    assert "mobility_values_index_left_group_ref_A" not in a.columns


def test_im_align_enabled_by_default():
    assert swaps_optimization_cfg.PREPARE_DICT.REF.IM_ALIGN.ENABLED is True
