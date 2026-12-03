import numpy as np
import pytest

from swaps.postprocessing.match_features import (
    ZeroShiftLookup,
    align_images_to_reference,
    forced_shift_source,
    load_forced_shift_lookup,
)
from swaps.utils.singleton_swaps_optimization import swaps_optimization_cfg


def _kwargs(enabled=True, source="table", max_deviation=0, fracs=(), align_images=True):
    return {
        "align_images": align_images,
        "broad_alignment": {
            "enabled": enabled,
            "shift_source": source,
            "max_deviation": max_deviation,
            "multi_scale_template_fracs": list(fracs),
        },
    }


def test_production_default_is_zero_shift_with_run_windows():
    cfg = swaps_optimization_cfg
    assert cfg.MATCH_FEATURES_KWARGS.broad_alignment.shift_source == "zero"
    assert cfg.PREPARE_DICT.REF.RT_ALIGN.ENABLED and cfg.PREPARE_DICT.REF.IM_ALIGN.ENABLED
    assert cfg.MATCH_FEATURES_KWARGS.template_match_rt_pad_frac == 0.5


def test_missing_shift_source_key_falls_back_to_table():
    # kwargs from effective configs written before shift_source existed were table runs
    assert forced_shift_source({}) == "table"


def test_shift_source_rejects_unknown():
    with pytest.raises(ValueError, match="shift_source"):
        forced_shift_source(_kwargs(source="image"))


def test_zero_source_needs_no_table(tmp_path):
    lookup = load_forced_shift_lookup(str(tmp_path), _kwargs(source="zero"))
    assert isinstance(lookup, ZeroShiftLookup)
    assert lookup.lookup("A", "B", 3.2) == (0, 0)


def test_table_source_reads_table(tmp_path):
    with pytest.raises(FileNotFoundError):
        load_forced_shift_lookup(str(tmp_path), _kwargs(source="table"))


def test_forced_zero_shift_matches_unaligned_placement():
    rng = np.random.default_rng(0)
    images = [rng.random((30, 30)), rng.random((30, 30))]
    forced = align_images_to_reference(images, forced_shifts=[None, (0, 0)], template_anchor=(15, 15))
    unaligned = align_images_to_reference(images, align_images=False, template_anchor=(15, 15))
    assert forced.shifts[1] == (0, 0)
    # nd_shift at (0, 0) is an identity up to spline round-off
    np.testing.assert_allclose(forced.aligned_images[1], unaligned.aligned_images[1], atol=1e-12)


# ------------------------------------------------- FDR feature selection

sbs_runner_ims = pytest.importorskip("sbs_runner_ims")
SHIFT_COLS = {"rt_shift", "im_shift", "rt_shift_abs_scaled", "im_shift_abs_scaled"}


def test_table_source_feature_cols_unchanged():
    cols = sbs_runner_ims._select_fdr_feature_cols(_kwargs(fracs=[0.1]))
    assert cols == [
        "im_shift_abs_scaled", "rt_shift_abs_scaled", "rt_shift", "im_shift",
        "template_matching_score",
        "sift_similarities", "zernike_similarities", "sift_distance", "zernike_distance",
        "count_confounders", "rt_profile_corr", "im_profile_corr",
        "delta_shift_rt", "delta_shift_im", "delta_template_matching_score",
        "template_matching_score_frac_0.1", "rt_shift_frac_0.1", "im_shift_frac_0.1",
        "delta_shift_rt_frac_0.1", "delta_shift_im_frac_0.1", "delta_template_matching_score_frac_0.1",
    ]


def test_zero_source_uses_delta_shift_instead_of_raw_shift():
    # under zero, rt/im_shift == delta_shift_rt/im; only the delta form is kept
    zero = sbs_runner_ims._select_fdr_feature_cols(_kwargs(source="zero", fracs=[0.1]))
    table = sbs_runner_ims._select_fdr_feature_cols(_kwargs(source="table", fracs=[0.1]))
    dropped = {"rt_shift", "im_shift", "rt_shift_frac_0.1", "im_shift_frac_0.1"}
    assert not dropped & set(zero)
    assert zero == [c for c in table if c not in dropped]
    assert {"rt_shift_abs_scaled", "im_shift_abs_scaled", "delta_shift_rt", "delta_shift_im"} <= set(zero)


def test_zero_source_with_local_refinement_keeps_shift_cols():
    cols = sbs_runner_ims._select_fdr_feature_cols(_kwargs(source="zero", max_deviation=2))
    assert SHIFT_COLS <= set(cols)
    assert "delta_shift_rt" not in cols


def test_no_alignment_feature_cols_without_align_images():
    cols = sbs_runner_ims._select_fdr_feature_cols(_kwargs(align_images=False))
    assert not SHIFT_COLS & set(cols) and "template_matching_score" not in cols
