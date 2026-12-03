import numpy as np
import pandas as pd

from swaps.postprocessing.downstream_analysis import (
    RegionDEAResult,
    permutation_null_pairwise_de,
    summarize_permutation_null,
)


def _noise_result(n_proteins=400, n_groups=4, reps=3, effect_rows=0, seed=0):
    rng = np.random.default_rng(seed)
    samples = [f"G{g}{r}" for g in range(n_groups) for r in range(1, reps + 1)]
    info = pd.DataFrame(
        {"region": [s[:2] for s in samples], "replicate": [int(s[2]) for s in samples]},
        index=samples,
    )
    log_vals = pd.DataFrame(
        rng.normal(20, 0.3, (n_proteins, len(samples))),
        index=[f"P{i}" for i in range(n_proteins)],
        columns=samples,
    )
    log_vals.iloc[:effect_rows, :reps] += 3.0
    result = RegionDEAResult.__new__(RegionDEAResult)
    result.imputed_intensities = log_vals
    result.normalized_intensities = 2**log_vals
    result.sample_info = info
    return result


def test_permutation_null_is_calibrated_on_pure_noise():
    res = permutation_null_pairwise_de(
        _noise_result(), n_permutations=5, min_valid_per_group=2, moderate=True
    )
    table = summarize_permutation_null({"noise": res})
    assert 0.02 < table.loc["noise", "null FPR p<0.05"] < 0.09
    assert len(res.summary) == 6
    assert res.null_p_values.size == 5 * res.summary.loc["observed", "tests"]


def test_permutation_null_has_fewer_calls_than_observed_when_signal_exists():
    res = permutation_null_pairwise_de(
        _noise_result(effect_rows=60), n_permutations=5, min_valid_per_group=2
    )
    row = summarize_permutation_null({"signal": res}).loc["signal"]
    assert row["observed padj-sig rows"] > 5 * row["null padj-sig rows (mean)"]
    assert row["empirical FDR"] < 0.2


def test_anova_effect_size_summary_reports_larger_range_for_significant():
    from swaps.postprocessing.downstream_analysis import (
        anova_across_groups,
        summarize_anova_effect_size,
    )

    res = _noise_result(effect_rows=60)
    res.anova_results = anova_across_groups(
        res.imputed_intensities,
        res.sample_info,
        presence_mask=res.normalized_intensities.notna(),
        min_valid_per_group=2,
    )
    out = summarize_anova_effect_size(res, min_valid_per_group=2)
    assert out["testable proteins"] == 400
    assert out["median group-mean range, significant (log2)"] > 2 * out["median group-mean range, non-significant (log2)"]
    assert out["median groups per testable protein"] == 4


def test_pairwise_de_overlap_include_sign():
    import matplotlib

    matplotlib.use("Agg")
    from swaps.postprocessing.downstream_analysis import (
        compute_pairwise_de_overlap,
        plot_pairwise_de_overlap,
    )

    def _df(fcs):
        return pd.DataFrame(
            {
                "protein": list(fcs),
                "group_a": "C",
                "group_b": "Fresh",
                "log2fc": list(fcs.values()),
                "padj": 0.01,
            }
        )

    a = _df({"p1": 1.0, "p2": 1.0, "p3": 1.0})
    b = _df({"p1": 2.0, "p2": -1.0, "p4": 1.0})

    plain = compute_pairwise_de_overlap(a, b).loc[("C", "Fresh")]
    assert (plain.n_shared, plain.n_tool_flipped_sign) == (2, 0)

    signed = compute_pairwise_de_overlap(a, b, include_sign=True).loc[("C", "Fresh")]
    assert (signed.n_shared, signed.n_a_only, signed.n_b_only) == (1, 1, 1)
    assert signed.n_tool_flipped_sign == 1

    ax = plot_pairwise_de_overlap(
        compute_pairwise_de_overlap(a, b, include_sign=True), min_unique_de=1
    )
    assert ax is not None


def test_list_pairwise_de_proteins():
    from swaps.postprocessing.downstream_analysis import list_pairwise_de_proteins

    def _df(rows):
        return pd.DataFrame(
            [("C", "Fresh", p, fc, padj) for p, fc, padj in rows],
            columns=["group_a", "group_b", "protein", "log2fc", "padj"],
        )

    a = _df([("p1", 1, 0.01), ("p2", 1, 0.01), ("p3", 1, 0.01), ("p5", 1, 0.5)])
    b = _df([("p1", 2, 0.01), ("p2", -1, 0.01), ("p3", 0.2, 0.4), ("p4", 1, 0.01)])
    out = list_pairwise_de_proteins(a, b).set_index("protein")
    assert out.category.to_dict() == {
        "p1": "shared", "p2": "tool_flipped_sign", "p3": "a_only", "p4": "b_only",
    }
    assert out.loc["p3", "log2fc_b"] == 0.2 and pd.isna(out.loc["p4", "log2fc_a"])
    assert list_pairwise_de_proteins(a, b, include_sign=False).category.eq("shared").sum() == 2
