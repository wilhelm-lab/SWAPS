import pytest
import numpy as np
import pandas as pd

from swaps.postprocessing.pathway_enrichment import (
    annotate_term_support,
    region_up_gene_sets,
)


def _pairwise():
    rows = []
    for proteins, group_a, group_b, fc, padj in [
        ("A", "R1", "R2", 1.0, 0.01), ("A", "R1", "R3", 1.0, 0.01),
        ("A", "R2", "R3", 0.1, 0.9),
        ("B", "R1", "R2", -1.0, 0.01), ("B", "R1", "R3", 1.0, 0.5),
        ("B", "R2", "R3", 1.0, 0.01),
    ]:
        rows.append(dict(protein=proteins, group_a=group_a, group_b=group_b,
                         log2fc=fc, p_value=padj, padj=padj))
    return pd.DataFrame(rows)


def test_region_up_requires_min_pairs_and_direction():
    genes = pd.Series({"A": "GA", "B": "GB"})
    up, bg = region_up_gene_sets(_pairwise(), genes, min_pairs=2)
    assert up == {"R1": ["GA"], "R2": ["GB"]}
    assert set(bg["R1"]) == {"GA", "GB"}
    assert region_up_gene_sets(_pairwise(), genes, min_pairs=3)[0] == {}


def test_support_levels():
    def row(tool, term, fdr):
        return dict(tool=tool, region="R1", library="L", Term=term, fdr=fdr)

    default = pd.DataFrame(
        [row("a", "both", .01), row("b", "both", .01), row("a", "only_a", .01),
         row("b", "only_a", .9), row("a", "only_a_strict", .01), row("b", "only_a_strict", .9)]
    )
    strict = pd.DataFrame([row("a", "both", .01), row("b", "both", .5), row("a", "only_a_strict", .01)])
    out = annotate_term_support(default, strict).set_index(["tool", "Term"]).support
    assert out[("a", "both")] == "shared & robust"
    assert out[("b", "both")] == "shared"
    assert out[("a", "only_a")] == "tool-only"
    assert out[("a", "only_a_strict")] == "tool-only, robust"
    assert out[("b", "only_a")] is None or pd.isna(out[("b", "only_a")])


def test_shared_term_support_summary():
    from swaps.postprocessing.pathway_enrichment import summarize_shared_term_support

    rows = []
    for term, ka, kb, strict_a, strict_b in [("t1", 10, 8, True, True), ("t2", 12, 12, True, False)]:
        for tool, k, strict in (("a", ka, strict_a), ("b", kb, strict_b)):
            rows.append(dict(region="R1", library="L", Term=term, tool=tool, k=k, K=20, fdr=.01,
                             fold_enrichment=3.0, sig=True, sig_other_tool=True, sig_strict=strict))
    table, findings = summarize_shared_term_support(pd.DataFrame(rows), "a", "b")
    assert table.loc["shared terms", "a"] == 2
    assert table.loc["% robust under stricter definition", "a"] == 100
    assert table.loc["% robust under stricter definition", "b"] == 50
    assert "50%" in findings[2]


def test_region_mean_log2fc_is_signed_per_region():
    from swaps.postprocessing.pathway_enrichment import region_mean_log2fc_rankings

    genes = pd.Series({"A": "GA", "B": "GB"})
    rankings = region_mean_log2fc_rankings(_pairwise(), genes)
    assert rankings["R1"]["GA"] == 1.0
    assert rankings["R2"]["GA"] == pytest.approx(-0.45)
    assert rankings["R3"]["GB"] == -1.0


def test_gsea_flags_positive_nes_and_shared_support(monkeypatch):
    from swaps.postprocessing.pathway_enrichment import compare_gsea_enrichment
    import swaps.postprocessing.pathway_enrichment as pe

    rng = np.random.default_rng(0)
    genes = [f"G{i}" for i in range(60)]
    rows = []
    for i, gene in enumerate(genes):
        fc = 2.0 - i / 20 + rng.normal(0, 0.01)
        rows.append(dict(protein=gene, group_a="R1", group_b="R2", log2fc=fc, p_value=.01, padj=.01))
    pairwise = pd.DataFrame(rows)
    lib = {"top": genes[:15], "bottom": genes[-15:]}
    monkeypatch.setattr(pe, "load_gene_set_library", lambda name, cache_dir=None: lib)
    out = compare_gsea_enrichment(
        {"a": pairwise, "b": pairwise}, pd.Series(genes, index=genes),
        libraries={"L": "x"}, min_size=10, permutation_num=200, threads=1,
    )
    top = out[(out["region"] == "R1") & (out["Term"] == "top")]
    assert top["sig"].all() and (top["support"] == "shared").all()
    assert not out[(out["region"] == "R1") & (out["Term"] == "bottom")]["sig"].any()
    mirrored = out[out["region"] == "R2"].groupby("Term")["sig"].all()
    assert mirrored["bottom"] and not mirrored["top"]


def test_gsea_shared_summary_and_plot():
    import matplotlib
    matplotlib.use("Agg")
    from swaps.postprocessing.pathway_enrichment import (
        plot_shared_term_support,
        summarize_shared_gsea_support,
    )

    rows = [
        dict(region="R1", library="L", Term=t, tool=tool, k=k, K=20, fdr=.01, NES=n,
             sig=True, sig_other_tool=True)
        for t, ka, kb, na, nb_ in [("t1", 10, 8, 2.0, 1.5), ("t2", 12, 12, 1.0, 2.5)]
        for tool, k, n in (("a", ka, na), ("b", kb, nb_))
    ]
    table, findings = summarize_shared_gsea_support(pd.DataFrame(rows), "a", "b")
    assert table.loc["shared terms", "a"] == 2
    assert "50%" in findings[3]
    plot_shared_term_support(pd.DataFrame(rows), "a", "b", score="NES")
