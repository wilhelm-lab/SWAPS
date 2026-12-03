"""
Pathway (GO BP/MF/CC, KEGG) over-representation analysis of region-up
proteins, for comparing two quantification tables on the same samples.

A protein is *region-up* for region R if it is significantly higher in R
(``padj < alpha``) in at least ``min_pairs`` of the pairwise comparisons of R
against the other groups (output of
:func:`swaps.postprocessing.downstream_analysis.pairwise_ttests_across_groups`).
Each tool's region-up set is tested against that tool's own tested
background, and every enriched term is annotated with how well it is
supported (found by both tools, stable under a stricter region-up rule).
"""

import io
import json
import logging
import os

import gseapy as gp
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import requests

from swaps.postprocessing.downstream_analysis import plot_diverging_overlap_bars

Logger = logging.getLogger(__name__)

DEFAULT_LIBRARIES = {
    "GO BP": "GO_Biological_Process_2023",
    "GO MF": "GO_Molecular_Function_2023",
    "GO CC": "GO_Cellular_Component_2023",
    "KEGG": "KEGG_2021_Human",
}
GSEA_LIBRARIES = {k: DEFAULT_LIBRARIES[k] for k in ("GO BP", "KEGG")}
SUPPORT_ORDER = ["shared & robust", "shared", "tool-only, robust", "tool-only"]
_TERM_KEY = ["region", "library", "Term"]


def uniprot_to_gene_symbols(
    protein_ids: pd.Index | list[str], cache_path: str | None = None
) -> pd.Series:
    """
    Map ``sp|ACC|NAME_HUMAN`` protein IDs to upper-case primary gene symbols
    via the UniProt REST API. Contaminants (``contam_`` prefix) and non-human
    entries map to NaN. Results are cached as a TSV at ``cache_path`` so
    reruns work offline.
    """
    ids = pd.Series(list(protein_ids), dtype=str).drop_duplicates()
    human = ids[~ids.str.startswith("contam_") & ids.str.contains("_HUMAN")]
    accession = human.str.split("|").str[1]

    cached = pd.Series(dtype=str)
    if cache_path and os.path.exists(cache_path):
        cached = pd.read_csv(cache_path, sep="\t", index_col=0)["gene"]
    missing = sorted(set(accession) - set(cached.index))
    fetched = []
    for i in range(0, len(missing), 300):
        resp = requests.get(
            "https://rest.uniprot.org/uniprotkb/accessions",
            params={
                "accessions": ",".join(missing[i : i + 300]),
                "fields": "accession,gene_primary",
                "format": "tsv",
            },
            timeout=120,
        )
        resp.raise_for_status()
        table = pd.read_csv(io.StringIO(resp.text), sep="\t")
        fetched.append(table.set_index("Entry")["Gene Names (primary)"].rename("gene"))
    if fetched:
        cached = pd.concat([cached, *fetched])
        cached = cached[~cached.index.duplicated()]
        if cache_path:
            os.makedirs(os.path.dirname(cache_path) or ".", exist_ok=True)
            cached.rename("gene").to_frame().to_csv(cache_path, sep="\t")

    genes = accession.map(cached).str.upper()
    return pd.Series(genes.to_numpy(), index=human.to_numpy()).reindex(ids.to_numpy())


def load_gene_set_library(name: str, cache_dir: str | None = None) -> dict[str, list[str]]:
    """Enrichr gene-set library as ``{term: [GENE, ...]}``, cached as JSON in ``cache_dir``."""
    path = os.path.join(cache_dir, f"{name}.json") if cache_dir else None
    if path and os.path.exists(path):
        with open(path) as handle:
            return json.load(handle)
    library = {
        term: [g.split(",")[0].upper() for g in genes]
        for term, genes in gp.get_library(name).items()
    }
    if path:
        os.makedirs(cache_dir, exist_ok=True)
        with open(path, "w") as handle:
            json.dump(library, handle)
    return library


def _region_long_table(
    pairwise: pd.DataFrame, protein_to_gene: pd.Series, exclude_groups: tuple[str, ...]
) -> pd.DataFrame:
    """
    Pairwise DE table with one row per (protein, group, other group): ``group``
    is the region, ``log2fc`` is signed so that positive means higher in
    ``group``, ``gene`` is the mapped symbol. Excluded groups and rows without a
    p-value or gene are dropped.
    """
    table = pairwise[
        ~pairwise["group_a"].isin(exclude_groups) & ~pairwise["group_b"].isin(exclude_groups)
    ].dropna(subset=["p_value"])
    table = table.assign(gene=table["protein"].map(protein_to_gene)).dropna(subset=["gene"])
    return pd.concat(
        [
            table.rename(columns={"group_a": "group"}),
            table.rename(columns={"group_b": "group"}).assign(log2fc=-table["log2fc"]),
        ]
    )


def region_up_gene_sets(
    pairwise: pd.DataFrame,
    protein_to_gene: pd.Series,
    alpha: float = 0.05,
    min_pairs: int = 3,
    min_abs_log2fc: float = 0.0,
    exclude_groups: tuple[str, ...] = ("Fresh",),
) -> tuple[dict[str, list[str]], dict[str, list[str]]]:
    """
    Region-up gene sets and tested backgrounds, per group, from a long-format
    pairwise DE table (``protein, group_a, group_b, log2fc, p_value, padj``).
    The background of every group is the same: all genes tested in at least
    one (non-excluded) comparison of the tool.
    """
    long = _region_long_table(pairwise, protein_to_gene, exclude_groups)
    all_genes = sorted(set(long["gene"]))
    background = {group: all_genes for group in long["group"].unique()}
    hits = long[
        (long["padj"] < alpha) & (long["log2fc"] > 0) & (long["log2fc"].abs() >= min_abs_log2fc)
    ]
    counts = hits.groupby(["group", "gene"]).size()
    up = (
        counts[counts >= min_pairs]
        .reset_index()
        .groupby("group")["gene"]
        .agg(list)
        .to_dict()
    )
    return up, background


def run_region_enrichment(
    up: dict[str, list[str]],
    background: dict[str, list[str]],
    libraries: dict[str, dict[str, list[str]]],
    tool: str,
    min_genes: int = 10,
) -> pd.DataFrame:
    """
    Over-representation test (gseapy, hypergeometric + BH) of each group's
    region-up genes against its tested background, for each library.
    Returns one row per (region, library, term).
    """
    tables = []
    for region, genes in up.items():
        if len(genes) < min_genes:
            continue
        for label, gene_sets in libraries.items():
            res = gp.enrich(
                gene_list=genes,
                gene_sets=gene_sets,
                background=background[region],
                outdir=None,
                no_plot=True,
                verbose=False,
            ).results
            tables.append(
                res.assign(
                    tool=tool,
                    region=region,
                    library=label,
                    n_up=len(genes),
                    n_background=len(background[region]),
                )
            )
    out = pd.concat(tables, ignore_index=True)
    k_K = out["Overlap"].str.split("/", expand=True).astype(int)
    out["k"], out["K"] = k_K[0], k_K[1]
    out["fold_enrichment"] = (out["k"] / out["n_up"]) / (out["K"] / out["n_background"])
    return out.rename(columns={"Adjusted P-value": "fdr"})


def region_mean_log2fc_rankings(
    pairwise: pd.DataFrame,
    protein_to_gene: pd.Series,
    exclude_groups: tuple[str, ...] = ("Fresh",),
) -> dict[str, pd.Series]:
    """
    Per-region GSEA ranking: mean log2FC of each gene in the region against all
    other (non-excluded) groups, positive = higher in the region. Proteins
    mapping to the same gene are averaged together.
    """
    long = _region_long_table(pairwise, protein_to_gene, exclude_groups)
    mean_fc = long.groupby(["group", "gene"])["log2fc"].mean()
    return {region: fc.droplevel("group") for region, fc in mean_fc.groupby("group")}


def run_region_gsea(
    rankings: dict[str, pd.Series],
    libraries: dict[str, dict[str, list[str]]],
    tool: str,
    min_size: int = 15,
    max_size: int = 500,
    permutation_num: int = 1000,
    seed: int = 123,
    threads: int = 4,
) -> pd.DataFrame:
    """
    Pre-ranked GSEA (gseapy, permutation + BH-style FDR q) of each region's
    ranking, for each library. Returns one row per (region, library, term).
    """
    tables = []
    for region, ranking in rankings.items():
        for label, gene_sets in libraries.items():
            res = gp.prerank(
                rnk=ranking,
                gene_sets=gene_sets,
                min_size=min_size,
                max_size=max_size,
                permutation_num=permutation_num,
                seed=seed,
                threads=threads,
                outdir=None,
                no_plot=True,
                verbose=False,
            ).res2d
            tables.append(res.assign(tool=tool, region=region, library=label, n_ranked=len(ranking)))
    out = pd.concat(tables, ignore_index=True)
    for col in ("ES", "NES", "FDR q-val", "NOM p-val"):
        out[col] = out[col].astype(float)
    return out.rename(columns={"FDR q-val": "fdr"})


def _flag_sig_other_tool(out: pd.DataFrame) -> pd.DataFrame:
    """Add ``sig_other_tool``: the (region, library, term) is ``sig`` in every other tool."""
    sig_by_tool = out.pivot_table(
        index=_TERM_KEY, columns="tool", values="sig", aggfunc="first"
    ).eq(True)
    other = pd.DataFrame(
        {
            tool: sig_by_tool.drop(columns=tool).all(axis=1)
            for tool in sig_by_tool.columns
        }
    ).stack().rename("sig_other_tool")
    other.index.names = [*_TERM_KEY[:-1], "Term", "tool"]
    out = out.merge(other.reset_index(), on=[*_TERM_KEY, "tool"], how="left")
    out["sig_other_tool"] = out["sig_other_tool"].eq(True)
    return out


def annotate_term_support(
    results: pd.DataFrame, strict_results: pd.DataFrame, alpha: float = 0.05
) -> pd.DataFrame:
    """
    Add support columns to the long enrichment table (``tool`` column
    distinguishes the quantification tables):

    - ``sig``: FDR below ``alpha``.
    - ``sig_other_tool``: the same (region, library, term) is significant in
      every other tool.
    - ``sig_strict``: still significant when the region-up set is rebuilt
      under the stricter rule (``strict_results``), i.e. not an artefact of
      the cutoff.
    - ``support``: ``shared & robust`` > ``shared`` > ``tool-only, robust`` >
      ``tool-only`` (NaN if not significant).
    """
    out = _flag_sig_other_tool(results.assign(sig=results["fdr"] < alpha))

    strict = strict_results.assign(sig_strict=strict_results["fdr"] < alpha)[
        [*_TERM_KEY, "tool", "sig_strict"]
    ]
    out = out.merge(strict, on=[*_TERM_KEY, "tool"], how="left")
    out["sig_strict"] = out["sig_strict"].eq(True)

    out["support"] = np.select(
        [
            out["sig"] & out["sig_other_tool"] & out["sig_strict"],
            out["sig"] & out["sig_other_tool"],
            out["sig"] & out["sig_strict"],
            out["sig"],
        ],
        SUPPORT_ORDER,
        default=None,
    )
    return out


def _shared_term_table(
    annotated: pd.DataFrame,
    tool_a: str,
    tool_b: str,
    metrics: tuple[str, ...] = ("k", "K", "fdr", "fold_enrichment", "sig_strict"),
) -> pd.DataFrame:
    """Terms significant in both tools, one row per (region, library, term), columns ``<metric>_<tool>``."""
    if "Tag %" in annotated:
        annotated = _add_gsea_member_counts(annotated)
    shared = annotated[annotated["sig"] & annotated["sig_other_tool"]]
    wide = shared.pivot_table(
        index=_TERM_KEY, columns="tool", values=list(metrics), aggfunc="first",
    )
    wide = wide.loc[:, wide.columns.get_level_values(1).isin([tool_a, tool_b])]
    wide.columns = [f"{metric}_{tool}" for metric, tool in wide.columns]
    return wide.dropna()


def summarize_shared_term_support(
    annotated: pd.DataFrame, tool_a: str = "SWAPS", tool_b: str = "IonQuant"
) -> tuple[pd.DataFrame, list[str]]:
    """
    How well is each shared pathway (enriched with both tools) supported by
    each tool? Returns a per-tool table of medians / shares and a list of
    one-line findings computed from it. Support is judged by (i) members of
    the term quantified (K) and region-specific (k), (ii) stability under the
    stricter region-up rule, and (iii) the enrichment FDR, which is reported
    as well so that the findings do not overstate.
    """
    w = _shared_term_table(annotated, tool_a, tool_b)
    per_tool = pd.DataFrame(
        {
            tool: {
                "shared terms": len(w),
                "median members quantified (K)": w[f"K_{tool}"].median(),
                "median region-specific members (k)": w[f"k_{tool}"].median(),
                "median k/K": (w[f"k_{tool}"] / w[f"K_{tool}"]).median(),
                "% robust under stricter definition": 100 * w[f"sig_strict_{tool}"].astype(bool).mean(),
                "median -log10 FDR": (-np.log10(w[f"fdr_{tool}"])).median(),
                "median fold enrichment": w[f"fold_enrichment_{tool}"].median(),
            }
            for tool in (tool_a, tool_b)
        }
    )
    share = lambda mask: 100 * mask.mean()
    findings = [
        f"{len(w)} region-term pairs are enriched with both tools.",
        f"{tool_a} quantified more members of the pathway in {share(w[f'K_{tool_a}'] > w[f'K_{tool_b}']):.0f}% "
        f"of them (fewer in {share(w[f'K_{tool_a}'] < w[f'K_{tool_b}']):.0f}%).",
        f"{tool_a} identified more region-specific members in {share(w[f'k_{tool_a}'] > w[f'k_{tool_b}']):.0f}% "
        f"(fewer in {share(w[f'k_{tool_a}'] < w[f'k_{tool_b}']):.0f}%).",
        f"{share(w[f'sig_strict_{tool_a}'].astype(bool)):.0f}% remain enriched with {tool_a} under the stricter "
        f"region-specific definition, against {share(w[f'sig_strict_{tool_b}'].astype(bool)):.0f}% with {tool_b}.",
        f"Enrichment FDR is comparable: lower with {tool_a} in {share(w[f'fdr_{tool_a}'] < w[f'fdr_{tool_b}']):.0f}% of terms.",
    ]
    return per_tool, findings


def summarize_shared_gsea_support(
    annotated: pd.DataFrame, tool_a: str = "SWAPS", tool_b: str = "IonQuant"
) -> tuple[pd.DataFrame, list[str]]:
    """
    GSEA counterpart of :func:`summarize_shared_term_support` for terms enriched
    with both tools: members in the ranking (K), leading-edge size (k) and NES.
    """
    w = _shared_term_table(annotated, tool_a, tool_b, ("k", "K", "NES", "fdr"))
    per_tool = pd.DataFrame(
        {
            tool: {
                "shared terms": len(w),
                "median members ranked (K)": w[f"K_{tool}"].median(),
                "median leading-edge members (k)": w[f"k_{tool}"].median(),
                "median k/K": (w[f"k_{tool}"] / w[f"K_{tool}"]).median(),
                "median NES": w[f"NES_{tool}"].median(),
            }
            for tool in (tool_a, tool_b)
        }
    )
    share = lambda mask: 100 * mask.mean()
    findings = [
        f"{len(w)} region-term pairs are enriched with both tools.",
        f"{tool_a} ranked more members of the pathway in {share(w[f'K_{tool_a}'] > w[f'K_{tool_b}']):.0f}% "
        f"of them (fewer in {share(w[f'K_{tool_a}'] < w[f'K_{tool_b}']):.0f}%).",
        f"{tool_a} had a larger leading edge in {share(w[f'k_{tool_a}'] > w[f'k_{tool_b}']):.0f}% "
        f"(smaller in {share(w[f'k_{tool_a}'] < w[f'k_{tool_b}']):.0f}%).",
        f"NES is higher with {tool_a} in {share(w[f'NES_{tool_a}'] > w[f'NES_{tool_b}']):.0f}% of terms.",
    ]
    return per_tool, findings


def plot_shared_term_support(
    annotated: pd.DataFrame,
    tool_a: str = "SWAPS",
    tool_b: str = "IonQuant",
    fig_dir: str | None = None,
    fig_name_suffix: str = "",
    score: str = "fdr",
    axes=None,
):
    """
    Shared pathways, tool_a (y) vs tool_b (x), one point per region-term pair
    (jittered; above the diagonal = more / higher with ``tool_a``): members of
    the term quantified (K), region-specific members (k), and ``score``:
    ``"fdr"`` (-log10 FDR) or ``"NES"`` (GSEA enrichment score). ``axes``: three
    existing axes to draw into (layout and saving then left to the caller).
    """
    w = _shared_term_table(annotated, tool_a, tool_b, ("k", "K", score))
    rng = np.random.default_rng(0)
    jitter = lambda x: x * np.exp(rng.uniform(-0.04, 0.04, len(x)))
    external_axes = axes is not None
    if external_axes:
        fig = axes[0].figure
    else:
        fig, axes = plt.subplots(1, 3, figsize=(17, 5))

    for ax, metric, label in (
        (axes[0], "K", "members quantified (K)"),
        (axes[1], "k", "region-specific members (k)"),
    ):
        x, y = w[f"{metric}_{tool_b}"], w[f"{metric}_{tool_a}"]
        lim = float(max(x.max(), y.max())) * 1.2
        ax.scatter(jitter(x), jitter(y), s=10, alpha=0.4)
        ax.plot([1, lim], [1, lim], "r--", lw=1)
        ax.set(xlabel=f"{label}, {tool_b}", ylabel=f"{label}, {tool_a}",
               title=f"{label[0].upper() + label[1:]} per shared term",
               xscale="log", yscale="log")
        ax.text(0.03, 0.97, f"{tool_a} higher: {100 * (y > x).mean():.0f}%\n{tool_b} higher: {100 * (x > y).mean():.0f}%",
                transform=ax.transAxes, va="top", fontsize=9)

    if score == "fdr":
        value, label = (lambda t: -np.log10(w[f"fdr_{t}"])), "-log10 FDR"
    else:
        value, label = (lambda t: w[f"{score}_{t}"]), score
    lim = float(max(value(tool_a).max(), value(tool_b).max()))
    axes[2].scatter(value(tool_b), value(tool_a), s=10, alpha=0.4)
    axes[2].plot([0, lim], [0, lim], "r--", lw=1)
    axes[2].set(xlabel=f"{label}, {tool_b}", ylabel=f"{label}, {tool_a}", title="Enrichment significance")
    if external_axes:
        return fig
    plt.tight_layout()

    if fig_dir is not None:
        os.makedirs(fig_dir, exist_ok=True)
        for ext in ("png", "svg"):
            fig.savefig(os.path.join(fig_dir, f"shared_term_support{fig_name_suffix}.{ext}"),
                        dpi=300, bbox_inches="tight")
    return fig


def compare_pathway_enrichment(
    pairwise_by_tool: dict[str, pd.DataFrame],
    protein_to_gene: pd.Series,
    libraries: dict[str, str] | None = None,
    cache_dir: str | None = None,
    alpha: float = 0.05,
    min_pairs: int = 3,
    strict_min_pairs: int = 5,
    strict_min_abs_log2fc: float = 0.585,
    min_genes: int = 10,
    exclude_groups: tuple[str, ...] = ("Fresh",),
) -> pd.DataFrame:
    """
    Run region-up enrichment for every tool (each against its own tested
    background) under the default and a stricter region-up rule, and return
    all tested terms annotated by :func:`annotate_term_support`.

    Parameters
    ----------
    pairwise_by_tool : dict
        ``{tool name: pairwise DE table}`` (``RegionDEAResult.pairwise_results``).
    protein_to_gene : pd.Series
        Protein ID -> gene symbol (see :func:`uniprot_to_gene_symbols`).
    libraries : dict, optional
        ``{display label: Enrichr library name}``; default GO BP/MF/CC + KEGG.
    strict_min_pairs, strict_min_abs_log2fc : int, float
        Stricter region-up rule used for the robustness flag (>= 5 pairs and
        |log2FC| >= 1.5-fold by default).
    """
    libraries = libraries or DEFAULT_LIBRARIES
    gene_sets = {
        label: load_gene_set_library(name, cache_dir) for label, name in libraries.items()
    }

    def _run(**rule):
        tables = []
        for tool, pairwise in pairwise_by_tool.items():
            up, background = region_up_gene_sets(
                pairwise, protein_to_gene, alpha=alpha, exclude_groups=exclude_groups, **rule
            )
            tables.append(run_region_enrichment(up, background, gene_sets, tool, min_genes))
        return pd.concat(tables, ignore_index=True)

    default = _run(min_pairs=min_pairs)
    strict = _run(min_pairs=strict_min_pairs, min_abs_log2fc=strict_min_abs_log2fc)
    return annotate_term_support(default, strict, alpha=alpha)


def _add_gsea_member_counts(table: pd.DataFrame) -> pd.DataFrame:
    """Add ``k`` (leading-edge size) and ``K`` (members ranked) from gseapy's ``Tag %`` if absent."""
    if "k" in table and "K" in table:
        return table
    k_K = table["Tag %"].str.split("/", expand=True).astype(int)
    return table.assign(k=k_K[0], K=k_K[1])


def compare_gsea_enrichment(
    pairwise_by_tool: dict[str, pd.DataFrame],
    protein_to_gene: pd.Series,
    libraries: dict[str, str] | None = None,
    cache_dir: str | None = None,
    alpha: float = 0.05,
    exclude_groups: tuple[str, ...] = ("Fresh",),
    **gsea_kwargs,
) -> pd.DataFrame:
    """
    Pre-ranked GSEA of every region for every tool, ranking genes by their mean
    log2FC against the other groups (:func:`region_mean_log2fc_rankings`).
    ``sig`` is NES > 0 and FDR < ``alpha``; ``sig_other_tool`` and ``support``
    (``shared`` / ``tool-only``) follow :func:`annotate_term_support`. Default
    libraries are GO BP and KEGG.
    """
    libraries = libraries or GSEA_LIBRARIES
    gene_sets = {
        label: load_gene_set_library(name, cache_dir) for label, name in libraries.items()
    }
    tables = [
        run_region_gsea(
            region_mean_log2fc_rankings(pairwise, protein_to_gene, exclude_groups),
            gene_sets, tool, **gsea_kwargs,
        )
        for tool, pairwise in pairwise_by_tool.items()
    ]
    out = pd.concat(tables, ignore_index=True)
    out = _add_gsea_member_counts(out)
    out["sig"] = (out["NES"] > 0) & (out["fdr"] < alpha)
    out = _flag_sig_other_tool(out)
    out["support"] = np.select(
        [out["sig"] & out["sig_other_tool"], out["sig"]], ["shared", "tool-only"], default=None
    )
    return out


def plot_term_support(
    annotated: pd.DataFrame,
    fig_dir: str | None = None,
    fig_name_suffix: str = "",
    label_a: str = "SWAPS",
    label_b: str = "IonQuant",
    color_a: str = "tomato",
    color_b: str = "steelblue",
    axes=None,
):
    """
    Diverging stacked bars in the format of ``plot_pairwise_de_overlap``: significant
    (region, term) pairs per library (left) and significant terms per region (right).
    Positive stack: terms enriched in both tools (shared, counted once) plus
    ``label_a``-only terms; negative bar: ``label_b``-only terms. Groups are sorted by
    total unique terms, descending. Returns the figure. ``axes``: two existing axes
    (by library, by region) to draw into; saving is then left to the caller.
    """
    sig = annotated[annotated["sig"]]

    def overlap_by(group_col: str) -> pd.DataFrame:
        sig_a = sig[sig["tool"] == label_a].groupby(group_col)["sig_other_tool"]
        sig_b = sig[sig["tool"] == label_b].groupby(group_col)["sig_other_tool"]
        out = pd.DataFrame(
            {
                "n_shared": sig_a.sum(),
                "n_a_only": sig_a.apply(lambda v: (~v).sum()),
                "n_b_only": sig_b.apply(lambda v: (~v).sum()),
            }
        ).fillna(0)
        return out.loc[out.sum(axis=1).sort_values(ascending=False).index]

    external_axes = axes is not None
    if external_axes:
        fig = axes[0].figure
    else:
        fig, axes = plt.subplots(
            1, 2, figsize=(19, 5), gridspec_kw={"width_ratios": [1, 1.4]}, constrained_layout=True
        )
    for ax, group_col, title, ylabel in [
        (axes[0], "library", "Enriched terms by library", "# significant (region, term)"),
        (axes[1], "region", "Enriched terms per region", "# significant terms"),
    ]:
        overlap = overlap_by(group_col)
        plot_diverging_overlap_bars(
            ax, list(overlap.index), overlap["n_shared"], overlap["n_a_only"],
            overlap["n_b_only"], label_a, label_b, color_a, color_b, ylabel,
        )
        ax.set_title(title)
        ax.set_xlabel(group_col)

    if fig_dir is not None and not external_axes:
        os.makedirs(fig_dir, exist_ok=True)
        for ext in ("png", "svg"):
            fig.savefig(
                os.path.join(fig_dir, f"term_support{fig_name_suffix}.{ext}"),
                dpi=300, bbox_inches="tight",
            )
    return fig
