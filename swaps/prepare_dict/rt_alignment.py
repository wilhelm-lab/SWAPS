"""Per-run RT drift correction for the cross-run RT search window.

Each run's RT offset from a common (consensus) time axis is fit from MS/MS
identifications shared across runs. The per-peptide search window is then
built in consensus time and mapped back into every run's own time axis, so a
run that elutes systematically early/late gets a window centred on where the
peptide actually elutes there.
"""

import logging
from dataclasses import dataclass
from typing import Iterable, List, Sequence

import numpy as np
import pandas as pd

Logger = logging.getLogger(__name__)

WINDOW_COLS = ("RT_search_left", "RT_search_center", "RT_search_right")
GROUP_WINDOW_COLS = ("GroupRT_search_left", "GroupRT_search_right")


@dataclass
class RunRtOffsets:
    """offsets[run] at grid = that run's RT minus consensus RT (minutes)."""

    grid: np.ndarray
    offsets: pd.DataFrame

    def at(self, run: str, rt) -> np.ndarray:
        rt = np.asarray(rt, dtype=float)
        if run not in self.offsets.columns or len(self.grid) == 0:
            return np.zeros_like(rt)
        return np.interp(rt, self.grid, self.offsets[run].to_numpy())

    def to_frame(self) -> pd.DataFrame:
        return (
            self.offsets.set_index(pd.Index(self.grid, name="rt_consensus"))
            .rename_axis(columns="run")
            .stack()
            .rename("offset_min")
            .reset_index()
        )


def _per_run_offset_at(piv: pd.DataFrame, grid: np.ndarray, off: pd.DataFrame) -> pd.DataFrame:
    return pd.DataFrame(
        {r: np.interp(piv[r].to_numpy(), grid, off[r].to_numpy()) for r in piv.columns},
        index=piv.index,
    )


def fit_run_rt_offsets(
    evidence: pd.DataFrame,
    id_cols: Sequence[str] = ("Sequence", "Modifications", "Charge"),
    run_col: str = "Raw file",
    rt_col: str = "Retention time",
    match_col: str = "Type",
    bin_width: float = 0.25,
    min_runs: int = 3,
    smooth_bins: int = 3,
    min_bin_anchors: int = 20,
    n_iter: int = 10,
) -> RunRtOffsets:
    """Fit per-run RT offsets from MS/MS-identified peptides seen in >= min_runs runs.

    Alternates between a per-peptide consensus RT (mean of offset-corrected
    run RTs) and per-run offsets (median residual per consensus-RT bin,
    gap-interpolated, rolling-smoothed, centred to mean 0 across runs).
    Bins with < min_bin_anchors anchors of a run take the nearest supported
    bin's value (flat at gradient edges). Runs without anchors get offset 0.
    """
    runs = sorted(evidence[run_col].dropna().unique())
    msms = evidence[~evidence[match_col].str.contains("MATCH", na=False)]
    piv = msms.groupby(list(id_cols) + [run_col], dropna=False)[rt_col].mean().unstack(run_col)
    piv = piv[piv.notna().sum(axis=1) >= min_runs]
    if piv.empty or piv.shape[1] < 2:
        Logger.warning("RT alignment: no peptides shared by >= %d runs; offsets set to 0", min_runs)
        return RunRtOffsets(np.empty(0), pd.DataFrame(columns=runs, dtype=float))

    lo, hi = np.nanmin(piv.to_numpy()), np.nanmax(piv.to_numpy())
    edges = np.arange(np.floor(lo / bin_width) * bin_width, hi + bin_width, bin_width)
    grid = (edges[:-1] + edges[1:]) / 2
    bins = pd.RangeIndex(len(grid))
    off = pd.DataFrame(0.0, index=bins, columns=piv.columns)
    for _ in range(n_iter):
        cons = (piv - _per_run_offset_at(piv, grid, off)).mean(axis=1)
        bin_idx = pd.cut(cons, edges, labels=False)
        resid = piv.sub(cons, axis=0).groupby(bin_idx.to_numpy())
        med = resid.median().reindex(bins)
        med = med.where(resid.count().reindex(bins).fillna(0) >= min_bin_anchors)
        med = med.interpolate(limit_direction="both").fillna(0.0)
        med = med.rolling(smooth_bins, center=True, min_periods=1).mean()
        off = med.sub(med.mean(axis=1), axis=0)

    off = off.reindex(columns=runs, fill_value=0.0)
    Logger.info(
        "RT alignment: %d anchor peptides, max |offset| per run (s): %s",
        len(piv),
        (off.abs().max() * 60).round(1).to_dict(),
    )
    return RunRtOffsets(grid, off)


def align_evidence_rt(
    evidence: pd.DataFrame,
    offsets: RunRtOffsets,
    run_col: str = "Raw file",
    rt_col: str = "Retention time",
) -> pd.DataFrame:
    """Copy of evidence with rt_col moved from each run's time into consensus time."""
    out = evidence.copy()
    for run, idx in out.groupby(run_col).groups.items():
        rt = out.loc[idx, rt_col].to_numpy(dtype=float)
        out.loc[idx, rt_col] = rt - offsets.at(run, rt)
    return out


def add_per_run_rt_windows(
    dict_df: pd.DataFrame, offsets: RunRtOffsets, runs: Iterable[str]
) -> pd.DataFrame:
    """Add {run}_<col> for every consensus-time RT window column present."""
    cols = [c for c in WINDOW_COLS + GROUP_WINDOW_COLS if c in dict_df.columns]
    new = {
        f"{run}_{c}": dict_df[c].to_numpy(dtype=float) + offsets.at(run, dict_df[c])
        for run in runs
        for c in cols
    }
    return pd.concat([dict_df, pd.DataFrame(new, index=dict_df.index)], axis=1)


def per_run_rt_col(dict_df: pd.DataFrame, run: str, col: str) -> str:
    """The run's own window column if present, else the shared one."""
    run_col = f"{run}_{col}"
    return run_col if run_col in dict_df.columns else col


def with_run_rt_window(dict_df: pd.DataFrame, run: str) -> pd.DataFrame:
    """dict_df with the shared RT window columns replaced by run's own (if any)."""
    cols: List[str] = [
        c for c in WINDOW_COLS + GROUP_WINDOW_COLS if f"{run}_{c}" in dict_df.columns
    ]
    if not cols:
        return dict_df
    return dict_df.assign(**{c: dict_df[f"{run}_{c}"] for c in cols})
