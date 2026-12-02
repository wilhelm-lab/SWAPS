"""Per-run RT / IM drift correction for the cross-run search windows.

Each run's offset from a common (consensus) axis is fit from MS/MS
identifications shared across runs. The per-peptide search window is then
built on the consensus axis and mapped back onto every run's own axis, so a
run that elutes systematically early/late (RT) or whose mobility calibration
drifted (IM) gets a window centred on where the peptide actually is there.
With both axes aligned, every run's image crop is already registered to the
others, so match_features can force a (0, 0) shift
(MATCH_FEATURES_KWARGS.broad_alignment.shift_source = "zero").
"""

import logging
from dataclasses import dataclass
from typing import Iterable, List, Sequence

import numpy as np
import pandas as pd

Logger = logging.getLogger(__name__)


@dataclass(frozen=True)
class AlignAxis:
    name: str
    evidence_col: str
    window_cols: tuple
    log_scale: float
    log_unit: str


RT_AXIS = AlignAxis(
    name="rt",
    evidence_col="Retention time",
    window_cols=(
        "RT_search_left", "RT_search_center", "RT_search_right",
        "GroupRT_search_left", "GroupRT_search_right",
    ),
    log_scale=60.0,
    log_unit="s",
)
# IM drift is a mobility-calibration drift: offsets scale with 1/K0, so the
# curve is binned on consensus 1/K0 (not RT)
IM_AXIS = AlignAxis(
    name="im",
    evidence_col="1/K0",
    window_cols=(
        "IM_search_left", "IM_search_center", "IM_search_right",
        "GroupIM_search_left", "GroupIM_search_center", "GroupIM_search_right",
    ),
    log_scale=1.0,
    log_unit="1/K0",
)
AXES = (RT_AXIS, IM_AXIS)


@dataclass
class RunOffsets:
    """offsets[run] at grid = that run's value minus the consensus value."""

    grid: np.ndarray
    offsets: pd.DataFrame
    axis: str = "rt"

    def at(self, run: str, x) -> np.ndarray:
        x = np.asarray(x, dtype=float)
        if run not in self.offsets.columns or len(self.grid) == 0:
            return np.zeros_like(x)
        return np.interp(x, self.grid, self.offsets[run].to_numpy())

    def to_frame(self) -> pd.DataFrame:
        return (
            self.offsets.set_index(pd.Index(self.grid, name=f"{self.axis}_consensus"))
            .rename_axis(columns="run")
            .stack()
            .rename("offset")
            .reset_index()
        )


def _per_run_offset_at(piv: pd.DataFrame, grid: np.ndarray, off: pd.DataFrame) -> pd.DataFrame:
    return pd.DataFrame(
        {r: np.interp(piv[r].to_numpy(), grid, off[r].to_numpy()) for r in piv.columns},
        index=piv.index,
    )


def fit_run_offsets(
    evidence: pd.DataFrame,
    axis: AlignAxis = RT_AXIS,
    id_cols: Sequence[str] = ("Sequence", "Modifications", "Charge"),
    run_col: str = "Raw file",
    match_col: str = "Type",
    bin_width: float = 0.25,
    min_runs: int = 3,
    smooth_bins: int = 3,
    min_bin_anchors: int = 20,
    n_iter: int = 10,
) -> RunOffsets:
    """Fit per-run offsets of axis.evidence_col from MS/MS-identified peptides
    seen in >= min_runs runs.

    Alternates between a per-peptide consensus value (mean of offset-corrected
    run values) and per-run offsets (median residual per consensus bin,
    gap-interpolated, rolling-smoothed, centred to mean 0 across runs).
    Bins with < min_bin_anchors anchors of a run take the nearest supported
    bin's value (flat at the axis edges). Runs without anchors get offset 0.
    """
    value_col = axis.evidence_col
    runs = sorted(evidence[run_col].dropna().unique())
    msms = evidence[~evidence[match_col].str.contains("MATCH", na=False)]
    piv = msms.groupby(list(id_cols) + [run_col], dropna=False)[value_col].mean().unstack(run_col)
    piv = piv[piv.notna().sum(axis=1) >= min_runs]
    if piv.empty or piv.shape[1] < 2:
        Logger.warning(
            "%s alignment: no peptides shared by >= %d runs; offsets set to 0",
            axis.name.upper(), min_runs,
        )
        return RunOffsets(np.empty(0), pd.DataFrame(columns=runs, dtype=float), axis.name)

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
        "%s alignment: %d anchor peptides, max |offset| per run (%s): %s",
        axis.name.upper(),
        len(piv),
        axis.log_unit,
        (off.abs().max() * axis.log_scale).round(4).to_dict(),
    )
    return RunOffsets(grid, off, axis.name)


def _axis_of(offsets: RunOffsets) -> AlignAxis:
    return next(a for a in AXES if a.name == offsets.axis)


def align_evidence(
    evidence: pd.DataFrame, offsets: RunOffsets, run_col: str = "Raw file"
) -> pd.DataFrame:
    """Copy of evidence with the offsets' axis column moved onto the consensus axis."""
    value_col = _axis_of(offsets).evidence_col
    out = evidence.copy()
    for run, idx in out.groupby(run_col).groups.items():
        x = out.loc[idx, value_col].to_numpy(dtype=float)
        out.loc[idx, value_col] = x - offsets.at(run, x)
    return out


def add_per_run_windows(
    dict_df: pd.DataFrame, offsets: RunOffsets, runs: Iterable[str]
) -> pd.DataFrame:
    """Add {run}_<col> for every consensus-axis window column present."""
    cols = [c for c in _axis_of(offsets).window_cols if c in dict_df.columns]
    new = {
        f"{run}_{c}": dict_df[c].to_numpy(dtype=float) + offsets.at(run, dict_df[c])
        for run in runs
        for c in cols
    }
    return pd.concat([dict_df, pd.DataFrame(new, index=dict_df.index)], axis=1)


def has_per_run_windows(dict_df: pd.DataFrame, run: str, axis: AlignAxis) -> bool:
    return f"{run}_{axis.window_cols[0]}" in dict_df.columns


def per_run_col(dict_df: pd.DataFrame, run: str, col: str) -> str:
    """The run's own window column if present, else the shared one."""
    run_col = f"{run}_{col}"
    return run_col if run_col in dict_df.columns else col


def with_run_windows(dict_df: pd.DataFrame, run: str) -> pd.DataFrame:
    """dict_df with the shared RT/IM window columns replaced by run's own (if any)."""
    cols: List[str] = [
        c for a in AXES for c in a.window_cols if f"{run}_{c}" in dict_df.columns
    ]
    if not cols:
        return dict_df
    return dict_df.assign(**{c: dict_df[f"{run}_{c}"] for c in cols})
