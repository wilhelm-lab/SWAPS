import logging
import time
from concurrent.futures import ProcessPoolExecutor, as_completed
from collections.abc import Collection
from typing import Any

import numpy as np
import pandas as pd
import duckdb
from scipy.ndimage import gaussian_filter1d
from scipy.signal import correlate, correlation_lags, find_peaks, savgol_filter
from .image_processing import detect_1d_peak_with_watershed
import tqdm

import os
from cowarp import warp
from .helper import load_peptide_batch_df_from_partquet, get_rt_window
from .match_features import _confounder_pool, _save_or_show, _profile_correlation, _denoise_kwargs_for_stage, _log_transform_enabled, _parse_seg_mask_thres, _parse_jump_dist_thres

Logger = logging.getLogger(__name__)
_COWARP_FALLBACK_LOGGED = False
_WORKER_CONTEXT: dict[str, Any] = {}

_SHAPE_PROFILE_LEN = 32
_SHAPE_KEYS = frozenset({
    "rt_profile", "curve_moments", "profile_resampled",
    "deriv_resampled", "shape_descriptor_ok", "profile_entropy",
})

# Per-curve dominance features added to results_target/results_decoy via
# passthrough from the pp dict at each compare_peak_properties_1d call site.
_DOMINANCE_KEYS = (
    "basin_dominance",
    "full_apex_offset",
    "strongest_competitor_ratio",
    "n_taller_peaks",
)


# Max L2 distance between two vectors in [0,1]^_SHAPE_PROFILE_LEN
_L2_FALLBACK = float(np.sqrt(float(_SHAPE_PROFILE_LEN)))
_MOMENT_FALLBACK = {
    "moment_std_diff": 20.0,
}
_SHAPE_FALLBACKS = {
    "profile_entropy_diff": float(np.log(float(_SHAPE_PROFILE_LEN))),  # max entropy for uniform dist
    "peak_width_ratio": 10.0,
    "xcorr_center_ratio": 0.0,
    "xcorr_peak_lag": 1.0,
    "apex_pos_diff": 1.0,
}

def compute_rt_alignment_shift(
    activation_curve_ref: np.ndarray,
    activation_curve_target: np.ndarray,
    rt_exp_center_ref: int,
    rt_exp_center_target: int,
    max_lag: int | None = 20,
    alignment_method: str = "xcorr",
    gaussian_sigma: float = 0.0,
) -> int:
    """Compute frame shift of target relative to reference."""
    if gaussian_sigma > 0 and alignment_method == "xcorr":
        activation_curve_ref = smooth_curve_with_gaussian(activation_curve_ref, gaussian_sigma)
        activation_curve_target = smooth_curve_with_gaussian(activation_curve_target, gaussian_sigma)

    if alignment_method == "xcorr":
        xcorr_shift = estimate_rt_shift_xcorr(
            activation_curve_ref,
            activation_curve_target,
            max_lag=max_lag,
        )
        if xcorr_shift is not None:
            return int(xcorr_shift)

    # Both fallbacks below must respect max_lag. estimate_rt_shift_xcorr returns
    # None whenever either curve is all-zero or flat -- which, since the decoy
    # availability filter was removed, happens routinely for swap decoys whose
    # peptide is absent in a run, and almost never for targets (they are gated on
    # intensity_sum > 0). An unclipped fallback can therefore return a shift of up
    # to +/-len(curve) for decoys only, pushing the basin out of the curve's index
    # range: that is both a bug and a target/decoy asymmetry.
    def _clip(v: int) -> int:
        return int(np.clip(v, -int(max_lag), int(max_lag))) if max_lag is not None else int(v)

    if rt_exp_center_ref > 0 and rt_exp_center_target > 0:
        return _clip(rt_exp_center_ref - rt_exp_center_target)

    apex_ref = int(np.argmax(activation_curve_ref)) if activation_curve_ref.max() > 0 else len(activation_curve_ref) // 2
    apex_target = int(np.argmax(activation_curve_target)) if activation_curve_target.max() > 0 else len(activation_curve_target) // 2
    return _clip(apex_ref - apex_target)


def estimate_rt_shift_xcorr(
    activation_curve_ref: np.ndarray,
    activation_curve_target: np.ndarray,
    max_lag: int | None = 20,
    min_overlap_frac: float = 0.0,
    normalize: bool = False,
) -> int | None:
    """Estimate a constant lag using cross-correlation.

    Default behaviour (min_overlap_frac=0, normalize=False): raw correlation
    score at every lag within max_lag.

    For normalised searches (normalize=True) each lag is scored on equal footing
    (corr / sqrt(n_overlap), mirroring IMS match_template NCC), and lags with
    too few overlapping samples are excluded first.

    IMS geometric analogue (derived from match_features.align_images_to_reference):
    with template_frac=f the reference patch spans 2*f*dim rows, centred at the
    anchor (template_rt_start ≈ (0.5-f)*dim for a centred anchor).
    skimage.feature.match_template's correlation surface has dim-2*f*dim+1 rows,
    so match_topleft ∈ [0,(1-2f)*dim], giving shift ∈ [-(0.5-f)*dim,+(0.5-f)*dim]
    — symmetric ±(0.5-f)*dim, i.e. ±0.4·dim at template_frac=0.1.
    """
    ref = np.asarray(activation_curve_ref, dtype=np.float32)
    tgt = np.asarray(activation_curve_target, dtype=np.float32)

    if ref.size == 0 or tgt.size == 0:
        return None

    # Fast zero-fill check
    if np.max(np.abs(ref)) == 0 or np.max(np.abs(tgt)) == 0:
        return None

    ref = ref - ref.mean()
    tgt = tgt - tgt.mean()

    # Early exit for flat signals
    ref_norm = np.linalg.norm(ref)
    tgt_norm = np.linalg.norm(tgt)
    if ref_norm < 1e-6 or tgt_norm < 1e-6:
        return None

    ref = ref / ref_norm
    tgt = tgt / tgt_norm

    corr = correlate(tgt, ref, mode="full", method="fft")
    lags = correlation_lags(tgt.size, ref.size, mode="full")

    # Per-lag overlap count used for normalization and the overlap floor.
    n_min = float(min(ref.size, tgt.size))
    n_overlap = np.minimum.reduce([
        np.full(lags.shape, n_min),
        (ref.size + lags).astype(np.float32),
        (tgt.size - lags).astype(np.float32),
    ])

    keep = (n_overlap >= min_overlap_frac * n_min) if min_overlap_frac > 0 else np.ones(lags.shape, bool)
    if max_lag is not None:
        keep &= np.abs(lags) <= int(max_lag)
    if not keep.any():
        return None

    scores = corr / np.sqrt(np.maximum(n_overlap, 1.0)) if normalize else corr
    best_lag = int(lags[keep][np.argmax(scores[keep])])
    # scipy correlate(tgt, ref) at lag k computes sum_n tgt[n+k]*ref[n], so lag k means
    # "shift tgt LEFT by k to align with ref" → the array shift to apply is -k.
    return -best_lag


def _pad_or_crop_curve(curve: np.ndarray, target_len: int) -> np.ndarray:
    curve = np.asarray(curve, dtype=np.float32)
    if curve.size == target_len:
        return curve
    if curve.size > target_len:
        return curve[:target_len]
    padded = np.zeros(target_len, dtype=np.float32)
    padded[: curve.size] = curve
    return padded


def _sym_pad_crop_curve(curve: np.ndarray, target_len: int) -> np.ndarray:
    """1D analogue of helper.sym_pad_crop_2d: symmetric centre-pad or centre-crop.

    Mirrors the IMS path where get_pept_act_from_parquet(…, shape=target_shape)
    calls sym_pad_crop_2d to fit the decoy image into the target's spatial extent.
    Always returns a fresh array (never an alias of the input) and preserves dtype,
    matching sym_pad_crop_2d's behaviour exactly.
    """
    curve = np.asarray(curve)
    src_len = curve.size
    diff = target_len - src_len
    bef = diff // 2  # floor division → same rounding as sym_pad_crop_2d
    result = np.zeros(target_len, dtype=curve.dtype)
    if diff >= 0:
        result[bef : bef + src_len] = curve
    else:
        result[:] = curve[-bef : -bef + target_len]
    return result


def shift_curve_zero_padded(curve: np.ndarray, shift: int, target_len: int | None = None) -> np.ndarray:
    """Shift a curve by an integer lag while keeping the output length fixed."""
    curve = np.asarray(curve, dtype=np.float32)
    if target_len is None:
        target_len = int(curve.size)
    
    if curve.size == 0 or target_len == 0:
        return np.zeros(target_len, dtype=np.float32)

    shifted = np.zeros(target_len, dtype=np.float32)

    if shift >= 0:
        length = min(curve.size, target_len - shift)
        if length > 0:
            shifted[shift:shift + length] = curve[:length]
    else:
        src_start = -shift
        length = min(curve.size - src_start, target_len)
        if length > 0:
            shifted[:length] = curve[src_start:src_start + length]
    
    return shifted


def smooth_curve_with_gaussian(curve: np.ndarray, sigma: float) -> np.ndarray:
    """Smooth a 1D curve with a Gaussian kernel"""
    curve = np.asarray(curve, dtype=np.float32)
    if curve.size == 0 or sigma <= 0:
        return curve
    if curve.size < 3:
        return curve
    return gaussian_filter1d(curve, sigma=float(sigma), mode="nearest", truncate=3.0).astype(np.float32)


def _denoise_1d_curve_for_quant(
    curve: np.ndarray,
    smooth_sigma: float = 0.0,
    threshold: float | None = None,
    min_width: int | None = None,
    log_transform: bool = False,
) -> np.ndarray:
    """1D analog of smooth_and_denoise_image (smooth → clean → optional log_transform).

    log_transform=False (default): raw/alignment denoising — absolute intensities
        preserved for correct intensity_sum; log would distort them.
    log_transform=True: consensus-stage denoising before watershed, mirroring IMS
        smooth_and_denoise_image(consensus, log_transform=True) in
        segment_consensus_from_aligned (IMS:3707). Smoothing in linear space before
        log prevents zero/low-activation frames from becoming deep valleys in the
        flood surface (log-first would amplify those gaps into spurious basin splits).

    smooth_sigma : Gaussian sigma applied in LINEAR space (IMS: smooth.gaussian_kwargs.sigma).
    threshold    : Zero out frames below this absolute intensity (IMS: clean.threshold).
    min_width    : Remove isolated non-zero segments shorter than this many frames
                  (IMS: clean.remove_kwargs.min_size, remove_small_objects connectivity=2).
    log_transform: Apply log2(1 + x) after smooth/clean (IMS: smooth_and_denoise_image
                  log_transform param, enabled via denoise.log_transform.enabled).

    Config: MATCH_FEATURES_KWARGS.denoise.smooth/clean staged at "raw" (alignment) or
    "consensus" (watershed); log_transform via _log_transform_enabled(denoise_cfg).
    """
    result = np.asarray(curve, dtype=np.float32)
    if smooth_sigma > 0:
        result = smooth_curve_with_gaussian(result, smooth_sigma)
    if threshold is not None and threshold > 0:
        result = np.where(result >= float(threshold), result, 0.0).astype(np.float32)
    if min_width is not None and min_width > 1:
        from scipy.ndimage import label as _nd_label
        labeled, n_regions = _nd_label(result > 0)
        for region_id in range(1, n_regions + 1):
            mask = labeled == region_id
            if int(mask.sum()) < int(min_width):
                result[mask] = 0.0
    if log_transform:
        result = np.log2(1 + result)
    return result


def _smooth_sigma_scalar(denoise_kwargs: "dict | None", default: float) -> float:
    """First-axis gaussian sigma from staged denoise kwargs (the RT axis in 1D);
    config sigma may be a per-axis list ([rt, im] in IMS) or a scalar."""
    s = (((denoise_kwargs or {}).get("smooth") or {}).get("gaussian_kwargs") or {}).get("sigma", default)
    return float(s[0] if isinstance(s, (list, tuple)) else s)


def _resolve_raw_denoise(denoise_cfg: dict) -> "tuple[float, float | None, int | None, bool]":
    """Resolve raw-stage (pre-alignment) denoise params → (sigma, threshold, min_width, enabled).

    Staged ops (smooth/clean with at="raw") win when configured. Otherwise smoothing
    falls back to denoise.raw_curve_smooth_sigma (non-IMS-only key, default 1.0):
    the sparse-solve curves are mostly zero frames with run-specific zero patterns,
    and aligning/scoring on them directly yields noisy shifts and depressed
    template_matching_score for true matches. 0 disables. clean stays purely staged;
    quantification (intensity_sum) always uses the raw curves regardless.
    """
    raw_kwargs = _denoise_kwargs_for_stage(denoise_cfg, "raw")
    sigma = _smooth_sigma_scalar(raw_kwargs, 0.0)
    if sigma <= 0:
        sigma = float(denoise_cfg.get("raw_curve_smooth_sigma", 1.0))
    threshold = (raw_kwargs.get("clean") or {}).get("threshold", None)
    min_width = ((raw_kwargs.get("clean") or {}).get("remove_kwargs") or {}).get("min_size", None)
    return sigma, threshold, min_width, bool(raw_kwargs) or sigma > 0


def _resample_maxnorm(p: np.ndarray, n: int = _SHAPE_PROFILE_LEN) -> np.ndarray:
    """Resample to n points then max-normalize to [0, 1].

    Unlike L2-norm, this preserves relative peak width: a narrow peak in 32 bins
    has a different shape than a broad one, giving profile_l2_dist real dynamic range.
    """
    x_old = np.linspace(0.0, 1.0, p.size)
    r = np.interp(np.linspace(0.0, 1.0, n), x_old, p)
    return r / (r.max() + 1e-8)


def _profile_entropy(q: np.ndarray) -> float:
    """Shannon entropy of a probability-mass vector q (must already sum to 1)."""
    q_clip = np.clip(q, 1e-10, None)
    return float(-np.dot(q_clip, np.log(q_clip)))


def _apex_window(curve: np.ndarray, apex_local: int, frac: float = 0.6) -> np.ndarray:
    """Fixed-fraction window centred on the apex -- 1D analog of SIFT patch_size=0.6*min(shape)."""
    half = max(2, int(round(frac * len(curve) / 2)))
    lo = max(0, apex_local - half)
    hi = min(len(curve), apex_local + half + 1)
    return curve[lo:hi]


def _curve_shape_descriptors(
    profile: np.ndarray,
    window: np.ndarray | None = None,
    smooth_sigma: float = 1.0,
    min_len: int = 5,
) -> dict:
    """Per-candidate 1D shape descriptors (Zernike/SIFT analogs).

    Returns a dict with the non-rt_profile members of _SHAPE_KEYS.
    Zernike analog: standardized central moments of the basin profile.
    SIFT analog: Savitzky-Golay first derivative of the resampled apex window.
    """
    p = np.asarray(profile, np.float64)
    w = np.asarray(profile if window is None else window, np.float64)
    ok = (
        p.size >= min_len and w.size >= min_len
        and np.isfinite(p).all() and np.isfinite(w).all()
        and p.sum() > 0 and w.sum() > 0 and (p >= 0).all()
    )
    if not ok:
        return {
            "curve_moments": np.full(3, np.nan, np.float32),
            "profile_resampled": np.full(_SHAPE_PROFILE_LEN, np.nan, np.float32),
            "deriv_resampled": np.full(_SHAPE_PROFILE_LEN, np.nan, np.float32),
            "profile_entropy": float("nan"),
            "shape_descriptor_ok": False,
        }
    if smooth_sigma > 0:
        p = smooth_curve_with_gaussian(p.astype(np.float32), smooth_sigma).astype(np.float64)
        w = smooth_curve_with_gaussian(w.astype(np.float32), smooth_sigma).astype(np.float64)

    # Standardized central moments (Zernike analog) — only std is informative;
    # skew/kurt are near-zero for all unimodal basins so not stored.
    q = p / p.sum()
    idx = np.arange(q.size, dtype=np.float64)
    mu = idx @ q
    c = idx - mu
    var = (c ** 2) @ q
    std = np.sqrt(var) if var > 0 else 1.0
    z = c / std
    moments = np.array([std, (z ** 3) @ q, ((z ** 4) @ q) - 3.0], dtype=np.float32)

    entropy = _profile_entropy(q)

    # Max-normed profiles preserve relative peak width in [0,1]^n so that
    # profile_l2_dist / deriv_l2_dist have genuine dynamic range.
    # The derivative is NOT further normalized so its amplitude encodes steepness.
    prof_r = _resample_maxnorm(p)
    win_r = _resample_maxnorm(w)
    deriv = savgol_filter(win_r, window_length=5, polyorder=2, deriv=1)
    return {
        "curve_moments": moments,
        "profile_resampled": prof_r.astype(np.float32),
        "deriv_resampled": deriv.astype(np.float32),
        "profile_entropy": entropy,
        "shape_descriptor_ok": True,
    }


def align_1d_curve_to_reference(
    reference_curve: np.ndarray,
    target_curve: np.ndarray,
    rt_exp_center_ref: int,
    rt_exp_center_target: int,
    max_lag: int | None = 20,
    alignment_method: str = "xcorr",
    cowarp_kwargs: dict | None = None,
    gaussian_sigma: float = 0.0,
) -> tuple[np.ndarray, int, float]:
    """Align one curve to a reference curve and return aligned curve, integer shift and score."""
    reference_curve = np.asarray(reference_curve, dtype=np.float32)
    target_curve = np.asarray(target_curve, dtype=np.float32)
    target_len = int(reference_curve.size)

    if alignment_method == "cowarp":
        if reference_curve.size > 0 and target_curve.size > 0:
            cowarp_error = None
            try:
                cowarp_kwargs = cowarp_kwargs or {}
                warped_curve, correlation = warp(reference_curve.copy(), target_curve.copy(), **cowarp_kwargs)
                aligned_curve = _pad_or_crop_curve(warped_curve, target_len)
                shift = estimate_rt_shift_xcorr(reference_curve, aligned_curve, max_lag=max_lag)
                if shift is None:
                    apex_ref = int(np.argmax(reference_curve)) if reference_curve.max() > 0 else target_len // 2
                    apex_aligned = int(np.argmax(aligned_curve)) if aligned_curve.max() > 0 else target_len // 2
                    shift = int(apex_ref - apex_aligned)
                return aligned_curve, int(shift), float(correlation)
            except Exception as exc:
                cowarp_error = exc

        global _COWARP_FALLBACK_LOGGED
        if not _COWARP_FALLBACK_LOGGED:
            _COWARP_FALLBACK_LOGGED = True
            Logger.warning(
                "COWARP requested but unavailable or failed; falling back to xcorr. reason=%s",
                repr(cowarp_error) if cowarp_error is not None else "no warp function or empty curve",
            )

    shift = compute_rt_alignment_shift(
        reference_curve,
        target_curve,
        rt_exp_center_ref,
        rt_exp_center_target,
        max_lag=max_lag,
        alignment_method="xcorr" if alignment_method == "cowarp" else alignment_method,
        gaussian_sigma=gaussian_sigma,
    )
    aligned_curve = shift_curve_zero_padded(target_curve, shift, target_len=target_len)
    ref_centered = reference_curve - reference_curve.mean()
    ali_centered = aligned_curve - aligned_curve.mean()
    ref_norm = np.linalg.norm(ref_centered)
    ali_norm = np.linalg.norm(ali_centered)
    score = float(np.dot(ref_centered, ali_centered) / (ref_norm * ali_norm)) if ref_norm > 1e-9 and ali_norm > 1e-9 else 0.0
    return aligned_curve, int(shift), score


def build_consensus_1d_curve(
    per_run_curves: dict[str, np.ndarray],
    per_run_shifts: dict[str, int],
    reference_run: str,
) -> np.ndarray:
    """Align curves by integer shifts and average into one consensus curve."""
    if not per_run_curves:
        return np.array([], dtype=np.float32)

    shifts_array = np.array(list(per_run_shifts.values()), dtype=np.int32)
    ref_len = len(per_run_curves[reference_run])
    min_shift = int(shifts_array.min())
    max_shift = int(shifts_array.max())
    consensus_len = max(1, int(ref_len + max_shift - min_shift))

    consensus = np.zeros(consensus_len, dtype=np.float32)
    count = np.zeros(consensus_len, dtype=np.float32)
    
    for run_name, curve in per_run_curves.items():
        curve = np.asarray(curve, dtype=np.float32)
        offset = int(per_run_shifts[run_name] - min_shift)
        end_idx = min(offset + len(curve), consensus_len)
        in_curve_end = end_idx - offset
        if in_curve_end > 0:
            consensus[offset:end_idx] += curve[:in_curve_end]
            count[offset:end_idx] += 1.0

    return np.divide(consensus, count, where=count > 0, out=np.zeros_like(consensus))


def _preaggregate_run_batch(
    df: pd.DataFrame,
) -> dict[int, tuple[np.ndarray, np.ndarray]]:
    """Pre-group activation by (mz_rank, frame_idx) once for the whole batch.

    Returns mz_rank -> (frame_idx_arr, activation_arr) for O(1) per-mz lookup,
    eliminating per-mz per-run pandas groupby calls in the hot loop.
    """
    if df.empty:
        return {}
    agg = (
        df.groupby(["mz_rank", "frame_idx"], sort=True)["activation"]
        .sum()
        .reset_index()
    )
    mz_col = agg["mz_rank"].values
    frame_col = agg["frame_idx"].values.astype(np.int32)
    act_col = agg["activation"].values.astype(np.float32)

    unique_mzs, counts = np.unique(mz_col, return_counts=True)
    split_pts = np.concatenate([[0], np.cumsum(counts)])
    return {
        int(mz_val): (
            frame_col[split_pts[i] : split_pts[i + 1]],
            act_col[split_pts[i] : split_pts[i + 1]],
        )
        for i, mz_val in enumerate(unique_mzs)
    }


def _build_1d_curve_from_arrays(
    frame_idx_arr: np.ndarray,
    activation_arr: np.ndarray,
    rt_start_idx: int,
    rt_end_idx: int,
    rt_exp_center: int,
) -> tuple[np.ndarray, int, float]:
    """Build 1D activation array from pre-aggregated frame arrays."""
    rt_range_len = rt_end_idx - rt_start_idx + 1
    activation_1d = np.zeros(rt_range_len, dtype=np.float32)
    mask = (frame_idx_arr >= rt_start_idx) & (frame_idx_arr <= rt_end_idx)
    if mask.any():
        indices = frame_idx_arr[mask] - rt_start_idx
        activation_1d[indices] = activation_arr[mask]
    return activation_1d, rt_exp_center, float(activation_1d.sum())


def _choose_off_target_shift_1d(
    watershed_labels: np.ndarray,
    target_label: int,
    rep: int = 0,
    min_offset_frac: float = 0.35,
    max_overlap_fraction: float = 0.05,
) -> int | None:
    """Choose an RT-axis shift that moves the target basin away from itself. """
    if target_label <= 0:
        return None
    base_mask = np.isin(watershed_labels, target_label)
    base_area = int(base_mask.sum())
    if base_area == 0:
        return None
    n = len(watershed_labels)
    frac_values = [min_offset_frac, min(0.5, min_offset_frac + 0.15)]
    candidates: list[int] = []
    seen: set[int] = set()
    for frac in frac_values:
        d = max(1, int(round(n * frac)))
        for sign in (1, -1):
            c = sign * d
            if c not in seen:
                seen.add(c)
                candidates.append(c)
    
    base_positions = np.where(base_mask)[0]
    evaluated: list[tuple[float, float, int]] = []
    valid: list[tuple[float, float, int]] = []
    for shift in candidates:
        shifted = base_positions + shift
        in_range = (shifted >= 0) & (shifted < n)
        shifted = shifted[in_range]
        if shifted.size == 0:
            continue
        overlap = float(base_mask[shifted].sum()) / float(shifted.size)
        record = (overlap, -float(abs(shift)), shift)
        evaluated.append(record)
        if overlap <= max_overlap_fraction:
            valid.append(record)
    if valid:
        return sorted(valid, key=lambda x: (x[0], x[1]))[int(rep) % len(valid)][2]
    if evaluated:
        return sorted(evaluated, key=lambda x: (x[0], x[1]))[int(rep) % len(evaluated)][2]
    return None


def _basin_profile(curve: np.ndarray, basin_local: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Full-length basin profile, zero-filled where the run's window doesn't cover
    the basin. Index i always means basin position i, for every run and every decoy."""
    prof = np.zeros(basin_local.size, dtype=np.float32)
    valid = (basin_local >= 0) & (basin_local < len(curve))
    prof[valid] = curve[basin_local[valid]]
    return prof, valid


def _anchor_centered_bounds(anchor: int, length: int, frac: float) -> tuple[int, int]:
    """(start, end) of an anchor-centred ±frac*length segment, clipped to [0, length].

    1D analogue of the IMS _anchor_centered_bounds(anchor_row, anchor_col, shape, frac)
    which returns (row_start, col_start, row_end, col_end) for a 2D image. Here there
    is only one axis (RT), so anchor_col/col_start/col_end collapse away.
    """
    start = max(int(anchor - frac * length), 0)
    end = min(int(anchor + frac * length), length)
    return start, end


def _build_reference_template(
    reference_curve: np.ndarray,
    template_anchor: int | None,
    template_frac: float,
) -> tuple[int, tuple[int, int], np.ndarray]:
    """Cut an anchor-centred template segment from `reference_curve`.

    1D analogue of the IMS _build_reference_template(reference_image, template_anchor,
    template_frac) -> (anchor_row, anchor_col, template_bounds, template).
    Here template_anchor is a single RT index instead of (row, col), so the return
    is (anchor, template_bounds, template) with template_bounds = (start, end).

    If template_anchor is None, falls back to the curve's argmax — mirroring the IMS
    fallback of np.unravel_index(np.argmax(reference_image), shape).
    """
    if template_anchor is None:
        anchor = int(np.argmax(reference_curve))
    else:
        anchor = int(template_anchor)
    template_rt_start, template_rt_end = _anchor_centered_bounds(
        anchor, len(reference_curve), template_frac
    )
    template_bounds = (template_rt_start, template_rt_end)
    template = reference_curve[template_rt_start:template_rt_end]
    return anchor, template_bounds, template


def _match_template_1d(search_curve: np.ndarray, template: np.ndarray) -> np.ndarray:
    """1D ZNCC surface, 1D analog of skimage.feature.match_template for 2D.

    Returns float32 array of length len(search_curve)-len(template)+1 with
    ZNCC ∈ [-1, 1] at every valid position. Numerator via scipy.signal.correlate;
    per-window energy from cumulative sums — O(n) denominator, no extra FFT.
    """
    s = np.asarray(search_curve, dtype=np.float64)
    t = np.asarray(template, dtype=np.float64)
    n, m = len(s), len(t)
    L = n - m + 1
    if L <= 0 or m == 0:
        return np.zeros(max(L, 0), dtype=np.float32)
    t_c = t - t.mean()
    t_norm = float(np.linalg.norm(t_c))
    if t_norm < 1e-9:
        return np.zeros(L, dtype=np.float32)
    t_c /= t_norm
    # Since t_c is zero-mean, correlate(s, t_c, mode='valid')[i] = sum_k(s[i+k]*t_c[k])
    # = sum_k((s[i+k] - mean_i)*t_c[k])  [zero-mean term vanishes]
    numer = correlate(s, t_c, mode="valid")
    cs = np.concatenate(([0.0], np.cumsum(s)))
    cs2 = np.concatenate(([0.0], np.cumsum(s * s)))
    w_sum = cs[m:] - cs[:L]
    w_sum2 = cs2[m:] - cs2[:L]
    w_norm = np.sqrt(np.maximum(w_sum2 - w_sum ** 2 / m, 0.0))
    out = np.zeros(L, dtype=np.float64)
    np.divide(numer, w_norm, out=out, where=w_norm > 1e-9)
    return np.clip(out, -1.0, 1.0).astype(np.float32)


def _find_shift_via_template_match_1d(
    search_curve: np.ndarray,
    template: np.ndarray,
    template_bounds: "tuple[int, int]",
    search_center: "int | None" = None,
    max_deviation: "int | None" = None,
) -> "tuple[int, float, np.ndarray, int]":
    """1D analog of IMS _find_shift_via_template_match (IMS:2567).

    Returns (shift, max_score, match_score, match_topleft).
    shift = template_rt_start - match_topleft.
    If both search_center and max_deviation are given, argmax is restricted to
    a (2*max_deviation+1)-wide window centred on the expected match position.
    """
    template_rt_start = template_bounds[0]
    match_score = _match_template_1d(search_curve, template)
    if search_center is not None and max_deviation is not None:
        center_rt = int(np.clip(
            template_rt_start - search_center, 0, len(match_score) - 1,
        ))
        lo = max(0, center_rt - max_deviation)
        hi = min(len(match_score), center_rt + max_deviation + 1)
        window = match_score[lo:hi]
        match_rt_topleft = int(np.argmax(window)) + lo
    else:
        match_rt_topleft = int(np.argmax(match_score))
    shift = template_rt_start - match_rt_topleft
    return shift, float(match_score[match_rt_topleft]), match_score, match_rt_topleft


def _global_best_from_score_map_1d(
    match_score: np.ndarray,
    template_bounds: "tuple[int, int]",
    pad_before: int = 0,
) -> "tuple[int, float]":
    """1D analog of IMS _global_best_from_score_map (IMS:2618).

    Returns (shift, max_score) using the global argmax of the score surface.

    pad_before: pad applied to the search curve before the surface was computed
    (from _find_shift_native_curve_1d). The surface is in padded-curve coordinate
    space; adding pad_before converts back to original-curve space. In IMS
    pad_before is always (0,0) because use_shift_crop_pad=False guarantees images
    are never smaller than the template. Non-IMS must pass pad_before explicitly
    when a run's window is shorter than the reference template.
    """
    template_rt_start = template_bounds[0]
    rt_topleft = int(np.argmax(match_score))
    shift = template_rt_start - rt_topleft + pad_before
    return shift, float(match_score[rt_topleft])


def _find_shift_native_curve_1d(
    curve: np.ndarray,
    template: np.ndarray,
    template_bounds: "tuple[int, int]",
    search_center: "int | None" = None,
    max_deviation: "int | None" = None,
) -> "tuple[int, float, np.ndarray, int, int]":
    """1D analog of IMS _find_shift_native_image (IMS:2720).

    Pads `curve` if shorter than `template`, then calls
    _find_shift_via_template_match_1d, correcting the returned shift for the pad.

    Returns (shift, max_score, match_score, match_topleft, pad_before).
    match_score is in padded-curve coordinate space; pass pad_before to
    _global_best_from_score_map_1d so the free-shift is correctly converted
    back to original-curve coordinates (non-IMS-specific; IMS pad_before=(0,0)
    always because use_shift_crop_pad=False keeps images ≥ template size).
    """
    curve = np.asarray(curve, dtype=np.float32)
    deficit = len(template) - len(curve)
    if deficit > 0:
        pad_before = (deficit + 1) // 2
        pad_after = deficit - pad_before
        search_curve = np.pad(curve, (pad_before, pad_after), mode="constant")
        search_center_adj = (
            search_center - pad_before if search_center is not None else None
        )
    else:
        pad_before = 0
        search_curve = curve
        search_center_adj = search_center
    shift, max_score, match_score, match_topleft = _find_shift_via_template_match_1d(
        search_curve, template, template_bounds, search_center_adj, max_deviation,
    )
    shift += pad_before
    return shift, max_score, match_score, match_topleft, pad_before


def _find_target_shift_1d(
    search_curve: np.ndarray,
    template: np.ndarray,
    template_bounds: "tuple[int, int]",
    ref_len: int,
    broad_rt: "int | None" = None,
    max_deviation: "int | None" = None,
) -> "tuple[int, float, np.ndarray, int, int]":
    """Target-run shift search with optional broad-alignment constraint.

    With a broad estimate: pre-shift by `broad_rt`, then fine-tune within
    ±max_deviation of 0 (expected extra shift after pre-shift = 0). IMS
    analog: forced_shifts + max_deviation window in align_images_to_reference
    (IMS:3139-3151). Without: unconstrained global search (search_center=None).

    Returns (shift, score, match_score, pad_before, base_shift). match_score /
    pad_before are in the (possibly pre-shifted) search-curve space; a surface
    argmax converts to a full shift as base_shift + surface_shift.
    """
    if broad_rt is not None:
        _pre_shifted = shift_curve_zero_padded(
            search_curve, broad_rt, target_len=ref_len,
        )
        _fine_shift, score, match_score, _, pad_before = _find_shift_native_curve_1d(
            _pre_shifted, template, template_bounds,
            search_center=0,
            max_deviation=max_deviation,
        )
        return broad_rt + int(_fine_shift), float(score), match_score, pad_before, broad_rt
    shift, score, match_score, _, pad_before = _find_shift_native_curve_1d(
        search_curve, template, template_bounds,
    )
    return int(shift), float(score), match_score, pad_before, 0


def _snap_anchor_to_watershed_label_1d(
    anchor: int,
    watershed_labels: np.ndarray,
    watershed_peaks: np.ndarray,
    labeled_idx: np.ndarray,
    jump_dist_thres: "tuple[int, int]",
) -> "tuple[int | None, int | None, dict | None]":
    """Snap a 1D RT anchor onto the nearest watershed peak in its label.

    1D analogue of _snap_anchor_to_watershed_label from match_features.py.
    `c` (IM scan) collapses away; `r` → `anchor`; `labeled_coords` →
    `labeled_idx` (pre-hoisted 1D indices of labeled pixels); `all_peaks` →
    `watershed_peaks` (1D RT peak indices); `jump_dist_thres[0]` is the RT
    threshold (IM component ignored).

    Returns (snapped_idx, label_id, jump_info):
      - Anchor inside a labeled region: snaps to nearest peak in that label.
        jump_info is None.
      - Anchor in background: jumps to nearest labeled pixel, then snaps to
        that label's nearest peak. jump_info carries the jump details
        (nearest_labeled_idx, rt_dist, dist_to_label[, jumped_label,
        snapped_peak]) for the caller to log.
      - Discarded (background jump > jump_dist_thres[0], or no labeled
        pixels): snapped_idx and label_id are None.
    """
    anchor_ws = int(watershed_labels[anchor]) if 0 <= anchor < len(watershed_labels) else 0
    if anchor_ws > 0:
        same_ws_peaks = watershed_peaks[watershed_labels[watershed_peaks] == anchor_ws]
        nearest_peak = int(same_ws_peaks[np.argmin(np.abs(same_ws_peaks - anchor))])
        return nearest_peak, anchor_ws, None

    if labeled_idx.size == 0:
        return None, None, None

    dists = np.abs(labeled_idx - anchor)
    nearest_idx = int(np.argmin(dists))
    nearest_labeled = int(labeled_idx[nearest_idx])
    rt_dist = abs(anchor - nearest_labeled)
    jump_info: dict = {
        "nearest_labeled_idx": nearest_labeled,
        "rt_dist": rt_dist,
        "dist_to_label": float(rt_dist),
    }

    if jump_dist_thres[0] > 0 and rt_dist > jump_dist_thres[0]:
        return None, None, jump_info

    jump_label = int(watershed_labels[nearest_labeled])
    same_ws_peaks = watershed_peaks[watershed_labels[watershed_peaks] == jump_label]
    nearest_peak = int(same_ws_peaks[np.argmin(np.abs(same_ws_peaks - anchor))])
    jump_info["jumped_label"] = jump_label
    jump_info["snapped_peak"] = nearest_peak
    return nearest_peak, jump_label, jump_info


def _build_1d_peptide_swap_decoy(
    decoy_curve: np.ndarray,
    reference_curve: np.ndarray,
    basin_consensus_idx: np.ndarray,
    offset_in_consensus: int,
    rt_start_idx: int,
    run_name: str,
    mz_rank: int,
    feature_instance_id: str,
    rt_shift: int,
    free_shift: int,
    shift: int = 0,
    template_bounds: "tuple[int, int] | None" = None,
    raw_smooth_sigma: float = 0.0,
    raw_threshold: "float | None" = None,
    raw_min_width: "int | None" = None,
) -> dict | None:
    """Quantify a wrong-peptide 1D curve at the target basin.

    1D analogue of _build_consensus_peptide_swap_decoy from match_features.py.
    Uses the target's RT window and basin positions; computes normalized
    cross-correlation between the reference and decoy curves as template_matching_score.

    rt_shift          — shift used to align the decoy for template_matching_score.
    free_shift        — decoy's own free shift (global argmax of template-match surface); stored as rt_shift feature.
    shift             — decoy's own constrained shift; used for delta_rt_shift = |free_shift - shift|.
    template_bounds   — (start, end) anchor-centred window from _build_reference_template.
    raw_smooth_sigma / raw_threshold / raw_min_width — resolved raw-stage denoise params
                        (from _resolve_raw_denoise); decoy_curve is denoised internally for
                        template_matching_score scoring (mirrors IMS _build_consensus_peptide_swap_decoy:
                        decoy_denoised = smooth_and_denoise_image(decoy_raw_image, **raw_denoise_kwargs)).
                        Basin extraction always uses raw.
    """
    # Mirrors IMS: decoy_denoised = smooth_and_denoise_image(decoy_raw_image, **raw_denoise_kwargs)
    decoy_denoised = _denoise_1d_curve_for_quant(decoy_curve, smooth_sigma=raw_smooth_sigma, threshold=raw_threshold, min_width=raw_min_width)
    basin_local = basin_consensus_idx - offset_in_consensus
    rt_profile, valid = _basin_profile(decoy_curve, basin_local)
    if valid.any():
        valid_local = basin_local[valid]
        bv = rt_profile[valid]
        intensity_sum = float(bv.sum())
        intensity_max = float(bv.max())
        basin_coverage = float((bv > 0).mean())
        apex_local = int(valid_local[int(np.argmax(bv))])
    else:
        # Basin projects entirely outside this decoy curve's index range. The
        # TARGET path emits a zero row in exactly this situation (see the `else`
        # branch of the per-run quantification), and IMS emits too --
        # calculate_peak_property_from_labels_and_image runs with
        # min_peak_sum_intensity=0 and returns a row even for a fully
        # shifted-out image. Returning None here dropped decoys asymmetrically
        # and was the sole remaining source of D/T < 1 for peptide_swap.
        intensity_sum = 0.0
        intensity_max = 0.0
        basin_coverage = 0.0
        apex_local = int(np.clip(basin_local[0] if basin_local.size else 0,
                                 0, max(len(decoy_curve) - 1, 0)))
    # NCC of reference_template vs decoy at rt_shift — 1D analog of IMS
    # _build_consensus_peptide_swap_decoy calling _find_shift_via_template_match.
    _d_al = shift_curve_zero_padded(decoy_denoised, int(rt_shift), target_len=len(reference_curve))
    _s_tb, _e_tb = template_bounds if template_bounds is not None else (0, len(reference_curve))
    # copy, not asarray view: in-place -= must not mutate the caller's reference_curve
    _r_w = np.array(reference_curve[_s_tb:_e_tb], dtype=np.float32); _r_w -= _r_w.mean()
    _d_w = np.asarray(_d_al[_s_tb:_e_tb], np.float32); _d_w -= _d_w.mean()
    _nr, _nd = float(np.linalg.norm(_r_w)), float(np.linalg.norm(_d_w))
    template_matching_score = float(np.dot(_r_w, _d_w) / (_nr * _nd)) if _nr > 1e-9 and _nd > 1e-9 else 0.0
    _window = _apex_window(decoy_curve, apex_local)
    _shape = _curve_shape_descriptors(rt_profile, _window)
    _pk, _ = find_peaks(decoy_curve, width=(1, None))
    _out = _pk[(_pk < basin_local.min()) | (_pk > basin_local.max())] if basin_local.size else _pk
    result = {
        "mz_rank": mz_rank,
        "Run_name": run_name,
        "feature_instance_id": feature_instance_id,
        "intensity_sum": intensity_sum,
        "intensity_max": intensity_max,
        "basin_coverage": basin_coverage,
        # Fraction of basin positions that fall inside this curve's index range.
        # 0.0 marks the cases that previously returned None (basin projected
        # entirely outside the decoy curve); also a continuous QC value otherwise.
        "basin_in_range_frac": float(valid.mean()),
        "basin_dominance": intensity_sum / (float(decoy_curve.sum()) + 1e-9),
        "full_apex_offset": abs(int(np.argmax(decoy_curve)) - apex_local) / max(len(decoy_curve) - 1, 1),
        "strongest_competitor_ratio": float(decoy_curve[_out].max() / (intensity_max + 1e-9)) if _out.size else 0.0,
        "n_taller_peaks": int((decoy_curve[_out] > intensity_max).sum()) if _out.size else 0,
        "apex_scan": int(apex_local + rt_start_idx),
        "rt_shift": free_shift,
        "delta_rt_shift": abs(free_shift - shift),
        "template_matching_score": template_matching_score,
        "rt_profile": rt_profile,
        **_shape,
    }
    assert _SHAPE_KEYS <= set(result), f"dropped keys: {_SHAPE_KEYS - set(result)}"
    return result


def _build_1d_off_target_decoy(
    run_curve: np.ndarray,
    watershed_labels: np.ndarray,
    target_label: int,
    offset_in_consensus: int,
    rt_start_idx: int,
    run_name: str,
    mz_rank: int,
    feature_instance_id: str,
    rt_shift: int,
    delta_rt_shift: float = 0.0,
    template_matching_score: float = 1.0,
    rep: int = 0,
    label_shift: int | None = None,
    min_offset_frac: float = 0.35,
    max_overlap_fraction: float = 0.05,
) -> tuple[dict | None, int | None]:
    """Quantify a run's own curve at a deliberately shifted basin position.

    1D analogue of _build_consensus_off_target_decoy from match_features.py.
    Shifts the target label along the RT axis and quantifies intensity there.
    Same run, same xcorr registration -- only the label position moves, so
    rt_shift and delta_rt_shift are copied from the target (mirrors IMS:
    the off-target decoy reuses bundle.alignment.shifts[run_index] unchanged).
    """
    resolved_shift = (
        _choose_off_target_shift_1d(
            watershed_labels, target_label, rep=rep,
            min_offset_frac=min_offset_frac, max_overlap_fraction=max_overlap_fraction,
        )
        if label_shift is None
        else int(label_shift)
    )
    if resolved_shift is None:
        return None, None
    base_basin = np.where(watershed_labels == target_label)[0]
    shifted_basin = base_basin + resolved_shift
    in_range = (shifted_basin >= 0) & (shifted_basin < len(watershed_labels))
    if not in_range.any():
        return None, resolved_shift
    basin_local = shifted_basin - offset_in_consensus
    rt_profile, valid = _basin_profile(run_curve, basin_local)
    if not valid.any():
        return None, resolved_shift
    valid_local = basin_local[valid]
    bv = rt_profile[valid]
    intensity_sum = float(bv.sum())
    intensity_max = float(bv.max())
    basin_coverage = float((bv > 0).mean())
    apex_local = int(valid_local[int(np.argmax(bv))])
    _window = _apex_window(run_curve, apex_local)
    _shape = _curve_shape_descriptors(rt_profile, _window)
    _pk, _ = find_peaks(run_curve, width=(1, None))
    _out = _pk[(_pk < basin_local.min()) | (_pk > basin_local.max())] if basin_local.size else _pk
    result = {
        "mz_rank": mz_rank,
        "Run_name": run_name,
        "feature_instance_id": feature_instance_id,
        "intensity_sum": intensity_sum,
        "intensity_max": intensity_max,
        "basin_coverage": basin_coverage,
        "basin_dominance": intensity_sum / (float(run_curve.sum()) + 1e-9),
        "full_apex_offset": abs(int(np.argmax(run_curve)) - apex_local) / max(len(run_curve) - 1, 1),
        "strongest_competitor_ratio": float(run_curve[_out].max() / (intensity_max + 1e-9)) if _out.size else 0.0,
        "n_taller_peaks": int((run_curve[_out] > intensity_max).sum()) if _out.size else 0,
        "apex_scan": int(apex_local + rt_start_idx),
        "rt_shift": rt_shift,
        "delta_rt_shift": delta_rt_shift,
        "template_matching_score": template_matching_score,
        "rt_profile": rt_profile,
        **_shape,
    }
    assert _SHAPE_KEYS <= set(result), f"dropped keys: {_SHAPE_KEYS - set(result)}"
    return result, resolved_shift


def _profile_stats(profile) -> tuple[float, int, float]:
    """(coverage, apex index, half-max width) of a masked basin profile.

    1D analogues of the IMS peak properties that compare_peak_properties uses but
    compare_peak_properties_1d did not: `area` -> fraction of basin frames carrying
    signal, `snap_rt` -> apex position inside the basin, `rt_length` -> number of
    frames above half maximum. All three are computed identically for targets and
    decoys and contain no sentinel branch: an all-zero profile yields
    (0.0, 0, 0.0), which is a legitimate value, not a label proxy.
    """
    if profile is None:
        return 0.0, 0, 0.0
    p = np.atleast_1d(np.asarray(profile, dtype=np.float64))
    if p.size == 0 or not np.isfinite(p).all():
        return 0.0, 0, 0.0
    peak = float(p.max())
    if peak <= 0:
        return 0.0, 0, 0.0
    return float((p > 0).mean()), int(np.argmax(p)), float((p >= 0.5 * peak).sum())


def compare_peak_properties_1d(pp_reference: dict, pp_matched: dict) -> dict:
    """Build a match-score dict from two 1D peak-property dicts."""
    ref_intensity = float(pp_reference["intensity_sum"])
    mat_intensity = float(pp_matched["intensity_sum"])
    ref_max = float(pp_reference["intensity_max"])
    mat_max = float(pp_matched["intensity_max"])
    ok = bool(pp_reference.get("shape_descriptor_ok")) and bool(pp_matched.get("shape_descriptor_ok"))

    ref_rt_profile = pp_reference.get("rt_profile")
    mat_rt_profile = pp_matched.get("rt_profile")
    _cov_a, _apex_a, _w_a = _profile_stats(ref_rt_profile)
    _cov_b, _apex_b, _w_b = _profile_stats(mat_rt_profile)

    ref_len = len(ref_rt_profile) if ref_rt_profile is not None and len(ref_rt_profile) > 1 else 2
    mat_len = len(mat_rt_profile) if mat_rt_profile is not None and len(mat_rt_profile) > 1 else 2
    apex_pos_ref = _apex_a / (ref_len - 1)
    apex_pos_mat = _apex_b / (mat_len - 1)

    if ok:
        ma = pp_reference["curve_moments"]
        mb = pp_matched["curve_moments"]
        a_prof = pp_reference["profile_resampled"]
        b_prof = pp_matched["profile_resampled"]
        a_der = pp_reference["deriv_resampled"]
        b_der = pp_matched["deriv_resampled"]

        # Cross-correlation on max-normed profiles: captures whether peaks are
        # co-located within the window (center_ratio → 1) or shifted (lag > 0).
        xcorr = np.correlate(a_prof, b_prof, mode="full")
        center = _SHAPE_PROFILE_LEN - 1  # zero-lag index for two length-32 arrays
        xcorr_at_zero = float(xcorr[center])
        xcorr_peak_val = float(xcorr.max())
        xcorr_peak_lag = float(abs(int(np.argmax(xcorr)) - center)) / _SHAPE_PROFILE_LEN
        xcorr_center_ratio = xcorr_at_zero / (xcorr_peak_val + 1e-8)

        profile_entropy_diff = abs(
            float(pp_reference["profile_entropy"]) - float(pp_matched["profile_entropy"])
        )
        peak_width_ratio = max(_w_a, _w_b) / (min(_w_a, _w_b) + 1e-8)
    else:
        xcorr_center_ratio = _SHAPE_FALLBACKS["xcorr_center_ratio"]
        xcorr_peak_lag     = _SHAPE_FALLBACKS["xcorr_peak_lag"]
        profile_entropy_diff = _SHAPE_FALLBACKS["profile_entropy_diff"]
        peak_width_ratio   = _SHAPE_FALLBACKS["peak_width_ratio"]

    
    return {
        "basin_coverage": _cov_b,
        "basin_coverage_diff": abs(_cov_a - _cov_b),
        "rt_length_diff": abs(_w_a - _w_b),
        "rt_length_diff_rel": abs(_w_a - _w_b) / max(_w_a, 1.0),
        "apex_offset_in_basin": float(abs(_apex_a - _apex_b)),
        "apex_pos_diff": float(abs(apex_pos_ref - apex_pos_mat)),
        "template_matching_score": float(pp_matched.get("template_matching_score", 1.0)),
        "rt_shift": abs(pp_reference.get("rt_shift", 0) - pp_matched["rt_shift"]),
        "delta_rt_shift": float(pp_matched.get("delta_rt_shift", 0.0)),
        "im_shift": 0,
        "int_sum_log_diff": abs(np.log1p(mat_intensity) - np.log1p(ref_intensity)),
        "int_max_log_diff": abs(np.log1p(mat_max) - np.log1p(ref_max)),
        "rt_profile_corr": _profile_correlation(ref_rt_profile, mat_rt_profile),
        "reference_run": pp_reference["Run_name"],
        "matched_run": pp_matched["Run_name"],
        # shape descriptor features
        "shape_descriptor_ok": int(ok),
        
        "moment_std_diff":    abs(float(ma[0] - mb[0])) if ok else _MOMENT_FALLBACK["moment_std_diff"],
        "profile_l2_dist":   float(np.linalg.norm(a_prof - b_prof)) if ok else _L2_FALLBACK,
        "deriv_l2_dist":     float(np.linalg.norm(a_der - b_der)) if ok else _L2_FALLBACK,
        "profile_entropy_diff": profile_entropy_diff,
        "peak_width_ratio":  peak_width_ratio,
        "xcorr_center_ratio": xcorr_center_ratio,
        "xcorr_peak_lag":    xcorr_peak_lag,
    }


def _reference_match_quant_files(
    dict_ref_row: "pd.Series",
    available_runs: "Collection[str] | None" = None,
) -> "tuple[str | None, list[str], list[str]]":
    """Classify per-run roles from a dict_ref row.
    """
    str_values = dict_ref_row[dict_ref_row.map(lambda x: isinstance(x, str))]
    ref_candidates = str_values.index[str_values == "Reference"].tolist()
    reference_raw_file = (
        ref_candidates[0]
        if ref_candidates and (available_runs is None or ref_candidates[0] in available_runs)
        else None
    )
    quant_only_raw_files = str_values.index[str_values == "Quant_Only"].tolist()
    match_raw_files = str_values.index[
        str_values.str.contains("Match", regex=False) | (str_values == "Quant_Only")
    ].tolist()
    return reference_raw_file, quant_only_raw_files, match_raw_files


def _init_match_features_worker_non_ims(
    dict_ref, raw_file_list, result_dir, processing_kwargs, match_decoy, merge_confounders_enabled
):
    """Store immutable batch context once per worker process."""

    _WORKER_CONTEXT["dict_ref"] = dict_ref
    _WORKER_CONTEXT["raw_file_list"] = raw_file_list
    _WORKER_CONTEXT["result_dir"] = result_dir
    _WORKER_CONTEXT["processing_kwargs"] = processing_kwargs
    _WORKER_CONTEXT["match_decoy"] = match_decoy
    _WORKER_CONTEXT["merge_confounders_enabled"] = merge_confounders_enabled
    _WORKER_CONTEXT["dict_ref_by_mz"] = (
        dict_ref.set_index("mz_rank")
        if dict_ref["mz_rank"].is_unique
        else dict_ref.drop_duplicates("mz_rank").set_index("mz_rank")
    )
    if bool((processing_kwargs or {}).get("broad_alignment", {}).get("enabled", False)):
        from .broad_alignment import build_shift_lookup, load_shift_table

        # non-IMS: peptide-based table (RT), because no image-based table exists
        _table_path = os.path.join(result_dir, "broad_alignment_shift_table.parquet")
        _WORKER_CONTEXT["broad_alignment_lookup"] = build_shift_lookup(
            load_shift_table(_table_path)
        )


def _match_features_batch_worker_non_ims(batch):
    return match_features_batch_non_ims(
        dict_ref=_WORKER_CONTEXT["dict_ref"],
        raw_file_list=_WORKER_CONTEXT["raw_file_list"],
        result_dir=_WORKER_CONTEXT["result_dir"],
        batch=batch,
        processing_kwargs=_WORKER_CONTEXT["processing_kwargs"],
        match_decoy=_WORKER_CONTEXT.get("match_decoy", True),
    )


def _visualize_decoy_curves_1d(
    fig_dir: str,
    mz: int,
    rep: int,
    rep_specs: dict[str, dict],
    per_run_curves: dict[str, np.ndarray],
    reference_run: str,
) -> None:
    import matplotlib.pyplot as plt

    fig, axes = plt.subplots(1, 2, figsize=(12, 4), sharey=False)
    colors = plt.cm.tab10.colors

    for ax, (title, curves) in zip(
        axes,
        [
            ("target", {r: c for r, c in per_run_curves.items() if r != reference_run}),
            ("decoy", {r: s["curve"] for r, s in rep_specs.items()}),
        ],
    ):
        for i, (run, curve) in enumerate(curves.items()):
            label = run if title == "target" else f"{run}\n(mz{rep_specs[run]['decoy_mz_rank']})"
            ax.plot(curve, color=colors[i % len(colors)], label=label, alpha=0.8)
        ax.set_title(f"mz{mz} rep{rep} — {title}")
        ax.set_xlabel("RT frame")
        ax.legend(fontsize=6)

    fig.tight_layout()
    _save_or_show(fig, fig_dir, f"mz{mz}_decoy_peptide_swap_rep{rep}.png")


def match_features_batch_non_ims(
    dict_ref,
    raw_file_list,
    result_dir,
    batch,
    processing_kwargs: dict | None = None,
    visualize_dir: str | None = None,
    match_decoy: bool = True,
):
    """Process one peptide batch using the non-IMS RT alignment path."""

    alignment_method = str(
        (processing_kwargs or {}).get("alignment_method", "template_match") or "template_match"
    )
    if alignment_method not in {"template_match", "cowarp", "xcorr"}:
        raise ValueError(
            f"MATCH_FEATURES_KWARGS.alignment_method={alignment_method!r} is not recognised; "
            f"valid values: 'template_match', 'cowarp', 'xcorr'."
        )

    dict_ref_by_mz = _WORKER_CONTEXT.get("dict_ref_by_mz")
    if dict_ref_by_mz is None:
        dict_ref_by_mz = (
            dict_ref.set_index("mz_rank")
            if dict_ref["mz_rank"].is_unique
            else dict_ref.drop_duplicates("mz_rank").set_index("mz_rank")
        )

    log_timing = bool((processing_kwargs or {}).get("debug_timing", False))
    log_consensus = bool((processing_kwargs or {}).get("log_consensus", False))
    xcorr_max_lag = int((processing_kwargs or {}).get("xcorr_max_lag", 20) or 20)
    template_frac = float((processing_kwargs or {}).get("template_frac", 0.3))
    gaussian_sigma = float((processing_kwargs or {}).get("rt_gaussian_sigma", 0.0) or 0.0)
    _align_in_log_space = bool(
        (processing_kwargs or {}).get("align_in_log_space", True)
    )
    cowarp_kwargs = {
        "auto_segment": bool((processing_kwargs or {}).get("cowarp_auto_segment", False)),
        "num_intervals": (processing_kwargs or {}).get("cowarp_num_intervals", 10),
        "segment_length": (processing_kwargs or {}).get("cowarp_segment_length", None),
        "slack": (processing_kwargs or {}).get("cowarp_slack", 10),
        "segmentation_type": str((processing_kwargs or {}).get("cowarp_segmentation_type", "stationary_points") or "stationary_points"),
        "deformation_coeff": (processing_kwargs or {}).get("cowarp_deformation_coeff", None),
        "filter_func_code": str((processing_kwargs or {}).get("cowarp_filter_func_code", "gaussian") or "gaussian"),
        "filter_func_params": (processing_kwargs or {}).get("cowarp_filter_func_params", 3),
        "process_filtered_signals": bool((processing_kwargs or {}).get("cowarp_process_filtered_signals", False)),
        "min_interval_length": (processing_kwargs or {}).get("cowarp_min_interval_length", None),
        "verbose": bool((processing_kwargs or {}).get("cowarp_verbose", False)),
    }
    # Non-IMS-specific watershed defaults. The global peak_consensus_kwargs default
    # h_rel=0.001 is calibrated for smooth 2D IMS images. A 1D consensus curve built
    # from 2-4 noisy RT elution profiles has more local maxima: h_rel=0.001
    # over-segments → noise bumps selected over true peaks → wrong basin →
    # wrong intensity. h_rel=0.05 requires each peak to stand 5% above its local
    # basin in the pre-processed (log2(1+x)) surface.
    # Gaussian smoothing is now applied in linear space before log transform via
    # _denoise_1d_curve_for_quant (mirroring IMS smooth_and_denoise_image) rather
    # than internally by detect_1d_peak_with_watershed. See _cons_smooth_sigma below.
    # User config (peak_consensus_kwargs.*) still overrides these defaults.
    _1D_WATERSHED_DEFAULTS = {"h_rel": 0.05}
    _watershed_kwargs = {**_1D_WATERSHED_DEFAULTS, **dict((processing_kwargs or {}).get("peak_consensus_kwargs", {}))}
    _jump_dist_thres = _parse_jump_dist_thres((processing_kwargs or {}).get("jump_dist_thres"))
    _seg_mask_thres = _parse_seg_mask_thres((processing_kwargs or {}).get("seg_mask_thres"))
    denoise_cfg = dict((processing_kwargs or {}).get("denoise", {}))
    _raw_smooth_sigma, _raw_threshold, _raw_min_width, _raw_denoise_enabled = _resolve_raw_denoise(denoise_cfg)
    # Consensus-stage denoising: applied to consensus curve before watershed, mirroring
    # IMS _consensus_denoise_kwargs passed to smooth_and_denoise_image (IMS:4196-4199).
    _log_enabled = _log_transform_enabled(denoise_cfg)
    _cons_denoise_kwargs = _denoise_kwargs_for_stage(denoise_cfg, "consensus")
    # For 1D curves, sigma must be scalar; if config has IMS-style [σ_rt, σ_im] take
    # first element. Default 2.0 preserved from the old internal watershed smoothing.
    _cons_smooth_sigma = _smooth_sigma_scalar(_cons_denoise_kwargs, 2.0)
    _cons_threshold = (_cons_denoise_kwargs.get("clean") or {}).get("threshold", None)
    _cons_min_width = ((_cons_denoise_kwargs.get("clean") or {}).get("remove_kwargs") or {}).get("min_size", None)
    _consensus_decoy_kwargs = dict((processing_kwargs or {}).get("consensus_decoy_kwargs", {}))
    _consensus_decoy_strategies = {
        str(s)
        for s in _consensus_decoy_kwargs.get(
            "strategies", ["peptide_swap", "off_target_shift"]
        )
    }
    _n_peptide_swap_decoys = max(int(_consensus_decoy_kwargs.get("n_peptide_swap_decoys", 1)), 0)
    _n_off_target_decoys = max(int(_consensus_decoy_kwargs.get("n_off_target_shift_decoys", 1)), 0)
    _off_target_min_frac = float(_consensus_decoy_kwargs.get("off_target_min_offset_frac", 0.35))
    _off_target_max_overlap = float(_consensus_decoy_kwargs.get("off_target_max_overlap_fraction", 0.05))
    _use_confounder_sampling = bool(_consensus_decoy_kwargs.get("use_confounder_sampling", True))

    _broad_alignment_enabled = bool(
        (processing_kwargs or {}).get("broad_alignment", {}).get("enabled", False)
    )
    _shift_lookup = None
    _broad_alignment_max_deviation = int(
        (processing_kwargs or {}).get("broad_alignment", {}).get("max_deviation", 5)
    )
    # NOTE non-IMS: no _align_images guard (no 2D image alignment in this path)
    # and no _multi_scale_fracs (multi-scale template matching is IMS-only).
    if _broad_alignment_enabled:
        _cached_lookup = _WORKER_CONTEXT.get("broad_alignment_lookup")
        if _cached_lookup is not None:
            _shift_lookup = _cached_lookup
        else:
            from .broad_alignment import build_shift_lookup, load_shift_table

            _table_path = os.path.join(result_dir, "broad_alignment_shift_table.parquet")
            _shift_lookup = build_shift_lookup(load_shift_table(_table_path))

    results_target: list[dict] = []
    results_decoy: list[dict] = []
    pp_reference_list, pp_match_target_list, pp_match_decoy_list = [], [], []
    no_quant_log: list[dict] = []
    no_match_log: list[dict] = []
    snap_log_collection: dict = {}
    batch_np = np.asarray(batch)

    con = duckdb.connect()
    con.execute("SET enable_progress_bar = false")
    per_run_lookup: dict[str, dict[int, tuple[np.ndarray, np.ndarray]]] = {}
    for run_name in raw_file_list:
        df = load_peptide_batch_df_from_partquet(
            os.path.join(result_dir, run_name, "activation"),
            batch_np,
            con=con,
        )
        per_run_lookup[run_name] = _preaggregate_run_batch(df)
    con.close()

    batch_dict_ref: dict[int, pd.Series] = {}
    for _mz in batch_np:
        try:
            batch_dict_ref[int(_mz)] = dict_ref_by_mz.loc[int(_mz)]
        except KeyError:
            pass

    for mz in batch_np:
        mz_start = time.perf_counter() if log_timing else None
        mz = int(mz)
        per_run_curves: dict[str, np.ndarray] = {}
        per_run_denoised_curves: dict[str, np.ndarray] = {}
        per_run_aligned_curves: dict[str, np.ndarray] = {}
        per_run_rt_exp: dict[str, int] = {}
        per_run_intensity: dict[str, float] = {}
        per_run_rt_range: dict[str, tuple[int, int]] = {}
        per_run_alignment_score: dict[str, float] = {}

        dict_ref_row = batch_dict_ref.get(mz)
        if dict_ref_row is None:
            continue

        for run_name in raw_file_list:
            lookup = per_run_lookup.get(run_name, {})
            if mz not in lookup:
                continue
            frame_idx_arr, activation_arr = lookup[mz]
            try:
                rt_start_idx, rt_end_idx, rt_exp_center = get_rt_window(dict_ref_row, run_name)
            except (KeyError, ValueError):
                continue
            activation_1d, rt_exp_center, intensity_sum = _build_1d_curve_from_arrays(
                frame_idx_arr, activation_arr, rt_start_idx, rt_end_idx, rt_exp_center,
            )
            per_run_curves[run_name] = activation_1d
            per_run_rt_exp[run_name] = rt_exp_center
            per_run_intensity[run_name] = intensity_sum
            per_run_rt_range[run_name] = (rt_start_idx, rt_end_idx)

        if not per_run_curves:
            no_match_log.append({"mz_rank": mz, "type": "no_curves_across_runs"})
            continue

        # Analog of IMS _get_raw_denoised_pept_act: apply raw-stage denoising to each
        # run's curve for alignment, consensus, and template_matching_score. Raw curves
        # (per_run_curves) are kept unchanged for intensity_sum — mirrors the IMS split
        # of images/raw_images in build_consensus_feature_bundle.
        per_run_denoised_curves = {
            run_name: (
                _denoise_1d_curve_for_quant(
                    curve,
                    smooth_sigma=_raw_smooth_sigma,
                    threshold=_raw_threshold,
                    min_width=_raw_min_width,
                )
                if _raw_denoise_enabled
                else curve
            )
            for run_name, curve in per_run_curves.items()
        }

        reference_run, quant_only_raw_files, match_raw_files = _reference_match_quant_files(dict_ref_row, per_run_curves)
        _quant_only_set = set(quant_only_raw_files)
        if reference_run is None:
            # _reference_match_quant_files returns None when the Reference role
            # is missing or not in available runs — a dict_ref defect. Falling
            # back to the most intense run biases int_sum_log_diff, so the rate
            # must be monitored and fixed upstream in dict_ref.
            reference_run = max(per_run_intensity, key=lambda r: per_run_intensity[r])
            no_match_log.append({
                "mz_rank": mz,
                "type": "reference_role_fallback",
                "run_name": reference_run,
            })
        # Analog of IMS _consensus_raw_files = [reference_raw_file] + match_raw_files (line 1199):
        # only runs with a search-engine role for this peptide enter alignment and consensus.
        _consensus_raw_files = [reference_run] + [r for r in match_raw_files if r in per_run_curves and r != reference_run]

        # Build the anchor-centred reference template from the denoised reference curve,
        # mirroring IMS align_images_to_reference → _build_reference_template on the
        # denoised image. _search_template is the 1D patch used by
        # _find_shift_native_curve_1d (analog of the 2D template in IMS).
        # Template is built in log2(1+x) space when align_in_log_space=True, same as
        # IMS which builds search_template from the log-space reference image.
        _ref_search_curve = (
            np.log2(1.0 + per_run_denoised_curves[reference_run])
            if _align_in_log_space
            else per_run_denoised_curves[reference_run]
        )
        _, _ref_template_bounds, _search_template = _build_reference_template(
            _ref_search_curve,
            per_run_rt_exp[reference_run],
            template_frac,
        )

        if log_consensus:
            Logger.debug(
                "[mz=%d] curves extracted: %s | reference: %s",
                mz,
                {r: f"len={len(c)} intensity={per_run_intensity[r]:.1f}" for r, c in per_run_curves.items()},
                reference_run,
            )

        # Effective broad shift per run for the alignment step, applied post-hoc
        # to the extracted curve (shift_curve_zero_padded pre-shift + ±max_deviation
        # template-match fine-tune). Runs absent from the table get None → xcorr
        # fallback.
        # NOTE non-IMS: lookup key is RT_search_center (minutes), matching the
        # peptide-based table's bin unit — IMS uses MS1_frame_idx_center_ref_<run>
        # (frames) from the image-based table.
        _broad_shift_rt: dict[str, int | None] = {}
        if _broad_alignment_enabled and _shift_lookup is not None:
            _rt_lookup_pos = float(dict_ref_by_mz.at[mz, "RT_search_center"])
            for _run in _consensus_raw_files:
                if _run == reference_run:
                    _broad_shift_rt[_run] = 0
                    continue
                _raw = _shift_lookup.lookup(reference_run, _run, _rt_lookup_pos)
                _broad_shift_rt[_run] = int(_raw[0]) if _raw is not None else None

        per_run_shifts: dict[str, int] = {}
        per_run_free_shifts: dict[str, int] = {}
        for run_name in _consensus_raw_files:
            if run_name == reference_run:
                per_run_shifts[run_name] = 0
                per_run_free_shifts[run_name] = 0
                per_run_aligned_curves[run_name] = per_run_denoised_curves[run_name]
                per_run_alignment_score[run_name] = 1.0
                continue

            _broad_rt = _broad_shift_rt.get(run_name) if _broad_alignment_enabled else None
            if alignment_method in ("cowarp", "xcorr") and _broad_rt is None:
                # Cowarp is non-IMS-specific; no analog in IMS. Keep warp-based
                # alignment here; compute template NCC on the aligned curve for
                # template_matching_score. free_shift = constrained shift (cowarp
                # delivers a globally warped result; no separate free-shift surface).
                aligned_curve, shift, _ = align_1d_curve_to_reference(
                    per_run_denoised_curves[reference_run],
                    per_run_denoised_curves[run_name],
                    per_run_rt_exp[reference_run],
                    per_run_rt_exp[run_name],
                    max_lag=xcorr_max_lag,
                    alignment_method=alignment_method,
                    cowarp_kwargs=cowarp_kwargs,
                    gaussian_sigma=gaussian_sigma,
                )
                _s_tb, _e_tb = _ref_template_bounds
                # copies, not asarray views: the in-place -= below must not
                # mutate the stored reference/aligned curves feeding consensus
                _r_w = np.array(
                    per_run_denoised_curves[reference_run][_s_tb:_e_tb], dtype=np.float32,
                )
                _a_w = np.array(aligned_curve[_s_tb:_e_tb], dtype=np.float32)
                _r_w -= _r_w.mean(); _a_w -= _a_w.mean()
                _nr, _na = float(np.linalg.norm(_r_w)), float(np.linalg.norm(_a_w))
                score = float(np.dot(_r_w, _a_w) / (_nr * _na)) if _nr > 1e-9 and _na > 1e-9 else 0.0
                free_shift = int(shift)
            else:
                # Template-match alignment — 1D analog of IMS
                # align_images_to_reference: unconstrained when no broad shift,
                # else pre-shift + ±max_deviation fine-tune (_find_target_shift_1d).
                _search_curve = (
                    np.log2(1.0 + per_run_denoised_curves[run_name])
                    if _align_in_log_space
                    else per_run_denoised_curves[run_name]
                )
                _ref_len = len(per_run_denoised_curves[reference_run])
                shift, score, _match_score_1d, _pad_before, _base_shift = _find_target_shift_1d(
                    _search_curve, _search_template, _ref_template_bounds, _ref_len,
                    broad_rt=_broad_rt,
                    max_deviation=_broad_alignment_max_deviation,
                )
                aligned_curve = shift_curve_zero_padded(
                    per_run_denoised_curves[run_name], shift, target_len=_ref_len,
                )
                if _broad_rt is None or _broad_alignment_max_deviation == 0:
                    # Free shift: global argmax of the same surface (IMS:2618);
                    # under a broad constraint it is live only for
                    # max_deviation=0 (IMS:3229 gate). Unconstrained: free ==
                    # shift by construction (IMS:3879 fallback).
                    _free_surface_shift, _ = _global_best_from_score_map_1d(
                        _match_score_1d, _ref_template_bounds, pad_before=_pad_before,
                    )
                    free_shift = _base_shift + _free_surface_shift
                else:
                    # IMS sentinel (free_shift=None → shift): delta_rt_shift
                    # carries no signal for max_deviation > 0, symmetric with
                    # the decoy below.
                    free_shift = shift
            per_run_shifts[run_name] = int(shift)
            per_run_free_shifts[run_name] = int(free_shift)
            per_run_aligned_curves[run_name] = aligned_curve
            per_run_alignment_score[run_name] = float(score)

        if log_consensus:
            Logger.debug(
                "[mz=%d] alignment (%s): %s",
                mz,
                alignment_method,
                {r: f"shift={per_run_shifts[r]:+d} score={per_run_alignment_score[r]:.3f}" for r in _consensus_raw_files},
            )

        consensus_inputs = per_run_aligned_curves
        consensus_shifts = {run_name: 0 for run_name in consensus_inputs}
        # IMS: only Reference and D1 (Quant_Only) contribute to consensus average
        # (analog of match_features_batch passing consensus_image_indices=_anchor_image_indices
        # into build_consensus_feature_bundle). Match-only runs are aligned and
        # quantified from labels but do not vote.
        _anchor_run_set = {reference_run} | _quant_only_set
        _runs_with_peak = [r for r in consensus_inputs if r in _anchor_run_set and len(find_peaks(consensus_inputs[r], width=(1, None))[0]) > 0]
        if not _runs_with_peak:
            # fallback: no anchored-run peaks — use any run with a peak
            _runs_with_peak = [r for r in consensus_inputs if len(find_peaks(consensus_inputs[r], width=(1, None))[0]) > 0]
        _consensus_inputs = {r: consensus_inputs[r] for r in _runs_with_peak} if _runs_with_peak else consensus_inputs
        _consensus_shifts = {r: consensus_shifts[r] for r in _consensus_inputs}

        if log_consensus:
            _excluded = set(consensus_inputs) - set(_consensus_inputs)
            Logger.debug(
                "[mz=%d] consensus inputs: %d/%d runs (excluded no-peak runs: %s) | shifts: %s",
                mz,
                len(_consensus_inputs),
                len(consensus_inputs),
                _excluded or "none",
                {r: f"{_consensus_shifts[r]:+d}" for r in _consensus_inputs},
            )

        consensus_curve = build_consensus_1d_curve(_consensus_inputs, _consensus_shifts, reference_run if reference_run in _consensus_inputs else next(iter(_consensus_inputs)))
        if consensus_curve.size == 0:
            no_match_log.append({"mz_rank": mz, "type": "empty_consensus"})
            continue

        if log_consensus:
            _cs = list(_consensus_shifts.values())
            Logger.debug(
                "[mz=%d] consensus curve: len=%d min_shift=%d max_shift=%d | intensity range=[%.1f, %.1f]",
                mz,
                len(consensus_curve),
                min(_cs),
                max(_cs),
                float(consensus_curve.min()),
                float(consensus_curve.max()),
            )

        # Compute consensus anchor position before watershed so all discard paths
        # can record it in snap_log_collection (mirroring IMS which always has
        # the anchor coords before entering _snap_anchor_to_watershed_label).
        consensus_min_shift = min(_consensus_shifts.values())
        # consensus is in the reference frame; offset_in_consensus == per_run_shifts[r]
        _ref_exp_in_consensus = per_run_rt_exp[reference_run] - consensus_min_shift

        # Pre-process consensus curve before watershed: smooth in linear space then
        # log2(1+x), mirroring IMS segment_consensus_from_aligned (IMS:3707) which
        # passes smooth_and_denoise_image output to detect_2d_peak_with_watershed.
        consensus_denoised = _denoise_1d_curve_for_quant(
            consensus_curve,
            smooth_sigma=_cons_smooth_sigma,
            threshold=_cons_threshold,
            min_width=_cons_min_width,
            log_transform=_log_enabled,
        )
        watershed_peaks, watershed_labels, _, _, _ = detect_1d_peak_with_watershed(consensus_denoised, **_watershed_kwargs)
        if watershed_peaks.size == 0:
            no_match_log.append({"mz_rank": mz, "type": "no_consensus_peak"})
            snap_log_collection[mz] = {
                "snap_record": {},
                "discard_record": {},
                "no_seg_log": {"anchor_positions": [(_ref_exp_in_consensus, 0)], "reason": "no_consensus_peak"},
                "jump_anchor_log": {},
            }
            continue

        # Hoist once — used by any anchor that falls in background (anchor_ws == 0),
        # mirroring IMS: labeled_coords = np.argwhere(watershed_labels > 0)
        labeled_idx = np.where(watershed_labels > 0)[0]
        _anchor_pos = int(np.clip(round(_ref_exp_in_consensus), 0, len(watershed_labels) - 1))
        consensus_apex_idx, _target_label, _snap_jump_info = _snap_anchor_to_watershed_label_1d(
            anchor=_anchor_pos,
            watershed_labels=watershed_labels,
            watershed_peaks=watershed_peaks,
            labeled_idx=labeled_idx,
            jump_dist_thres=_jump_dist_thres,
        )
        if _target_label is None:
            no_match_log.append({
                "mz_rank": mz,
                "type": "snap_jump_exceeds_threshold",
                **({"snap_jump_info": _snap_jump_info} if _snap_jump_info else {}),
            })
            snap_log_collection[mz] = {
                "snap_record": {},
                "discard_record": {
                    reference_run: {"anchor": (_anchor_pos, 0), **(_snap_jump_info or {})}
                },
                "no_seg_log": None,
                "jump_anchor_log": {},
            }
            continue

        if log_consensus:
            Logger.debug(
                "[mz=%d] watershed: %d peaks at %s | ref_exp_in_consensus=%d | elected apex=%d (label=%d)%s",
                mz,
                len(watershed_peaks),
                watershed_peaks.tolist(),
                _ref_exp_in_consensus,
                consensus_apex_idx,
                _target_label,
                f" [jump {_snap_jump_info}]" if _snap_jump_info else "",
            )

        _basin_consensus_idx = np.where(watershed_labels == _target_label)[0]

        # IMS bbox fallback analog (IMS:3489–3542): a too-small basin does NOT drop
        # the peptide. IMS: _rt_start = ctr_r - 0.3*rows, _rt_end = ctr_r + 0.3*rows
        # where rows = consensus_image.shape[0] and ctr_r = mean of aligned RT anchors.
        # 1D analog: rows → len(consensus_curve). Bbox center: IMS uses
        # _ctr_r = mean(_anchor_rs) where _anchor_rs collects aligned_anchors[i][0]
        # for all non_none_indices (IMS:3511-3523). _positional_anchors sets
        # aligned_anchors[i] = None for Match-only runs, so non_none_indices =
        # Reference + Quant_Only = _anchor_run_set. IM collapses away.
        # Identity snap: consensus_apex_idx resets to _anchor_pos.
        # _snap_jump_info cleared — original jump is superseded by the bbox reset.
        _no_seg_log: dict | None = None
        if _seg_mask_thres[0] > 0 and _basin_consensus_idx.size < _seg_mask_thres[0]:
            # IMS: _anchor_rs = [aligned_anchors[i][0] for i in non_none_indices] (IMS:3511-3516)
            # non_none_indices ≡ Reference + Quant_Only = _anchor_run_set (Match-only excluded).
            _anchor_rs_1d = [
                int(np.clip(per_run_rt_exp[r] + per_run_shifts[r], 0, len(consensus_curve) - 1))
                for r in _consensus_raw_files if r in _anchor_run_set
            ]
            # IMS: _ctr_r = int(round(float(np.mean(_anchor_rs)))) (IMS:3523)
            _ctr_rt = int(round(float(np.mean(_anchor_rs_1d))))
            _rt_start = max(int(_ctr_rt - 0.3 * len(consensus_curve)), 0)
            _rt_end = min(int(_ctr_rt + 0.3 * len(consensus_curve)), len(consensus_curve))
            watershed_labels = np.zeros(len(consensus_curve), dtype=int)
            watershed_labels[_rt_start:_rt_end] = (
                consensus_curve[_rt_start:_rt_end] > 0
            ).astype(int)
            _no_seg_log = {
                "anchor_positions": [(_anchor_rs_1d[i], 0) for i in range(len(_anchor_rs_1d))],
                "rect": (_rt_start, 0, _rt_end, 0),
            }
            if watershed_labels.max() > 0:  # IMS:3539 — only register label if window has signal
                _target_label = 1
                consensus_apex_idx = _anchor_pos
                _snap_jump_info = None
                _basin_consensus_idx = np.where(watershed_labels == _target_label)[0]
            else:
                _basin_consensus_idx = np.empty(0, dtype=np.int64)

        # Analog of IMS caller check: if not segmentation_state.target_label_ids: return (IMS:3963)
        if _basin_consensus_idx.size == 0:
            no_match_log.append({"mz_rank": mz, "type": "bbox_fallback_empty_window"})
            snap_log_collection[mz] = {
                "snap_record": {},
                "discard_record": {},
                "no_seg_log": _no_seg_log,
                "jump_anchor_log": {},
            }
            continue

        if log_consensus:
            Logger.debug(
                "[mz=%d] basin: label=%d size=%d consensus_idx=[%s..%s]",
                mz,
                _target_label,
                len(_basin_consensus_idx),
                int(_basin_consensus_idx[0]) if _basin_consensus_idx.size else "N/A",
                int(_basin_consensus_idx[-1]) if _basin_consensus_idx.size else "N/A",
            )

        _batch_exclude = batch_np[batch_np != mz]
        _confounder_in_batch = (
            _confounder_pool(int(mz), batch_np, dict_ref_by_mz)
            if _use_confounder_sampling
            else np.empty(0, dtype=batch_np.dtype)
        )
        _peptide_swap_decoys_by_rep: list[dict[str, dict]] = []
        if (
            match_decoy
            and "peptide_swap" in _consensus_decoy_strategies
            and _n_peptide_swap_decoys > 0
            and _batch_exclude.size > 0
        ):
            for _rep in range(_n_peptide_swap_decoys):
                _rep_specs: dict[str, dict] = {}
                for _run in _consensus_raw_files:
                    if _run == reference_run:
                        continue
                    _dlookup = per_run_lookup.get(_run, {})
                    _decoy_pool = (
                        _confounder_in_batch
                        if _confounder_in_batch.size > 0
                        else _batch_exclude
                    )
                    if _decoy_pool.size == 0:
                        continue
                    _decoy_mz = int(np.random.choice(_decoy_pool))
                    _d_frame_arr, _d_act_arr = _dlookup.get(
                        _decoy_mz,
                        (np.empty(0, dtype=np.int32), np.empty(0, dtype=np.float32)),
                    )
                    _target_len = len(per_run_curves[_run])
                    # Build curve on the decoy's own RT window, then conform to the target's length via pad/crop.
                    _d_rt_s_own = per_run_rt_range[_run][0]  # fallback = target window start
                    try:
                        _d_row = dict_ref_by_mz.loc[[_decoy_mz]].iloc[0]
                        _d_rt_s_own, _d_rt_e_own, _d_rt_exp_own = get_rt_window(_d_row, _run)
                        _d_curve_own, _, _ = _build_1d_curve_from_arrays(
                            _d_frame_arr, _d_act_arr, _d_rt_s_own, _d_rt_e_own, _d_rt_exp_own
                        )
                        _d_curve = _sym_pad_crop_curve(_d_curve_own, _target_len)
                        _d_rt_exp_in_window = int(np.clip(_d_rt_exp_own, 0, len(_d_curve) - 1))
                    except (KeyError, ValueError, IndexError):
                        _rt_s, _rt_e = per_run_rt_range[_run]
                        _d_curve, _, _ = _build_1d_curve_from_arrays(
                            _d_frame_arr, _d_act_arr, _rt_s, _rt_e, per_run_rt_exp[_run]
                        )
                        _d_rt_exp_in_window = len(_d_curve) // 2
                    # Denoise decoy curve for alignment/scoring (mirrors IMS
                    # smooth_and_denoise_image on the decoy image in
                    # _build_consensus_peptide_swap_decoy).
                    _d_curve_denoised = (
                        _denoise_1d_curve_for_quant(
                            _d_curve,
                            smooth_sigma=_raw_smooth_sigma,
                            threshold=_raw_threshold,
                            min_width=_raw_min_width,
                        )
                        if _raw_denoise_enabled
                        else _d_curve
                    )
                    # Decoy alignment — 1D analog of IMS
                    # _build_consensus_peptide_swap_decoy: unconstrained
                    # (search_center=None) when broad alignment is off; caged
                    # to ±max_deviation around the paired target's resolved
                    # shift when it is on (IMS:1817 forced_shift +
                    # IMS:5166/5194 search_center), so the decoy stays in the
                    # same registered coordinate frame as the target it
                    # competes against.
                    # For cowarp: align_1d_curve_to_reference; free_shift = shift.
                    if alignment_method in ("cowarp", "xcorr"):
                        _, _d_shift, _ = align_1d_curve_to_reference(
                            per_run_denoised_curves[reference_run],
                            _d_curve_denoised,
                            per_run_rt_exp[reference_run],
                            _d_rt_exp_in_window,
                            max_lag=xcorr_max_lag,
                            alignment_method=alignment_method,
                            cowarp_kwargs=cowarp_kwargs,
                            gaussian_sigma=gaussian_sigma,
                        )
                        _d_free_shift = int(_d_shift)
                    else:
                        _d_search_curve = (
                            np.log2(1.0 + _d_curve_denoised)
                            if _align_in_log_space
                            else _d_curve_denoised
                        )
                        _d_center = (
                            per_run_shifts[_run] if _broad_alignment_enabled else None
                        )
                        _d_shift, _, _d_match_score_1d, _, _d_pad_before = _find_shift_native_curve_1d(
                            _d_search_curve, _search_template, _ref_template_bounds,
                            search_center=_d_center,
                            max_deviation=(
                                _broad_alignment_max_deviation
                                if _d_center is not None
                                else None
                            ),
                        )
                        if _d_center is None or _broad_alignment_max_deviation == 0:
                            _d_free_shift, _ = _global_best_from_score_map_1d(
                                _d_match_score_1d, _ref_template_bounds, pad_before=_d_pad_before,
                            )
                        else:
                            # IMS sentinel (IMS:5205): free only for max_deviation=0.
                            _d_free_shift = int(_d_shift)
                    _rep_specs[_run] = {
                        "decoy_mz_rank": _decoy_mz, "curve": _d_curve,
                        "shift": int(_d_shift), "free_shift": _d_free_shift,
                        "rt_start_idx": int(_d_rt_s_own),
                    }
                if _rep_specs:
                    _peptide_swap_decoys_by_rep.append(_rep_specs)
                    if visualize_dir is not None:
                        _visualize_decoy_curves_1d(
                            visualize_dir, mz, _rep, _rep_specs, per_run_curves, reference_run,
                        )

        _off_target_label_shifts: list[int | None] = []
        if (
            match_decoy
            and "off_target_shift" in _consensus_decoy_strategies
            and _n_off_target_decoys > 0
        ):
            for _rep in range(_n_off_target_decoys):
                _off_target_label_shifts.append(
                    _choose_off_target_shift_1d(
                        watershed_labels, _target_label, rep=_rep,
                        min_offset_frac=_off_target_min_frac,
                        max_overlap_fraction=_off_target_max_overlap,
                    )
                )

        per_run_pp: list[dict] = []
        for run_name in _consensus_raw_files:
            shift = per_run_shifts[run_name]
            free_shift = per_run_free_shifts[run_name]
            rt_start_idx, _rt_end_idx = per_run_rt_range[run_name]
            offset_in_consensus = shift - consensus_min_shift
            apex_in_run_coords = consensus_apex_idx - offset_in_consensus + rt_start_idx

            _curve_raw = per_run_curves[run_name]
            # IMS: raw image → intensity_sum; denoising happens at alignment stage
            # (per_run_denoised_curves). Raw is used here so intensity_sum is not
            # inflated or suppressed by the denoising that aids alignment.
            _curve = _curve_raw
            _basin_local = _basin_consensus_idx - offset_in_consensus
            rt_profile, _valid = _basin_profile(_curve, _basin_local)
            if _valid.any():
                _bv = rt_profile[_valid]
                _valid_local = _basin_local[_valid]
                intensity_sum = float(_bv.sum())
                intensity_max = float(_bv.max())
                basin_coverage = float((_bv > 0).mean())
                _apex_local = int(_valid_local[int(np.argmax(_bv))])
                _window = _apex_window(_curve_raw, _apex_local)
            else:
                intensity_sum = 0.0
                intensity_max = 0.0
                basin_coverage = 0.0
                _apex_local = int(np.clip(
                    _basin_local[0] if _basin_local.size else 0,
                    0, max(len(_curve_raw) - 1, 0),
                ))
                _window = None
            # Shape descriptors and peak detection always use the raw curve so they
            # remain comparable to decoy descriptors (which have no denoising applied).
            _shape = _curve_shape_descriptors(rt_profile, _window)
            _pk, _ = find_peaks(_curve_raw, width=(1, None))
            _out = _pk[(_pk < _basin_local.min()) | (_pk > _basin_local.max())] if _basin_local.size else _pk

            if log_consensus:
                Logger.debug(
                    "[mz=%d] quant %s: shift=%+d offset_in_consensus=%d apex_frame=%d basin_local=[%s..%s] valid=%d/%d intensity=%.1f",
                    mz,
                    run_name,
                    shift,
                    offset_in_consensus,
                    apex_in_run_coords,
                    int(_basin_local[0]) if _basin_local.size else "N/A",
                    int(_basin_local[-1]) if _basin_local.size else "N/A",
                    int(_valid.sum()),
                    len(_basin_local),
                    intensity_sum,
                )

            feat_id = f"{mz}_0"
            _pp_dict = {
                "mz_rank": mz,
                "Run_name": run_name,
                "feature_instance_id": feat_id,
                "intensity_sum": intensity_sum,
                "intensity_max": intensity_max,
                "apex_scan": int(apex_in_run_coords),
                "rt_shift": free_shift,
                "delta_rt_shift": abs(free_shift - shift),
                # NCC at the constrained (or global, for template_match) shift from the
                # template match surface — 1D analog of IMS max_scores[i]
                # (match_score at the chosen topleft). Identical surface and
                # scoring rule for targets and decoys (TDC symmetric).
                "template_matching_score": per_run_alignment_score[run_name],
                "basin_coverage": basin_coverage,
                "basin_size": int(len(_basin_local)),
                "basin_in_range_frac": float(_valid.mean()),
                "basin_dominance": intensity_sum / (float(_curve_raw.sum()) + 1e-9),
                "full_apex_offset": abs(int(np.argmax(_curve_raw)) - _apex_local) / max(len(_curve_raw) - 1, 1),
                "strongest_competitor_ratio": float(_curve_raw[_out].max() / (intensity_max + 1e-9)) if _out.size else 0.0,
                "n_taller_peaks": int((_curve_raw[_out] > intensity_max).sum()) if _out.size else 0,
                "rt_profile": rt_profile,
                **_shape,
            }
            assert _SHAPE_KEYS <= set(_pp_dict), f"dropped keys: {_SHAPE_KEYS - set(_pp_dict)}"
            per_run_pp.append(_pp_dict)

        # Reference-run properties go to pp_reference (quantification output),
        # exactly as IMS does: `if _rf == reference_raw_file:
        # pp_reference_list.append(_annotated_pp); continue`.
        reference_props = per_run_pp[_consensus_raw_files.index(reference_run)]
        pp_reference_list.append(reference_props)

        # Comparison basis: the CONSENSUS row, not the reference run. IMS scores
        # every match with compare_peak_properties(consensus_pp, _annotated_pp),
        # where consensus_pp is built by _extract_feature_rows_for_label_ids over
        # raw_consensus (the mean of the aligned images) with run_name="consensus",
        # shift=(0,0) and template_matching_score=1.0. Comparing against a single
        # noisy run instead widens the target distribution of rt_profile_corr and
        # int_sum_log_diff without any corresponding effect on decoys.
        # consensus_curve is already in reference-window index space, so the basin
        # indices apply to it directly (offset 0).
        _cons_profile, _cons_valid = _basin_profile(consensus_curve, _basin_consensus_idx)
        if _cons_valid.any():
            _cv = _cons_profile[_cons_valid]
            _cons_apex_local = int(
                _basin_consensus_idx[_cons_valid][int(np.argmax(_cv))]
            )
            _cons_intensity_sum = float(_cv.sum())
            _cons_intensity_max = float(_cv.max())
            _cons_window = _apex_window(consensus_curve, _cons_apex_local)
        else:
            _cons_apex_local = int(consensus_apex_idx)
            _cons_intensity_sum = 0.0
            _cons_intensity_max = 0.0
            _cons_window = None
        _cons_shape = _curve_shape_descriptors(_cons_profile, _cons_window)
        consensus_props = {
            "mz_rank": mz,
            "Run_name": "consensus",
            "feature_instance_id": f"{mz}_0",
            "intensity_sum": _cons_intensity_sum,
            "intensity_max": _cons_intensity_max,
            "apex_scan": int(
                _cons_apex_local
                + consensus_min_shift
                + per_run_rt_range[reference_run][0]
            ),
            "rt_shift": 0,
            "delta_rt_shift": 0.0,
            "template_matching_score": 1.0,
            "rt_profile": _cons_profile,
            **_cons_shape,
        }

        # snap_record: (original_anchor, snapped_apex) — mirroring IMS snap_log["snap_record"]
        # jump_anchor_log: only present when snap jumped from background to a labeled pixel
        _snap_record: dict[str, tuple] = {
            reference_run: ((_anchor_pos, 0), (int(consensus_apex_idx), 0))
        }
        _jump_anchor_log: dict[str, dict] = {}
        if _snap_jump_info is not None:
            _jump_anchor_log[reference_run] = {
                "anchor": (_anchor_pos, 0),
                "nearest_labeled_pixel": (_snap_jump_info["nearest_labeled_idx"], 0),
                "dist_to_label": _snap_jump_info["dist_to_label"],
            }
        snap_log_collection[mz] = {
            "snap_record": _snap_record,
            "discard_record": {},
            "no_seg_log": _no_seg_log,
            "jump_anchor_log": _jump_anchor_log,
        }

        # Add matches for non-reference runs
        for run_name, props in zip(_consensus_raw_files, per_run_pp):
            if run_name == reference_run:
                continue

            _match_t = compare_peak_properties_1d(consensus_props, props)
            _match_t.update({k: props.get(k, 0.0) for k in _DOMINANCE_KEYS})
            _match_t["mz_rank"] = mz
            _match_t["feature_instance_id"] = props["feature_instance_id"]
            results_target.append(_match_t)
            pp_match_target_list.append(props)

            if not match_decoy:
                continue

            # --- Decoy Phase 3: quantify decoys for this non-reference run ---
            _offset_in_consensus = per_run_shifts[run_name] - consensus_min_shift
            _feat_id = props["feature_instance_id"]

            # Peptide swap: wrong peptide's curve quantified at target basin
            if "peptide_swap" in _consensus_decoy_strategies and _n_peptide_swap_decoys > 0:
                for _rep, _rep_specs in enumerate(_peptide_swap_decoys_by_rep):
                    _run_spec = _rep_specs.get(run_name)
                    if _run_spec is None:
                        no_quant_log.append({
                            "mz_rank": mz, "run_name": run_name, "type": "match_decoy",
                            "feature_instance_id": _feat_id,
                            "decoy_strategy": "peptide_swap", "decoy_rep": _rep,
                            "decoy_mz_rank": -1,
                        })
                        continue
                    _decoy_mz = _run_spec["decoy_mz_rank"]
                    _d_curve = _run_spec["curve"]
                    # Always score the decoy at the target's registered shift.
                    # IMS without BA lets the decoy run its own unconstrained 2D
                    # template match — this works there because the IM dimension
                    # discriminates co-eluting confounders (same RT, different IM).
                    # In 1D non-IMS there is no IM axis: a confounder's Gaussian
                    # elution curve is virtually indistinguishable from the target's
                    # at lag≈0, so the free-shift Pearson score is high for decoys
                    # and TDC completely breaks down. Anchoring the decoy at the
                    # target's registered position is the 1D analogue of the IMS
                    # broad_alignment forced-shift: it evaluates the wrong peptide
                    # at the coordinate frame defined by the target's alignment,
                    # which de-aligns confounders and restores TDC separation.
                    _scoring_shift = per_run_shifts[run_name]
                    _prop_d = _build_1d_peptide_swap_decoy(
                        _d_curve,
                        per_run_denoised_curves[reference_run],
                        _basin_consensus_idx,
                        # Same coordinate convention as the target path
                        # (offset_in_consensus = shift - consensus_min_shift).
                        # consensus_min_shift is 0 today because the consensus is
                        # built from already-aligned curves, but omitting the term
                        # here would break silently the moment that changes (e.g.
                        # the broad-alignment port building the consensus from raw
                        # curves with real shifts).
                        _run_spec["shift"] - consensus_min_shift,
                        _run_spec["rt_start_idx"],
                        run_name, mz, _feat_id,
                        rt_shift=_scoring_shift,
                        free_shift=_run_spec["free_shift"],
                        shift=_run_spec["shift"],
                        template_bounds=_ref_template_bounds,
                        raw_smooth_sigma=_raw_smooth_sigma,
                        raw_threshold=_raw_threshold,
                        raw_min_width=_raw_min_width,
                    )
                    if _prop_d is None:
                        no_quant_log.append({
                            "mz_rank": mz, "run_name": run_name, "type": "match_decoy",
                            "feature_instance_id": _feat_id,
                            "decoy_strategy": "peptide_swap", "decoy_rep": _rep,
                            "decoy_mz_rank": _decoy_mz,
                        })
                        continue
                    _prop_d["decoy_mz_rank"] = _decoy_mz
                    _prop_d["decoy_strategy"] = "peptide_swap"
                    _prop_d["decoy_rep"] = _rep
                    _match_d = compare_peak_properties_1d(consensus_props, _prop_d)
                    _match_d.update({k: _prop_d.get(k, 0.0) for k in _DOMINANCE_KEYS})
                    pp_match_decoy_list.append(_prop_d)
                    _match_d["mz_rank"] = mz
                    _match_d["decoy_mz_rank"] = _decoy_mz
                    _match_d["feature_instance_id"] = _feat_id
                    _match_d["decoy_strategy"] = "peptide_swap"
                    _match_d["decoy_rep"] = _rep
                    results_decoy.append(_match_d)

            # Off-target shift: target run's curve quantified at a wrong basin position
            if "off_target_shift" in _consensus_decoy_strategies and _n_off_target_decoys > 0:
                for _rep, _precomputed_shift in enumerate(_off_target_label_shifts):
                    _prop_d, _resolved_shift = _build_1d_off_target_decoy(
                        per_run_curves[run_name],
                        watershed_labels,
                        _target_label,
                        _offset_in_consensus,
                        per_run_rt_range[run_name][0],
                        run_name, mz, _feat_id,
                        rt_shift=props["rt_shift"],
                        delta_rt_shift=props.get("delta_rt_shift", 0.0),
                        template_matching_score=float(props.get("template_matching_score", 1.0)),
                        rep=_rep,
                        label_shift=_precomputed_shift,
                        min_offset_frac=_off_target_min_frac,
                        max_overlap_fraction=_off_target_max_overlap,
                    )
                    if _prop_d is None or _resolved_shift is None:
                        no_quant_log.append({
                            "mz_rank": mz, "run_name": run_name, "type": "match_decoy",
                            "feature_instance_id": _feat_id,
                            "decoy_strategy": "off_target_shift", "decoy_rep": _rep,
                        })
                        continue
                    _prop_d["decoy_mz_rank"] = -1
                    _prop_d["decoy_strategy"] = "off_target_shift"
                    _prop_d["decoy_rep"] = _rep
                    _prop_d["label_shift_rt"] = int(_resolved_shift)
                    _match_d = compare_peak_properties_1d(consensus_props, _prop_d)
                    _match_d.update({k: _prop_d.get(k, 0.0) for k in _DOMINANCE_KEYS})
                    pp_match_decoy_list.append(_prop_d)
                    _match_d["mz_rank"] = mz
                    _match_d["decoy_mz_rank"] = -1
                    _match_d["feature_instance_id"] = _feat_id
                    _match_d["decoy_strategy"] = "off_target_shift"
                    _match_d["decoy_rep"] = _rep
                    _match_d["label_shift_rt"] = int(_resolved_shift)
                    results_decoy.append(_match_d)

        if log_timing:
            Logger.info(
                "Non-IMS mz_rank=%d done in %.3fs | runs=%d | curves=%d | consensus_len=%d",
                mz,
                time.perf_counter() - mz_start,
                len(per_run_curves),
                len(per_run_pp),
                len(consensus_curve) if consensus_curve.size > 0 else 0,
            )

    _MATCH_DECOY_COLS = ["mz_rank", "feature_instance_id", "reference_run", "matched_run",
                         "rt_shift", "im_shift", "template_matching_score",
                         "int_sum_log_diff", "int_max_log_diff"]
    _PP_DECOY_COLS = ["mz_rank", "Run_name", "feature_instance_id", "intensity_sum",
                      "intensity_max", "apex_scan", "rt_shift", "template_matching_score",
                      "basin_dominance", "full_apex_offset", "strongest_competitor_ratio",
                      "n_taller_peaks"]
    matches_target = pd.DataFrame(results_target)
    matches_decoy = pd.DataFrame(results_decoy) if results_decoy else pd.DataFrame(columns=_MATCH_DECOY_COLS)
    pp_reference_target = pd.DataFrame(pp_reference_list) if pp_reference_list else pd.DataFrame()
    pp_match_target = pd.DataFrame(pp_match_target_list) if pp_match_target_list else pd.DataFrame()
    pp_match_decoy = pd.DataFrame(pp_match_decoy_list) if pp_match_decoy_list else pd.DataFrame(columns=_PP_DECOY_COLS)
    df_no_quant = pd.DataFrame(no_quant_log)
    df_no_match = pd.DataFrame(no_match_log)

    _DESC_COLS = ["rt_profile", "curve_moments", "profile_resampled", "deriv_resampled"]
    for _df in (pp_reference_target, pp_match_target, pp_match_decoy):
        _drop = [c for c in _DESC_COLS if c in _df.columns]
        if _drop:
            _df.drop(columns=_drop, inplace=True)

    return (
        matches_target,
        matches_decoy,
        pp_reference_target,
        pp_match_target,
        pp_match_decoy,
        df_no_quant,
        df_no_match,
        snap_log_collection,
    )


def match_features_batches_parallel_non_ims(
    dict_ref,
    raw_file_list,
    result_dir,
    peptide_indicies: np.ndarray | None = None,
    batch_size_max: int = 1500,
    max_workers: int = 4,
    processing_kwargs: dict | None = None,
    match_decoy: bool = True,
    merge_confounders_enabled: bool = True,
    oversize_multiplier: float | None = None,
    oversize_batch_size: int = 20,
):
    """Match non-IMS peptide features across runs using 1D RT alignment."""
    debug_limit_mz = int((processing_kwargs or {}).get("debug_limit_mz", 0) or 0)
    debug_limit_runs = int((processing_kwargs or {}).get("debug_limit_runs", 0) or 0)

    if peptide_indicies is None:
        peptide_indicies = dict_ref["mz_rank"].values
        Logger.info("No peptide indices provided, using all mz_rank from dict_ref.")
    else:
        Logger.info("Using provided peptide indices. Total count: %d", len(peptide_indicies))

    # Sort mz_ranks so each batch is a contiguous range — this lets DuckDB skip
    # row groups in the mz-sorted parquet
    sorted_mz = np.sort(peptide_indicies)
    if debug_limit_mz > 0:
        sorted_mz = sorted_mz[:debug_limit_mz]
        Logger.info("Debug mode active: limiting to first %d mz_rank values", debug_limit_mz)

    active_runs = raw_file_list[:debug_limit_runs] if debug_limit_runs > 0 else raw_file_list
    if debug_limit_runs > 0:
        Logger.info("Debug mode active: limiting to first %d runs", debug_limit_runs)

    n_total = len(sorted_mz)

    # Once per run (workers re-resolve the same values per batch): a silent
    # fallback to sigma=0 kills alignment quality without any error, so the
    # effective raw-stage denoise params must always be visible in the log.
    _sig, _thr, _mw, _en = _resolve_raw_denoise(dict((processing_kwargs or {}).get("denoise", {})))
    Logger.info(
        "raw-stage align/score smoothing: sigma=%.2f (enabled=%s, threshold=%s, min_width=%s)",
        _sig, _en, _thr, _mw,
    )

    n_batches = max(
        max_workers * 2, 
        int(np.ceil(n_total / batch_size_max))
    )
    peptide_batches = np.array_split(sorted_mz, n_batches)

    results_target, results_decoy = [], []
    pp_reference_list: list[pd.DataFrame] = []
    pp_match_target_list: list[pd.DataFrame] = []
    pp_match_decoy_list: list[pd.DataFrame] = []
    no_quant_log: list[dict] = []
    no_match_log: list[dict] = []
    snap_log_collection: dict = {}

    with ProcessPoolExecutor(
        max_workers=max_workers,
        initializer=_init_match_features_worker_non_ims,
        initargs=(
            dict_ref,
            active_runs,
            result_dir,
            processing_kwargs,
            match_decoy,
            merge_confounders_enabled,
        ),
    ) as executor:
        futures = [
            executor.submit(_match_features_batch_worker_non_ims, batch)
            for batch in peptide_batches
        ]

        for future in tqdm.tqdm(
            as_completed(futures),
            total=len(futures),
            desc="Processing batches",
            unit="batch",
        ):
            (
                res_target,
                res_decoy,
                pp_reference_target,
                pp_match_target,
                pp_match_decoy,
                no_quant,
                no_match,
                batch_snap_log,
            ) = future.result()
            results_target.append(res_target)
            results_decoy.append(res_decoy)
            pp_reference_list.append(pp_reference_target)
            pp_match_target_list.append(pp_match_target)
            pp_match_decoy_list.append(pp_match_decoy)
            no_quant_log.extend(no_quant.to_dict("records"))
            no_match_log.extend(no_match.to_dict("records"))
            snap_log_collection.update(batch_snap_log)

    matches_target = (
        pd.concat(results_target, ignore_index=True)
        if results_target
        else pd.DataFrame()
    )
    matches_decoy = (
        pd.concat(results_decoy, ignore_index=True)
        if results_decoy
        else pd.DataFrame()
    )
    pp_reference_target = (
        pd.concat(pp_reference_list, ignore_index=True)
        if pp_reference_list
        else pd.DataFrame()
    )
    pp_match_target = (
        pd.concat(pp_match_target_list, ignore_index=True)
        if pp_match_target_list
        else pd.DataFrame()
    )
    pp_match_decoy = (
        pd.concat(pp_match_decoy_list, ignore_index=True)
        if pp_match_decoy_list
        else pd.DataFrame()
    )
    df_no_quant = pd.DataFrame(no_quant_log)
    df_no_match = pd.DataFrame(no_match_log)

    return (
        matches_target,
        matches_decoy,
        pp_reference_target,
        pp_match_target,
        pp_match_decoy,
        df_no_quant,
        df_no_match,
        snap_log_collection,
    )


match_features_batches_non_ims = match_features_batches_parallel_non_ims


def _diag_broad_shift_map(
    processing_kwargs: "dict | None",
    result_dir: str,
    reference_run: str,
    run_names,
    dict_ref_row,
) -> "tuple[dict[str, int | None], int | None]":
    """Resolve per-run broad-alignment RT shifts for the diagnostic plots.

    Mirrors the production fallback lookup (the diag crop path has no window
    overrides): key = RT_search_center against the saved shift table. Returns
    ({}, None) when broad alignment is disabled. max_deviation is non-None
    whenever enabled, so callers can still cage decoys around the target's
    resolved shift even if a run has no table entry (IMS parity: the decoy
    forced_shift does not depend on the table).
    """
    _ba = (processing_kwargs or {}).get("broad_alignment", {}) or {}
    if not bool(_ba.get("enabled", False)):
        return {}, None
    max_deviation = int(_ba.get("max_deviation", 5))
    try:
        from .broad_alignment import build_shift_lookup, load_shift_table

        _lookup = build_shift_lookup(
            load_shift_table(
                os.path.join(result_dir, "broad_alignment_shift_table.parquet")
            )
        )
        _rt_pos = float(dict_ref_row["RT_search_center"])
    except (OSError, KeyError, ValueError) as exc:
        print(f"[diag] broad-alignment lookup unavailable ({exc}); targets align unconstrained")
        return {}, max_deviation
    shifts: "dict[str, int | None]" = {}
    for _run in run_names:
        if _run == reference_run:
            shifts[_run] = 0
            continue
        _raw = _lookup.lookup(reference_run, _run, _rt_pos)
        shifts[_run] = int(_raw[0]) if _raw is not None else None
    return shifts, max_deviation


def plot_rt_alignment(
    mz_rank: int,
    dict_ref: pd.DataFrame,
    raw_file_list: list[str],
    result_dir: str,
    processing_kwargs: dict | None = None,
    log_scale: bool = False,
    legend_outside: bool = False,
    show_basins: bool = False,
):
    """Plot before/after RT alignment curves for a single peptide.

    Returns a matplotlib Figure with two subplots.  Call from a notebook after
    running match_features_batches_non_ims to inspect any mz_rank.
    """
    import matplotlib.pyplot as plt

    log_consensus = bool((processing_kwargs or {}).get("log_consensus", False))
    alignment_method = str((processing_kwargs or {}).get("alignment_method", "template_match") or "template_match")
    xcorr_max_lag = int((processing_kwargs or {}).get("xcorr_max_lag", 20) or 20)
    gaussian_sigma = float((processing_kwargs or {}).get("rt_gaussian_sigma", 0.0) or 0.0)
    _align_in_log_space = bool(
        (processing_kwargs or {}).get("align_in_log_space", True)
    )
    _diag_template_frac = float((processing_kwargs or {}).get("template_frac", 0.3))
    _watershed_kwargs = dict((processing_kwargs or {}).get("peak_consensus_kwargs", {}))
    _jump_dist_thres = _parse_jump_dist_thres((processing_kwargs or {}).get("jump_dist_thres"))
    _seg_mask_thres = _parse_seg_mask_thres((processing_kwargs or {}).get("seg_mask_thres"))
    cowarp_kwargs = {
        "auto_segment": bool((processing_kwargs or {}).get("cowarp_auto_segment", False)),
        "num_intervals": (processing_kwargs or {}).get("cowarp_num_intervals", 10),
        "segment_length": (processing_kwargs or {}).get("cowarp_segment_length", None),
        "slack": (processing_kwargs or {}).get("cowarp_slack", 10),
        "segmentation_type": str((processing_kwargs or {}).get("cowarp_segmentation_type", "stationary_points") or "stationary_points"),
        "deformation_coeff": (processing_kwargs or {}).get("cowarp_deformation_coeff", None),
        "filter_func_code": str((processing_kwargs or {}).get("cowarp_filter_func_code", "gaussian") or "gaussian"),
        "filter_func_params": (processing_kwargs or {}).get("cowarp_filter_func_params", 3),
        "process_filtered_signals": bool((processing_kwargs or {}).get("cowarp_process_filtered_signals", False)),
        "min_interval_length": (processing_kwargs or {}).get("cowarp_min_interval_length", None),
        "verbose": bool((processing_kwargs or {}).get("cowarp_verbose", False)),
    }
    denoise_cfg = dict((processing_kwargs or {}).get("denoise", {}))
    _raw_smooth_sigma, _raw_threshold, _raw_min_width, _raw_denoise_enabled = _resolve_raw_denoise(denoise_cfg)
    _log_enabled = _log_transform_enabled(denoise_cfg)
    _cons_denoise_kwargs = _denoise_kwargs_for_stage(denoise_cfg, "consensus")
    _cons_smooth_sigma = _smooth_sigma_scalar(_cons_denoise_kwargs, 2.0)
    _cons_threshold = (_cons_denoise_kwargs.get("clean") or {}).get("threshold", None)
    _cons_min_width = ((_cons_denoise_kwargs.get("clean") or {}).get("remove_kwargs") or {}).get("min_size", None)

    dict_ref_by_mz = (
        dict_ref.set_index("mz_rank")
        if dict_ref["mz_rank"].is_unique
        else dict_ref.drop_duplicates("mz_rank").set_index("mz_rank")
    )
    try:
        dict_ref_row = dict_ref_by_mz.loc[int(mz_rank)]
    except KeyError:
        raise ValueError(f"mz_rank={mz_rank} not found in dict_ref")

    con = duckdb.connect()
    con.execute("SET enable_progress_bar = false")
    per_run_lookup: dict[str, dict[int, tuple[np.ndarray, np.ndarray]]] = {}
    for run_name in raw_file_list:
        df = load_peptide_batch_df_from_partquet(
            os.path.join(result_dir, run_name, "activation"),
            np.array([mz_rank]),
            con=con,
        )
        per_run_lookup[run_name] = _preaggregate_run_batch(df)
    con.close()

    per_run_curves: dict[str, np.ndarray] = {}
    per_run_denoised_curves: dict[str, np.ndarray] = {}
    per_run_aligned_curves: dict[str, np.ndarray] = {}
    per_run_rt_exp: dict[str, int] = {}
    per_run_intensity: dict[str, float] = {}
    per_run_shifts: dict[str, int] = {}
    per_run_alignment_score: dict[str, float] = {}
    per_run_rt_start: dict[str, int] = {}

    for run_name in raw_file_list:
        lookup = per_run_lookup.get(run_name, {})
        if mz_rank not in lookup:
            continue
        frame_idx_arr, activation_arr = lookup[mz_rank]
        try:
            rt_start_idx, rt_end_idx, rt_exp_center = get_rt_window(dict_ref_row, run_name)
        except (KeyError, ValueError):
            continue
        activation_1d, rt_exp_center, intensity_sum = _build_1d_curve_from_arrays(
            frame_idx_arr, activation_arr, rt_start_idx, rt_end_idx, rt_exp_center,
        )
        per_run_curves[run_name] = activation_1d
        per_run_rt_exp[run_name] = rt_exp_center
        per_run_intensity[run_name] = intensity_sum
        per_run_rt_start[run_name] = rt_start_idx

    if not per_run_curves:
        raise ValueError(f"No activation data found for mz_rank={mz_rank}")

    per_run_denoised_curves = {
        run_name: (
            _denoise_1d_curve_for_quant(
                curve, smooth_sigma=_raw_smooth_sigma, threshold=_raw_threshold, min_width=_raw_min_width,
            ) if _raw_denoise_enabled else curve
        )
        for run_name, curve in per_run_curves.items()
    }

    reference_run, _, _ = _reference_match_quant_files(dict_ref_row, per_run_curves)
    if reference_run is None:
        reference_run = max(per_run_intensity, key=lambda r: per_run_intensity[r])
    _override = (processing_kwargs or {}).get("reference_run")
    if _override and _override in per_run_curves:
        reference_run = _override

    _ref_search_curve_diag = (
        np.log2(1.0 + per_run_denoised_curves[reference_run])
        if _align_in_log_space
        else per_run_denoised_curves[reference_run]
    )
    _, _diag_template_bounds, _diag_template = _build_reference_template(
        _ref_search_curve_diag, per_run_rt_exp[reference_run], _diag_template_frac,
    )
    _broad_shift_rt, _broad_max_dev = _diag_broad_shift_map(
        processing_kwargs, result_dir, reference_run, per_run_curves, dict_ref_row,
    )

    if log_consensus:
        print(f"[mz={mz_rank}] curves extracted:")
        for r, c in per_run_curves.items():
            print(f"  {r}: len={len(c)}  intensity={per_run_intensity[r]:.1f}  rt_exp_local={per_run_rt_exp[r]}")
        print(f"[mz={mz_rank}] reference run: {reference_run}")

    for run_name in per_run_curves:
        if run_name == reference_run:
            per_run_shifts[run_name] = 0
            per_run_aligned_curves[run_name] = per_run_denoised_curves[run_name]
            per_run_alignment_score[run_name] = 1.0
            continue
        if alignment_method in ("cowarp", "xcorr"):
            aligned_curve, shift, score = align_1d_curve_to_reference(
                per_run_denoised_curves[reference_run],
                per_run_denoised_curves[run_name],
                per_run_rt_exp[reference_run],
                per_run_rt_exp[run_name],
                max_lag=xcorr_max_lag,
                alignment_method=alignment_method,
                cowarp_kwargs=cowarp_kwargs,
                gaussian_sigma=gaussian_sigma,
            )
        else:
            _search_curve = (
                np.log2(1.0 + per_run_denoised_curves[run_name])
                if _align_in_log_space
                else per_run_denoised_curves[run_name]
            )
            shift, score, _, _, _ = _find_target_shift_1d(
                _search_curve, _diag_template, _diag_template_bounds,
                len(per_run_denoised_curves[reference_run]),
                broad_rt=_broad_shift_rt.get(run_name),
                max_deviation=_broad_max_dev,
            )
            aligned_curve = shift_curve_zero_padded(
                per_run_denoised_curves[run_name], shift, target_len=len(per_run_denoised_curves[reference_run]),
            )
        per_run_shifts[run_name] = int(shift)
        per_run_aligned_curves[run_name] = aligned_curve
        per_run_alignment_score[run_name] = float(score)

    if log_consensus:
        print(f"[mz={mz_rank}] alignment ({alignment_method}):")
        for r in per_run_curves:
            print(f"  {r}: shift={per_run_shifts[r]:+d}  score={per_run_alignment_score[r]:.3f}")

    colors = plt.cm.tab10.colors
    run_names = list(per_run_curves.keys())

    display_sigma = max(1.0, gaussian_sigma)

    def _smooth(curve: np.ndarray) -> np.ndarray:
        return smooth_curve_with_gaussian(curve, display_sigma)

    # consensus is always built from aligned curves (same as IMS 2D path).
    _proc_base = per_run_aligned_curves
    _proc_base_shifts = {r: 0 for r in _proc_base}
    _runs_with_peak = [r for r in _proc_base if len(find_peaks(_proc_base[r], width=(1, None))[0]) > 0]
    _proc_inputs = {r: _proc_base[r] for r in _runs_with_peak} if _runs_with_peak else _proc_base
    _proc_shifts = {r: _proc_base_shifts[r] for r in _proc_inputs}
    _proc_ref = reference_run if reference_run in _proc_inputs else next(iter(_proc_inputs))
    consensus_proc = build_consensus_1d_curve(_proc_inputs, _proc_shifts, _proc_ref)
    _consensus_proc_denoised = _denoise_1d_curve_for_quant(
        consensus_proc,
        smooth_sigma=_cons_smooth_sigma,
        threshold=_cons_threshold,
        min_width=_cons_min_width,
        log_transform=_log_enabled,
    )
    _ws_peaks, _ws_labels, _, _, _ = detect_1d_peak_with_watershed(_consensus_proc_denoised, **_watershed_kwargs)
    # Consensus index 0 maps to absolute frame: ref_start + min_shift
    _proc_x0 = per_run_rt_start[reference_run] + min(_proc_shifts.values())

    if log_consensus:
        _excluded = set(_proc_base) - set(_proc_inputs)
        _min_shift = min(_proc_shifts.values())
        _ref_exp_in_cons = per_run_rt_exp[reference_run] - _min_shift
        print(f"[mz={mz_rank}] consensus inputs: {len(_proc_inputs)}/{len(_proc_base)} runs")
        if _excluded:
            print(f"  excluded (no scipy peak): {_excluded}")
        print(f"  shifts into consensus: { {r: f'{_proc_shifts[r]:+d}' for r in _proc_inputs} }")
        print(f"  min_shift={_min_shift}  consensus_len={len(consensus_proc)}  proc_x0={_proc_x0}")
        print(f"[mz={mz_rank}] consensus curve: min={consensus_proc.min():.2f}  max={consensus_proc.max():.2f}")
        print(f"[mz={mz_rank}] watershed peaks (consensus idx): {_ws_peaks.tolist()}")
        print(f"  ref_exp_in_consensus={_ref_exp_in_cons}  → snap anchor to nearest labeled pixel")
        if _ws_peaks.size:
            _labeled_idx = np.where(_ws_labels > 0)[0]
            _apex, _label, _jump_info = _snap_anchor_to_watershed_label_1d(
                anchor=int(np.clip(round(_ref_exp_in_cons), 0, len(_ws_labels) - 1)),
                watershed_labels=_ws_labels,
                watershed_peaks=_ws_peaks,
                labeled_idx=_labeled_idx,
                jump_dist_thres=_jump_dist_thres,
            )
            if _apex is not None and _label is not None:
                _basin = np.where(_ws_labels == _label)[0]
                _jump_str = f" [jump {_jump_info}]" if _jump_info else ""
                _seg_warn = (
                    f" WARNING: basin size {_basin.size} < seg_mask_thres[0]={_seg_mask_thres[0]}"
                    if _seg_mask_thres[0] > 0 and _basin.size < _seg_mask_thres[0]
                    else ""
                )
                print(f"  elected apex={_apex}  label={_label}  basin=[{_basin[0]}..{_basin[-1]}]  size={len(_basin)}{_jump_str}{_seg_warn}")
                print(f"  absolute frame of apex: {_proc_x0 + _apex}")
                print(f"[mz={mz_rank}] per-run apex (absolute frame):")
                for r in per_run_curves:
                    _s = per_run_shifts[r]
                    _off = _s - _min_shift
                    _apex_abs = _apex - _off + per_run_rt_start[r]
                    _apex_back = _apex_abs + _off - per_run_rt_start[r]
                    print(f"  {r}: offset_in_consensus={_off:+d}  apex_frame={_apex_abs}  → consensus_apex_idx={_apex_back}")
            else:
                print(f"  snap failed (jump_dist_thres={_jump_dist_thres}): {_jump_info}")

    apex_before: dict[str, int] = {}
    apex_after: dict[str, int] = {}

    fig, axes = plt.subplots(1, 3, figsize=(21, 4), sharey=False)

    # --- Before alignment ---
    ax = axes[0]
    ref_apex_abs = per_run_rt_exp[reference_run] + per_run_rt_start[reference_run]
    _ref_raw = per_run_curves[reference_run]
    real_ref_apex_abs = int(np.argmax(_ref_raw)) + per_run_rt_start[reference_run] if _ref_raw.max() > 0 else ref_apex_abs
    all_x_starts = [per_run_rt_start[r] for r in run_names]
    all_x_ends = [per_run_rt_start[r] + len(per_run_curves[r]) - 1 for r in run_names]
    for i, run_name in enumerate(run_names):
        curve = _smooth(per_run_curves[run_name])
        x = np.arange(len(curve)) + per_run_rt_start[run_name]
        label = f"{run_name}" + (" [ref]" if run_name == reference_run else "")
        color = colors[i % len(colors)]
        ax.plot(x, curve, color=color, label=label, lw=1.5)
        ax.fill_between(x, curve, alpha=0.08, color=color)
        run_apex_abs = per_run_rt_exp[run_name] + per_run_rt_start[run_name]
        ax.axvline(run_apex_abs, color=color, lw=0.7, ls=":", alpha=0.7)
        apex_before[run_name] = int(x[int(np.argmax(curve))])
    ax.axvline(real_ref_apex_abs, color="red", lw=1.2, ls=":", alpha=0.9, label="ref apex (actual)")
    ax.set_xlim(min(all_x_starts), max(all_x_ends))
    ax.set_xlabel("Frame index")
    ax.set_ylabel("Activation")
    ax.set_title(f"Before alignment: mz_rank={mz_rank}")
    _legend_kw = dict(fontsize=7, bbox_to_anchor=(1.01, 1), loc="upper left", borderaxespad=0) if legend_outside else dict(fontsize=7, loc="upper right")
    ax.legend(**_legend_kw)

    # --- After alignment ---
    ax = axes[1]
    ref_start = per_run_rt_start[reference_run]
    ref_end = ref_start + len(per_run_curves[reference_run]) - 1
    for i, run_name in enumerate(run_names):
        curve = _smooth(per_run_aligned_curves[run_name])
        x = np.arange(len(curve)) + ref_start
        window_offset = per_run_rt_start[reference_run] - per_run_rt_start[run_name]
        label = f"{run_name} (shift={per_run_shifts[run_name]:+d}, win_off={window_offset:+d})" + (" [ref]" if run_name == reference_run else "")
        color = colors[i % len(colors)]
        ax.plot(x, curve, color=color, label=label, lw=1.5)
        ax.fill_between(x, curve, alpha=0.08, color=color)
        apex_after[run_name] = int(x[int(np.argmax(curve))])
    ax.axvline(ref_apex_abs, color="black", lw=0.7, ls="--", alpha=0.4, label="ref apex (exp)")
    ax.axvline(real_ref_apex_abs, color="red", lw=1.2, ls=":", alpha=0.9, label="ref apex (actual)")
    ax.set_xlim(ref_start, ref_end)
    ax.set_xlabel("Frame index")
    ax.set_ylabel("Activation")
    ax.set_title(f"After alignment: mz_rank={mz_rank} ({alignment_method})")
    ax.legend(**_legend_kw)

   # --- Consensus ---
    ax = axes[2]
    basin_colors = plt.cm.Set2.colors

    x_proc = np.arange(len(consensus_proc)) + _proc_x0

    if show_basins:
        for li, label_id in enumerate(lbl for lbl in np.unique(_ws_labels) if lbl > 0):
            mask = _ws_labels == label_id
            idxs = np.where(mask)[0]
            regions = np.split(idxs, np.where(np.diff(idxs) > 1)[0] + 1)
            for ri, region in enumerate(regions):
                ax.axvspan(
                    _proc_x0 + region[0] - 0.5, _proc_x0 + region[-1] + 0.5,
                    alpha=0.2, color=basin_colors[li % len(basin_colors)],
                    label=f"basin {label_id}" if ri == 0 else "",
                )

    _proc_min_shift = min(_proc_shifts.values())
    for i, run_name in enumerate(run_names):
        curve = _smooth(_proc_base[run_name])
        norm = curve / (np.max(curve) or 1.0)
        offset = _proc_base_shifts[run_name] - _proc_min_shift
        x_run = np.arange(len(norm)) + _proc_x0 + offset
        ax.plot(x_run, norm, color=colors[i % len(colors)], lw=0.8, alpha=0.4)
        
    disp = _smooth(consensus_proc)
    disp = disp / (disp.max() or 1.0)
    ax.plot(x_proc, disp, color="black", lw=2.5, label="consensus (mean)")
    ax.fill_between(x_proc, disp, alpha=0.15, color="black")

    ax.axvline(ref_apex_abs, color="black", lw=0.7, ls="--", alpha=0.4)
    ax.axvline(real_ref_apex_abs, color="red", lw=1.2, ls=":", alpha=0.9, label="ref apex (actual)")
    ax.set_xlim(x_proc[0], x_proc[-1])
    ax.set_xlabel("Frame index")
    ax.set_ylabel("Normalised activation")
    ax.set_title(f"mz_rank={mz_rank} — Consensus")
    ax.legend(**_legend_kw)

    if log_scale:
        for ax in axes:
            ax.set_yscale("log")

    fig.tight_layout()

    apex_table = pd.DataFrame(
        {
            "run": list(apex_before.keys()),
            "apex_frame_before": list(apex_before.values()),
            "apex_frame_after": [apex_after.get(r) for r in apex_before],
            "is_reference": [r == reference_run for r in apex_before],
        }
    )
    return fig, apex_table


def plot_consensus_watershed(
    mz_rank: int,
    dict_ref: pd.DataFrame,
    raw_file_list: list[str],
    result_dir: str,
    processing_kwargs: dict | None = None,
):
    """Visualize the consensus curve and 1D watershed segmentation for one peptide.

    Returns (fig, consensus_curve, ws_peaks, ws_labels) so the caller can do
    further analysis on the raw arrays.

    Two panels:
      Top  — consensus curve (raw intensity) with colored watershed basins,
              individual run curves as faint background lines, and markers for
              all detected peaks plus the elected apex.
      Bottom — log2(1+x)-transformed denoised curve (what the watershed
               algorithm actually sees) with the same basin coloring.
    """
    import matplotlib.pyplot as plt
    from .image_processing import detect_1d_peak_with_watershed

    alignment_method = str((processing_kwargs or {}).get("alignment_method", "template_match") or "template_match")
    xcorr_max_lag = int((processing_kwargs or {}).get("xcorr_max_lag", 20) or 20)
    gaussian_sigma = float((processing_kwargs or {}).get("rt_gaussian_sigma", 0.0) or 0.0)
    _align_in_log_space = bool(
        (processing_kwargs or {}).get("align_in_log_space", True)
    )
    _diag_template_frac = float((processing_kwargs or {}).get("template_frac", 0.3))
    _watershed_kwargs = dict((processing_kwargs or {}).get("peak_consensus_kwargs", {}))
    _jump_dist_thres = _parse_jump_dist_thres((processing_kwargs or {}).get("jump_dist_thres"))
    _seg_mask_thres = _parse_seg_mask_thres((processing_kwargs or {}).get("seg_mask_thres"))
    cowarp_kwargs = {
        "auto_segment": bool((processing_kwargs or {}).get("cowarp_auto_segment", False)),
        "num_intervals": (processing_kwargs or {}).get("cowarp_num_intervals", 10),
        "segment_length": (processing_kwargs or {}).get("cowarp_segment_length", None),
        "slack": (processing_kwargs or {}).get("cowarp_slack", 10),
        "segmentation_type": str((processing_kwargs or {}).get("cowarp_segmentation_type", "stationary_points") or "stationary_points"),
        "deformation_coeff": (processing_kwargs or {}).get("cowarp_deformation_coeff", None),
        "filter_func_code": str((processing_kwargs or {}).get("cowarp_filter_func_code", "gaussian") or "gaussian"),
        "filter_func_params": (processing_kwargs or {}).get("cowarp_filter_func_params", 3),
        "process_filtered_signals": bool((processing_kwargs or {}).get("cowarp_process_filtered_signals", False)),
        "min_interval_length": (processing_kwargs or {}).get("cowarp_min_interval_length", None),
        "verbose": bool((processing_kwargs or {}).get("cowarp_verbose", False)),
    }
    denoise_cfg = dict((processing_kwargs or {}).get("denoise", {}))
    _raw_smooth_sigma, _raw_threshold, _raw_min_width, _raw_denoise_enabled = _resolve_raw_denoise(denoise_cfg)
    _log_enabled = _log_transform_enabled(denoise_cfg)
    _cons_denoise_kwargs = _denoise_kwargs_for_stage(denoise_cfg, "consensus")
    _cons_smooth_sigma = _smooth_sigma_scalar(_cons_denoise_kwargs, 2.0)
    _cons_threshold = (_cons_denoise_kwargs.get("clean") or {}).get("threshold", None)
    _cons_min_width = ((_cons_denoise_kwargs.get("clean") or {}).get("remove_kwargs") or {}).get("min_size", None)

    dict_ref_by_mz = (
        dict_ref.set_index("mz_rank")
        if dict_ref["mz_rank"].is_unique
        else dict_ref.drop_duplicates("mz_rank").set_index("mz_rank")
    )
    try:
        dict_ref_row = dict_ref_by_mz.loc[int(mz_rank)]
    except KeyError:
        raise ValueError(f"mz_rank={mz_rank} not found in dict_ref")

    con = duckdb.connect()
    con.execute("SET enable_progress_bar = false")
    per_run_lookup: dict[str, dict[int, tuple[np.ndarray, np.ndarray]]] = {}
    for run_name in raw_file_list:
        df = load_peptide_batch_df_from_partquet(
            os.path.join(result_dir, run_name, "activation"),
            np.array([mz_rank]),
            con=con,
        )
        per_run_lookup[run_name] = _preaggregate_run_batch(df)
    con.close()

    per_run_curves: dict[str, np.ndarray] = {}
    per_run_denoised_curves: dict[str, np.ndarray] = {}
    per_run_aligned_curves: dict[str, np.ndarray] = {}
    per_run_rt_exp: dict[str, int] = {}
    per_run_intensity: dict[str, float] = {}
    per_run_shifts: dict[str, int] = {}
    per_run_rt_start: dict[str, int] = {}
    per_run_alignment_score: dict[str, float] = {}

    for run_name in raw_file_list:
        lookup = per_run_lookup.get(run_name, {})
        if mz_rank not in lookup:
            continue
        frame_idx_arr, activation_arr = lookup[mz_rank]
        try:
            rt_start_idx, rt_end_idx, rt_exp_center = get_rt_window(dict_ref_row, run_name)
        except (KeyError, ValueError):
            continue
        activation_1d, rt_exp_center, intensity_sum = _build_1d_curve_from_arrays(
            frame_idx_arr, activation_arr, rt_start_idx, rt_end_idx, rt_exp_center,
        )
        per_run_curves[run_name] = activation_1d
        per_run_rt_exp[run_name] = rt_exp_center
        per_run_intensity[run_name] = intensity_sum
        per_run_rt_start[run_name] = rt_start_idx

    if not per_run_curves:
        raise ValueError(f"No activation data found for mz_rank={mz_rank}")

    per_run_denoised_curves = {
        run_name: (
            _denoise_1d_curve_for_quant(
                curve, smooth_sigma=_raw_smooth_sigma, threshold=_raw_threshold, min_width=_raw_min_width,
            ) if _raw_denoise_enabled else curve
        )
        for run_name, curve in per_run_curves.items()
    }

    reference_run, _, _ = _reference_match_quant_files(dict_ref_row, per_run_curves)
    if reference_run is None:
        reference_run = max(per_run_intensity, key=lambda r: per_run_intensity[r])
    _override = (processing_kwargs or {}).get("reference_run")
    if _override and _override in per_run_curves:
        reference_run = _override

    _ref_search_curve_diag = (
        np.log2(1.0 + per_run_denoised_curves[reference_run])
        if _align_in_log_space
        else per_run_denoised_curves[reference_run]
    )
    _, _diag_template_bounds, _diag_template = _build_reference_template(
        _ref_search_curve_diag, per_run_rt_exp[reference_run], _diag_template_frac,
    )
    _broad_shift_rt, _broad_max_dev = _diag_broad_shift_map(
        processing_kwargs, result_dir, reference_run, per_run_curves, dict_ref_row,
    )

    for run_name in per_run_curves:
        if run_name == reference_run:
            per_run_shifts[run_name] = 0
            per_run_aligned_curves[run_name] = per_run_denoised_curves[run_name]
            per_run_alignment_score[run_name] = 1.0
            continue
        if alignment_method in ("cowarp", "xcorr"):
            aligned_curve, shift, score = align_1d_curve_to_reference(
                per_run_denoised_curves[reference_run],
                per_run_denoised_curves[run_name],
                per_run_rt_exp[reference_run],
                per_run_rt_exp[run_name],
                max_lag=xcorr_max_lag,
                alignment_method=alignment_method,
                cowarp_kwargs=cowarp_kwargs,
                gaussian_sigma=gaussian_sigma,
            )
        else:
            _search_curve = (
                np.log2(1.0 + per_run_denoised_curves[run_name])
                if _align_in_log_space
                else per_run_denoised_curves[run_name]
            )
            shift, score, _, _, _ = _find_target_shift_1d(
                _search_curve, _diag_template, _diag_template_bounds,
                len(per_run_denoised_curves[reference_run]),
                broad_rt=_broad_shift_rt.get(run_name),
                max_deviation=_broad_max_dev,
            )
            aligned_curve = shift_curve_zero_padded(
                per_run_denoised_curves[run_name], shift, target_len=len(per_run_denoised_curves[reference_run]),
            )
        per_run_shifts[run_name] = int(shift)
        per_run_aligned_curves[run_name] = aligned_curve
        per_run_alignment_score[run_name] = float(score)

    _proc_base = per_run_aligned_curves
    _proc_shifts = {r: 0 for r in _proc_base}
    _runs_with_peak = [r for r in _proc_base if len(find_peaks(_proc_base[r], width=(1, None))[0]) > 0]
    _proc_inputs = {r: _proc_base[r] for r in _runs_with_peak} if _runs_with_peak else _proc_base
    _proc_shifts = {r: _proc_shifts[r] for r in _proc_inputs}
    _proc_ref = reference_run if reference_run in _proc_inputs else next(iter(_proc_inputs))

    consensus_curve = build_consensus_1d_curve(_proc_inputs, _proc_shifts, _proc_ref)
    consensus_denoised = _denoise_1d_curve_for_quant(
        consensus_curve,
        smooth_sigma=_cons_smooth_sigma,
        threshold=_cons_threshold,
        min_width=_cons_min_width,
        log_transform=_log_enabled,
    )
    ws_peaks, ws_labels, _, ws_labels_multi, _ = detect_1d_peak_with_watershed(consensus_denoised, **_watershed_kwargs)

    _proc_x0 = per_run_rt_start[reference_run]
    x_cons = np.arange(len(consensus_curve)) + _proc_x0

    elected_apex_idx: int | None = None
    elected_label: int | None = None
    if ws_peaks.size > 0:
        _ref_exp_in_cons = per_run_rt_exp[reference_run]
        _labeled_idx = np.where(ws_labels > 0)[0]
        elected_apex_idx, elected_label, snap_jump_info = _snap_anchor_to_watershed_label_1d(
            anchor=int(np.clip(round(_ref_exp_in_cons), 0, len(ws_labels) - 1)),
            watershed_labels=ws_labels,
            watershed_peaks=ws_peaks,
            labeled_idx=_labeled_idx,
            jump_dist_thres=_jump_dist_thres,
        )
        if snap_jump_info is not None:
            print(f"[mz={mz_rank}] snap jump: {snap_jump_info}")
        if elected_label is not None:
            _elected_basin = np.where(ws_labels == elected_label)[0]
            if _seg_mask_thres[0] > 0 and _elected_basin.size < _seg_mask_thres[0]:
                print(f"[mz={mz_rank}] WARNING: elected basin size={_elected_basin.size} < seg_mask_thres[0]={_seg_mask_thres[0]}")

    basin_colors = plt.cm.Set2.colors
    run_colors = plt.cm.tab10.colors
    run_names = list(per_run_curves.keys())

    def _fill_basins(ax: "plt.Axes", y: np.ndarray) -> None:
        for li, label_id in enumerate(lbl for lbl in np.unique(ws_labels) if lbl > 0):
            mask = ws_labels == label_id
            idxs = np.where(mask)[0]
            is_elected = label_id == elected_label
            regions = np.split(idxs, np.where(np.diff(idxs) > 1)[0] + 1)
            for ri, region in enumerate(regions):
                ax.axvspan(
                    x_cons[region[0]] - 0.5,
                    x_cons[region[-1]] + 0.5,
                    alpha=0.35 if is_elected else 0.18,
                    color=basin_colors[li % len(basin_colors)],
                    label=f"basin {label_id}" + (" (elected)" if is_elected else "") if ri == 0 else "",
                )

    fig, axes = plt.subplots(2, 1, figsize=(14, 8), sharex=True)

    ax = axes[0]
    cons_max = float(consensus_curve.max()) or 1.0
    _fill_basins(ax, consensus_curve)
    for i, run_name in enumerate(run_names):
        _off = 0
        x_run = np.arange(len(_proc_base[run_name])) + _proc_x0 + _off
        ax.plot(
            x_run,
            _proc_base[run_name],
            color=run_colors[i % len(run_colors)],
            lw=0.9,
            alpha=0.45,
            label=run_name + (" [ref]" if run_name == reference_run else ""),
        )
    ax.plot(x_cons, consensus_curve, color="black", lw=2.0, label="consensus (mean)")
    for pk in ws_peaks:
        ax.axvline(x_cons[pk], color="steelblue", lw=1.2, ls="--", alpha=0.8)
        ax.plot(x_cons[pk], consensus_curve[pk], "v", color="steelblue", ms=7, zorder=5)
    if elected_apex_idx is not None:
        ax.plot(
            x_cons[elected_apex_idx], consensus_curve[elected_apex_idx],
            "*", color="red", ms=14, zorder=6, label=f"elected apex (frame {x_cons[elected_apex_idx]:.0f})",
        )
    ax.set_ylabel("Activation (raw)")
    ax.set_title(f"mz_rank={mz_rank} — Consensus curve + watershed basins")
    ax.legend(fontsize=7, loc="upper right")

    ax = axes[1]
    _fill_basins(ax, consensus_denoised)
    ax.plot(x_cons, consensus_denoised, color="darkorange", lw=1.8, label="log2(1 + activation)")
    for pk in ws_peaks:
        ax.axvline(x_cons[pk], color="steelblue", lw=1.2, ls="--", alpha=0.8)
        ax.plot(x_cons[pk], consensus_denoised[pk], "v", color="steelblue", ms=7, zorder=5,
                label="watershed peak" if pk == ws_peaks[0] else "")
    if elected_apex_idx is not None:
        ax.plot(
            x_cons[elected_apex_idx], consensus_denoised[elected_apex_idx],
            "*", color="red", ms=14, zorder=6, label="elected apex",
        )
    ax.set_xlabel("Frame index")
    ax.set_ylabel("log2(1 + activation)")
    ax.set_title(f"mz_rank={mz_rank} — Denoised curve (watershed input, log2(1+x), {ws_peaks.size} peak(s) detected)")
    ax.legend(fontsize=7, loc="upper right")

    fig.tight_layout()
    return fig, consensus_curve, ws_peaks, ws_labels


def plot_target_vs_decoy(
    mz_rank: int,
    decoy_mz_rank: int,
    run_name: str,
    dict_ref: pd.DataFrame,
    raw_file_list: list[str],
    result_dir: str,
    processing_kwargs: dict | None = None,
):
    """Side-by-side diagnostic for one (target, peptide-swap decoy) pair.

    Plots the four things that actually determine whether target-decoy
    competition is well posed, in the coordinate frames the pipeline itself
    uses:

      1. consensus curve with the elected watershed basin shaded;
      2. the target run's raw curve with the basin projected into it
         (basin_idx - per_run_shift);
      3. the decoy peptide's curve with the basin projected into it
         (basin_idx - decoy_shift), plus the decoy's own apex;
      4. the two quantified `rt_profile` arrays overlaid — the arrays that
         feed intensity_sum / rt_profile_corr / the shape descriptors.

    `decoy_mz_rank` should be read from matches_decoy.parquet's own
    `decoy_mz_rank` column so the plot shows the partner actually used, rather
    than a fresh draw.
    """
    import matplotlib.pyplot as plt

    max_lag = int((processing_kwargs or {}).get("xcorr_max_lag", 20) or 20)
    sigma = float((processing_kwargs or {}).get("rt_gaussian_sigma", 0.0) or 0.0)
    _align_in_log_space = bool(
        (processing_kwargs or {}).get("align_in_log_space", True)
    )
    method = str((processing_kwargs or {}).get("alignment_method", "template_match") or "template_match")
    _watershed_kwargs = dict((processing_kwargs or {}).get("peak_consensus_kwargs", {}))
    _jump_dist_thres = _parse_jump_dist_thres((processing_kwargs or {}).get("jump_dist_thres"))
    _seg_mask_thres = _parse_seg_mask_thres((processing_kwargs or {}).get("seg_mask_thres"))
    _diag_template_frac = float((processing_kwargs or {}).get("template_frac", 0.3))
    denoise_cfg = dict((processing_kwargs or {}).get("denoise", {}))
    _raw_smooth_sigma, _raw_threshold, _raw_min_width, _raw_denoise_enabled = _resolve_raw_denoise(denoise_cfg)
    _log_enabled = _log_transform_enabled(denoise_cfg)
    _cons_denoise_kwargs = _denoise_kwargs_for_stage(denoise_cfg, "consensus")
    _cons_smooth_sigma = _smooth_sigma_scalar(_cons_denoise_kwargs, 2.0)
    _cons_threshold = (_cons_denoise_kwargs.get("clean") or {}).get("threshold", None)
    _cons_min_width = ((_cons_denoise_kwargs.get("clean") or {}).get("remove_kwargs") or {}).get("min_size", None)

    _mz_arr = dict_ref["mz_rank"].values
    row_t = dict_ref.iloc[int(np.where(_mz_arr == int(mz_rank))[0][0])]
    row_d = dict_ref.iloc[int(np.where(_mz_arr == int(decoy_mz_rank))[0][0])]

    con = duckdb.connect()
    con.execute("SET enable_progress_bar = false")
    look: dict[str, dict[int, tuple[np.ndarray, np.ndarray]]] = {}
    for r in raw_file_list:
        df = load_peptide_batch_df_from_partquet(
            os.path.join(result_dir, r, "activation"),
            np.array([int(mz_rank), int(decoy_mz_rank)]),
            con=con,
        )
        look[r] = _preaggregate_run_batch(df)
    con.close()

    curves: dict[str, np.ndarray] = {}
    rt_exp: dict[str, int] = {}
    intensity: dict[str, float] = {}
    rt_range: dict[str, tuple[int, int]] = {}
    for r in raw_file_list:
        if int(mz_rank) not in look[r]:
            continue
        f_arr, a_arr = look[r][int(mz_rank)]
        try:
            s, e, c = get_rt_window(row_t, r)
        except (KeyError, ValueError):
            continue
        cur, c, isum = _build_1d_curve_from_arrays(f_arr, a_arr, s, e, c)
        curves[r], rt_exp[r], intensity[r], rt_range[r] = cur, c, isum, (s, e)

    if not curves:
        raise ValueError(f"No activation data for mz_rank={mz_rank}")
    if run_name not in curves:
        raise ValueError(f"run {run_name!r} has no curve for mz_rank={mz_rank}")

    denoised: dict[str, np.ndarray] = {
        r: (
            _denoise_1d_curve_for_quant(
                curve, smooth_sigma=_raw_smooth_sigma, threshold=_raw_threshold, min_width=_raw_min_width,
            ) if _raw_denoise_enabled else curve
        )
        for r, curve in curves.items()
    }

    ref, _, _ = _reference_match_quant_files(row_t, curves)
    if ref is None:
        ref = max(intensity, key=intensity.get)

    _ref_search_curve_diag = (
        np.log2(1.0 + denoised[ref]) if _align_in_log_space else denoised[ref]
    )
    _, _diag_template_bounds, _diag_template = _build_reference_template(
        _ref_search_curve_diag, rt_exp[ref], _diag_template_frac,
    )
    _broad_shift_rt, _broad_max_dev = _diag_broad_shift_map(
        processing_kwargs, result_dir, ref, curves, row_t,
    )

    shifts: dict[str, int] = {ref: 0}
    aligned: dict[str, np.ndarray] = {ref: denoised[ref]}
    for r in curves:
        if r == ref:
            continue
        if method in ("cowarp", "xcorr"):
            ac, sh, _ = align_1d_curve_to_reference(
                denoised[ref], denoised[r], rt_exp[ref], rt_exp[r],
                max_lag=max_lag, alignment_method=method, gaussian_sigma=sigma,
            )
        else:
            _search_curve = np.log2(1.0 + denoised[r]) if _align_in_log_space else denoised[r]
            sh, _, _, _, _ = _find_target_shift_1d(
                _search_curve, _diag_template, _diag_template_bounds,
                len(denoised[ref]),
                broad_rt=_broad_shift_rt.get(r),
                max_deviation=_broad_max_dev,
            )
            ac = shift_curve_zero_padded(denoised[r], sh, target_len=len(denoised[ref]))
        shifts[r], aligned[r] = int(sh), ac

    keep = [r for r in aligned if len(find_peaks(aligned[r], width=(1, None))[0]) > 0]
    inputs = {r: aligned[r] for r in (keep or list(aligned))}
    cons = build_consensus_1d_curve(
        inputs, {r: 0 for r in inputs}, ref if ref in inputs else next(iter(inputs))
    )
    cons_denoised = _denoise_1d_curve_for_quant(
        cons,
        smooth_sigma=_cons_smooth_sigma,
        threshold=_cons_threshold,
        min_width=_cons_min_width,
        log_transform=_log_enabled,
    )
    ws_peaks, ws_labels, _, _, _ = detect_1d_peak_with_watershed(cons_denoised, **_watershed_kwargs)
    if ws_peaks.size == 0:
        raise ValueError(f"no watershed peak on consensus for mz_rank={mz_rank}")
    _labeled_idx = np.where(ws_labels > 0)[0]
    apex, label, _ = _snap_anchor_to_watershed_label_1d(
        anchor=int(np.clip(round(rt_exp[ref]), 0, len(ws_labels) - 1)),
        watershed_labels=ws_labels,
        watershed_peaks=ws_peaks,
        labeled_idx=_labeled_idx,
        jump_dist_thres=_jump_dist_thres,
    )
    if label is None:
        raise ValueError(f"snap anchor failed (jump_dist_thres={_jump_dist_thres}) for mz_rank={mz_rank}")
    basin = np.where(ws_labels == label)[0]
    if _seg_mask_thres[0] > 0 and basin.size < _seg_mask_thres[0]:
        print(f"[mz={mz_rank}] WARNING: elected basin size={basin.size} < seg_mask_thres[0]={_seg_mask_thres[0]}")

    off_t = shifts[run_name]
    prof_t, valid_t = _basin_profile(curves[run_name], basin - off_t)

    d_frames, d_act = look[run_name].get(
        int(decoy_mz_rank),
        (np.empty(0, dtype=np.int32), np.empty(0, dtype=np.float32)),
    )
    d_start, d_end, d_exp = get_rt_window(row_d, run_name)
    d_own, _, _ = _build_1d_curve_from_arrays(d_frames, d_act, d_start, d_end, d_exp)
    d_curve = _sym_pad_crop_curve(d_own, len(curves[run_name]))
    d_curve_denoised = (
        _denoise_1d_curve_for_quant(d_curve, smooth_sigma=_raw_smooth_sigma, threshold=_raw_threshold, min_width=_raw_min_width)
        if _raw_denoise_enabled else d_curve
    )
    if method in ("cowarp", "xcorr"):
        _, d_shift, _ = align_1d_curve_to_reference(
            denoised[ref], d_curve_denoised, rt_exp[ref],
            int(np.clip(d_exp, 0, max(len(d_curve_denoised) - 1, 0))),
            max_lag=max_lag, alignment_method=method, gaussian_sigma=sigma,
        )
        d_free_shift = int(d_shift)
    else:
        _d_search_curve = (
            np.log2(1.0 + d_curve_denoised) if _align_in_log_space else d_curve_denoised
        )
        # Same caging as production: decoy searches ±max_deviation around the
        # target's resolved shift when broad alignment is on (IMS:5166).
        _d_center = shifts[run_name] if _broad_max_dev is not None else None
        d_shift, _, _d_match_score_1d, _, _d_pad_before = _find_shift_native_curve_1d(
            _d_search_curve, _diag_template, _diag_template_bounds,
            search_center=_d_center,
            max_deviation=_broad_max_dev if _d_center is not None else None,
        )
        if _d_center is None or _broad_max_dev == 0:
            d_free_shift, _ = _global_best_from_score_map_1d(
                _d_match_score_1d, _diag_template_bounds, pad_before=_d_pad_before,
            )
        else:
            d_free_shift = int(d_shift)
    off_d = int(d_shift)
    prof_d, valid_d = _basin_profile(d_curve, basin - off_d)

    label_shift = _choose_off_target_shift_1d(ws_labels, label, rep=0)
    prof_o = None
    if label_shift is not None:
        prof_o, _ = _basin_profile(curves[run_name], (basin + label_shift) - off_t)

    fig, ax = plt.subplots(4, 1, figsize=(13, 12))

    ax[0].plot(cons, color="black", lw=2)
    ax[0].axvspan(basin[0], basin[-1], color="tab:green", alpha=0.25)
    ax[0].axvline(apex, color="red", ls=":", lw=1.2)
    ax[0].set_ylabel("Activation")
    ax[0].set_title(
        f"Consensus  mz={mz_rank}  ref={ref}  apex={apex}  "
        f"basin=[{basin[0]}..{basin[-1]}] (n={len(basin)})"
    )

    ax[1].plot(curves[run_name], color="tab:blue", lw=1.5)
    ax[1].axvspan(basin[0] - off_t, basin[-1] - off_t, color="tab:green", alpha=0.25)
    ax[1].set_ylabel("Activation")
    ax[1].set_title(
        f"TARGET  {run_name}  shift={off_t:+d}  sum={prof_t.sum():.4g}  "
        f"valid={int(valid_t.sum())}/{len(basin)}"
    )

    ax[2].plot(d_curve, color="tab:red", lw=1.5)
    ax[2].axvspan(basin[0] - off_d, basin[-1] - off_d, color="tab:green", alpha=0.25)
    if d_curve.max() > 0:
        ax[2].axvline(int(np.argmax(d_curve)), color="tab:orange", ls="--",
                      lw=1.2, label="decoy apex")
        ax[2].legend(fontsize=7)
    ax[2].set_ylabel("Activation")
    ax[2].set_title(
        f"DECOY peptide_swap  mz={decoy_mz_rank}  shift={off_d:+d} "
        f"free_shift={d_free_shift:+d}  "
        f"sum={prof_d.sum():.4g}  valid={int(valid_d.sum())}/{len(basin)}"
    )

    ax[3].plot(prof_t, "o-", color="tab:blue", label=f"target sum={prof_t.sum():.4g}")
    ax[3].plot(prof_d, "s-", color="tab:red", label=f"swap sum={prof_d.sum():.4g}")
    if prof_o is not None:
        ax[3].plot(prof_o, "^-", color="tab:purple",
                   label=f"off-target sum={prof_o.sum():.4g}")
    ax[3].set_xlabel("Basin position")
    ax[3].set_ylabel("Activation")
    ax[3].legend(fontsize=8)
    ax[3].set_title("Quantified rt_profile arrays (the input to every feature)")

    fig.tight_layout()
    info = {
        "reference_run": ref,
        "basin": basin,
        "target_shift": off_t,
        "decoy_shift": int(d_shift),
        "decoy_free_shift": d_free_shift,
        "sum_target": float(prof_t.sum()),
        "sum_swap": float(prof_d.sum()),
        "sum_off_target": None if prof_o is None else float(prof_o.sum()),
    }
    return fig, info