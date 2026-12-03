from yacs.config import CfgNode as ConfigurationNode

__C = ConfigurationNode()

# importing default as a global singleton
swaps_optimization_cfg = __C

# general setup
__C.DESCRIPTION = "Default config from the Singleton"
__C.DEBUG = False
__C.SWA = True  # whether to perform scan-wise activation; if False, skips SWA and saves dict_ref with empty activation, useful for debugging downstream steps without running SWA
__C.DATA_PATH = (
    []
)  # path(s) to raw data directories (.d or .mzml); accepts a single string or a list of strings
__C.EXCLUDE_DATASET_NAME = (
    []
)  # list of dataset names to exclude, e.g. ["20230515_HeLa_100ng_1", "125pg_ddaPASEF_a000_2R_150ms_500SPD_S2-C7_1_19515.d"]
__C.RESULT_PATH = ""  # path to save all intermediate and final results
__C.ADD_TIMESTAMP_TO_RESULT_PATH = False  # disable when reusing the same result path
__C.EXPORT_DATA_HDF5_DIR = (
    ""  # path to export HDF5 data; empty string exports to the data directory
)
__C.SEARCH_OUTPUT_PATH = ""  # path to search engine output; for FragPipe: output directory; for MaxQuant: path to evidence.txt; for Sage: path to results.sage.tsv
__C.USE_IMS = True
__C.N_CPU = (
    -1
)  # number of CPUs for multiprocessing; <0 means use all CPUs from SLURM_CPUS_PER_TASK (or 1 if not in a SLURM job)

# prepare dictionary
__C.PREPARE_DICT = ConfigurationNode()
__C.PREPARE_DICT.SEARCH_ENGINE = "fragpipe"  # one of ["maxquant", "fragpipe", "sage"]
__C.PREPARE_DICT.RT_REF = (
    "ref"  # How to calc ref RT; supported: "pred" (AlphaPeptDeep model)
)
__C.PREPARE_DICT.IM_REF = (
    "ref"  # How to calc ref IM; supported: "ref" (from search engine output)
)
__C.PREPARE_DICT.PRED = ConfigurationNode()
__C.PREPARE_DICT.PRED.UPDATED_RT_MODEL_PATH = (
    ""  # path to a pre-trained RT model; empty string triggers retraining
)
__C.PREPARE_DICT.PRED.UPDATED_IM_MODEL_PATH = (
    ""  # path to a pre-trained IM model; empty string triggers retraining
)
__C.PREPARE_DICT.PRED.TRAIN_FRAC = 0.9
__C.PREPARE_DICT.PRED.RT_TRAIN_EPOCHS = (
    15  # For nanoflow higher epochs are needed, e.g. 30
)
__C.PREPARE_DICT.PRED.IM_TRAIN_EPOCHS = 8

__C.PREPARE_DICT.REF = ConfigurationNode()
__C.PREPARE_DICT.REF.RT_TOL = (
    -0.1
)  # RT tolerance in minutes; negative means infer from data
__C.PREPARE_DICT.REF.IM_LENGTH = (
    -1
)  # IM elution length in mobility index; negative means infer from data
__C.PREPARE_DICT.REF.DELTA_IM_95 = (
    -0.1
)  # delta IM covering 95% of data; negative means infer from data; only used when IM_REF == "pred"
__C.PREPARE_DICT.REF.SUMMARIZE_WITHOUT_MATCH = False
__C.PREPARE_DICT.REF.MIN_RT_RANGE = (
    0.0  # min RT_search_right - RT_search_left (same unit as RT_search_*); narrower windows are re-centered on RT_search_center; 0 = disabled
)
__C.PREPARE_DICT.REF.RT_ALIGN = ConfigurationNode()
__C.PREPARE_DICT.REF.RT_ALIGN.ENABLED = True  # fit per-run RT offsets from MS/MS IDs, build RT_search_* in consensus time and add per-run {run}_RT_search_* windows used by SWA + image cropping
__C.PREPARE_DICT.REF.RT_ALIGN.BIN_WIDTH = 0.25  # consensus-RT bin width (min) of the offset curve
__C.PREPARE_DICT.REF.RT_ALIGN.MIN_RUNS = 3  # anchor peptides need MS/MS IDs in >= this many runs
__C.PREPARE_DICT.REF.RT_ALIGN.SMOOTH_BINS = 3  # rolling-mean window (bins) over the offset curve
__C.PREPARE_DICT.REF.RT_ALIGN.MIN_BIN_ANCHORS = 20  # bins with fewer anchors (per run) take the nearest supported bin's offset
__C.PREPARE_DICT.REF.IM_ALIGN = ConfigurationNode()
__C.PREPARE_DICT.REF.IM_ALIGN.ENABLED = True  # IM analogue of RT_ALIGN: fit per-run 1/K0 offsets (binned on consensus 1/K0 -- mobility-calibration drift scales with 1/K0) from MS/MS IDs, build IM_search_* in consensus IM and add per-run {run}_IM_search_* windows used for each run's image crop
__C.PREPARE_DICT.REF.IM_ALIGN.BIN_WIDTH = 0.02  # consensus-1/K0 bin width of the offset curve
__C.PREPARE_DICT.REF.IM_ALIGN.MIN_RUNS = 3  # anchor peptides need MS/MS IDs in >= this many runs
__C.PREPARE_DICT.REF.IM_ALIGN.SMOOTH_BINS = 3  # rolling-mean window (bins) over the offset curve
__C.PREPARE_DICT.REF.IM_ALIGN.MIN_BIN_ANCHORS = 20  # bins with fewer anchors (per run) take the nearest supported bin's offset

__C.PREPARE_DICT.SAGE = ConfigurationNode()
__C.PREPARE_DICT.SAGE.RT_WINDOW = (
    0.0  # RT elution window (min) for SAGE; 0 = auto (1% of max RT)
)
__C.PREPARE_DICT.SAGE.IM_WINDOW = (
    0.0  # IM elution window for SAGE; 0 = auto (0.1 1/K0 units)
)
__C.PREPARE_DICT.SAGE.Q_VALUE_CUTOFF = (
    0.01  # spectrum/peptide/protein q-value cutoff applied when reading SAGE's results.sage.tsv
)

__C.PREPARE_DICT.MZ_BIN_DIGITS = 2
__C.PREPARE_DICT.ISO_MIN_AB_THRES = 0.01
__C.PREPARE_DICT.PPM_TOL = 20  # ppm tolerance for matching precursors to MS1 peaks
__C.PREPARE_DICT.BIN_WIDTH = 0.01  # m/z bin width

__C.PREPARE_DICT.OK = ConfigurationNode()
__C.PREPARE_DICT.OK.DIR = ""  # path to Oktoberfest rescoring output directory; empty string disables rescoring
__C.PREPARE_DICT.OK.OUTPUT = "psms"  # one of ["psms", "peptides"]
__C.PREPARE_DICT.OK.FDR = 0.01  # FDR threshold for Oktoberfest rescoring

__C.PREPARE_DICT.MERGE_CONFOUNDERS = ConfigurationNode()
__C.PREPARE_DICT.MERGE_CONFOUNDERS.ENABLED = False  # merge confounder groups (coSWA) into one SWA candidate row; off by default for backward compatibility
__C.PREPARE_DICT.MERGE_CONFOUNDERS.GROUP_ID_OFFSET = (
    -1
)  # id offset added to a group's min mz_rank to form confounder_group_id; -1 = auto-derive from max mz_rank
__C.PREPARE_DICT.MERGE_CONFOUNDERS.EXCLUDE_CROSS_TARGET_DECOY = (
    True  # never merge a target with a decoy into the same confounder group
)

# optimization
__C.OPTIMIZATION = ConfigurationNode()
__C.OPTIMIZATION.N_BATCH = (
    -1
)  # number of batches of MS1 scans; -1 means use the same value as N_CPU
__C.OPTIMIZATION.DELTA_MOBILITY_INDEX_THRES = 80  # threshold for delta mobility index; only effective when extract_im_peak=True (currently hardcoded to False)
__C.OPTIMIZATION.IM_PEAK_EXTRACTION_WIDTH = 4  # width for IM peak extraction; only effective when extract_im_peak=True (currently hardcoded to False)

# match features kwargs (postprocessing peak detection/matching parameters)
__C.MATCH_FEATURES_KWARGS = ConfigurationNode()
__C.MATCH_FEATURES_KWARGS.apply_seg = True
__C.MATCH_FEATURES_KWARGS.align_images = True  # set False to skip template-matching alignment; rt/im shift and template_matching_score will be 0
__C.MATCH_FEATURES_KWARGS.align_in_log_space = True  # whether the template-matching shift search itself runs on log2(1+x)-transformed images (True) or on linear images (False). Purely an alignment/registration knob -- independent of denoise.log_transform.enabled below, which controls the separate question of whether the consensus average and per-run descriptor images end up in log space. Search always finds a shift; that shift is then applied to the linear image regardless of this flag.
__C.MATCH_FEATURES_KWARGS.use_shift_crop_pad = False  # False (default): resize every image to the reference's shape via cv2.resize before template matching. True: skip resizing -- match_template runs directly on each run's native-shaped image, and the found integer shift is applied by exact slicing (pad where the image is smaller than the reference, crop where larger) instead of interpolation.
__C.MATCH_FEATURES_KWARGS.alignment_method = "template_match"  # "template_match" (default): sliding-window match_template search of a template_frac-sized crop of the reference within each run's (possibly larger) search image, as documented above. "phase_correlation": skimage.registration.phase_cross_correlation between the FULL resized reference and each run's full resized image (FFT-based, sub-pixel accurate to 1/phase_correlation_kwargs.upsample_factor, then rounded to the nearest integer pixel) -- the global, full-image search is needed to FIND the shift (phase correlation can't crop before it knows where the signal is), but the returned registration error is then recomputed on the same template_frac-sized, anchor-centred crop template_match uses (after applying the discovered shift), not the full image -- otherwise the error's Fourier-energy terms are diluted by background pixels far from the actual peptide signal. So template_frac stays meaningful under both methods, just for different purposes: it sizes the searched crop under template_match, and the error-measurement window under phase_correlation. template_matching_score holds match_template's [0, 1] correlation score (higher = better) under template_match; under phase_correlation it holds phase_cross_correlation's (windowed) registration error instead (lower = better, unbounded) -- same column, opposite sense, so anything reading it downstream (the Mokapot feature list, delta_template_matching_score) must know which alignment_method produced a given run's rows. Requires use_shift_crop_pad=False (phase correlation needs equal-shaped image pairs) and is incompatible with broad_alignment.enabled/multi_scale_template_fracs (no windowed-search or correlation-surface concept for phase correlation) -- either combination raises a config error.
__C.MATCH_FEATURES_KWARGS.phase_correlation_kwargs = ConfigurationNode()
__C.MATCH_FEATURES_KWARGS.phase_correlation_kwargs.upsample_factor = 10  # passed to skimage.registration.phase_cross_correlation; sub-pixel registration precision = 1/upsample_factor pixels. Only used when alignment_method="phase_correlation".
__C.MATCH_FEATURES_KWARGS.phase_correlation_kwargs.normalization = None  # passed to skimage.registration.phase_cross_correlation: None (raw cross-correlation, default here) or "phase" (phase-only whitening). None matches the convention already used for full-image phase correlation elsewhere (swaps.postprocessing.rt_im_image_registration) -- phase-only whitening is noise-sensitive on this sparse data. Only used when alignment_method="phase_correlation".
__C.MATCH_FEATURES_KWARGS.broad_alignment = ConfigurationNode()
__C.MATCH_FEATURES_KWARGS.broad_alignment.enabled = True  # if True, center each candidate's per-run RT/IM template-match search on a precalibrated, RT-binned majority-vote shift (swaps.postprocessing.broad_alignment) instead of searching the whole image -- fixes low-S/N peptides picking a spurious, far-away shift, while still letting the true local optimum (bounded by max_deviation) win over the table's own (imperfect, per-bin) estimate. The table auto-builds (if missing) at RESULT_PATH/<broad_alignment.table_filename>, shared across every quantification_* config variant of the same dataset that names the same file. No-ops with a warning if align_images=False. rt_shift/im_shift/template_matching_score stay real (non-NaN) values and remain in the Mokapot FDR feature list.
__C.MATCH_FEATURES_KWARGS.broad_alignment.shift_source = "zero"  # where the forced per-run shift comes from. "table": the calibrated RT-binned shift table (table_filename, auto-built if missing). "zero": force (0, 0) for every run -- valid when PREPARE_DICT.REF.RT_ALIGN and IM_ALIGN already give every run its own window, so the crops are pre-registered; no table is built or read. With max_deviation=0, rt_shift/im_shift (and their _frac_<x> variants) then equal delta_shift_rt/im and only the delta_shift_* form is used as FDR feature (rt/im_shift_abs_scaled are kept).
__C.MATCH_FEATURES_KWARGS.broad_alignment.max_deviation = 0  # radius (in RT/IM pixel units of the activation image -- one row per MS1 frame, one column per mobility bin) of the constrained search window around the calibrated shift; 0 forces the exact calibrated shift (just rescoring there), larger values allow more local refinement at some risk of drifting toward a nearby wrong peak.
__C.MATCH_FEATURES_KWARGS.broad_alignment.multi_scale_template_fracs = []  # extra template_frac values (each in (0, 0.5]) to additionally search at, alongside the main MATCH_FEATURES_KWARGS.template_frac -- adds shift_rt/shift_im/template_matching_score/delta_shift_rt/delta_shift_im/delta_template_matching_score columns suffixed "_frac_<x>" per value, for real targets AND both decoy strategies (peptide_swap decoys get a genuine re-search against each scale's own template; off_target decoys and the consensus row reuse/sentinel the same values as the main scale, mirroring how they already treat the main scale). Only takes effect when align_images=True, broad_alignment.enabled=True, and max_deviation=0 (same gating as the existing single-scale delta_* columns) -- empty list (default) = disabled, zero extra cost.
__C.MATCH_FEATURES_KWARGS.broad_alignment.table_filename = "broad_alignment_shift_table.parquet"  # shift-table file under RESULT_PATH that match_features reads; auto-calibrated (with calibration_n_peptides and template_match_rt_pad_frac) if missing. Give each calibration setting its own name so variants sharing a RESULT_PATH never overwrite each other's table.
__C.MATCH_FEATURES_KWARGS.broad_alignment.calibration_n_peptides = 500  # RT-stratified peptides sampled to calibrate the shift table; too few leaves most 0.4-min RT bins below min_samples_per_bin (=10), so they fall back to a neighbouring bin's shift
__C.MATCH_FEATURES_KWARGS.dir_name = "quantification"
__C.MATCH_FEATURES_KWARGS.batching = ConfigurationNode()
__C.MATCH_FEATURES_KWARGS.batching.batch_size_max = 500  # max peptides/confounder-group-members per worker batch
__C.MATCH_FEATURES_KWARGS.batching.oversize_multiplier = 3.0  # peptides/groups whose estimated image size exceeds this x the batch's median get carved into their own small batch, so a few oversized merge_confounders images can't compound in one worker (see match_features._build_peptide_batches); 0 or None disables the carve-out
__C.MATCH_FEATURES_KWARGS.batching.oversize_batch_size = 20  # max oversized solo peptides grouped into one carved-out batch; an oversized confounder group always gets its own batch regardless of this value
__C.MATCH_FEATURES_KWARGS.seg_mask_thres = ConfigurationNode()
__C.MATCH_FEATURES_KWARGS.seg_mask_thres.rt = 2  # min RT span of target labels
__C.MATCH_FEATURES_KWARGS.seg_mask_thres.im = 5  # min IM span of target labels
__C.MATCH_FEATURES_KWARGS.jump_dist_thres = ConfigurationNode()
__C.MATCH_FEATURES_KWARGS.jump_dist_thres.rt = 10  # max RT jump in pixels; 0 = disabled
__C.MATCH_FEATURES_KWARGS.jump_dist_thres.im = 10  # max IM jump in pixels; 0 = disabled
__C.MATCH_FEATURES_KWARGS.template_frac = 0.3  # half-width (as a fraction of each dim) of the template patch used for SIFT/consensus template matching; must be in (0, 0.5]
__C.MATCH_FEATURES_KWARGS.template_match_top_intensity_frac = 1.0  # restrict the template-matching correlation search to only the top n pixels by intensity in each search image/template, where n = this fraction * (reference image's pixel count) -- a fixed pixel budget derived once from the reference's own size and applied uniformly to the template and every run's search image, regardless of each image's own size. E.g. 0.05 on a 200x50-pixel reference keeps only the strongest 500 pixels per search image, zeroing the rest, to make the shift search robust to low-intensity background/noise pixels. Must be in (0, 1]; 1.0 (default) = no filtering, uses every pixel. Only affects the search space used to find rt_shift/im_shift/template_matching_score -- the returned aligned/consensus images stay unfiltered, same scope as align_in_log_space. Under alignment_method="phase_correlation" this ALSO gates the windowed registration-error crop (see alignment_method's comment): a reference_mask -- the top-n-by-intensity pixels within just that crop (n resolved from the crop's own pixel count, not the full image's) -- is derived from the reference and applied to both the reference and registered-candidate crops before recomputing the error, so background pixels inside the anchor-centred window don't count toward it either.
__C.MATCH_FEATURES_KWARGS.template_match_rt_pad_frac = 0.5  # zero-pad each search image along RT by this fraction of the template's RT height on both sides before match_template, so the template may hang off the image edge by up to that fraction. Without padding the reachable RT shift is only +/-(0.5 - template_frac) of the window (+/-20% at template_frac=0.3) and any larger shift -- discovered or forced by broad_alignment -- is silently clipped to the edge; 0.5 at template_frac=0.3 extends it to +/-50%. Zero matches the activation background (mostly exact zeros). Also used for broad_alignment calibration and decoy searches so all searches share one reach. 0.0 = previous behaviour.
# denoise: smooth/clean are staged ops (smooth.at / clean.at select which pipeline
# stage each runs at); log_transform is NOT staged -- see below.
#   "raw"       → applied to each run's own image before template-matching alignment
#   "consensus" → applied to the averaged consensus image before watershed segmentation
#
# log_transform.enabled controls a single, fixed point in the pipeline that applies to
# BOTH the consensus image and every individual run's own image: log2(1+x) is applied
# exactly once, AFTER averaging (for the consensus descriptor) or AFTER alignment (for
# each run's own descriptor) -- never before, and never as part of the average itself.
# This matters because mean_i(log2(1+x_i)) != log2(1 + mean_i(x_i)): averaging
# already-logged images (a geometric-mean-like quantity, by Jensen's inequality)
# systematically under-represents the true consensus intensity/shape relative to
# log-transforming the linear-space average, and would make the consensus descriptor
# incomparable to a real run's own log2(1+x) descriptor. Keeping log_transform
# unstaged guarantees the consensus is always built by averaging in linear space first.
# Watershed segmentation (on the consensus) also has log_transform applied to it,
# after smooth/clean, consistent with the "consensus" stage order (smooth -> clean ->
# log_transform); this is separate from the alignment search space, see
# align_in_log_space above.
__C.MATCH_FEATURES_KWARGS.denoise = ConfigurationNode()
__C.MATCH_FEATURES_KWARGS.denoise.smooth = ConfigurationNode()
__C.MATCH_FEATURES_KWARGS.denoise.smooth.at = "consensus"
__C.MATCH_FEATURES_KWARGS.denoise.smooth.filter = "gaussian"
__C.MATCH_FEATURES_KWARGS.denoise.smooth.gaussian_kwargs = ConfigurationNode()
__C.MATCH_FEATURES_KWARGS.denoise.smooth.gaussian_kwargs.sigma = [1, 2]
__C.MATCH_FEATURES_KWARGS.denoise.smooth.gaussian_kwargs.mode = "nearest"
__C.MATCH_FEATURES_KWARGS.denoise.smooth.uniform_kwargs = ConfigurationNode()
__C.MATCH_FEATURES_KWARGS.denoise.smooth.uniform_kwargs.size = [3, 5]
__C.MATCH_FEATURES_KWARGS.denoise.clean = ConfigurationNode()
__C.MATCH_FEATURES_KWARGS.denoise.clean.at = "consensus"
__C.MATCH_FEATURES_KWARGS.denoise.clean.threshold = 0
__C.MATCH_FEATURES_KWARGS.denoise.clean.remove_kwargs = ConfigurationNode()
__C.MATCH_FEATURES_KWARGS.denoise.clean.remove_kwargs.min_size = 3
__C.MATCH_FEATURES_KWARGS.denoise.log_transform = ConfigurationNode()
__C.MATCH_FEATURES_KWARGS.denoise.log_transform.enabled = True
__C.MATCH_FEATURES_KWARGS.floor_extraction = ConfigurationNode()
__C.MATCH_FEATURES_KWARGS.floor_extraction.enabled = False  # if True, a two-step post-FDR correction (postprocessing.extract_noise_floor): (1) estimate_dataset_noise_level samples n_candidates_sampled random mz_ranks across all runs once per dataset (shared across every FDR.METHOD variant), pools every non-zero pixel of every sampled (mz_rank, run) image (no noise/signal segmentation), fits a 2-component Gaussian mixture to the pooled values seeded at the histogram's two local maxima (see _fit_two_component_gmm's docstring -- sklearn's default single k-means-seeded EM run was verified to reliably land in a worse, overlapping local optimum on this skewed data), and takes the low-intensity component's responsibility-weighted raw-space mean (not the naive back-transform of the fitted log-space mean, which is biased for small x); (2) apply_floor_extraction then subtracts noise_mean * area from intensity_sum IN PLACE on pp_reference, pp_match_target_filtered, and pp_match_target_msms individually (each before concatenation into pp_all), so every downstream consumer of any of those three -- build_pivot/DirectLFQ, the raw ions_raw/rank-intensity/quant-by-run plots, and calc_quant_corr's own QC plot -- sees the corrected value consistently. Runs entirely after FDR control (inside _finalize_fdr_results), so it never touches decoys or percolator training/scoring. The pre-correction value is preserved as intensity_sum_without_floor_correction; floor_background_estimate (per-row, scales with that row's own area) is also added. The GMM fit is saved as RESULT_PATH/floor_extraction_gmm_fit.png(+.svg) for inspection. See dev_swaps2.0_110_background_extraction_mix_of_gaussian.ipynb for the exploration behind this method.
__C.MATCH_FEATURES_KWARGS.floor_extraction.n_candidates_sampled = 100  # number of random mz_ranks sampled from dict_ref (no organism/species filtering -- dataset-agnostic) for noise-level estimation; each contributes one image per run it has activation data in.
__C.MATCH_FEATURES_KWARGS.floor_extraction.seed = 789  # RNG seed for the candidate sample, for reproducibility across reruns of the same dataset.
__C.MATCH_FEATURES_KWARGS.peak_consensus_kwargs = ConfigurationNode()
__C.MATCH_FEATURES_KWARGS.peak_consensus_kwargs.int_threshold = 1
__C.MATCH_FEATURES_KWARGS.peak_consensus_kwargs.h_rel = 0.001
__C.MATCH_FEATURES_KWARGS.peak_consensus_kwargs.norm_percentile = 95
__C.MATCH_FEATURES_KWARGS.peak_consensus_kwargs.compactness = 0.001
__C.MATCH_FEATURES_KWARGS.peak_consensus_kwargs.normalize_before_hmaxima = False
__C.MATCH_FEATURES_KWARGS.consensus_decoy_kwargs = ConfigurationNode()
__C.MATCH_FEATURES_KWARGS.consensus_decoy_kwargs.strategies = [
    "bbox_swap",
]  # ["peptide_swap", "off_target_shift", "bbox_swap", "bbox_noise"]
__C.MATCH_FEATURES_KWARGS.consensus_decoy_kwargs.n_peptide_swap_decoys = 1
__C.MATCH_FEATURES_KWARGS.consensus_decoy_kwargs.n_off_target_shift_decoys = 1
__C.MATCH_FEATURES_KWARGS.consensus_decoy_kwargs.off_target_min_offset_frac = 0.35
__C.MATCH_FEATURES_KWARGS.consensus_decoy_kwargs.off_target_max_overlap_fraction = 0.05
# peptide_swap/bbox_swap only: prefer near-isobaric co-eluting candidates
# (confounders column in dict_ref) as decoy source; falls back to full batch if
# none are in-batch
__C.MATCH_FEATURES_KWARGS.consensus_decoy_kwargs.use_confounder_sampling = False
# bbox_swap: BEFORE alignment, splices a randomly sampled foreign peptide's
# own center-cropped patch (native shape, no whole-image resize) into this
# run's own genuine raw image at its own known anchor (Reference/Quant_Only
# runs) or its own geometric center (Match runs), then pushes the resulting
# hybrid image through the SAME search a whole-image peptide_swap decoy uses
# -- so it earns its own rt/im shift + template_matching_score instead of
# reusing the target's. See _build_bbox_swap_decoy_raw_image in
# match_features.py.
__C.MATCH_FEATURES_KWARGS.consensus_decoy_kwargs.n_bbox_swap_decoys = 1
__C.MATCH_FEATURES_KWARGS.consensus_decoy_kwargs.bbox_swap_template_frac = 0.3  # half-width (as a fraction of each dim) of the swapped bbox; independent of the alignment template_frac above
__C.MATCH_FEATURES_KWARGS.consensus_decoy_kwargs.bbox_swap_max_intensity_tries = 5  # resample a different foreign peptide up to this many times if the sampled patch is all-zero; whether the eventual intensity is real signal or background noise doesn't matter, only that it's non-empty
# bbox_noise: BEFORE alignment, replaces this run's own anchor-centred bbox
# with a per-pixel resample of the REST of that same run's own image (its own
# background, outside the bbox) -- no foreign peptide involved, unlike
# bbox_swap. Pixel-level resampling destroys spatial coherence regardless of
# where the source pixels came from, so this is the cheapest possible
# construction (zero extra I/O). Same downstream search as bbox_swap/
# peptide_swap. See _build_bbox_noise_decoy_raw_image in match_features.py.
__C.MATCH_FEATURES_KWARGS.consensus_decoy_kwargs.n_bbox_noise_decoys = 1
__C.MATCH_FEATURES_KWARGS.consensus_decoy_kwargs.bbox_noise_template_frac = 0.2  # half-width (as a fraction of each dim) of the resampled bbox; independent of the alignment template_frac and of bbox_swap_template_frac above

__C.FDR = ConfigurationNode()
__C.FDR.ENABLED = True  # if False, skip Mokapot/percolator FDR control entirely; pp_match_target_filtered is pp_match_target with only intensity filtering (FDR.INT_THRES) applied
__C.FDR.TRAIN = 0.01  # percolator's own -F default; train_fdr was never actually passed to percolator until this was wired up, so 0.01 matches what every prior run actually used
__C.FDR.TEST = 0.01
__C.FDR.INT_THRES = 100  # intensity threshold for FDR; 0 means no threshold
__C.FDR.ONLY_SCORE_MATCH = True  # if True, exclude Reference/Quant_Only run-peptide pairs from rescoring and pass them directly as "MS/MS" in the output
__C.FDR.POST_PROCESSING = ["mix-max"]  # list of "tdc" (-Y, target-decoy competition) / "mix-max" (-y); used whenever a FDR.METHOD entry has METHOD="semi-supervised" (real percolator CLI, for either TRAINING_DATA) -- each listed value reruns that entry once more with that post-processing, so e.g. ["tdc", "mix-max"] runs both for every semi-supervised entry. Ignored for METHOD="supervised" entries (single run, no multiplication).
__C.FDR.DECOY_TARGET_RATIO = 1.0  # decoys sampled per MS/MS-trusted target for training (1.0 = balanced); only used for TRAINING_DATA="MS/MS" entries
__C.FDR.DECOY_MSMS_ONLY = False  # if True, restrict training decoys to those generated at MS/MS-confirmed slots instead of the full decoy pool (see select_trusted_training_rows) -- shrinks the decoy pool to roughly 1 per trusted target, so DECOY_TARGET_RATIO > 1 will typically fall back to using all available decoys; only used for TRAINING_DATA="MS/MS" entries
__C.FDR.SEED = 0  # decoy subsampling / supervised class_weight CV fold shuffling random seed; only used for TRAINING_DATA="MS/MS" entries
__C.FDR.METHOD = [{"TRAINING_DATA": "All", "METHOD": "semi-supervised"}]
# list of {"TRAINING_DATA": "MS/MS" | "All" (case-insensitive), "METHOD": "supervised" | "semi-supervised"}.
# "supervised" is only valid with TRAINING_DATA="MS/MS" (fixed-label fit needs MS/MS-confirmed ground-truth
# labels). The rescoring engine is derived from the pair, not chosen directly:
#   - METHOD="semi-supervised" -> real percolator CLI (postprocessing.rescore.brew_with_percolator).
#     TRAINING_DATA="All": trains and scores the full candidate population directly (today's plain
#     "percolator" method). TRAINING_DATA="MS/MS": trains on the MS/MS-trusted pool (see
#     select_trusted_training_rows) and freezes those weights via percolator's own static-model mode
#     (--weights / --static --init-weights) before scoring the full population -- see
#     doi:10.1021/acs.jproteome.9b00780's "static model" strategy.
#   - METHOD="supervised" (TRAINING_DATA="MS/MS" only) -> fixed-label LinearSVC fit
#     (postprocessing.rescore.brew_trusted_target_model), no iterative label refinement, no percolator
#     CLI involved.
# Listing more than one entry reruns the rescoring + finalize tail once per entry (further multiplied by
# FDR.POST_PROCESSING for semi-supervised entries), each into its own quant_dir subdir -- there is no
# combined/ensembled output. Ignored when FDR.ENABLED is False.
