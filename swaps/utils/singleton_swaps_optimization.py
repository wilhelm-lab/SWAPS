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
__C.PREPARE_DICT.SEARCH_ENGINE = "maxquant"  # one of ["maxquant", "fragpipe", "sage"]
__C.PREPARE_DICT.RT_REF = (
    "pred"  # How to calc ref RT; supported: "pred" (AlphaPeptDeep model)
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

__C.PREPARE_DICT.SAGE = ConfigurationNode()
__C.PREPARE_DICT.SAGE.RT_WINDOW = (
    0.0  # RT elution window (min) for SAGE; 0 = auto (1% of max RT)
)
__C.PREPARE_DICT.SAGE.IM_WINDOW = (
    0.0  # IM elution window for SAGE; 0 = auto (0.1 1/K0 units)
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
__C.MATCH_FEATURES_KWARGS.broad_alignment.enabled = False  # if True, center each candidate's per-run RT/IM template-match search on a precalibrated, RT-binned majority-vote shift (swaps.postprocessing.broad_alignment) instead of searching the whole image -- fixes low-S/N peptides picking a spurious, far-away shift, while still letting the true local optimum (bounded by max_deviation) win over the table's own (imperfect, per-bin) estimate. The table auto-builds (if missing) at RESULT_PATH/broad_alignment_shift_table.parquet, shared across every quantification_* config variant of the same dataset. No-ops with a warning if align_images=False. rt_shift/im_shift/template_matching_score stay real (non-NaN) values and remain in the Mokapot FDR feature list.
__C.MATCH_FEATURES_KWARGS.broad_alignment.max_deviation = 5  # radius (in RT/IM pixel units of the activation image -- one row per MS1 frame, one column per mobility bin) of the constrained search window around the calibrated shift; 0 forces the exact calibrated shift (just rescoring there), larger values allow more local refinement at some risk of drifting toward a nearby wrong peak.
__C.MATCH_FEATURES_KWARGS.broad_alignment.multi_scale_template_fracs = []  # extra template_frac values (each in (0, 0.5]) to additionally search at, alongside the main MATCH_FEATURES_KWARGS.template_frac -- adds shift_rt/shift_im/template_matching_score/delta_shift_rt/delta_shift_im/delta_template_matching_score columns suffixed "_frac_<x>" per value, for real targets AND both decoy strategies (peptide_swap decoys get a genuine re-search against each scale's own template; off_target decoys and the consensus row reuse/sentinel the same values as the main scale, mirroring how they already treat the main scale). Only takes effect when align_images=True, broad_alignment.enabled=True, and max_deviation=0 (same gating as the existing single-scale delta_* columns) -- empty list (default) = disabled, zero extra cost.
__C.MATCH_FEATURES_KWARGS.broad_alignment.image_based = ConfigurationNode()
__C.MATCH_FEATURES_KWARGS.broad_alignment.image_based.enabled = False  # if True, sbs_runner_ims.py also calibrates RESULT_PATH/broad_alignment_shift_table_global_raw_image.parquet (swaps.postprocessing.broad_alignment_image_based) alongside the peptide-activation-image-based table -- production broad_alignment.enabled runs are peptide-activation-image based only (match_features.py never reads the image-based table), so this defaults off to skip the extra reopen-every-raw-.d-file-via-AlphaTims cost (~15GB RSS/file). Kept available for future work on the image-based alternative.
__C.MATCH_FEATURES_KWARGS.broad_alignment.image_based.window_widths = [40, 60, 120, 240]  # sliding-window widths (MS1 frames) swept per raw-file pair when fitting the image-based rt_shift(rt) curve (swaps.postprocessing.broad_alignment_image_based) -- an alternative to broad_alignment.py's calibration-peptide table, built from full-image phase correlation instead; writes its own RESULT_PATH/broad_alignment_shift_table_global_raw_image.parquet (does not touch/replace the peptide-based table). Larger widths average over more signal (smoother, less prone to peak-hopping) at the cost of RT resolution. Only used when image_based.enabled=True.
__C.MATCH_FEATURES_KWARGS.broad_alignment.image_based.strides = [5, 20]  # sliding-window strides (MS1 frames) swept alongside window_widths.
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
__C.MATCH_FEATURES_KWARGS.denoise.raw_curve_smooth_sigma = 1.0  # non-IMS (match_features_non_ims) only -- gaussian sigma applied to each run's 1D activation curve before alignment (per_run_denoised_curves), i.e. everything that feeds the reference template, the NCC shift search, template_matching_score and the consensus average; the decoy paths inherit it. The sparse-solve curves are mostly zero frames with run-specific zero patterns, so aligning on them directly yields noisy shifts and depressed scores for true matches. Only consulted when smooth.at != "raw" (a staged raw smooth takes precedence, using its sigma's first element); 0 disables and restores raw-curve alignment. IMS code never reads this key, and intensity_sum always stays on the raw curves.
__C.MATCH_FEATURES_KWARGS.denoise.log_transform = ConfigurationNode()
__C.MATCH_FEATURES_KWARGS.denoise.log_transform.enabled = True
__C.MATCH_FEATURES_KWARGS.peak_consensus_kwargs = ConfigurationNode()
__C.MATCH_FEATURES_KWARGS.peak_consensus_kwargs.int_threshold = 1
__C.MATCH_FEATURES_KWARGS.peak_consensus_kwargs.h_rel = 0.001
__C.MATCH_FEATURES_KWARGS.peak_consensus_kwargs.norm_percentile = 95
__C.MATCH_FEATURES_KWARGS.peak_consensus_kwargs.compactness = 0.001
__C.MATCH_FEATURES_KWARGS.peak_consensus_kwargs.normalize_before_hmaxima = False
__C.MATCH_FEATURES_KWARGS.consensus_decoy_kwargs = ConfigurationNode()
__C.MATCH_FEATURES_KWARGS.consensus_decoy_kwargs.strategies = [
    "peptide_swap",
]  # ["peptide_swap", "off_target_shift", "bbox_swap", "bbox_noise"]
__C.MATCH_FEATURES_KWARGS.consensus_decoy_kwargs.n_peptide_swap_decoys = 1
__C.MATCH_FEATURES_KWARGS.consensus_decoy_kwargs.n_off_target_shift_decoys = 1
__C.MATCH_FEATURES_KWARGS.consensus_decoy_kwargs.off_target_min_offset_frac = 0.35
__C.MATCH_FEATURES_KWARGS.consensus_decoy_kwargs.off_target_max_overlap_fraction = 0.05
# peptide_swap/bbox_swap only: prefer near-isobaric co-eluting candidates
# (confounders column in dict_ref) as decoy source; falls back to full batch if
# none are in-batch
__C.MATCH_FEATURES_KWARGS.consensus_decoy_kwargs.use_confounder_sampling = True
# bbox_swap: BEFORE alignment, splices a randomly sampled foreign peptide's
# own center-cropped patch (native shape, no whole-image resize) into this
# run's own genuine raw image at its own known anchor (Reference/Quant_Only
# runs) or its own geometric center (Match runs), then pushes the resulting
# hybrid image through the SAME search a whole-image peptide_swap decoy uses
# -- so it earns its own rt/im shift + template_matching_score instead of
# reusing the target's. See _build_bbox_swap_decoy_raw_image in
# match_features.py.
__C.MATCH_FEATURES_KWARGS.consensus_decoy_kwargs.n_bbox_swap_decoys = 1
__C.MATCH_FEATURES_KWARGS.consensus_decoy_kwargs.bbox_swap_template_frac = 0.2  # half-width (as a fraction of each dim) of the swapped bbox; independent of the alignment template_frac above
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
__C.MATCH_FEATURES_KWARGS.debug_limit_mz = 0  # 0 = disabled; otherwise limit to first N mz_rank values
__C.MATCH_FEATURES_KWARGS.debug_limit_runs = 0  # 0 = disabled; otherwise limit to first N runs
__C.MATCH_FEATURES_KWARGS.debug_timing = True  # log per-mz and per-batch timing information
__C.MATCH_FEATURES_KWARGS.alignment_method = "template_match"  # "template_match": sliding-window ZNCC of anchor-centred reference template against each run's curve (analog of IMS template_match). "cowarp": DTW-based warp via cowarp library (rarely used, non-IMS-specific). "xcorr": global cross-correlation shift within +/-xcorr_max_lag (estimate_rt_shift_xcorr); with broad_alignment.enabled and a broad shift available for a run, falls through to the constrained template-match search (no windowed-xcorr analog).
__C.MATCH_FEATURES_KWARGS.xcorr_max_lag = 20  # max allowed lag in frames for cross-correlation
__C.MATCH_FEATURES_KWARGS.cowarp_auto_segment = False
__C.MATCH_FEATURES_KWARGS.cowarp_num_intervals = None
__C.MATCH_FEATURES_KWARGS.cowarp_segment_length = None
__C.MATCH_FEATURES_KWARGS.cowarp_slack = None
__C.MATCH_FEATURES_KWARGS.cowarp_segmentation_type = "stationary_points"
__C.MATCH_FEATURES_KWARGS.cowarp_deformation_coeff = None
__C.MATCH_FEATURES_KWARGS.cowarp_filter_func_code = "gaussian"
__C.MATCH_FEATURES_KWARGS.cowarp_filter_func_params = 3
__C.MATCH_FEATURES_KWARGS.cowarp_process_filtered_signals = False
__C.MATCH_FEATURES_KWARGS.cowarp_min_interval_length = None
__C.MATCH_FEATURES_KWARGS.cowarp_verbose = False
__C.MATCH_FEATURES_KWARGS.quant_denoise = ConfigurationNode()
__C.MATCH_FEATURES_KWARGS.quant_denoise.smooth_sigma = 0.0   # Gaussian sigma in frames; 0 = disabled
__C.MATCH_FEATURES_KWARGS.quant_denoise.threshold = None     # absolute intensity threshold; None = disabled
__C.MATCH_FEATURES_KWARGS.quant_denoise.min_width = None     # minimum connected-region width in frames; None = disabled

__C.FDR = ConfigurationNode()
__C.FDR.ENABLED = True  # if False, skip Mokapot/percolator FDR control entirely; pp_match_target_filtered is pp_match_target with only intensity filtering (FDR.INT_THRES) applied
__C.FDR.TRAIN = 0.01  # percolator's own -F default; train_fdr was never actually passed to percolator until this was wired up, so 0.01 matches what every prior run actually used
__C.FDR.TEST = 0.01
__C.FDR.INT_THRES = 100  # intensity threshold for FDR; 0 means no threshold
__C.FDR.ONLY_SCORE_MATCH = True  # if True, exclude Reference/Quant_Only run-peptide pairs from rescoring and pass them directly as "MS/MS" in the output
__C.FDR.PERCOLATOR_POST_PROCESSING = "tdc"  # "tdc" (-Y, target-decoy competition) or "mix-max" (-y); selects percolator's post-processing method and the percolator_dir_name suffix
__C.FDR.METHOD = ["percolator"]  # list of one or more of "percolator" (trains on all target candidates via the percolator CLI) / "mokapot_trusted" (trains only on MS/MS-confirmed targets + a balanced decoy sample; see postprocessing.rescore.brew_trusted_target_model / swaps/rescore_msms_trusted_ims.py). Listing more than one just reruns the rescoring + finalize tail once per method, each writing into its own quant_dir subdir (percolator_postprocessing_<x>_trainfdr<y>/ or mokapot_trusted_<model_type>_trainfdr<y>/) -- there is no combined/ensembled output. Ignored when FDR.ENABLED is False.
__C.FDR.MOKAPOT_TRUSTED = ConfigurationNode()
__C.FDR.MOKAPOT_TRUSTED.MODEL_TYPE = "percolator"  # "percolator" (mokapot's stock semi-supervised PercolatorModel, restricted to the trusted pool) or "supervised" (fixed-label fit, no iterative label refinement). Only used when "mokapot_trusted" is in FDR.METHOD
__C.FDR.MOKAPOT_TRUSTED.DECOY_TARGET_RATIO = 1.0  # decoys sampled per MS/MS-trusted target for training (1.0 = balanced)
__C.FDR.MOKAPOT_TRUSTED.DECOY_MSMS_ONLY = False  # if True, restrict training decoys to those generated at MS/MS-confirmed slots instead of the full decoy pool (see select_trusted_training_rows) -- shrinks the decoy pool to roughly 1 per trusted target, so DECOY_TARGET_RATIO > 1 will typically fall back to using all available decoys
__C.FDR.MOKAPOT_TRUSTED.SEED = 0  # decoy subsampling / supervised class_weight CV fold shuffling random seed

__C.PIPECHO = ConfigurationNode()
__C.PIPECHO.ENABLED = False
__C.PIPECHO.SELECT_BY = "random"  # "random", or a column name in evidence
__C.PIPECHO.SELECT_DESCENDING = True  # ignored when SELECT_BY is "random"
__C.PIPECHO.N_PER_RUN = 500
__C.PIPECHO.SEED = 0
