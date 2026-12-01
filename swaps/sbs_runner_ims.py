"""Module providing a function calling the scan by scan optimization."""

# Force the non-interactive Agg backend before anything transitively imports
# matplotlib.pyplot (directlfq.lfq_manager, postprocessing.rescore,
# utils.plot, ...). This is the top-level batch entry point, often run
# detached/backgrounded on a shared node where DISPLAY may be set (e.g.
# stale SSH X11 forwarding) but no longer reachable -- without this,
# matplotlib falls back to an interactive backend that raises an
# uncatchable fatal X11 IO error (bypasses Python's exception handling
# entirely) the moment that connection drops mid-run. Must come before
# every other import here, since several of them (directlfq in particular)
# import matplotlib.pyplot themselves.
import matplotlib

matplotlib.use("Agg")

import logging
import os
import pickle
from concurrent.futures import ThreadPoolExecutor, as_completed as tpe_as_completed
from datetime import datetime
from typing import Optional
import time
import argparse
import yaml
import pandas as pd
import duckdb
import directlfq.lfq_manager as lfq_manager

from utils.tools import get_dot_d_paths, report_snap_log_collection
from utils.ims_utils import (
    load_dotd_data,
    export_im_and_ms1scans,
)
from utils.config import get_cfg_defaults, merge_cfg_from_file
from utils.singleton_swaps_optimization import swaps_optimization_cfg
from optimization.inference import (
    process_frames_parallel,
    generate_id_partitions,
)
from prepare_dict.prepare_dict import (
    construct_dict_from_search_pivoted,
    dict_add_index_to_raw_file,
    dict_add_im_index,
    dict_add_rt_index,
    filter_maxquant_by_ok,
)
from prepare_dict.rt_alignment import per_run_rt_col, with_run_rt_window
from prepare_dict.search_engine_output_parser import sage_parser, fragpipe_psm_parser
from postprocessing.rescore import (
    brew_with_percolator,
    brew_trusted_target_model,
    select_trusted_training_rows,
    normalize_shift_by_runs,
    combine_matches_target_decoy,
    split_pp_by_match_status,
    _PERCOLATOR_POST_PROCESSING_FLAGS,
)
from postprocessing.match_features import (
    match_features_batches_parallel,
)
from postprocessing.broad_alignment import calibrate_broad_alignment, shift_table_path
from utils.plot import (
    calc_quant_corr,
    plot_match_type_from_combined,
    plot_quantification_by_run,
)
from postprocessing.helper import build_pivot, build_mz_sorted_activation
from postprocessing.direct_lfq import (
    reformat_swaps_combined_for_directlfq,
    undistinguishable_excl_output_name,
)
from postprocessing.extract_noise_floor import (
    estimate_dataset_noise_level,
    apply_floor_extraction,
)

# Clear existing logging handlers
for handler in logging.root.handlers[:]:
    logging.root.removeHandler(handler)
logging.basicConfig(
    format="%(asctime)s - %(name)s - %(levelname)s - %(message)s",
    level=logging.INFO,
)


def _quant_dir(cfg) -> str:
    """RESULT_PATH/MATCH_FEATURES_KWARGS.dir_name, with a "_no_fdr" suffix
    when FDR control is disabled so the two output types never collide and
    it's obvious from the directory name alone which mode produced it."""
    dir_name = cfg.MATCH_FEATURES_KWARGS.dir_name
    if not cfg.FDR.ENABLED:
        dir_name += "_no_fdr"
    return os.path.join(cfg.RESULT_PATH, dir_name)


def _resolve_fdr_variant(variant: dict) -> tuple[str, str, str, str]:
    """Validate one cfg.FDR.METHOD entry.

    Returns (training_data, method, training_data_token, method_token), where
    training_data/method are normalized ("ms/ms"|"all", "supervised"|"semi-supervised")
    and the *_token values are filesystem-safe fragments for base_dir_name.
    """
    training_data = str(variant["TRAINING_DATA"]).strip().lower()
    method = str(variant["METHOD"]).strip()
    if training_data not in ("ms/ms", "all"):
        raise ValueError(
            f"cfg.FDR.METHOD: unknown TRAINING_DATA {variant['TRAINING_DATA']!r} -- "
            "expected 'MS/MS' or 'All'"
        )
    if method not in ("supervised", "semi-supervised"):
        raise ValueError(
            f"cfg.FDR.METHOD: unknown METHOD {method!r} -- expected 'supervised' or "
            "'semi-supervised'"
        )
    if method == "supervised" and training_data != "ms/ms":
        raise ValueError(
            "cfg.FDR.METHOD: 'supervised' is only valid with TRAINING_DATA='MS/MS' "
            "(fixed-label fit needs MS/MS-confirmed ground-truth labels)"
        )
    training_data_token = "msms" if training_data == "ms/ms" else "all"
    method_token = method.replace("-", "")
    return training_data, method, training_data_token, method_token


def _raw_file_list_from_cfg(cfg) -> list:
    """Derive raw_file_list from the configured .d datasets (not by listing
    RESULT_PATH) -- RESULT_PATH also holds non-raw-file cache/output dirs
    (e.g. broad_alignment_image_based_pairs, broad_alignment_rt_im_cache,
    broad_alignment_vis, peak_detection_2d) that a naive directory listing
    would wrongly treat as raw files, breaking downstream lookups like
    dict_ref's per-raw-file MS1_frame_idx_left_ref_<raw_file> columns."""
    return [
        os.path.basename(dot_d_path).split(".")[0]
        for data_path in cfg.DATA_PATH
        for dot_d_path in get_dot_d_paths(data_path, cfg.EXCLUDE_DATASET_NAME)
    ]


def _to_parquet_safe(df: pd.DataFrame, path: str, **kwargs):
    """df.to_parquet, coercing undistinguishable_group_id to a single dtype.

    The column mixes the int default -1 (no coSWA collision) with str tags
    like "10000030_0" (collision group); pyarrow's Table.from_pandas can't
    infer one Arrow type for that object column and raises ArrowInvalid.
    """
    if "undistinguishable_group_id" in df.columns:
        df = df.copy()
        df["undistinguishable_group_id"] = df["undistinguishable_group_id"].astype(str)
    df.to_parquet(path, **kwargs)


def _save_effective_cfg(cfg, processing_kwargs: dict, result_path: str):
    """Write the fully-resolved config (YACS + processing_kwargs) to result_path."""
    import yaml as _yaml

    cfg.defrost()
    out = _yaml.safe_load(cfg.dump())  # convert YACS to plain dict
    cfg.freeze()
    out["MATCH_FEATURES_KWARGS"] = processing_kwargs
    save_path = os.path.join(result_path, "effective_config.yaml")
    with open(save_path, "w") as f:
        _yaml.dump(out, f, default_flow_style=False, sort_keys=False)
    logging.info("Saved effective config to %s", save_path)


def opt_scan_by_scan(config_path: str):
    """Scan by scan optimization for joint identification and quantification."""

    # --------------Load config-----------------#
    cfg = get_cfg_defaults(swaps_optimization_cfg)  # type: ignore
    name_timestamp = datetime.now().strftime("%Y%m%d_%H%M%S_%f")
    if config_path is not None:
        merge_cfg_from_file(cfg, config_path)
        logging.info("merge with cfg file %s", config_path)
    processing_kwargs = yaml.safe_load(cfg.MATCH_FEATURES_KWARGS.dump())

    if cfg.ADD_TIMESTAMP_TO_RESULT_PATH:
        cfg.RESULT_PATH = cfg.RESULT_PATH + "_" + name_timestamp
        cfg.ADD_TIMESTAMP_TO_RESULT_PATH = False  # in case of reuse of config file
    os.makedirs(cfg.RESULT_PATH, exist_ok=True)
    if cfg.N_CPU < 0:
        cfg.N_CPU = int(
            os.getenv("SLURM_CPUS_PER_TASK", 1)
        )  # TODO: only work in slurm jobs
        logging.info("Number of CPUs: %s", cfg.N_CPU)
    if cfg.OPTIMIZATION.N_BATCH < 0:
        cfg.OPTIMIZATION.N_BATCH = cfg.N_CPU  # set batches as the same as N_CPU

    _save_effective_cfg(cfg, processing_kwargs, cfg.RESULT_PATH)

    # -------------Prepare general dictionary---------#
    try:
        dict_ref = pd.read_pickle(os.path.join(cfg.RESULT_PATH, "dict_ref.pkl"))
        logging.info("Loaded prepared dictionary with %s entries", len(dict_ref))
    except FileNotFoundError:
        logging.info("==================Prepare Dictionary==================")

        match cfg.PREPARE_DICT.SEARCH_ENGINE.lower():
            case "maxquant":
                evidence = pd.read_csv(
                    cfg.SEARCH_OUTPUT_PATH, sep="\t", low_memory=False
                )
            case "sage":
                # Sage's results.sage.tsv carries every candidate PSM, not just
                # the ones passing FDR control (e.g. ~265k rows for one 125pg
                # run, ~60% of which get dropped by sage_parser's own q-value
                # filter). Push the same peptide/spectrum/protein q-value
                # cutoff down into the CSV scan itself so pandas never
                # materializes the unfiltered table.
                sage_q_cutoff = float(cfg.PREPARE_DICT.SAGE.Q_VALUE_CUTOFF)
                con = duckdb.connect()
                con.execute("SET enable_progress_bar = false")
                evidence = con.execute(
                    f"SELECT * FROM read_csv('{cfg.SEARCH_OUTPUT_PATH}', delim='\t', header=true) "
                    f"WHERE peptide_q <= {sage_q_cutoff} "
                    f"AND spectrum_q <= {sage_q_cutoff} "
                    f"AND protein_q <= {sage_q_cutoff}"
                ).df()
                con.close()
                logging.info(
                    "Loaded %s Sage PSMs passing q<=%s (spectrum/peptide/protein) from %s",
                    len(evidence),
                    sage_q_cutoff,
                    cfg.SEARCH_OUTPUT_PATH,
                )
                evidence = sage_parser(
                    evidence,
                    rt_window=cfg.PREPARE_DICT.SAGE.RT_WINDOW,
                    im_window=cfg.PREPARE_DICT.SAGE.IM_WINDOW,
                    q_value_cutoff=sage_q_cutoff,
                )
            case "fragpipe":
                evidence = pd.DataFrame()
                for exp_dir in os.listdir(cfg.SEARCH_OUTPUT_PATH):
                    exp_dir_path = os.path.join(cfg.SEARCH_OUTPUT_PATH, exp_dir)
                    psm_path = os.path.join(exp_dir_path, "psm.tsv")
                    if (
                        os.path.isdir(exp_dir_path)
                        and exp_dir != "MSBooster"
                    ):
                        if not os.path.exists(psm_path):
                            # e.g. a stray non-experiment subdir (empty "original/"
                            # backup dir seen in some fragpipe outputs) -- skip it
                            # rather than crash, same treatment as "MSBooster".
                            logging.warning(
                                "Skipping %s: no psm.tsv found", exp_dir_path
                            )
                            continue
                        tmp = pd.read_csv(psm_path, sep="\t")
                        evidence = pd.concat([evidence, tmp], ignore_index=True)
                        logging.info(
                            "Loaded evidence with %s rows from %s", len(tmp), exp_dir
                        )

                evidence = fragpipe_psm_parser(evidence)
        if len(cfg.PREPARE_DICT.OK.DIR) > 0:
            evidence = filter_maxquant_by_ok(
                evidence_100fdr=evidence,  # type: ignore
                ok_dir=cfg.PREPARE_DICT.OK.DIR,
                ok_output_type=cfg.PREPARE_DICT.OK.OUTPUT,
                rescore_fdr=cfg.PREPARE_DICT.OK.FDR,
            )
            logging.info(
                "Evidence filtered by Oktoberfest rescoring: %d rows retained",
                len(evidence),
            )
        if cfg.EXCLUDE_DATASET_NAME:
            excluded_raw = {name.split(".")[0] for name in cfg.EXCLUDE_DATASET_NAME}
            before = len(evidence)  # type: ignore
            evidence = evidence.loc[~evidence["Raw file"].isin(excluded_raw)]  # type: ignore
            logging.info(
                "Excluded %d evidence rows from %s",
                before - len(evidence),
                excluded_raw,
            )
        # The search engine may have been run against more raw files than are
        # actually present under DATA_PATH now (e.g. a stray fragpipe
        # experiment subdir with no matching .d folder) -- any such raw file
        # would end up referenced in dict_ref's Reference/Match/Quant_Only
        # columns with no activation data ever built for it, crashing Stage 3
        # (match_features.py's _select_mz: KeyError on that raw file). Drop
        # its evidence rows here instead, same treatment as EXCLUDE_DATASET_NAME.
        _available_raw_files = {
            os.path.basename(dot_d_path).split(".")[0]
            for data_path in cfg.DATA_PATH
            for dot_d_path in get_dot_d_paths(data_path, cfg.EXCLUDE_DATASET_NAME)
        }
        _missing_raw_files = set(evidence["Raw file"].unique()) - _available_raw_files  # type: ignore
        if _missing_raw_files:
            before = len(evidence)  # type: ignore
            evidence = evidence.loc[evidence["Raw file"].isin(_available_raw_files)]  # type: ignore
            logging.warning(
                "Excluded %d evidence rows for raw file(s) %s: present in the "
                "search results but no corresponding .d folder found under DATA_PATH",
                before - len(evidence),
                sorted(_missing_raw_files),
            )
        dict_ref = construct_dict_from_search_pivoted(
            cfg_prepare_dict=cfg.PREPARE_DICT,
            evidence=evidence,  # type: ignore
            n_blocks_by_pept=1,
            rt_offsets_path=os.path.join(cfg.RESULT_PATH, "rt_run_offsets.parquet"),
        )
        dict_ref.to_pickle(os.path.join(cfg.RESULT_PATH, "dict_ref.pkl"))

    # -------------Scan-Wise Activation for each .d dataset------------#
    # added_im_and_rt_index = False
    if cfg.SWA:
        logging.info(
            "Processing Scan-Wise Activation for each .d dataset in %s excluding %s",
            cfg.DATA_PATH,
            cfg.EXCLUDE_DATASET_NAME,
        )
        dot_d_paths = []
        for data_path in cfg.DATA_PATH:
            dot_d_paths.extend(get_dot_d_paths(data_path, cfg.EXCLUDE_DATASET_NAME))
        for dot_d_path in dot_d_paths:
            dot_d_dir = os.path.basename(dot_d_path)
            logging.info(
                "============Scan-Wise Activation for dataset: %s============",
                dot_d_dir,
            )
            logging.info(
                "--------------------------Load Data--------------------------"
            )
            # Get the lowest level directory name with .d extension
            dir_wo_extension = dot_d_dir.split(".")[0]
            act_dir = os.path.join(cfg.RESULT_PATH, dir_wo_extension, "activation")
            os.makedirs(act_dir, exist_ok=True)

            # Load data
            if cfg.USE_IMS:
                data, hdf_file_name = load_dotd_data(
                    dot_d_path,
                    swaps_result_dir=cfg.EXPORT_DATA_HDF5_DIR,
                )
                ms1scans, mobility_values_df = export_im_and_ms1scans(
                    data=data,  # type: ignore
                    swaps_result_dir=os.path.join(cfg.RESULT_PATH, dir_wo_extension),
                )
                dict_ref = dict_add_index_to_raw_file(
                    dict_ref,
                    mobility_values_df,
                    ms1scans,
                    dir_wo_extension,
                )
                # if not added_im_and_rt_index:
                dict_ref = dict_add_im_index(
                    dict_ref,
                    mobility_values_df,
                    "IM_search_left",
                    "IM_search_center",
                    "IM_search_right",
                    idx_suffix=f"_ref_{dir_wo_extension}",
                )
                # per-run window when PREPARE_DICT.REF.RT_ALIGN added one,
                # else the shared RT_search_* window
                dict_ref = dict_add_rt_index(
                    dict_ref,
                    ms1scans,
                    mq_rt_left_col=per_run_rt_col(dict_ref, dir_wo_extension, "RT_search_left"),
                    mq_rt_center_col=per_run_rt_col(dict_ref, dir_wo_extension, "RT_search_center"),
                    mq_rt_right_col=per_run_rt_col(dict_ref, dir_wo_extension, "RT_search_right"),
                    idx_suffix=f"_ref_{dir_wo_extension}",
                )
                # coSWA: group-window frame/IM indices for confounder-group
                # members, so match_features crops the representative image to
                # the merged (union) window the SWA solve actually spans, not
                # the representative's own narrower individual window. Guard on
                # GroupIM_search_left (this block's first-consumed column) so a
                # stale dict_ref.pkl predating these columns is skipped rather
                # than crashing -- regenerate dict_ref.pkl to pick up the fix.
                if "GroupIM_search_left" in dict_ref.columns:
                    dict_ref = dict_add_im_index(
                        dict_ref,
                        mobility_values_df,
                        "GroupIM_search_left",
                        "GroupIM_search_center",
                        "GroupIM_search_right",
                        idx_suffix=f"_group_ref_{dir_wo_extension}",
                    )
                    dict_ref = dict_add_rt_index(
                        dict_ref,
                        ms1scans,
                        mq_rt_left_col=per_run_rt_col(dict_ref, dir_wo_extension, "GroupRT_search_left"),
                        mq_rt_center_col=None,
                        mq_rt_right_col=per_run_rt_col(dict_ref, dir_wo_extension, "GroupRT_search_right"),
                        idx_suffix=f"_group_ref_{dir_wo_extension}",
                    )
                # added_im_and_rt_index = True

                # Save the updated dict_ref with added activation info to the result directory for downstream processing
                dict_ref.to_pickle(
                    os.path.join(cfg.RESULT_PATH, "dict_ref_with_activation.pkl")
                )
            else:
                raise NotImplementedError(
                    "Currently only support IMS data. Please set USE_IMS to True."
                )
                # mzml_data = load_mzml(cfg.DATA_PATH, unify_format=True)
                # ms1scans = mzml_data
                # mobility_values_df = None

            # Optimization
            start_time = time.time()
            logging.info("-----------------Scan by Scan Optimization-----------------")

            n_batch = cfg.OPTIMIZATION.N_BATCH
            max_mz_rank = dict_ref.mz_rank.max()
            logging.info("Number of batches: %s", n_batch)
            batch_scan_indices = generate_id_partitions(
                n_batch=n_batch,
                id_array=ms1scans.index.values,
                how="round_robin",
            )  # for small scale testing: ms1scans["Id"].iloc[0:500]
            logging.debug("indices in first batch: %s", batch_scan_indices[0])
            # process scans
            process_frames_parallel(
                data=data,
                n_jobs=cfg.N_CPU,
                ms1scans=ms1scans,
                parquet_file_stem=os.path.join(act_dir, "swa"),
                batch_scan_indices=batch_scan_indices,
                maxquant_result_ref_with_im_index_sortmz=with_run_rt_window(
                    dict_ref, dir_wo_extension
                ),
                mobility_values=mobility_values_df,
                # cutoff=cutoff,
                delta_mobility_thres=cfg.OPTIMIZATION.DELTA_MOBILITY_INDEX_THRES,
                ppm_tol=cfg.PREPARE_DICT.PPM_TOL,
                bin_width=cfg.PREPARE_DICT.BIN_WIDTH,
                process_in_blocks=True,
                width=cfg.OPTIMIZATION.IM_PEAK_EXTRACTION_WIDTH,
                # save_dir=os.path.join(act_dir, "target"),
                extract_im_peak=False,
                use_ims=cfg.USE_IMS,
                return_res_coo_dict=False,
                max_mz_rank=max_mz_rank,
                merge_confounders=cfg.PREPARE_DICT.MERGE_CONFOUNDERS.ENABLED,
            )
    else:
        logging.info(
            "Scan-Wise Activation is skipped as SWA is set to False in config. Please make sure *.parquet files exists in RESULT_PATH/<raw_file>/activation/ for downstream processing."
        )
        assert os.path.exists(
            os.path.join(cfg.RESULT_PATH, "dict_ref_with_activation.pkl")
        ), "dict_ref_with_activation.pkl not found, please run with SWA enabled or make sure the file exists for downstream processing."
        dict_ref = pd.read_pickle(
            os.path.join(cfg.RESULT_PATH, "dict_ref_with_activation.pkl")
        )

    # Once finished, write the updated dict_ref with added activation info to the result directory for downstream processing

    # -----------------Quantification and Feature-Feature Match--------------#
    logging.info(
        "==================Quantification and Feature-Feature Match=================="
    )
    raw_file_list = _raw_file_list_from_cfg(cfg)

    # One-time preprocessing: merge frame-partitioned parquets into a single
    # mz_rank-sorted parquet per directory so workers can skip row groups.
    # build_mz_sorted_activation is idempotent — skips if the file exists.
    logging.info("Building mz-sorted activation parquets (skips if already done)...")
    act_dirs = [
        os.path.join(cfg.RESULT_PATH, raw_file, "activation")
        for raw_file in raw_file_list
    ]

    with ThreadPoolExecutor(
        max_workers=min(
            5, min(len(act_dirs), cfg.N_CPU)
        )  # TODO: dirty fix to avoid OOM
    ) as tpe:
        futures = {tpe.submit(build_mz_sorted_activation, d): d for d in act_dirs}
        for fut in tpe_as_completed(futures):
            d = futures[fut]
            exc = fut.exception()
            if exc:
                logging.error("build_mz_sorted_activation failed for %s: %s", d, exc)
            else:
                logging.info("Done: %s", d)

    if cfg.MATCH_FEATURES_KWARGS.broad_alignment.enabled:
        broad_alignment_table_path = shift_table_path(cfg.RESULT_PATH, processing_kwargs)
        if os.path.exists(broad_alignment_table_path):
            logging.info(
                "broad_alignment shift table already exists, skipping calibration: %s",
                broad_alignment_table_path,
            )
        else:
            logging.info("Calibrating broad_alignment shift table...")
            calibrate_broad_alignment(
                result_dir=cfg.RESULT_PATH,
                raw_file_list=raw_file_list,
                dict_ref_path=os.path.join(
                    cfg.RESULT_PATH, "dict_ref_with_activation.pkl"
                ),
                output_path=broad_alignment_table_path,
                n_peptides=int(cfg.MATCH_FEATURES_KWARGS.broad_alignment.calibration_n_peptides),
                rt_pad_frac=float(cfg.MATCH_FEATURES_KWARGS.template_match_rt_pad_frac),
            )

    (
        matches_target,
        matches_decoy,
        pp_reference,
        pp_match_target,
        pp_match_decoy,
        df_no_quant,
        df_no_match,
        snap_log_collection,
    ) = match_features_batches_parallel(
        dict_ref=dict_ref,
        raw_file_list=raw_file_list,
        result_dir=cfg.RESULT_PATH,
        peptide_indicies=dict_ref["mz_rank"].values,  # type: ignore
        batch_size_max=cfg.MATCH_FEATURES_KWARGS.batching.batch_size_max,
        max_workers=cfg.N_CPU,
        processing_kwargs=processing_kwargs,
        # Decoys only exist to feed Mokapot/percolator FDR control below —
        # skip generating them entirely when FDR is disabled.
        match_decoy=cfg.FDR.ENABLED,
        merge_confounders_enabled=cfg.PREPARE_DICT.MERGE_CONFOUNDERS.ENABLED,
        oversize_multiplier=cfg.MATCH_FEATURES_KWARGS.batching.oversize_multiplier,
        oversize_batch_size=cfg.MATCH_FEATURES_KWARGS.batching.oversize_batch_size,
    )
    quant_dir = _quant_dir(cfg)
    os.makedirs(quant_dir, exist_ok=True)
    dfs_to_save = {
        "no_quant_log.parquet": df_no_quant,
        "no_match_log.parquet": df_no_match,
        "matches_target.parquet": matches_target,
        "matches_decoy.parquet": matches_decoy,
        "pp_reference.parquet": pp_reference,
        "pp_match_target.parquet": pp_match_target,
        "pp_match_decoy.parquet": pp_match_decoy,
    }

    with ThreadPoolExecutor(max_workers=4) as ex:
        futs = [
            ex.submit(_to_parquet_safe, df, os.path.join(quant_dir, fn), index=False)
            for fn, df in dfs_to_save.items()
        ]
        for f in futs:
            f.result()
    with open(os.path.join(quant_dir, "snap_log_collection.pkl"), "wb") as f:
        pickle.dump(snap_log_collection, f, protocol=pickle.HIGHEST_PROTOCOL)
    df_jump = report_snap_log_collection(snap_log_collection, quant_dir)
    if df_jump is not None:
        df_jump.to_csv(os.path.join(quant_dir, "jump_anchor_log.csv"), index=True)
    _save_effective_cfg(cfg, processing_kwargs, quant_dir)

    run_fdr_control_onwards(
        cfg,
        processing_kwargs,
        dict_ref,
        quant_dir,
        matches_target,
        matches_decoy,
        pp_reference,
        pp_match_target,
        pp_match_decoy,
    )


def _filter_and_split_pp_by_msms(
    cfg,
    dict_ref: pd.DataFrame,
    matches_target: pd.DataFrame,
    matches_decoy: pd.DataFrame,
    pp_match_target: pd.DataFrame,
    pp_match_decoy: pd.DataFrame,
):
    """Intensity-filter pp_match_target/decoy (+ matching matches_target/decoy),
    then split pp_match_target into Not_Match vs MS/MS-status subsets.

    Runs regardless of cfg.FDR.ENABLED — MS/MS-status rows must not bypass
    intensity filtering just because they later skip the FDR/q-value filter.
    Returns (matches_target, matches_decoy, pp_match_target, pp_match_decoy,
    pp_match_target_notmsms, pp_match_target_msms); pp_match_target_msms is
    None unless cfg.FDR.ONLY_SCORE_MATCH.
    """
    if cfg.FDR.INT_THRES > 0:
        pp_match_target = pp_match_target.loc[
            pp_match_target["intensity_sum"] >= cfg.FDR.INT_THRES
        ].copy()
        pp_match_decoy = pp_match_decoy.loc[
            pp_match_decoy["intensity_sum"] >= cfg.FDR.INT_THRES
        ].copy()
        logging.info(
            "After intensity filtering (>= %s): %d target, %d decoy pp rows kept",
            cfg.FDR.INT_THRES,
            len(pp_match_target),
            len(pp_match_decoy),
        )
        if cfg.FDR.ENABLED:
            valid_target = pd.MultiIndex.from_frame(
                pp_match_target[["feature_instance_id", "Run_name"]].drop_duplicates()
            )
            valid_decoy = pd.MultiIndex.from_frame(
                pp_match_decoy[["feature_instance_id", "Run_name"]].drop_duplicates()
            )
            matches_target = matches_target[
                pd.MultiIndex.from_arrays(
                    [
                        matches_target["feature_instance_id"],
                        matches_target["matched_run"],
                    ]
                ).isin(valid_target)
            ]
            matches_decoy = matches_decoy[
                pd.MultiIndex.from_arrays(
                    [matches_decoy["feature_instance_id"], matches_decoy["matched_run"]]
                ).isin(valid_decoy)
            ]
            logging.info(
                "After intensity filtering (>= %s): %d target, %d decoy matches",
                cfg.FDR.INT_THRES,
                len(matches_target),
                len(matches_decoy),
            )

    # Percolator/mokapot are always trained/scored on everything (Match +
    # MS/MS-status rows alike). ONLY_SCORE_MATCH only changes what happens to
    # the scored output below: MS/MS-status rows are kept regardless of
    # q-value (already intensity-filtered above), Match rows still need
    # q-value < 0.01.
    pp_match_target_msms = None
    if cfg.FDR.ONLY_SCORE_MATCH:
        pp_match_target_notmsms, pp_match_target_msms, _ = split_pp_by_match_status(
            dict_ref, pp_match_target, pp_match_decoy
        )
    else:
        pp_match_target_notmsms = pp_match_target

    return (
        matches_target,
        matches_decoy,
        pp_match_target,
        pp_match_decoy,
        pp_match_target_notmsms,
        pp_match_target_msms,
    )


def _build_fdr_feature_cols(
    dict_ref: pd.DataFrame,
    processing_kwargs: dict,
    matches_target: pd.DataFrame,
    matches_decoy: pd.DataFrame,
):
    """Normalize rt/im shift, build tdc_df, and select the FDR feature columns
    available in it (config-driven: alignment/broad_alignment features are
    only wired in when the config guarantees every row has a genuine value).
    Returns (tdc_df, feature_cols).
    """
    matches_target_normalized, matches_decoy_normalized = normalize_shift_by_runs(
        matches_target, matches_decoy
    )
    tdc_df = combine_matches_target_decoy(
        matches_target_normalized, matches_decoy_normalized, dict_ref
    )
    tdc_df = tdc_df.merge(
        dict_ref[["mz_rank", "count_confounders"]], on="mz_rank", how="left"
    )
    _align_images = bool(processing_kwargs.get("align_images", True))
    _alignment_feature_cols = [
        "im_shift_abs_scaled",
        "rt_shift_abs_scaled",
        "rt_shift",
        "im_shift",
        "template_matching_score",
    ]
    _base_feature_cols = [
        # "im_shift_scaled",
        # "rt_shift_scaled",
        "sift_similarities",
        "zernike_similarities",
        "sift_distance",
        "zernike_distance",
        "count_confounders",
        "rt_profile_corr",
        "im_profile_corr",
    ]
    # rt_shift/im_shift/template_matching_score are meaningless when
    # align_images=False (alignment is skipped, so shift is always (0,0)
    # and the score a fixed 0.0 sentinel), but stay genuine per-candidate
    # values under broad_alignment (search is centered on, not fixed to,
    # the calibrated shift -- see align_images_to_reference's
    # broad_alignment_max_deviation), so they remain useful FDR features.
    _feature_cols = (
        _base_feature_cols
        if not _align_images
        else _alignment_feature_cols + _base_feature_cols
    )
    # delta_shift_rt/im and delta_template_matching_score compare a
    # max_deviation=0 forced rescore against the unconstrained global
    # optimum over the same match_template surface (see
    # _global_best_from_score_map) -- 0.0 sentinel everywhere else, which
    # would look like "free search agrees exactly" rather than "not
    # applicable" for every row if max_deviation != 0, so only wire these
    # in when the config guarantees every row actually has a genuine
    # value.
    _broad_alignment_cfg = processing_kwargs.get("broad_alignment", {})
    _broad_alignment_forced_rescore = (
        _align_images
        and bool(_broad_alignment_cfg.get("enabled", False))
        and int(_broad_alignment_cfg.get("max_deviation", 5)) == 0
    )
    if _broad_alignment_forced_rescore:
        _feature_cols = _feature_cols + [
            "delta_shift_rt",
            "delta_shift_im",
            "delta_template_matching_score",
        ]
    # Extra template_frac scales (see MATCH_FEATURES_KWARGS.broad_alignment.
    # multi_scale_template_fracs) -- same shape as the main-scale block
    # above (rt_shift/im_shift/template_matching_score + delta_*), suffixed
    # "_frac_<x>" per scale; only wired in under the same forced-rescore
    # gating, since match_features.py only ever populates them there too.
    if _broad_alignment_forced_rescore:
        for _frac in _broad_alignment_cfg.get("multi_scale_template_fracs", []):
            _tag = f"frac_{float(_frac)}"
            _feature_cols = _feature_cols + [
                f"template_matching_score_{_tag}",
                f"rt_shift_{_tag}",
                f"im_shift_{_tag}",
                f"delta_shift_rt_{_tag}",
                f"delta_shift_im_{_tag}",
                f"delta_template_matching_score_{_tag}",
            ]
    _missing_feature_cols = [c for c in _feature_cols if c not in tdc_df.columns]
    if _missing_feature_cols:
        logging.warning(
            "Feature column(s) %s not present in tdc_df (matches_target/decoy "
            "predate this feature being added) -- dropping from feature_cols "
            "for this run instead of failing.",
            _missing_feature_cols,
        )
        _feature_cols = [c for c in _feature_cols if c not in _missing_feature_cols]
    return tdc_df, _feature_cols


def _finalize_fdr_results(
    cfg,
    quant_dir: str,
    dir_name: str,
    pp_match_target_filtered: pd.DataFrame,
    pp_match_target_msms: Optional[pd.DataFrame],
    pp_reference: pd.DataFrame,
    dict_ref: pd.DataFrame,
    noise_mean: Optional[float] = None,
):
    """Shared tail of FDR control: combined pivot, DirectLFQ, result analysis.

    Identical regardless of what produced pp_match_target_filtered
    (percolator, mokapot-trusted-target rescoring, or plain intensity
    filtering with FDR disabled) -- dir_name namespaces the outputs of each
    caller under its own quant_dir subdir.

    noise_mean (dataset-level, computed once by the caller via
    estimate_dataset_noise_level -- see MATCH_FEATURES_KWARGS.floor_extraction)
    is applied here, before pp_all/pivot are built, to pp_reference,
    pp_match_target_filtered, and pp_match_target_msms individually so every
    downstream consumer of any of those three (build_pivot/DirectLFQ, the
    raw ions_raw/rank-intensity/quant-by-run plots, and calc_quant_corr's own
    QC plot below, which reads pp_reference/pp_match_target_filtered
    directly rather than through the pivot) sees the corrected intensity_sum
    consistently.
    """
    os.makedirs(os.path.join(quant_dir, dir_name), exist_ok=True)
    if cfg.MATCH_FEATURES_KWARGS.floor_extraction.enabled:
        assert noise_mean is not None, (
            "floor_extraction.enabled=True but noise_mean was not provided -- "
            "caller must estimate it via estimate_dataset_noise_level."
        )
        pp_match_target_filtered = apply_floor_extraction(pp_match_target_filtered, noise_mean)
        pp_reference = apply_floor_extraction(pp_reference, noise_mean)
        if pp_match_target_msms is not None:
            pp_match_target_msms = apply_floor_extraction(pp_match_target_msms, noise_mean)
    dfs_to_concat = {
        "MBR": pp_match_target_filtered,
        "MS/MS Ref": pp_reference,
    }
    if pp_match_target_msms is not None:
        dfs_to_concat["MS/MS"] = pp_match_target_msms
    pp_all = pd.DataFrame()
    for df_type, df in dfs_to_concat.items():
        df["Match Type"] = df_type
        pp_all = pd.concat([pp_all, df], ignore_index=True)
    pivot = build_pivot(pp_all, dict_ref)
    with ThreadPoolExecutor(max_workers=2) as ex:
        futs = [
            ex.submit(
                _to_parquet_safe,
                pp_all,
                os.path.join(
                    quant_dir,
                    dir_name,
                    "pp_reference_quant_only_match_target_filtered.parquet",
                ),
                index=False,
            ),
            ex.submit(
                _to_parquet_safe,
                pivot,
                os.path.join(quant_dir, dir_name, "swaps_combined_ions.parquet"),
            ),
        ]
        for f in futs:
            f.result()

    logging.info("=================DirectLFQ Analysis==================")
    _ = reformat_swaps_combined_for_directlfq(
        pivot,
        dict_ref,
        output_dir=os.path.join(quant_dir, dir_name),
        ion_id_col="mz_rank",
        protein_id_col="Proteins",
    )
    lfq_manager.run_lfq(
        input_file=os.path.join(quant_dir, dir_name, "swaps.aq_reformat.tsv")
    )
    excl_input_file = os.path.join(
        quant_dir,
        dir_name,
        undistinguishable_excl_output_name("swaps.aq_reformat.tsv"),
    )
    if os.path.exists(excl_input_file):
        logging.info(
            "Running DirectLFQ again excluding undistinguishable coSWA ions: %s",
            excl_input_file,
        )
        lfq_manager.run_lfq(input_file=excl_input_file)

    logging.info("=================Result Analysis==================")
    result_analysis_dir = os.path.join(quant_dir, dir_name, "result_analysis")
    calc_quant_corr(
        pp_reference,
        pp_match_target_filtered,
        result_analysis_dir,
    )
    plot_match_type_from_combined(df=pivot, fig_dir=result_analysis_dir)
    try:
        # compare with IonQuant results (FragPipe-only: SEARCH_OUTPUT_PATH is
        # a directory there; for MaxQuant/Sage it's a path to a single file,
        # so the join below can't resolve and raises NotADirectoryError
        # instead of FileNotFoundError)
        combined_ionquant = pd.read_csv(
            os.path.join(cfg.SEARCH_OUTPUT_PATH, "combined_ion.tsv"),
            sep="\t",
        )
        plot_match_type_from_combined(
            df=combined_ionquant,
            fig_dir=result_analysis_dir,
            fig_name_suffix="_ionquant",
        )
    except (FileNotFoundError, NotADirectoryError):
        logging.info(
            "IonQuant combined_ion.csv not found in search output path. Skipping comparison with IonQuant results. Skipping"
        )
    plot_quantification_by_run(
        pivot,
        dataset_name="SWAPS_ions_raw",
        int_col_keyword="Intensity",
        label_char_range=(0, 10),
        fig_dir=result_analysis_dir,
    )
    lfq_swaps_ion = pd.read_csv(
        os.path.join(
            quant_dir, dir_name, "swaps.aq_reformat.tsv.ion_intensities.tsv"
        ),
        sep="\t",
    )
    plot_quantification_by_run(
        lfq_swaps_ion,
        dataset_name="SWAPS_ions_directLFQ",
        label_char_range=(0, 14),
        id_cols=["protein", "ion"],
        fig_dir=result_analysis_dir,
    )
    lfq_swaps_protein = pd.read_csv(
        os.path.join(
            quant_dir,
            dir_name,
            "swaps.aq_reformat.tsv.protein_intensities.tsv",
        ),
        sep="\t",
    )
    plot_quantification_by_run(
        lfq_swaps_protein,
        dataset_name="SWAPS_proteins_directLFQ",
        label_char_range=(0, 14),
        id_cols=["protein", "Protein"],
        fig_dir=result_analysis_dir,
    )


def run_fdr_control_onwards(
    cfg,
    processing_kwargs: dict,
    dict_ref: pd.DataFrame,
    quant_dir: str,
    matches_target: pd.DataFrame,
    matches_decoy: pd.DataFrame,
    pp_reference: pd.DataFrame,
    pp_match_target: pd.DataFrame,
    pp_match_decoy: pd.DataFrame,
):
    """Run FDR control, DirectLFQ quantification, and result analysis.

    Takes the feature-feature-match outputs (either freshly computed by
    opt_scan_by_scan, or loaded from a prior run's quant_dir) and carries the
    pipeline through to the final result analysis plots.
    """
    logging.info("=================FDR control==================")

    (
        matches_target,
        matches_decoy,
        pp_match_target,
        pp_match_decoy,
        pp_match_target_notmsms,
        pp_match_target_msms,
    ) = _filter_and_split_pp_by_msms(
        cfg, dict_ref, matches_target, matches_decoy, pp_match_target, pp_match_decoy
    )

    # One (dir_name, pp_match_target_filtered) entry per cfg.FDR.METHOD entry
    # (times FDR.POST_PROCESSING for semi-supervised entries; or exactly one,
    # FDR-disabled entry) -- _finalize_fdr_results runs once per entry below,
    # each writing into its own dir_name subdir, so listing multiple entries
    # just reruns the rescoring + finalize tail once per entry instead of
    # picking one.
    _fdr_runs: list[tuple[str, pd.DataFrame]] = []
    if cfg.FDR.ENABLED:
        tdc_df, _feature_cols = _build_fdr_feature_cols(
            dict_ref, processing_kwargs, matches_target, matches_decoy
        )
        fdr_methods = cfg.FDR.METHOD
        assert fdr_methods, "cfg.FDR.METHOD is empty -- must list at least one method."
        assert cfg.FDR.POST_PROCESSING, (
            "cfg.FDR.POST_PROCESSING is empty -- must list at least one of "
            "'tdc'/'mix-max'."
        )
        for variant in fdr_methods:
            training_data, method, td_token, m_token = _resolve_fdr_variant(variant)

            # Trusted-pool selection is shared by both MS/MS-training methods
            # (semi-supervised static-model training and the fixed-label
            # supervised fit) -- compute it once per variant, not per
            # post_processing multiplication below.
            train_df = None
            if training_data == "ms/ms":
                train_df = select_trusted_training_rows(
                    tdc_df,
                    dict_ref,
                    decoy_target_ratio=cfg.FDR.DECOY_TARGET_RATIO,
                    run_col="matched_run",
                    rng=cfg.FDR.SEED,
                    decoy_msms_only=cfg.FDR.DECOY_MSMS_ONLY,
                )

            # POST_PROCESSING only multiplies semi-supervised runs (real
            # percolator CLI, either TRAINING_DATA) -- supervised is a single
            # fixed-label fit with its own competition, unaffected by it.
            post_processing_values = (
                cfg.FDR.POST_PROCESSING if method == "semi-supervised" else [None]
            )
            for post_processing in post_processing_values:
                if method == "semi-supervised":
                    if post_processing not in _PERCOLATOR_POST_PROCESSING_FLAGS:
                        raise ValueError(
                            f"cfg.FDR.POST_PROCESSING: unknown value {post_processing!r} "
                            f"-- expected one of {list(_PERCOLATOR_POST_PROCESSING_FLAGS)}"
                        )
                    # Percolator itself is trained/scored identically
                    # regardless of ONLY_SCORE_MATCH, so its work_dir (and
                    # cache) is shared; only the downstream filtered outputs
                    # differ, so they get their own subdir. train_fdr changes
                    # what percolator actually learns (unlike
                    # ONLY_SCORE_MATCH, which only gates downstream
                    # filtering), so every value gets its own work_dir to
                    # avoid silently overwriting a different train_fdr's
                    # percolator_psms.tsv.
                    base_dir_name = (
                        f"trainingdata_{td_token}_{m_token}"
                        f"_postprocessing_{post_processing}_trainfdr{cfg.FDR.TRAIN}"
                    )
                    psms, peptide, all_psms = brew_with_percolator(
                        tdc_df,
                        feature_cols=_feature_cols,
                        train_df=train_df,  # None for "all" -> single-phase train==score
                        train_fdr=cfg.FDR.TRAIN,
                        test_fdr=cfg.FDR.TEST,
                        work_dir=os.path.join(quant_dir, base_dir_name),
                        post_processing=post_processing,
                        decoy_col="Decoy",
                        filename_col="matched_run",
                        peptide_col="Sequence",
                        protein_col="Proteins",
                    )
                    # Filter for the columns passed the makopot filter
                    psms["mz_rank"] = psms["PSMId"].str.split("_").str[0].astype(int)

                    # Filter for the columns passed the makopot filter
                    psms_filtered = psms.loc[(psms["q-value"] < 0.01)]
                else:  # "supervised" -- _resolve_fdr_variant guarantees training_data == "ms/ms"
                    # Same work_dir-sharing rationale as the semi-supervised
                    # branch above: training/scoring is invariant to
                    # ONLY_SCORE_MATCH, so it's shared across that flag's
                    # values; train_fdr changes what the model learns, so it
                    # gets its own work_dir.
                    base_dir_name = f"trainingdata_{td_token}_{m_token}_trainfdr{cfg.FDR.TRAIN}"
                    psms_filtered_full, _, _ = brew_trusted_target_model(
                        train_df,
                        tdc_df,
                        _feature_cols,
                        model_type="supervised",
                        train_fdr=cfg.FDR.TRAIN,
                        work_dir=os.path.join(quant_dir, base_dir_name),
                        decoy_col="Decoy",
                        peptide_col="Sequence",
                        protein_col="Proteins",
                        filename_col="matched_run",
                        rng=cfg.FDR.SEED,
                    )
                    # psms_filtered_full already has "mz_rank"/"filename"/
                    # "q-value" columns (see brew_trusted_target_model's return
                    # contract), matching the semi-supervised branch's psms
                    # shape above.
                    psms_filtered = psms_filtered_full.loc[
                        psms_filtered_full["q-value"] < cfg.FDR.TEST
                    ]

                dir_name = os.path.join(
                    base_dir_name, f"only_score_match_{cfg.FDR.ONLY_SCORE_MATCH}"
                )
                pp_match_target_filtered = pp_match_target_notmsms.merge(
                    psms_filtered[["filename", "mz_rank"]],
                    left_on=["mz_rank", "Run_name"],
                    right_on=["mz_rank", "filename"],
                    how="inner",
                )
                os.makedirs(os.path.join(quant_dir, dir_name), exist_ok=True)
                _to_parquet_safe(
                    pp_match_target_filtered,
                    os.path.join(quant_dir, dir_name, "pp_match_target_filtered.parquet"),
                    index=False,
                )
                _fdr_runs.append(
                    (dir_name, pp_match_target_filtered.drop(columns=["filename"]))
                )
    else:
        logging.info(
            "cfg.FDR.ENABLED is False — skipping Mokapot/percolator FDR control; "
            "pp_match_target_filtered is pp_match_target_notmsms with only "
            "intensity filtering (FDR.INT_THRES) applied."
        )
        pp_match_target_filtered = pp_match_target_notmsms.copy()
        dir_name = os.path.join(
            "intensity_filtered_postprocessing",
            f"only_score_match_{cfg.FDR.ONLY_SCORE_MATCH}",
        )
        os.makedirs(os.path.join(quant_dir, dir_name), exist_ok=True)
        _to_parquet_safe(
            pp_match_target_filtered,
            os.path.join(quant_dir, dir_name, "pp_match_target_filtered.parquet"),
            index=False,
        )
        _fdr_runs.append((dir_name, pp_match_target_filtered))

    noise_mean = None
    if cfg.MATCH_FEATURES_KWARGS.floor_extraction.enabled:
        logging.info(
            "=================Floor (background) noise estimation=================="
        )
        noise_mean, _ = estimate_dataset_noise_level(
            dict_ref,
            _raw_file_list_from_cfg(cfg),
            cfg.RESULT_PATH,
            n_candidates=cfg.MATCH_FEATURES_KWARGS.floor_extraction.n_candidates_sampled,
            seed=cfg.MATCH_FEATURES_KWARGS.floor_extraction.seed,
            save_plot_path=os.path.join(cfg.RESULT_PATH, "floor_extraction_gmm_fit.png"),
        )

    for _dir_name, _mbr_df in _fdr_runs:
        _finalize_fdr_results(
            cfg,
            quant_dir,
            _dir_name,
            _mbr_df,
            pp_match_target_msms,
            pp_reference,
            dict_ref,
            noise_mean=noise_mean,
        )


def _load_fdr_control_inputs(cfg):
    """Load dict_ref, quant_dir, and the matches_target/decoy + pp_reference/
    pp_match_target/pp_match_decoy parquets a prior full-pipeline run left in
    quant_dir = RESULT_PATH/MATCH_FEATURES_KWARGS.dir_name (as resolved from
    cfg), instead of recomputing them via match_features_batches_parallel.

    Returns (processing_kwargs, dict_ref, quant_dir, matches_target,
    matches_decoy, pp_reference, pp_match_target, pp_match_decoy).
    """
    processing_kwargs = yaml.safe_load(cfg.MATCH_FEATURES_KWARGS.dump())

    dict_ref_path = os.path.join(cfg.RESULT_PATH, "dict_ref_with_activation.pkl")
    if not os.path.exists(dict_ref_path):
        dict_ref_path = os.path.join(cfg.RESULT_PATH, "dict_ref.pkl")
    dict_ref = pd.read_pickle(dict_ref_path)
    logging.info(
        "Loaded dict_ref from %s with %s entries", dict_ref_path, len(dict_ref)
    )

    quant_dir = _quant_dir(cfg)
    logging.info("Resuming from FDR control using quant_dir: %s", quant_dir)
    matches_target = pd.read_parquet(os.path.join(quant_dir, "matches_target.parquet"))
    matches_decoy = pd.read_parquet(os.path.join(quant_dir, "matches_decoy.parquet"))
    pp_reference = pd.read_parquet(os.path.join(quant_dir, "pp_reference.parquet"))
    pp_match_target = pd.read_parquet(
        os.path.join(quant_dir, "pp_match_target.parquet")
    )
    pp_match_decoy = pd.read_parquet(os.path.join(quant_dir, "pp_match_decoy.parquet"))

    return (
        processing_kwargs,
        dict_ref,
        quant_dir,
        matches_target,
        matches_decoy,
        pp_reference,
        pp_match_target,
        pp_match_decoy,
    )


def run_from_fdr_control(config_path: str):
    """Resume the pipeline at FDR control, reusing a prior run's match outputs.

    Loads dict_ref and the matches_target/decoy + pp_reference/pp_match_target/
    pp_match_decoy parquets from quant_dir = RESULT_PATH/MATCH_FEATURES_KWARGS.dir_name
    (as resolved from config_path) instead of recomputing them via
    match_features_batches_parallel.
    """
    cfg = get_cfg_defaults(swaps_optimization_cfg)  # type: ignore
    merge_cfg_from_file(cfg, config_path)
    logging.info("merge with cfg file %s", config_path)

    (
        processing_kwargs,
        dict_ref,
        quant_dir,
        matches_target,
        matches_decoy,
        pp_reference,
        pp_match_target,
        pp_match_decoy,
    ) = _load_fdr_control_inputs(cfg)

    run_fdr_control_onwards(
        cfg,
        processing_kwargs,
        dict_ref,
        quant_dir,
        matches_target,
        matches_decoy,
        pp_reference,
        pp_match_target,
        pp_match_decoy,
    )


def main():
    """
    Entry point for the CLI tool. Wraps the opt_scan_by_scan function.

    Args:
        config_path (str): Path to the configuration YAML file.
    """
    parser = argparse.ArgumentParser(description="Run ScanByScan processing.")
    parser.add_argument("config_path", help="Path to the configuration YAML file")
    parser.add_argument(
        "--from-fdr",
        action="store_true",
        help=(
            "Skip prepare-dict/SWA/feature-feature-matching and resume at FDR "
            "control, reusing matches_target/decoy + pp_reference/pp_match_target/"
            "pp_match_decoy parquets from RESULT_PATH/MATCH_FEATURES_KWARGS.dir_name."
        ),
    )
    args = parser.parse_args()

    # Call the actual function with the parsed argument
    if args.from_fdr:
        run_from_fdr_control(args.config_path)
    else:
        opt_scan_by_scan(args.config_path)


if __name__ == "__main__":
    # fire.Fire(main)
    main()
