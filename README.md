# SWAPS: Scan-Wise Activation and Peak Selection

> **Looking for the version published in the Journal of Proteome Research?**
> The code accompanying [Xiao et al., *J. Proteome Res.*](https://pubs.acs.org/doi/10.1021/acs.jproteome.4c00972)
> (SWA + CNN-based peak selection) is frozen at tag
> [`v1.0-swaps-cnn-jpr`](https://github.com/wilhelm-lab/SWAPS/tree/v1.0-swaps-cnn-jpr)
> (see the [release](https://github.com/wilhelm-lab/SWAPS/releases/tag/v1.0-swaps-cnn-jpr)).
> Follow the README of that tag to install and run it:
> ```
> pip install git+https://github.com/wilhelm-lab/SWAPS.git@v1.0-swaps-cnn-jpr
> ```
> The `main` branch contains the current version described below, which builds on SWAPS v1.

## Introduction
**S**can-**W**ise **A**ctivation and **P**eak **S**election (SWAPS) is an MS1-centric framework for
peptide identification and quantification across many LC-IMS-MS/MS runs. It decomposes every MS1
frame into contributions of known peptide isotope patterns (scan-wise activation, SWA), which gives each
candidate peptide a 2D retention time × ion mobility image in every run. The current version matches
these images across runs (**feature–feature matching, FFM**), controls the false discovery rate of the
transferred identifications, and quantifies peptides and proteins.

![SWAPS feature–feature matching overview](docs/images/graphical_abstract.png)

The pipeline runs in six stages:

1. **Prepare dictionary** — parse the search engine output (FragPipe, MaxQuant or Sage) into a
   reference dictionary of precursors with expected m/z isotope envelopes and RT / ion mobility
   search windows. Per-run RT and ion mobility offsets are fitted from MS/MS identifications so every
   run gets its own aligned window.
2. **Scan-wise activation** — solve a sparse coding problem on every MS1 frame of each Bruker `.d` file
   (read with AlphaTims) and store the peptide activations.
3. **Feature–feature matching** — build each peptide's RT × IM image in every run, average the aligned
   images into a consensus image, segment it by watershed, and derive per-run match features
   (template matching, SIFT and Zernike descriptors, RT/IM profile correlation). Decoy images are
   generated in parallel.
4. **FDR control** — rescore matches against decoys with Percolator (semi-supervised by default).
5. **Label-free quantification** — protein quantification with DirectLFQ.
6. **Result analysis** — summary tables and QC figures.

A decision-flow diagram of the runner and a reference of all configuration keys is available in
[`docs/sbs_runner_flow.html`](docs/sbs_runner_flow.html).

## Requirements
- Python 3.10
- Bruker timsTOF data (`.d`, e.g. ddaPASEF).
- Search engine output from FragPipe (default), MaxQuant or Sage for the same runs.
- [Percolator](https://github.com/percolator/percolator) available as `percolator` on your `PATH`
  (tested with v3.07).

## Installation
Create a clean environment and install SWAPS from source:
```
conda create --name swaps python==3.10.12 --no-default-packages
conda activate swaps
git clone https://github.com/wilhelm-lab/SWAPS.git
cd SWAPS
pip install poetry
poetry install
```

## Running SWAPS
### Configuration
SWAPS is configured with one `.yaml` file. Every key you leave out takes its default from
[`swaps/utils/singleton_swaps_optimization.py`](swaps/utils/singleton_swaps_optimization.py), which also
documents each option. A minimal configuration:
```yaml
# required
DATA_PATH:                         # directory (or list of directories) containing the .d files
  - /path/to/raw_data/
RESULT_PATH: /path/to/results
SEARCH_OUTPUT_PATH: /path/to/fragpipe_output/   # FragPipe: output directory with one psm.tsv per experiment subfolder
                                                # MaxQuant: path to evidence.txt
                                                # Sage: path to results.sage.tsv
# required unless the defaults fit
PREPARE_DICT:
  SEARCH_ENGINE: fragpipe          # fragpipe (default) | maxquant | sage
N_CPU: 24                          # default -1: SLURM_CPUS_PER_TASK inside a Slurm job, otherwise 1
EXPORT_DATA_HDF5_DIR: /path/to/hdf5_cache/      # default "": writes an .hdf copy next to each .d file
```
Set `N_CPU` explicitly when running outside Slurm, otherwise SWAPS runs on a single core.
`EXPORT_DATA_HDF5_DIR` matters if the raw data folder is read-only or short on space.
Use `EXCLUDE_DATASET_NAME` to skip individual runs in `DATA_PATH`. The FDR strategy is set with
`FDR.METHOD` and `FDR.POST_PROCESSING` (default: semi-supervised Percolator trained on all candidates,
mix-max post-processing, 1% FDR).

### Run
From the repository root, in the activated environment:
```
python swaps/sbs_runner_ims.py <path-to-config.yaml>
```
All results are written to `RESULT_PATH`. Existing results can be reused:
- If `dict_ref.pkl` exists, the dictionary is loaded instead of rebuilt.
- With `SWA: false`, scan-wise activation is skipped and the existing activations are used.
- `--from-fdr` reruns only FDR control, quantification and result analysis on existing matching
  results, e.g. after changing `FDR.*` settings:
```
python swaps/sbs_runner_ims.py <path-to-config.yaml> --from-fdr
```

### Results structure
```
RESULT_PATH/
├── effective_config.yaml              # resolved configuration, for reproducibility
├── dict_ref.pkl                       # peptide dictionary
├── dict_ref_with_activation.pkl       # dictionary after SWA
├── rt_run_offsets.parquet             # per-run RT alignment
├── im_run_offsets.parquet             # per-run ion mobility alignment
├── <run>/                             # one folder per raw file
│   ├── ms1scans.csv
│   ├── mobility_values.csv
│   └── activation/activation_sorted_by_mz.parquet
└── quantification/                    # MATCH_FEATURES_KWARGS.dir_name
    ├── pp_reference.parquet           # features at MS/MS-identified run-peptide pairs
    ├── pp_match_target.parquet        # transferred (matched) target features
    ├── pp_match_decoy.parquet         # decoy features
    ├── matches_target.parquet / matches_decoy.parquet
    └── trainingdata_all_semisupervised_postprocessing_mix-max_trainfdr0.01/   # one folder per FDR setting
        ├── percolator_*.tsv, percolator_*.png, feature_*_distr.png
        └── only_score_match_True/
            ├── pp_match_target_filtered.parquet          # matches passing FDR
            ├── swaps_combined_ions.parquet               # all quantified precursors
            ├── swaps.aq_reformat.tsv.ion_intensities.tsv     # DirectLFQ precursor intensities
            ├── swaps.aq_reformat.tsv.protein_intensities.tsv # DirectLFQ protein intensities
            └── result_analysis/                          # QC figures
```

## Tests
```
pytest              # fast unit tests on synthetic data
pytest -m slow      # end-to-end pipeline tests
```

## Publications
- SWAPS v1: Xiao et al., *J. Proteome Res.*, [doi:10.1021/acs.jproteome.4c00972](https://pubs.acs.org/doi/10.1021/acs.jproteome.4c00972) — code at tag [`v1.0-swaps-cnn-jpr`](https://github.com/wilhelm-lab/SWAPS/tree/v1.0-swaps-cnn-jpr)
- SWAPS feature–feature matching: manuscript in preparation

---
For questions, please contact *zixuan.xiao@tum.de*
