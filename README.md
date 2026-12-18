# tthcc_an

Analysis repository for Run 3 boosted `ttHcc` / `ttHbb` studies, including
AK8 boosted Higgs tagger studies, an event-level NN output study, and a
prototype event-level BDT workflow.

## Overview

This repository is used for additional studies of the boosted `ttHcc` analysis.
The original analysis framework is based on:

- `pepper-tth`: https://gitlab.cern.ch/tthcc-run-3/pepper-tth.git

The current focus of this repository is:

- AK8 boosted Higgs tagger studies using Pepper-produced ROOT ntuples
- a 2024 boosted `1L` event-level multiclass NN output study
- a prototype 2024 `0L` event-level BDT workflow for `ttH`-enriched selection studies

## Repository Layout

- `config/`: study configuration files
  - `config/boosted_higgs_tagger_study/`: boosted-tagger sample and Hcc WP configs
  - `config/event_bdt/`: event-BDT sample and training configs
  - `config/nn_study/`: event-level NN-study configs
- `scripts/`: runnable entrypoints and submission helpers
- `src/`: core analysis code
  - `src/tthcc_an/boosted_higgs_tagger_study/`: boosted-tagger config, dataset, cache, scans, plotting, and reporting
  - `src/tthcc_an/event_bdt/`: event-BDT prototype modules
  - `src/tthcc_an/nn_study/`: event-level NN score-study modules
- `outputs/`: local study outputs
- `condor/`: prepared HTCondor workflows and chunk outputs

## Main Entry Points

The main user-facing workflows are:

- boosted Higgs tagger studies:

```bash
python scripts/run_boosted_higgs_tagger_study.py
```

- event-level BDT prototype:

```bash
python scripts/run_event_bdt.py
```

- event-level NN output study:

```bash
python scripts/run_nn_study.py \
  --config config/nn_study/nn_study_2024_1l_v1.json
```

- signal trigger-efficiency studies:

```bash
python scripts/run_trigger_efficiency.py
```

## Boosted Higgs Tagger Study

The boosted-study script is:

```bash
python scripts/run_boosted_higgs_tagger_study.py
```

It reads Pepper-produced ROOT files with an `Events` tree containing `FatJet_*`
branches such as:

- truth matching counters: `FatJet_n_hcc`, `FatJet_n_hbb`, `FatJet_n_t1b`, ...
- gParT3 branches: `FatJet_globalParT3_Xcc`, `FatJet_globalParT3_Xbb`, `FatJet_globalParT3_QCD`, ...
- ParticleNet branches: `FatJet_particleNetWithMass_HccvsQCD`, `FatJet_particleNet_XccVsQCD`, ...
- event weight branch: `weight`

Main features:

- supports `H->cc`, `H->bb`, and combined `H->bb / cc` (`higgs`) targets
- reads multiple `ttHcc`, `ttHbb`, and `ttbar` samples from JSON config
- only reads the `FatJet` branches needed for the requested scores
- supports `all_jets`, `leading_pt`, `mass_window_all_jets`, and `mass_window_leading_pt`
- studies working points on mass-window-selected jets by default
- computes weighted working points at chosen signal efficiencies
- writes tables, text summaries, JSON summaries, ROC curves, and score plots
- writes 2D cumulative contour studies in the `gParT3 Higgs vs QCD` vs `gParT3 Hbb vs Hcc` and `gParT3 Higgs vs QCD` vs `gParT3 Xbb vs Xcc` planes
- stores a reusable `plot_input.npz` cache for later plot-only redraws
- uses histogram chunk payloads by default for low-memory HTCondor merges
- uses `mplhep` with CMS style for figures

Currently supported scores:

- `gpart_h2cc = Xcc / (Xcc + QCD)`
- `gpart_h2bb = Xbb / (Xbb + QCD)`
- `gpart_xbb_vs_xcc = Xbb / (Xbb + Xcc)`
- `gpart_hbb_vs_hcc = Xbb / (Xbb + Xcc)`
- `gpart_higgs_vs_qcd = (Xbb + Xcc) / (Xbb + Xcc + QCD)`
- `pnet_hcc = particleNetWithMass_HccvsQCD`
- `pnet_xcc = particleNet_XccVsQCD`
- `pnetlegacy_xcc = particleNetLegacy_Xcc`

Default `auto` score selection is target-dependent:

- `hcc -> gpart_h2cc`
- `hbb -> gpart_h2bb, gpart_xbb_vs_xcc, gpart_hbb_vs_hcc`
- `higgs -> gpart_higgs_vs_qcd`

## Weighting

The weighted study uses:

- `gen_sumw`
- `xsec`
- `lumi_fb`
- Pepper event branch `weight`

The sample normalization is:

```text
sample_norm = lumi_fb * xsec / gen_sumw
```

The script keeps two jet-level weights:

- analysis weight: `sample_norm * abs(weight)`
- signed bookkeeping weight: `sample_norm * weight`

The analysis weight is used for:

- weighted signal/background efficiencies
- working point cuts
- ROC curves
- score-distribution plots

The signed weight is kept for bookkeeping in the output tables.

## Truth Categories

Each selected AK8 jet is assigned one truth label:

- `hcc_pure`
- `hcc_contaminated`
- `hcc_partial`
- `hbb_pure`
- `hbb_contaminated`
- `hbb_partial`
- `top`
- `other`

For `target = hcc`:

- signal = `hcc_pure`
- background = `hcc_contaminated + hcc_partial + hbb_* + top + other`

For `target = hbb`:

- signal = `hbb_pure`
- background = `hbb_contaminated + hbb_partial + hcc_* + top + other`

For `target = higgs`:

- signal = `hbb_pure + hcc_pure`
- background = `hbb_contaminated + hbb_partial + hcc_contaminated + hcc_partial + top + other`

## 2D Contour Plots

The study writes two dedicated 2D contour plots:

- `plots/gpart_higgs_vs_qcd__vs__gpart_hbb_vs_hcc__contours.png`
- `plots/gpart_higgs_vs_qcd__vs__gpart_xbb_vs_xcc__contours.png`

These plots are not tied to one study target. They show the weighted fat-jet
distributions in two score planes:

- `gpart_higgs_vs_qcd` vs `gpart_hbb_vs_hcc`
- `gpart_higgs_vs_qcd` vs `gpart_xbb_vs_xcc`

The three plotted truth populations are:

- `hbb_pure`
- `hcc_pure`
- `Others = everything except hbb_pure and hcc_pure`

The contours are cumulative enclosed-fraction contours:

- each category is histogrammed separately in the fixed range `[0, 1] x [0, 1]`
- the 2D histogram is Gaussian-smoothed before thresholding
- the smoothed histogram is normalized to unit integral for that category
- contour thresholds correspond to enclosed fractions `10%` through `90%`
- the plot uses filled `contourf` bands plus overlaid contour lines

For each contour study, the code also writes summary text/JSON products:

- `summaries/...__region_efficiencies.txt`
- `summaries/...__fixed_other_efficiency_scan.txt`
- `summaries/...__fixed_x_ycut_scan.txt`

## Hcc Working-Point Optimization

The boosted-tagger workflow is an independent subsystem under
`src/tthcc_an/boosted_higgs_tagger_study/`. Its primary 2024 Hcc optimization
config is:

- `config/boosted_higgs_tagger_study/boosted_higgs_tagger_2024_hcc_wp_v1.json`

The candidate fatjet preselection is config-driven and independent of all
event-level NN selections:

- `FatJet_pt >= 300 GeV`
- `abs(FatJet_eta) <= 2.4`
- `50 < FatJet_msoftdrop < 200 GeV`
- all passing AK8 jets are retained as jet-level entries
- no regressed mass, `score_ttX`, `score_qcd`, `score_ttLF`, or later NN cut is used

The optimized rectangle uses:

```text
x = gpart_higgs_vs_qcd = (Xbb + Xcc) / (Xbb + Xcc + QCD)
y = gpart_xbb_vs_xcc  = Xbb / (Xbb + Xcc)

Hcc region: x >= x_cut and y <= y_cut
```

This inclusive `>=` / `<=` convention is used consistently by the new scan.
The historical contour presets use `x > x_cut` and `0 < y <= y_cut`; their
coordinates are retained as references and are not silently redefined.

For the primary jet-level optimization:

- signal is `hcc_pure`
- background is `hbb_pure + hcc_contaminated + hcc_partial + hbb_contaminated + hbb_partial + top + other`
- each candidate AK8 jet is one entry
- yields use `sample_norm * abs(weight)`; signed bookkeeping remains `sample_norm * weight`
- the ranking metric is only `S/sqrt(S+B)`
- `S/sqrt(B)` is reported as a diagnostic and is not used for ranking
- the baseline applies the candidate preselection but no x/y score requirement
- constrained maxima are reported for total-background efficiencies of `0.1%`, `0.5%`, `1%`, `2%`, and `5%`

The event-level reference answers whether an event retains at least one
candidate fatjet in the Hcc region. Signal is the configured `ttHcc` process;
background is every other configured MC process. An event is weighted once even
if several jets pass. No downstream NN selection is applied. New raw caches
carry a remappable per-entry event index, while histogram chunks store an
already deduplicated event-level scan aggregate.

The regular 201 x 201 jet scan is evaluated with weighted 2D histograms and
cumulative sums, rather than 40,401 full jet-array selections. The event scan
uses a per-event acceptance frontier and cannot be reconstructed from a jet
histogram.

Main machine-readable outputs are:

- `tables/hcc_wp_scan.csv`
- `tables/hcc_wp_recommendations.csv`
- `summaries/hcc_wp_scan.{json,txt}`
- `plots/hcc_wp_scan/*.png`
- `tables/hcc_wp_scan_event_level.csv`
- `summaries/hcc_wp_scan_event_level.{json,txt}`
- `plots/hcc_wp_scan_event_level/*.png`

Global and constrained maxima are optimization diagnostics only. The code does
not label any point as the final analysis working point.

The directory
`outputs/boosted_higgs_tagger_study_2024_tight_20260525` is a read-only
historical reference. Its `plot_input.npz` was produced after the old
100-150 GeV mass window and therefore cannot recover jets in 50-100 or
150-200 GeV. It remains valid for legacy plot-only redraws, but the new Hcc scan
requires a new ROOT run or new chunk payloads. Legacy caches without event
identity explicitly report that event-level information is unavailable.

Local smoke test:

```bash
python scripts/run_boosted_higgs_tagger_study.py \
  --config config/boosted_higgs_tagger_study/boosted_higgs_tagger_2024_hcc_wp_v1.json \
  --max-files-per-sample 1 \
  --outdir outputs/boosted_higgs_tagger_study_2024_hcc_wp_v1_smoke
```

Full local run after validating the smoke output:

```bash
python scripts/run_boosted_higgs_tagger_study.py \
  --config config/boosted_higgs_tagger_study/boosted_higgs_tagger_2024_hcc_wp_v1.json
```

Recommended chunked production command:

```bash
python scripts/submit_boosted_higgs_tagger_condor.py \
  --config config/boosted_higgs_tagger_study/boosted_higgs_tagger_2024_hcc_wp_v1.json \
  --workflow-mode chunked \
  --files-per-chunk 20 \
  --condor-dir condor/boosted_higgs_tagger_2024_hcc_wp_v1 \
  --request-memory "8 GB" \
  --merge-request-memory "24 GB" \
  --job-flavour workday \
  --merge-job-flavour tomorrow \
  --submit
```

The submission helper now copies resolved `study` and `plot` settings into
every chunk manifest, so scan grid and event-level settings remain config-driven.


## Config Files

Available configs in this repository:

- [config/boosted_higgs_tagger_study/samples.example.json](/eos/user/h/hanw/ttHcc/tthcc_an/config/boosted_higgs_tagger_study/samples.example.json)
- [config/boosted_higgs_tagger_study/samples_2024_add_nonttbarmatch_allmc.json](/eos/user/h/hanw/ttHcc/tthcc_an/config/boosted_higgs_tagger_study/samples_2024_add_nonttbarmatch_allmc.json)
- [config/boosted_higgs_tagger_study/boosted_higgs_tagger_2024_hcc_wp_v1.json](/eos/user/h/hanw/ttHcc/tthcc_an/config/boosted_higgs_tagger_study/boosted_higgs_tagger_2024_hcc_wp_v1.json)
- [config/event_bdt/samples_2024_0l_jecs_v1.json](/eos/user/h/hanw/ttHcc/tthcc_an/config/event_bdt/samples_2024_0l_jecs_v1.json)
- [config/event_bdt/train_ttHcc_0l_3class_baseline_jecs.json](/eos/user/h/hanw/ttHcc/tthcc_an/config/event_bdt/train_ttHcc_0l_3class_baseline_jecs.json)
- [config/event_bdt/train_ttHcc_0l_4class_baseline_jecs.json](/eos/user/h/hanw/ttHcc/tthcc_an/config/event_bdt/train_ttHcc_0l_4class_baseline_jecs.json)

The 2024 config already contains:

- the sample list
- all MC datasets listed in the corresponding `gen_sumw` JSON
- process-group labels for `ttbar`, `tt+bb`, `ttV`, `tt+ll`, `single top`, `W+jets`, `Z+jets`, `QCD`, and `ttH*`
- the 2024 luminosity
- the `gen_sumw` JSON path
- the cross section JSON path
- default study options such as `outdir`, `targets`, `scores`, `sig_effs`, and selection cuts
- default plot styling options

The study output path is controlled by `study.outdir` in the JSON config.

- if `study.outdir` is relative, it is resolved from the repository root
- if `study.outdir` is absolute, for example `/eos/user/...`, it is used directly
- `--outdir` is only needed when you want a temporary override from the command line

Command-line options now follow this priority:

- explicit CLI argument
- value from the JSON config
- built-in fallback

For normal analysis updates, you only need to edit the JSON files in `config/`.
The Python module [src/tthcc_an/config_loader.py](/eos/user/h/hanw/ttHcc/tthcc_an/src/tthcc_an/config_loader.py:133) is only the internal loader/validator for those JSON files.

At the moment the shipped 2024 config defaults to:

- `targets = ["hcc", "hbb", "higgs"]`
- `scores = ["auto"]`
- `candidate_strategy = "mass_window_all_jets"`
- `xbb_vs_xcc_region_preset = "loose"`

For the `gpart_higgs_vs_qcd` vs `gpart_xbb_vs_xcc` contour plot, two region
presets are available:

- `loose`: `Hcc x > 0.7333`, `Hbb x > 0.9133`, corresponding to the `QCD` mistag reference at `1%`
- `tight`: `Hcc x > 0.9467`, `Hbb x > 0.9467`, corresponding to the `QCD` mistag reference at `0.1% / 0.4%`

The shipped 2024 config currently points to:

- event ntuples under `/eos/user/h/hanw/ttHcc/pepper_data/2024/add_nonttbarmatch_event`
- normalization metadata in `/eos/user/h/hanw/ttHcc/pepper_data/2024/add_nonttbarmatch/gen_sumws.json`

If you update the ROOT ntuples or `gen_sumws.json`, rerun the full study or a
chunked Condor workflow. `--plot-only` only redraws from an existing
`plot_input.npz` cache and does not pick up changed inputs.

## Common 2024 Commands

Quick smoke test after updating ntuples or `gen_sumws.json`:

```bash
source /cvmfs/sft.cern.ch/lcg/views/LCG_108/x86_64-el9-gcc15-opt/setup.sh
cd /eos/user/h/hanw/ttHcc/tthcc_an

python scripts/run_boosted_higgs_tagger_study.py \
  --config config/boosted_higgs_tagger_study/samples_2024_add_nonttbarmatch_allmc.json \
  --max-files-per-sample 1 \
  --xbb-vs-xcc-region-preset tight \
  --outdir outputs/boosted_higgs_tagger_study_2024_smoke_tight
```

Full local rerun for the `historical mistag reference = 0.1% / 0.4%` `xbb-vs-xcc` study:

```bash
source /cvmfs/sft.cern.ch/lcg/views/LCG_108/x86_64-el9-gcc15-opt/setup.sh
cd /eos/user/h/hanw/ttHcc/tthcc_an

python scripts/run_boosted_higgs_tagger_study.py \
  --config config/boosted_higgs_tagger_study/samples_2024_add_nonttbarmatch_allmc.json \
  --xbb-vs-xcc-region-preset tight \
  --outdir outputs/boosted_higgs_tagger_study_2024_tight
```

Current plot-only refresh for the existing tight study cache at
`outputs/boosted_higgs_tagger_study_2024_tight_20260525`:

```bash
source /cvmfs/sft.cern.ch/lcg/views/LCG_108/x86_64-el9-gcc15-opt/setup.sh
cd /eos/user/h/hanw/ttHcc/tthcc_an

python scripts/run_boosted_higgs_tagger_study.py \
  --config config/boosted_higgs_tagger_study/samples_2024_add_nonttbarmatch_allmc.json \
  --plot-only \
  --plot-input outputs/boosted_higgs_tagger_study_2024_tight_20260525/plot_input.npz \
  --outdir outputs/boosted_higgs_tagger_study_2024_tight_20260525 \
  --xbb-vs-xcc-region-preset tight
```

Recommended chunked Condor rerun for the same study:

```bash
source /cvmfs/sft.cern.ch/lcg/views/LCG_108/x86_64-el9-gcc15-opt/setup.sh
cd /eos/user/h/hanw/ttHcc/tthcc_an

python scripts/submit_boosted_higgs_tagger_condor.py \
  --config config/boosted_higgs_tagger_study/samples_2024_add_nonttbarmatch_allmc.json \
  --workflow-mode chunked \
  --files-per-chunk 20 \
  --condor-dir condor/boosted_higgs_tagger_2024_tight \
  --outdir outputs/boosted_higgs_tagger_study_2024_tight \
  --submit \
  -- --xbb-vs-xcc-region-preset tight
```

## 0L Event-BDT Prototype

The repository also contains an actively used event-level BDT workflow for the
2024 `0L` study on the JEC-updated event ntuples:

- training sample config: [config/event_bdt/samples_2024_0l_jecs_v1.json](/eos/user/h/hanw/ttHcc/tthcc_an/config/event_bdt/samples_2024_0l_jecs_v1.json)
- current 3-class baseline: [config/event_bdt/train_ttHcc_0l_3class_baseline_jecs.json](/eos/user/h/hanw/ttHcc/tthcc_an/config/event_bdt/train_ttHcc_0l_3class_baseline_jecs.json)
- current 4-class baseline: [config/event_bdt/train_ttHcc_0l_4class_baseline_jecs.json](/eos/user/h/hanw/ttHcc/tthcc_an/config/event_bdt/train_ttHcc_0l_4class_baseline_jecs.json)
- CLI: [scripts/run_event_bdt.py](/eos/user/h/hanw/ttHcc/tthcc_an/scripts/run_event_bdt.py:1)

Current scope of the workflow:

- channel: `0L`
- classification is defined by `study.training_classes`
- each class entry provides:
  - `name`: machine name used in output branches and plot filenames
  - `label`: human-readable label used in plots
  - `group`: `signal` or `background`, used for binary fallback and reweighting
  - `processes`: the sample-process names assigned to that class
- eval-only samples remain outside training and can still appear in process-level plots through `study.eval_processes_extra`
- data source: Pepper-produced `Events` trees under `/eos/user/h/hanw/ttHcc/pepper_data/2024/JECs_v1_events`
- normalization metadata: `/eos/user/h/hanw/ttHcc/pepper_data/2024/JECs_v1/gen_sumws.json`

The current `samples_2024_0l_jecs_v1.json` keeps these processes active:

- `qcd`
- `ttbar`
- `ttHbb`
- `ttHcc`
- `ttH_nonbb` as `eval_only`

Wider backgrounds such as `W+jets`, `Z+jets`, `ttV`, `single top`, `ttbb`, and
`ttll` are still kept in the JSON as commented entries. The training-class
definitions already allow `ttbb` / `ttll`, so if you uncomment them in the
sample config they automatically flow into the `ttbar` class.

Two multiclass setups are currently maintained:

- `3-class`: `tth = ttHbb + ttHcc`, `ttbar = ttbar + ttbb + ttll`, `qcd = qcd`
  with output `outputs/event_bdt_ttHcc_0l_3class_baseline_jecs_v3`
- `4-class`: `tthbb = ttHbb`, `tthcc = ttHcc`, `ttbar = ttbar + ttbb + ttll`,
  `qcd = qcd` with output `outputs/event_bdt_ttHcc_0l_4class_baseline_jecs_v1`

The baseline configs use the same simple `0L` preselection:

- `ntargetfatjet >= 1`
- `TargetFatJet_pt >= 300`
- `|TargetFatJet_eta| <= 2.4`

Both active configs currently use:

- `k_folds = 5`
- reweighting in `TargetFatJet_pt`, `HT`, and `CleanedHT`
- analysis branches `TargetFatJet_msoftdrop`,
  `TargetFatJet_regressed_mass_generic`, and
  `TargetFatJet_regressed_mass_x2p`

The current feature set mixes event-level, jet-level, and target-fatjet
observables such as:

- `MET_pt`, `HT`, `CleanedHT`
- `Cleaned_HTb`, `Cleaned_HTc`, `Cleaned_HTcb`
- `CleanedJet_nbtag`, `CleanedJet_nctag`, `ncleanedjet`
- leading cleaned jets `CleanedJet_pt__1..4` and `CleanedJet_tag__1..4`
- `TargetFatJet_pt`, `TargetFatJet_bbtagged`, `TargetFatJet_cctagged`
- `minDR_b`, `DR_Tarb1`, `DR_Tarb2`, `minDR_TarClean`,
  `minDEta_TarClean`, `minDPhi_TarClean`

XGBoost configuration is now driven from `study.training_classes`:

- `len(training_classes) == 2` selects binary mode
- `len(training_classes) >= 3` selects multiclass mode
- if `xgboost.objective` is omitted, it defaults to `binary:logistic` or `multi:softprob`
- if `xgboost.eval_metric` is omitted, it defaults to `['auc', 'logloss']` or `['mlogloss', 'merror']`
- if `xgboost.num_class` is omitted in multiclass mode, it is set automatically from the number of classes
- if a non-eval sample is active in the training sample config, it must be covered by one of the configured classes

### Event-BDT Commands

Recommended current `3-class` workflow:

1. set up the runtime environment and enter the repository:

```bash
source /cvmfs/sft.cern.ch/lcg/views/LCG_108/x86_64-el9-gcc15-opt/setup.sh
cd /eos/user/h/hanw/ttHcc/tthcc_an
```

2. build or refresh the prepared cache when branches or selections changed:

```bash
python scripts/run_event_bdt.py \
  prepare \
  --config config/event_bdt/train_ttHcc_0l_3class_baseline_jecs.json \
  --force
```

3. run the current `3-class` training:

```bash
python scripts/run_event_bdt.py \
  train \
  --config config/event_bdt/train_ttHcc_0l_3class_baseline_jecs.json
```

4. redraw the `3-class` diagnostics from the saved payloads:

```bash
python scripts/run_event_bdt.py \
  evaluate \
  --config config/event_bdt/train_ttHcc_0l_3class_baseline_jecs.json
```

5. run the analogous `4-class` training or refresh its evaluation products:

```bash
python scripts/run_event_bdt.py \
  train \
  --config config/event_bdt/train_ttHcc_0l_4class_baseline_jecs.json

python scripts/run_event_bdt.py \
  evaluate \
  --config config/event_bdt/train_ttHcc_0l_4class_baseline_jecs.json
```

`evaluate` does not retrain. It redraws from the saved `predictions.npz`,
`prepared_inputs.npz`, and `training_summary.json`, so it can also regenerate
the training-curve plots for older runs after code-only plotting updates.

### Event-BDT Outputs

For a standard multiclass event-BDT training run, the output directory contains:

- `prepared_inputs.npz`
- `predictions.npz`
- `training_summary.json`
- `feature_importance.json`
- `mass_correlation_summary.json` when `study.analysis_branches` is configured and the corresponding branches are present in `prepared_inputs.npz`
- `models/*.json`
- `plots/training_curve__mlogloss.png`
- `plots/training_curve__merror.png`
- `plots/roc_ovr.png`
- `plots/score_by_training_class__<class>.png` for each configured training class
- `plots/score_by_training_class_weighted_events__<class>.png` for each configured training class
- `plots/score_by_training_class_weighted_events__<class>_logy.png` for each configured training class
- `plots/score_by_training_class_weighted_events__tth_scores_qcd_drop_<97|98|99>_logy.png` for multiclass configs that contain `tthbb`, `tthcc`, `ttbar`, and `qcd`
- `plots/score_by_process__<class>.png` for each configured training class
- `plots/score_by_process_weighted_events__<class>.png` for each configured training class
- `plots/score_by_process_weighted_events__<class>_logy.png` for each configured training class
- `plots/feature_mass_correlation__<process>.png` for each process in the prepared/prediction payload when `study.analysis_branches` is configured
- `plots/score_vs_mass__<process>.png` for each process in the prepared/prediction payload when `study.analysis_branches` is configured
- `class_score_threshold_scan.txt` and `class_score_threshold_scan.json`
- `qcd_score_threshold_scan.txt` and `qcd_score_threshold_scan.json` when the multiclass config contains a `qcd` training class
- `plots/tth_score_study/*`, `tth_score_study_summary.txt`, and `tth_score_study_summary.json` for the current multiclass JECs studies

The threshold-scan products follow the current analysis semantics:

- `signal-like` class scans keep `score >= cut` for `bdt_score_tth`,
  `bdt_score_ttbar`, `bdt_score_tthbb`, and `bdt_score_tthcc`
- the QCD scan keeps `bdt_score_qcd <= cut`
- `qcd_score_threshold_scan` also reports an auxiliary `ttH` significance on the
  same cut:
  - `3-class`: `S = ttH(bb+cc)`, `B = ttbar + QCD`
  - `4-class`: `S = ttHbb + ttHcc`, `B = ttbar + QCD`

The `tth_score_study` output currently includes:

- pairwise `ttH`-score ROC curves such as `ttHbb vs QCD`, `ttHbb vs ttbar`,
  `ttHcc vs QCD`, and `ttHcc vs ttbar`
- QCD-cut scans in the `100 <= TargetFatJet_msoftdrop <= 150 GeV` window with
  `ttHbb/sqrt(QCD)` and `ttHcc/sqrt(QCD)`
- normalized mass-sculpting overlays for `TargetFatJet_msoftdrop`,
  `TargetFatJet_regressed_mass_generic`, and
  `TargetFatJet_regressed_mass_x2p`
- dedicated QCD-only fine-binning comparisons, including a single-panel
  overlay of the three mass definitions in the `100-150 GeV` window
- signal-only peak and width summaries for `ttHbb` and `ttHcc`

When `predict` is used, scored ROOT files keep the full original `Events` tree
and append one or more BDT score branches:

- multiclass branches follow `bdt_score_<class-name>`
- the current `3-class` config writes `bdt_score_tth`, `bdt_score_ttbar`, and
  `bdt_score_qcd`
- the current `4-class` config writes `bdt_score_tthbb`, `bdt_score_tthcc`,
  `bdt_score_ttbar`, and `bdt_score_qcd`

By default, every event is preserved in the output tree, but only events that
pass the configured `base_selection` receive a finite score. Other events keep
`NaN` in the added score branch. Use `--score-all-events` if you want to score
all events.

The event-BDT prototype is intended for local iteration and design studies. It
has a local `predict` mode for rewriting ROOT files, but it still does not have
a dedicated Condor submission helper.

## Typical Commands

### Full weighted 2024 run

```bash
LCG108
cd /eos/user/h/hanw/ttHcc/tthcc_an

python scripts/run_boosted_higgs_tagger_study.py \
  --config config/boosted_higgs_tagger_study/samples_2024_add_nonttbarmatch_allmc.json
```

### Restrict scores or targets temporarily

```bash
LCG108
cd /eos/user/h/hanw/ttHcc/tthcc_an

python scripts/run_boosted_higgs_tagger_study.py \
  --config config/boosted_higgs_tagger_study/samples_2024_add_nonttbarmatch_allmc.json \
  --targets hcc \
  --scores gpart_h2cc \
  --sig-effs 0.3 0.5 0.7 \
  --outdir outputs/boosted_higgs_tagger_study_2024_hcc
```

### Use a different candidate strategy temporarily

```bash
python scripts/run_boosted_higgs_tagger_study.py \
  --config config/boosted_higgs_tagger_study/samples_2024_add_nonttbarmatch_allmc.json \
  --candidate-strategy mass_window_all_jets \
  --msd-window-low 100 \
  --msd-window-high 150 \
  --outdir outputs/boosted_higgs_tagger_study_2024_msd
```

### Switch the `xbb` vs `xcc` contour region preset

```bash
python scripts/run_boosted_higgs_tagger_study.py \
  --config config/boosted_higgs_tagger_study/samples_2024_add_nonttbarmatch_allmc.json \
  --merge-chunks 'condor/<tag>/chunk_outputs/chunk_*.npz' \
  --plot-only \
  --xbb-vs-xcc-region-preset tight \
  --outdir outputs/boosted_higgs_tagger_xbbxcc_tight
```

## Unified Boosted Higgs Tagger Workflow

The corrected production config is
`config/boosted_higgs_tagger_study/boosted_higgs_tagger_2024_v3_nonhiggs_wp.json`.
The Inclusive Higgs working point is defined by the weighted candidate-fatjet
mistag efficiency of the non-Higgs truth population:

~~~text
non-Higgs = hcc_contaminated + hcc_partial
          + hbb_contaminated + hbb_partial
          + top + other
~~~

Equivalently, non-Higgs is everything except `hcc_pure` and `hbb_pure`. Each
candidate fatjet is one jet-level entry and carries
`sample_norm * abs(event_weight_raw)`; there is no event deduplication in the
WP selector. This is distinct from process-level QCD sample efficiency, which
is retained only as a secondary jet/event diagnostic.

The staged workflow is:

1. Select AK8 candidates with `pt >= 300 GeV`, `|eta| <= 2.4`, and the open
   interval `50 < msoftdrop < 200 GeV`.
2. Select the loosest x cut satisfying each requested weighted non-Higgs truth
   candidate-jet efficiency.
3. Use the corrected 1% and 2% non-Higgs x cuts in the y-split aggregate, where
   `Hcc: y <= 0.80` and `Hbb: y > 0.80`.

The provisional downstream strategy is the corrected 2% non-Higgs WP with
`y=0.80`; the corrected 1% WP is a tighter reference. The old `x>0.9467`,
`y=0.85` region remains only a historical tight region reference. These are
analysis choices, not significance-global-maximum selections.

The old `outputs/boosted_higgs_tagger_study_2024_v2` is preserved as a
historical/debug result based on process-QCD-selected x cuts. The v2 NPZ has
enough truth-x information to seed corrected v3 Inclusive-Higgs tables and
plots, but it does not contain the per-event information needed to rebuild
raw Hcc/Hbb/both/neither counts at the new x cuts. Therefore the marker
`SEED_FROM_V2_NPZ.txt` remains in the v3 output until full production is run.

### Corrected Production Command

~~~bash
python scripts/submit_boosted_higgs_tagger_condor.py \
  --config config/boosted_higgs_tagger_study/boosted_higgs_tagger_2024_v3_nonhiggs_wp.json \
  --workflow-mode chunked --files-per-chunk 20 \
  --condor-dir condor/boosted_higgs_tagger_2024_v3_nonhiggs_wp \
  --request-memory "8 GB" --merge-request-memory "24 GB" \
  --job-flavour workday --merge-job-flavour tomorrow \
  --submit
~~~

## GlobalParT3 Top/W Denominator Comparison

The independent config is
`config/boosted_higgs_tagger_study/boosted_higgs_tagger_2024_topw_comparison_v1.json`.
It inherits the v3 45 datasets, normalization, truth codes and all-jet candidate
selection: pT >=300 GeV, |eta| <=2.4, open 50<msoftdrop<200 GeV. The fixed
y=Xbb/(Xbb+Xcc) split remains 0.80. No new nominal selection is installed.

With H=Xbb+Xcc, Q=QCD, W=Xcs+Xqq, Thad=TopbWqq+TopbWq and
Tlep=TopbWev+TopbWmv+TopbWtauhv, the six scores are:

| Score | Formula |
| --- | --- |
| D0 | H/(H+Q) |
| D_Tqq | H/(H+Q+TopbWqq) |
| D_Thad | H/(H+Q+Thad) |
| D_W | H/(H+Q+W) |
| D_ThadW | H/(H+Q+Thad+W) |
| D_TallW | H/(H+Q+Thad+Tlep+W) |

Only the ten raw `FatJet_globalParT3_*` probability fields are read for these
scores; WvsQCD, withMass discriminators and regression corrections are excluded.
All fields must exist. Missing fields fail with an audit report, never zero
substitution. Nonfinite, negative and >1 inputs are counted with raw/abs-weight/
signed statistics and excluded from a shared common-valid population. H+Q=0
is undefined; H=0,Q>0 gives D=0 but undefined y and is excluded from common
region comparisons. No sum-to-one requirement is imposed on this subset.
D0 is recalculated on the identical common population. Legacy D0-only validity
and the fixed D0>=0.843 baseline are also tabulated separately for regression.

### Audit And Input Availability

On 2026-11-16 the inherited `2024/add_nonttbarmatch_event` and gen-sumw paths
were absent. Same-named directories were found under `2024/FatJet_Tagging/`;
all 45 gen-sumw values match the v3 summary. The user subsequently confirmed
FatJet_Tagging as the production root. The independent config now uses
`study.input_location` and `study.sample_file_pattern` for all inherited samples,
and overrides only the gen-sumw path. Local and Condor discovery share this
template; chunk manifests retain explicit file subsets. Historical v3 paths and
configuration are unchanged. A bounded smoke explicitly used
five relocated files, <=200 events per file; this is not a full v3 reproduction.

The five files contain all ten fields and record cuts ending at HasBoostObjects,
with jets below D0=0.843. Thus no such tag preselection was seen in these files;
this does not establish an unbiased baseline for every production file. Local
CMSSW_15_0_17 `PhysicsTools/NanoAOD/python/jetsAK8_cff.py` maps the fields to
distinct mass-decorrelated V03 outputs named in
`RecoBTag/ONNXRuntime/python/pfGlobalParticleTransformerAK8_cff.py`. Exact original
deployment provenance is unverified. Xqq above one (up to 1.3095703125) was
observed, despite that documentation, and is explicitly excluded/reported.
An additional event-level check of the same TTto4Q/QCD representative files
found 186/200 and 195/200 events respectively with no FatJet satisfying
D0>=0.843, ruling out that particular event preselection in those two files.
No renormalization or clipping is used to conceal the discrepancy. The explicit
top sums here do not claim to reproduce an unspecified BTV TopbW aggregate or
all top classes of the model.

TT and TTBB sampled Cutnames contain no RemoveTTbbOverlap; the current Pepper
call is commented. TTH-HtoNon2B records RemoveTTHOverlap, whose current function
normally removes cc/bb but can be changed by `tthnonbb_keep_cc`; the production
setting is unverified. The existing sample mix is preserved. Relative score
results therefore retain unresolved normalization/composition limitations.
Metrics use the unchanged `lumi_fb*xsec_fb/gen_sumw * abs(raw event weight)`;
luminosity is in fb^-1 and repository xsecs in fb, with no additional pb factor.
Signed bookkeeping is retained; abs-weight yields are not final Data/MC predictions.

### Two-Pass Cache And Batch Workflow

The first pass (`--topw-phase calibrate`, default) fills bounded additive
score/group/region histograms. The 10001-point default grid refines the old
0.001 grid to 0.0001. Inclusive `>=` cuts include all ties; each target uses
the loosest executable grid cut with achieved mistag <= target. Efficiencies
are measured at actual cuts, not interpolated. Targets are 0.1/0.5/1/2/5%.
Matching to the historical D0 achieved mistag and Hcc acceptance reports lower
and upper executable grid envelopes and their residuals. This is grid matching,
not an exact unbinned quantile. A reject-all threshold above one is explicitly
reported if ties at one prevent a nonempty cut satisfying a target.

The second pass (`--topw-phase evaluate`) reads the same file population with
the frozen calibration JSON. Batches retain complete events and directly
evaluate every selected cut, accumulating four event states (Hcc only, Hbb
only, both, neither), each weighted once. Identity is sample+resolved file+entry
offset, never the possibly repeated stored event number. The event baseline
has >=1 common-valid candidate. Paired D0/new-score migrations are evaluated
on the same jets. Per-denominator-term migrations at the common historical
numeric threshold are separately labelled diagnostics, not newly calibrated WPs.

New compressed `topw_v1` chunks contain only additive statistics and source
fingerprints (path/sample/process/size/mtime/normalization). No full jet arrays
are cached. Merge rejects duplicate files, incompatible definitions/cuts and
changed normalizations. Final evaluation merge requires exactly the calibration
file set and fingerprints. Frozen calibration content is hashed. Old v3 payloads
cannot supply the new probabilities; old payload/plot-only behavior is unchanged.
`calibration_input.npz` redraws calibration plots; `plot_input.npz` redraws
evaluation plots without ROOT reading. Keep the calibration JSON alongside both.

With the confirmed FatJet_Tagging paths:

```bash
source /cvmfs/sft.cern.ch/lcg/views/LCG_108/x86_64-el9-gcc15-opt/setup.sh
cfg=config/boosted_higgs_tagger_study/boosted_higgs_tagger_2024_topw_comparison_v1.json
out=outputs/boosted_higgs_tagger_study_2024_topw_comparison_v1

# Bounded independent smoke (these flags must match between both passes).
python scripts/run_boosted_higgs_tagger_study.py --config "$cfg" \
  --outdir "$out/smoke" --max-files-per-sample 1 --topw-max-events-per-file 200 --skip-plots
python scripts/run_boosted_higgs_tagger_study.py --config "$cfg" \
  --outdir "$out/smoke" --max-files-per-sample 1 --topw-max-events-per-file 200 --skip-plots \
  --topw-phase evaluate --topw-calibration "$out/smoke/summaries/x_discriminator_calibration.json"

# Generate first-pass Condor files; no submission without an explicit --submit.
python scripts/submit_boosted_higgs_tagger_condor.py --config "$cfg" \
  --workflow-mode chunked --files-per-chunk 20 \
  --condor-dir condor/boosted_topw_calibrate_v1 --request-memory "8 GB" \
  --merge-request-memory "24 GB" -- --topw-phase calibrate

# If merging manually after first-pass chunks finish:
python scripts/run_boosted_higgs_tagger_study.py --config "$cfg" \
  --merge-chunks 'condor/boosted_topw_calibrate_v1/chunk_outputs/*.npz'

# Only after first-pass merge creates the frozen calibration JSON:
python scripts/submit_boosted_higgs_tagger_condor.py --config "$cfg" \
  --workflow-mode chunked --files-per-chunk 20 \
  --condor-dir condor/boosted_topw_evaluate_v1 --request-memory "8 GB" \
  --merge-request-memory "24 GB" -- --topw-phase evaluate \
  --topw-calibration "$out/summaries/x_discriminator_calibration.json"
python scripts/run_boosted_higgs_tagger_study.py --config "$cfg" \
  --merge-chunks 'condor/boosted_topw_evaluate_v1/chunk_outputs/*.npz' \
  --topw-calibration "$out/summaries/x_discriminator_calibration.json"

# Cache-only redraws; no original file discovery/opening.
python scripts/run_boosted_higgs_tagger_study.py --config "$cfg" --plot-only \
  --plot-input "$out/calibration_input.npz"
python scripts/run_boosted_higgs_tagger_study.py --config "$cfg" --plot-only \
  --plot-input "$out/plot_input.npz" \
  --topw-calibration "$out/summaries/x_discriminator_calibration.json"
```

Local complete runs use the same two commands without --export-chunk/--merge-chunks
and without the smoke limits. No Condor submission or full production was run
while implementing this study.

### Comparison Outputs And Interpretation

Tables: `x_discriminator_wp_comparison.csv`,
`x_discriminator_fixed_hcc_comparison.csv`, `x_discriminator_event_comparison.csv`,
`x_discriminator_migration.csv` under tables/. Calibration writes threshold
rows first; evaluation replaces them with detailed group/region statistics.
Summaries: `x_discriminator_branch_audit.json`,
`x_discriminator_comparison.{json,txt}`, and the frozen
`x_discriminator_calibration.json`. Phase/settings/source and common-valid vs
legacy-D0 regression are recorded. Binned mass/pT moments and low-Neff coordinates
are saved in evaluation JSON and NPZ; flows and index order are documented there.

PNG output is under `plots/x_discriminator_comparison/`: truth/process shape
overlays, process yields, three ROC comparisons with 1/2% markers, WP efficiency
and fixed-Hcc background comparisons, D0-vs-D_ThadW correlation/migrations,
D0 and D_ThadW strategy planes at 2%, mass sculpting in x-only/Hcc/Hbb regions,
and pT dependence at fixed global WPs. Mass compares D0/D_ThadW/D_TallW at
1/2%, 50-200 GeV, with a baseline and normalized cut/baseline ratio. No regressed
mass is required. Pure-Higgs combined ROC uses the inherited physical mixture,
not equal class weights. Displayed ROC/AUC and 2D densities are binned/grid
approximations; evaluation region/event counts are exact at chosen cuts.
Neff=sumw^2/sumw2 <10 is a diagnostic warning; zero passing MC does not prove
zero physical background. No independent-jet Bernoulli error or bootstrap is
claimed because jets from one event are correlated. No new nominal is selected.

The ROC legends include the existing grid-approximated AUC. CMS labels display
one `Simulation`. Dedicated D0/D_Tqq comparisons are saved as
`migration__D0__D_Tqq__{0.01,0.02}.png`,
`mass_sculpting__<group>__<region>__D0__D_Tqq.png`, and
`pt_dependence__<group>__D0__D_Tqq.png`, retaining the previous comparisons.
`--plot-only` updates plots without rewriting numerical summaries or caches.

Old evaluation caches have D_Tqq mass/pT/migration statistics but lack the paired
D0/D_Tqq density. They cannot reconstruct that density from marginal histograms.
The optional `--topw-phase correlate-tqq --topw-calibration <frozen JSON>` pass
reads the same ROOT population with the same validity/weights, accumulating only
baseline bookkeeping and the paired density. It supports ordinary chunk export
and merge, validates the full frozen file population, and writes the independent
`correlation_tqq_input.npz` plus three
`correlation__D0__D_Tqq__<truth>.png` plots. Existing calibration/evaluation results
are preserved. Evaluation plot-only automatically uses this supplement when
present and rejects mismatched provenance. New evaluation caches include this
paired density directly. For an old production, generate supplement jobs with:

```bash
python scripts/submit_boosted_higgs_tagger_condor.py --config "$cfg" \
  --outdir "$out" --workflow-mode chunked --files-per-chunk 20 \
  --condor-dir condor/boosted_topw_correlate_tqq_v1 \
  --request-memory "8 GB" --merge-request-memory "8 GB" \
  --submit-mode eossubmit -- --topw-phase correlate-tqq \
  --topw-calibration "$out/summaries/x_discriminator_calibration.json"
```

This generates files only. Submit the generated DAG explicitly when ROOT
rereading/batch submission is authorized. After merge, the regular evaluation
plot-only command also redraws the supplementary correlations without ROOT I/O.

## Outputs

For a standard run, the output directory contains:

- `tables/*.csv`
- `summaries/*.txt`
- `plots/*.png`
- `study_summary.json`
- `plot_input.npz`

In addition to the truth-category plots, the script now also writes process-group plots such as:

- `plots/*__background_process_score.png`
- `plots/*__background_process_wp.png`
- `plots/*__significance_scan.png`
- `plots/gpart_higgs_vs_qcd__vs__gpart_hbb_vs_hcc__contours.png`

The text summaries include:

- target signal efficiency
- score cut
- actual signal efficiency
- background efficiency
- weighted signal yield
- weighted background yield
- `S/B`
- `S/sqrt(S+B)`
- `S/sqrt(B)`
- purity

The CSV tables also contain:

- per-category efficiencies
- per-category weighted pass yields
- signed weighted pass yields
- unweighted pass counts for background categories

## Plot-Only Workflow

After a full run, the script stores:

- `<study.outdir>/plot_input.npz`

This is a slim cache containing:

- direct-run mode: jet-level arrays such as `truth_code`, `process_code`, `weight`, and requested scores
- chunked HTCondor mode: compact score histograms, truth/process yields, and sample metadata

You can redraw plots later without rereading ROOT files or recomputing the main
study outputs.

### Redraw plots only from `plot_input.npz`

```bash
LCG108
cd /eos/user/h/hanw/ttHcc/tthcc_an

python scripts/run_boosted_higgs_tagger_study.py \
  --config config/boosted_higgs_tagger_study/samples_2024_add_nonttbarmatch_allmc.json \
  --plot-input /path/to/<study.outdir>/plot_input.npz \
  --plot-only
```

### Redraw plots only with smaller fonts

```bash
LCG108
cd /eos/user/h/hanw/ttHcc/tthcc_an

python scripts/run_boosted_higgs_tagger_study.py \
  --config config/boosted_higgs_tagger_study/samples_2024_add_nonttbarmatch_allmc.json \
  --plot-input /path/to/<study.outdir>/plot_input.npz \
  --plot-only \
  --plot-title-size 11 \
  --plot-label-size 9.5 \
  --plot-tick-size 8.5 \
  --plot-legend-size 6.5 \
  --plot-cms-size 9.5
```

## Refreshing Results From Existing Chunk Outputs

If a full study was already run on HTCondor, you do not need to reread ROOT
files. You can reuse the saved chunk `.npz` files.

### Rebuild tables and summaries from chunk outputs

```bash
LCG108
cd /eos/user/h/hanw/ttHcc/tthcc_an

python scripts/run_boosted_higgs_tagger_study.py \
  --config config/boosted_higgs_tagger_study/samples_2024_add_nonttbarmatch_allmc.json \
  --merge-chunks 'condor/<tag>/chunk_outputs/chunk_*.npz' \
  --skip-plots
```

This is useful after changing:

- summary formatting
- table content
- significance columns
- target definitions
- score definitions

It is also the recommended refresh path after changing study logic such as:

- which truth categories belong to `signal` or `background`
- default target lists or default scores
- histogram-based plot content

It will also regenerate `plot_input.npz`.

### Redraw plots directly from chunk outputs

```bash
LCG108
cd /eos/user/h/hanw/ttHcc/tthcc_an

python scripts/run_boosted_higgs_tagger_study.py \
  --config config/boosted_higgs_tagger_study/samples_2024_add_nonttbarmatch_allmc.json \
  --merge-chunks 'condor/<tag>/chunk_outputs/chunk_*.npz' \
  --plot-only \
  --outdir outputs/boosted_higgs_tagger_study_2024_replot
```

This is useful if an older output directory does not yet have `plot_input.npz`.

If you changed plotting code only, `--plot-only` is usually enough. If you
changed target definitions, summary logic, or histogram payload content, prefer
`--merge-chunks` without `--plot-only` so tables and summaries are rebuilt too.

## HTCondor Workflow

For large studies on lxplus, the recommended mode is the chunked HTCondor DAG:

- chunk jobs read subsets of ROOT files and export compact histogram `.npz` payloads by default
- one merge job runs afterwards and writes the final outputs

Recommended submission:

If `study.outdir` is already set in the JSON config, the default command only
needs `--config` plus the batch-resource settings:

```bash
python scripts/submit_boosted_higgs_tagger_condor.py \
  --config config/boosted_higgs_tagger_study/samples_2024_add_nonttbarmatch_allmc.json \
  --files-per-chunk 60 \
  --request-memory "8 GB" \
  --merge-request-memory "24 GB" \
  --job-flavour workday \
  --merge-job-flavour tomorrow \
  --submit
```

For the current all-MC configuration, `--files-per-chunk 60` is a good starting
point if you want fewer Condor jobs than the more conservative smaller-chunk setup.

The workflow directory under `condor/<tag>/` contains:

- `chunk_configs/`: per-chunk JSON manifests
- `chunk_outputs/`: slim `.npz` payloads
- `chunks.sub`: chunk-job submit file
- `merge.sub`: merge-job submit file
- `workflow.dag`: DAG file
- `job_metadata.json`: summary of the prepared workflow, final output path, and submit settings

Because this repository and its outputs live on EOS, the submission helper uses
CERN `EosSubmit`.

If you want to prepare the workflow without immediate submission, omit
`--submit`.

After submission, the helper prints:

- `Prepared workflow directory`
- `Metadata file`
- `Final study output`

Keep the workflow directory, because it is the main place to inspect Condor
status and logs for that run.

You can also forward extra study arguments after `--`, for example:

```bash
python scripts/submit_boosted_higgs_tagger_condor.py \
  --config config/boosted_higgs_tagger_study/samples_2024_add_nonttbarmatch_allmc.json \
  --files-per-chunk 60 \
  --request-memory "8 GB" \
  --merge-request-memory "24 GB" \
  -- --targets hcc hbb higgs
```

### Check Condor Status

The fastest first check is:

```bash
condor_q -nobatch $USER
```

If you want an auto-refreshing view:

```bash
watch -n 30 'condor_q -nobatch $USER'
```

When jobs are submitted through `EosSubmit`, they may land on a remote schedd.
In that case, plain `condor_q` can show `0 jobs` even though the workflow is
running. Then use:

```bash
condor_q -global -nobatch $USER
```

Once you know the schedd hostname, for example `<schedd>`, query that schedd
directly:

```bash
condor_q -name <schedd> -nobatch $USER
```

To keep watching that schedd:

```bash
watch -n 30 'condor_q -name <schedd> -nobatch $USER'
```

If you want to follow one specific workflow, first note the workflow directory
printed at submission time, for example `condor/<tag>/`. Then inspect:

```bash
tail -f condor/<tag>/workflow.dag.dagman.out
```

and, when the merge stage starts:

```bash
tail -f condor/<tag>/logs/merge/job.*.log
```

Useful workflow files are:

- `condor/<tag>/job_metadata.json`
- `condor/<tag>/workflow.dag.dagman.out`
- `condor/<tag>/logs/chunks/`
- `condor/<tag>/logs/merge/`

If you need to remove a workflow, first identify the cluster ids with
`condor_q`, then run:

```bash
condor_rm -name <schedd> <cluster_id_1> <cluster_id_2>
```

## Manual Chunk Export / Merge

For debugging, manual chunk export and merge are also supported.

These examples keep `outdir` on the command line because they are usually
temporary debug runs. For regular studies, prefer setting `study.outdir` in the
config file.

### Export one chunk

```bash
LCG108
python scripts/run_boosted_higgs_tagger_study.py \
  --config config/boosted_higgs_tagger_study/samples_2024_add_nonttbarmatch_allmc.json \
  --scores gpart_h2cc gpart_h2bb gpart_higgs_vs_qcd \
  --chunk-payload-mode histogram \
  --export-chunk outputs/debug/chunk_0000.npz \
  --outdir outputs/debug/final
```

### Merge chunk payloads

```bash
LCG108
python scripts/run_boosted_higgs_tagger_study.py \
  --config config/boosted_higgs_tagger_study/samples_2024_add_nonttbarmatch_allmc.json \
  --scores gpart_h2cc gpart_h2bb gpart_higgs_vs_qcd \
  --merge-chunks 'outputs/debug/*.npz' \
  --outdir outputs/debug/final
```

## 2024 Event-Level NN Study

The independent NN-study subsystem is:

- entry point: `scripts/run_nn_study.py`
- implementation: `src/tthcc_an/nn_study/`
- v1 configs: `config/nn_study/nn_study_2024_{0l,1l}_v1.json`
- real-mass-trained v2 configs:
  `config/nn_study/nn_study_2024_{0l,1l}_v2_predMass.json`
- zero-mass-trained v3 configs:
  `config/nn_study/nn_study_2024_{0l,1l}_v3_zeroMass.json`
- coarse-class v4 configs:
  `config/nn_study/nn_study_2024_{0l,1l}_v4.json`
- ROOT inputs: `/eos/user/h/hanw/ttHcc/pepper_data/2024/NNeval_{0L,1L}_v1_pred_RealMass_events`
- Pepper normalization outputs: `/eos/user/h/hanw/ttHcc/pepper_data/2024/NNeval_{0L,1L}_v1_pred_RealMass`
- v2 ROOT inputs: `/eos/user/h/hanw/ttHcc/pepper_data/2024/NNeval_{0L,1L}_v2_event`
- v2 normalization outputs: `/eos/user/h/hanw/ttHcc/pepper_data/2024/NNeval_{0L,1L}_v2`
- v3 ROOT inputs: `/eos/user/h/hanw/ttHcc/pepper_data/2024/NNeval_{0L,1L}_v3_event`
- v3 normalization outputs: `/eos/user/h/hanw/ttHcc/pepper_data/2024/NNeval_{0L,1L}_v3`

The v2 model training replaces the randomized target-fatjet mass used by v1
with the real target-fatjet mass. The v2 configs keep the same NN-study truth,
sample-stitching, weighting, mass-sculpting, and score-scan definitions so the
two model versions remain directly comparable.

The v3 model sets the target-fatjet mass input to zero during training. Its
configs preserve the same analysis definitions for a direct v1/v2/v3 model
comparison. The 0L v3 config already points to the expected
`NNeval_0L_v3/gen_sumws.json`; that production is allowed to be incomplete, so
the config cannot run until the normalization file and required sample outputs
exist.

V4 changes the model definition rather than only the input production. Its
native prediction classes are `ttHZ/ttjets` in 1L and `ttHZ/ttjets/qcd` in 0L,
from `score_ttHZ`, `score_ttjets`, and, in 0L, `score_qcd`. The NN study keeps
the fine ttH/ttZ/tt+jets truth categories separately for composition and
ttHcc/ttHbb significance scans, while confusion matrices and ROC/AUC use the
coarse V4 truth. The unrelated 0L `bdt_score_*` branches are not NN classes.

V4 provides both coarse-truth score plots for classifier performance and
additional all-fine-truth shape/yield plots under `plots/score_fine_truth/` for
physics composition. Its first diagnostic mass-sculpting candidates are
`score_ttHZ > 0.40, 0.50, 0.60, 0.70, 0.80, 0.90, 0.95` and
`score_ttjets < 0.05, 0.10, 0.20, 0.30, 0.40, 0.50, 0.60`; these are
visualization cuts, not final working points. The 0L V4 config additionally scans
`score_qcd < 0.03, 0.04, 0.05, 0.075, 0.10, 0.15, 0.20, 0.30` for the same
five mass populations; 1L V4 remains unchanged. The 1L V4 mass summary also has a summary-only
`score_ttHZ > 0.60...0.85` scan in steps of 0.01 for `ttHcc_sample` and
`all_background_samples`; these denser points do not add curves to the mass
plots. The 0L QCD scan uses a linear 201-point `[0,1]`
grid with `reference_threshold: null`; no QCD working point is implied. The full
0L production cache is available at
`outputs/nn_study_2024_0l_v4/cache/prepared_events.npz` and should be reused
with `--from-cache`.

The config-driven 0L V4 two-score study scans `score_ttHZ > A` together with
`score_qcd < B`, stores S/B/Z and group-efficiency matrices, reports the 95%
and 98% near-optimal plateaus, and evaluates an optional `score_ttjets` cut at
representative points. Run it alone with:

```bash
python scripts/run_nn_study.py \
  --config config/nn_study/nn_study_2024_0l_v4.json \
  --from-cache \
  --only score-significance-2d
```

Regenerate only the configured 0L V4 QCD mass-sculpting plots with:

```bash
python scripts/run_nn_study.py \
  --config config/nn_study/nn_study_2024_0l_v4.json \
  --from-cache \
  --only mass-sculpting \
  --mass-sculpting-score score_qcd
```

Prepare and run V4 from cache with:

```bash
python scripts/run_nn_study.py \
  --config config/nn_study/nn_study_2024_1l_v4.json \
  --prepare-cache

python scripts/run_nn_study.py \
  --config config/nn_study/nn_study_2024_1l_v4.json \
  --from-cache

python scripts/run_nn_study.py \
  --config config/nn_study/nn_study_2024_0l_v4.json \
  --from-cache --only qcd-score-scan
```

The actual 1L ntuples contain 12 softmax outputs named:

```text
score_ttHcc  score_ttHbb  score_ttZcc  score_ttZbb  score_ttZqq  score_ttLF
score_ttcj   score_ttcc   score_tt2c   score_ttbj   score_ttbb   score_tt2b
```

Both configs also declare the composite outputs `score_ttH`, `score_ttZ`,
`score_ttX`, `score_Xbb`, `score_Xcc`, and `score_ttjets` under
`auxiliary_scores`. They receive shape and expected-yield plots, but do not
extend the mutually exclusive truth classes used by confusion matrices and
pairwise ROC/AUC calculations. The 0L config additionally includes
`score_qcd` as a full classification output with truth `n_gentop == 0`.

The deployed 0L ONNX metadata lists 18 outputs, additionally including
`zbb`, `zcc`, `zqq`, `wcq`, and `wqq`. Those five branches are not present in
the current NNeval ROOT files. The 13 persisted branches, including
`score_qcd`, sum to one within float precision, so NN-study argmax diagnostics
use exactly those 13 available branches. The weighting summary records this
ONNX/ntuple difference rather than inventing unavailable class scores.

`score_ttZqq` is still present. The 12 scores sum to one within float
precision in the inspected files. Truth labeling uses the current Pepper
branches `higgs_decay`, `z_decay`, `n_gentop`, `tt_hf_flavor`, and
`tt_hf_count`. The category convention is:

- `ttHcc/ttHbb`: `higgs_decay == 4/5`
- `ttZqq/ttZcc/ttZbb`: two generated tops and `z_decay == 1..3/4/5`
- `ttLF`: two generated tops, no H/Z decay label, and `tt_hf_flavor == 0`
- `ttcj/tt2c/ttcc`: charm flavor with `tt_hf_count <= 1/== 2/> 2`
- `ttbj/tt2b/ttbb`: bottom flavor with `tt_hf_count <= 1/== 2/> 2`

The files are written after the Pepper `HasTargetFatJet` cut, following
`ReqMassWindow`. They have exactly one target fatjet in the inspected sample,
while `nJet` can be as low as 3. Therefore the shipping config applies no
additional event cut: an empty `study.selection` means all events already
stored in the ntuple. Optional selections can be supplied in config or with
`--selection`.

The nominal sample composition follows the current 1L Pepper stitching:

- Three decay-channel datasets each provide the ttHcc, ttHbb, and ttZ samples;
  stable sample labels combine each set for population-level plots.
- inclusive `TTto*` contributes only LF/charm classes.
- `TTBBto*` and `TTto*-BBDPS` contribute only bottom classes.
- data, `TTH-HtoNon2B`, single-top, W+jets, and unrelated ttV samples are not
  part of this truth-class performance study.

This avoids reusing the inclusive `TTto*` bottom component on top of the
dedicated bottom samples. ROOT files without an `Events` tree are skipped and
reported; `--max-files-per-sample` counts valid `Events` files.

Run the study with:

```bash
source /cvmfs/sft.cern.ch/lcg/views/LCG_108/x86_64-el9-gcc15-opt/setup.sh

python scripts/run_nn_study.py \
  --config config/nn_study/nn_study_2024_1l_v1.json
```

Recommended smoke test:

```bash
python scripts/run_nn_study.py \
  --config config/nn_study/nn_study_2024_1l_v1.json \
  --max-files-per-sample 1 \
  --outdir /tmp/nn_study_2024_1l_v1_smoke
```

### 2024 NN V7.1 (0L and 1L, MC only)

```bash
python -u scripts/run_nn_v6_cleanedjet_mc.py 0l --v7-1
python -u scripts/run_nn_v6_cleanedjet_mc.py 1l --v7-1
```

The `nn_study_2024_{0l,1l}_v7p1_dtqqwp_pretraingenflat.json` configs use the
channel's own `mc/events` and `mc/gen_sumws.json`, Pepper Run 3 cross sections
and 109.95 fb⁻¹. Add `--from-cache` to either command to redraw from its prepared MC cache.

With `analysis_regions.auto_veto` enabled, the mass-inclusive scan starts from
`score_ttHZ >= 0.75` before applying a veto. The smallest threshold maximizing
ttHcc `S/sqrt(S+B)` on the configured score grid (0 to 1 in steps of 0.005) sets
`score_qcd < cut` in 0L or `score_non_tt < cut` in 1L. The scan uses
`sample_norm * abs(weight)` and counts all other selected MC as background.
The baseline log-x plot marks this cut. The mass studies and conditional ttHZ
composition use it, and the multi-cut diagnostic grids include it as a comparison point.
Inclusive and AR score distributions remain available before the veto.

Each output directory contains `summaries/ar_veto_working_point.json`, a
`score_*__significance__ttHZ_ge_0p75__mass_inclusive.csv` scan table and the
matching plots under `plots/qcd_score_scan/` or `plots/non_tt_score_scan/`.

### 2024 NN V6 (0L)

Use `config/nn_study/nn_study_2024_0l_v6.json` for the Pepper production using the x2p-regressed AK8 mass in training and inference. The 39 MC samples, truth groups, native scores, TT stitching, comparison cuts and weight conventions follow the 0L V5 study. All cuts act on the stored V6 scores.

Both V6 channels read nominal `<dataset>_merged_<part>.root` files from the Pepper `*_v6_merged` directory for MC and data. Pepper applied its luminosity and dataset cross section during merging. The MC reader divides out that factor before applying the existing study normalization. Private Data/MC diagnostics then apply the physical signed-weight normalization once. When switching from the per-chunk input, rebuild the event and mass-data caches with `--force`. Refresh the 0L QCD and ttHZ score-data caches separately for each blinding mode. After sourcing LCG, run `bash scripts/rerun_nn_study_v6.sh 0l` or `bash scripts/rerun_nn_study_v6.sh 1l` for the complete cache replacement and redraw, including the configured private data products.

```bash
cfg=config/nn_study/nn_study_2024_0l_v6.json
python scripts/run_nn_study.py --config "$cfg" --prepare-cache
python scripts/run_nn_study.py --config "$cfg" --from-cache
python scripts/run_nn_study.py --config "$cfg" --from-cache --only regressed-mass-mcstat
python scripts/run_nn_study.py --config "$cfg" --prepare-data-cache
python scripts/run_nn_study.py --config "$cfg" --from-cache --only regressed-mass-fine-binning
```

The MC cache contains both measured mass branches. Generic and x2p sculpting PNGs include the physical branch name in their filename. Companion window scans, fine mass stacks, MC-stat plots and blinded Data/MC panels are under `outputs/nn_study_2024_0l_v6/regressed_mass_x2p/`. These use the x2p branch for MC and observed sidebands and have independent observed histogram caches. The V5 score-diagnostic commands below also accept the V6 config. In private unblinded diagnostics the score distributions are mass inclusive, and each process shape study plots both masses. The QCD-only sculpting population selects source samples labelled QCD.

### 2024 NN V6 (1L)

Use `config/nn_study/nn_study_2024_1l_v6.json` for the three native scores `score_ttHZ`, `score_ttjets` and `score_non_tt`. V6 uses the X2P-regressed AK8 mass during training and evaluation. The MC study uses the 85 datasets in the 1L V6 production, the Pepper 2024 luminosity of 109.95 fb⁻¹ and the numeric cross sections in `config/nn_study/crosssections_2024_1l_v6.json`, evaluated from the Pepper file recorded in `normalization.xsec_source`. MC study weights are `sample_norm * abs(weight)`.

The study assigns truth by source dataset. The ttHcc and ttHbb samples and the hadronic decays of dedicated ttZ form ttHZ. The stitched tt continuum and the five associated ttX backgrounds form ttjets. W+jets, DY/Z+jets, single top, dibosons and QCD form non-tt. The fine-truth plots keep those processes separate. The non-tt scan retains `score_non_tt < cut` on a linear grid from 0 to 1. The AR selection is `score_ttHZ >= 0.70`. The configurable `regressed_mass_fine_binning.veto_cut` of 0.30 applies only to the fine mass stack, sideband and MC-stat diagnostics.

```bash
nn=(python scripts/run_nn_study.py --config config/nn_study/nn_study_2024_1l_v6.json)
"${nn[@]}" --prepare-cache
"${nn[@]}" --from-cache
"${nn[@]}" --from-cache --only fine-truth-stacks regressed-mass-mcstat
"${nn[@]}" --prepare-data-cache
"${nn[@]}" --from-cache --only regressed-mass-fine-binning
```

To repeat only the linear non-tt veto efficiency, yields and AR mass-window significance, run `"${nn[@]}" --from-cache --only non-tt-score-scan`. Generic and X2P use their respective mass values for sculpting and for the inclusive 100–150 GeV window edges. X2P window plots and fine stacks are in `regressed_mass_x2p/` under the V6 output. For 1L V6, `--prepare-data-cache` fills both mass histograms in one traversal of Muon and EGamma. With the configured `data_blinding` value of `unblinded`, every mass bin from 50 to 200 GeV includes observed events passing the score cuts, including events at 100 and 150 GeV. For each mass definition the private cache, PNGs and detailed summaries are under `plots/ttHZ_non_tt_discriminant/private_unblinded/`. Adding `--data-blinding sidebands` to both the preparation and plotting commands selects the separate blinded outputs. The baseline non-tt Data/Pred. plot from the nominal Pepper histogram is already in `1L_v6/hists/NNEvaluation/1L/score_non_tt_NNEvaluation_1L.png` under the Pepper production.

### 2024 NN V5 (0L and 1L)

The independent configs are `config/nn_study/nn_study_2024_0l_v5.json` and
`config/nn_study/nn_study_2024_1l_v5.json`. They reuse the V4 fine/coarse truth,
MC samples, TT stitching, weights, native-score shapes/yields, coarse confusion
and pairwise ROC/AUC (weighted and unweighted), AR plots, significance and
mass-sculpting modules. 0L also retains the raw `score_ttHZ x score_qcd` scan,
third-score diagnostic, QCD composition/low-score/conditional-veto/log-x plots,
and the independent fine-binning mass-stack and MC-stat workflow.

| Channel | ROOT directory | Gen-sumw |
| --- | --- | --- |
| 0L | `/eos/user/h/hanw/ttHcc/pepper_data/2024/NNeval/0L/0L_v5_events` | `/eos/user/h/hanw/ttHcc/pepper_data/2024/NNeval/0L/0L_v5/gen_sumws.json` |
| 1L | `/eos/user/h/hanw/ttHcc/pepper_data/2024/NNeval/1L/1L_v5_events` | `/eos/user/h/hanw/ttHcc/pepper_data/2024/NNeval/1L/1L_v5/gen_sumws.json` |

The global sample pattern remains `{input_location}/{name}/*.root`.
Native scores are `score_ttHZ`, `score_ttjets`, plus `score_qcd` in 0L.
Neither `D_ttHZ` nor `D_ttHZQCD` is loaded, cached or studied. The hierarchical
D scan and `--only tthz-qcd-discriminant` are disabled; generic coarse pairwise
ROC still uses the unchanged pairwise score ratio.

Plotting-only AR uses `score_ttHZ >= 0.70`, plus `score_qcd < 0.10` in 0L.
The tight mass diagnostic separately uses `score_qcd < 0.01` and
`score_ttHZ > {0.30,0.40,0.50,0.60,0.70}`. These inherited thresholds are
comparison settings, not final V5 working points. V4's current AR value
(`0.075`) is left unchanged. V5 display labels use `plot.study_label`.

Outputs and MC caches are independent under `outputs/nn_study_2024_{0l,1l}_v5/`,
with `cache/prepared_events.npz` and `cache/prepared_events.metadata.json`.
Config-only loading (`discover_sample_files=False`) works before production
finishes. V5 enables `study.require_complete_samples`: ROOT-based runs stop
if gen-sumw is missing or any configured sample has no ROOT files. This checks
missing inputs, not whether every production job has finished; wait for Pepper
completion before preparing final caches. `--from-cache` retains source/hash
validation and does not discover ROOT inputs or reuse a V4 cache.

After production completes, run from the repository with LCG108 active:

```bash
python scripts/run_nn_study.py --config config/nn_study/nn_study_2024_0l_v5.json --prepare-cache
python scripts/run_nn_study.py --config config/nn_study/nn_study_2024_1l_v5.json --prepare-cache
python scripts/run_nn_study.py --config config/nn_study/nn_study_2024_0l_v5.json --from-cache
python scripts/run_nn_study.py --config config/nn_study/nn_study_2024_1l_v5.json --from-cache
python scripts/run_nn_study.py --config config/nn_study/nn_study_2024_0l_v5.json --from-cache --only qcd-score-scan
python scripts/run_nn_study.py --config config/nn_study/nn_study_2024_0l_v5.json --from-cache --only mass-sculpting
python scripts/run_nn_study.py --config config/nn_study/nn_study_2024_0l_v5.json --from-cache --only regressed-mass-mcstat
```

The last mode needs only the MC cache: it produces five mass stacks with
MC-stat bands, two relative-stat heatmaps, and
`summaries/regressed_mass_mcstat__mc_only.{json,txt}`. It does not load data
or trigger metadata. The mass plots remain under `plots/ttHZ_qcd_discriminant/`
for filename compatibility; this directory name does not enable any D study.

When both correctly trigger-selected V5 `ParkingHH` and `JetMET` datasets
are ready, prepare the separate blinded data cache and data/MC plots:

```bash
python scripts/run_nn_study.py --config config/nn_study/nn_study_2024_0l_v5.json --prepare-data-cache
python scripts/run_nn_study.py --config config/nn_study/nn_study_2024_0l_v5.json --from-cache --only regressed-mass-fine-binning
```

Data are read only from the configured V5 event directory, with the Pepper
`ParkingHH > JetMET` trigger priority checked. The independent cache is
`outputs/nn_study_2024_0l_v5/cache/prepared_data_mass_sidebands.npz`.
Observed `100 <= mass <= 150 GeV` counts are blinded in plots and summaries;
MC remains visible, and the data/MC mode adds the Data/Pred. panel. Missing
data never fall back to V4 or pseudodata. The default full study remains
MC-only; fine-binning modes are invoked separately as above.

On 2026-10-28, light inspection found no gen-sumw in either channel, only a
ParkingHH directory in 0L, and an empty 1L events directory. One 0L data file
contained all three native scores; their sum differed from one by at most
`7.45e-8` in its 28 events. MC truth/sample schema and 1L scores still require
validation once those productions are available.

### V5 ttHZ process diagnostics

`--only tthz-process-diagnostics` complements the QCD process study with strict
`score_ttHZ > threshold` scans. It uses the same source-aware exclusive process
groups, signed physical weights, TT stitching, Data overlap audit and private
output safeguards. Neither the nominal selection nor V4/1L studies change.

```bash
# MC only: no data ROOT/cache/trigger access.
python scripts/run_nn_study.py --config config/nn_study/nn_study_2024_0l_v5.json --from-cache --only tthz-process-diagnostics --tthz-process-mc-only

# Cached Data/MC with identical mass sidebands for Data and MC.
python scripts/run_nn_study.py --config config/nn_study/nn_study_2024_0l_v5.json --from-cache --only tthz-process-diagnostics --data-blinding sidebands

# Authorized private unblinding, using an existing matching ttHZ data cache.
python scripts/run_nn_study.py --config config/nn_study/nn_study_2024_0l_v5.json --from-cache --only tthz-process-diagnostics --data-blinding unblinded --allow-unblinded-data
```

For the first Data/MC run (or after source/binning changes), explicitly append
`--refresh-tthz-data-cache` to the matching blinded or authorized unblinded
command. This reads only the necessary real-data branches and also generates
the diagnostic plots. Without this flag, missing/stale data cache only emits
a preparation command and skips Data/MC panels; MC plots/tables still run.
The old score_qcd histograms cannot reconstruct score_ttHZ. New caches are
`cache/tthz_data_mc__sidebands.json` and, for unblinded observations,
`plots/qcd_data_mc/private_unblinded/cache/tthz_data_histograms.json`.
They do not replace any MC cache, QCD-score cache or mass-only data cache.

Settings live in `qcd_data_mc.tthz_process_diagnostics`. The primary baseline
has no QCD, ttHZ, mass or flavour cut beyond process-stage selection; the second
context applies only `conditional_qcd_cut: 0.01` (set null to disable).
Both main score_ttHZ distributions are plotted **before** a ttHZ cut, using
50 uniform linear bins over [0,1], expected yields and log-y. The ratios remain
Data/nonQCD and Data/allMC, not Data divided by individual processes. Sideband
mode removes inclusive [100,150] GeV from both Data and MC; MC-only cumulative
tables and shape comparisons remain mass-inclusive.

The cumulative `>` grid is 0.20, 0.30, 0.40, 0.50, 0.60, 0.65, 0.70, 0.75,
0.80, 0.85, 0.90, 0.95, plus no-cut. Both contexts report signed yield, raw
count, sumw2, effective statistics, process efficiency relative to that context,
all-MC fractions and LF/c/b non-QCD fractions. These candidates do not choose
a working point. Fixed-process shapes use ttLF/ttc/ttb/QCD, no extra QCD cut,
and ttHZ > 0.30/0.40/0.50/0.60/0.70/0.80/0.90 plus no-cut. They compare
regressed mass and actual mSD (50-200 GeV, 5 GeV/bin, from existing mass config)
and linear score_qcd (100 bins over [0,1]). Optional mSD is skipped if uncached.
No redundant conditional shape set or self-truncated ttHZ shape set is added.
Shapes retain signed bins, normalize within the displayed range and show
normalized-cut/normalized-uncut ratios, not efficiencies. Per-bin Neff < 10
is recorded as a warning, not a cut; ratios have no independent-sample errors.

Public outputs under `plots/ttHZ_process_diagnostics/` are:

- `ttHZ_score__process_contributions__{baseline,qcd_lt_0p01}__sidebands_blinded.png`
- `ttHZ_cut__cumulative_process_fractions.png` and its `__qcd_lt_0p01.png` counterpart
- `{ttLF,ttc,ttb,qcd}__{regressed_mass_generic,msoftdrop,score_qcd}__ttHZ_cut_shape.png`

Summaries are `summaries/ttHZ_process_diagnostics.{json,txt}` (MC-only adds
`__mc_only`). Authorized unblinded plots and summaries instead live under
`plots/qcd_data_mc/private_unblinded/ttHZ_process_diagnostics/` (summaries in
its `summaries/` subdirectory); all private directories retain 0700 and verified
EOS ACL restrictions. No blinded observed mass-window counts enter public
summaries. The configured MC remains incomplete (single top and some ttV/ttH
coverage missing); SF decomposition/systematic limitations are inherited from
the QCD Data/MC workflow, without fitting normalization to observations.

### V5 QCD process diagnostics

`--only qcd-process-diagnostics` is an opt-in, cache-only baseline diagnostic.
It never applies the nominal QCD veto, ttHZ threshold, mass window or flavour
tagging. It is not included in a default full run and changes neither V4 nor 1L.

```bash
# Data/MC uses the same mass sidebands for both populations; MC shapes stay mass-inclusive.
python scripts/run_nn_study.py --config config/nn_study/nn_study_2024_0l_v5.json --from-cache --only qcd-process-diagnostics --data-blinding sidebands

# Only after collaboration authorization; all outputs go under the protected private tree.
python scripts/run_nn_study.py --config config/nn_study/nn_study_2024_0l_v5.json --from-cache --only qcd-process-diagnostics --data-blinding unblinded --allow-unblinded-data

# No data/cache/trigger access; distinct MC-only summary filename.
python scripts/run_nn_study.py --config config/nn_study/nn_study_2024_0l_v5.json --from-cache --only qcd-process-diagnostics --qcd-process-mc-only
```

Process groups are disjoint: only the `TTto*/TTTo*/TTBBto*` sample family
(including BBDPS, with existing cache stitching) is split into `ttLF`,
`ttc = ttcj+ttcc+tt2c`, and `ttb = ttbj+ttbb+tt2b` fine truth.
QCD multijet is identified by `QCD-`/`QCD_` sample names, independently of
Wto2Q/Zto2Q/WJets/ZJets/DY (`Vjets`). Originating ttH, ttZ and single-top
(`ST_`, `ST-`, `TBbarQ`, `TbarBQ`) samples are separate. All remaining events,
including unmatched ttbar truth, enter `Other non-QCD`; actual sample lists
and absent groups are recorded. Single top and some ttV/ttH coverage remain
missing in the current cache: the prediction is explicitly incomplete.

The process-decomposed Data/MC plot reuses the existing 60 bins over
`log10(score_qcd) = [-6,0]`, signed physical weights, trigger overlap audit,
Data errors and both Data/nonQCD and Data/allMC ratios. No individual-process
closure ratio is calculated. The plotted single-process curves are expected
yields, not independently normalized shapes. Nonpositive log-y bins are
masked for display only and retain their signed values in the summary.

`qcd_data_mc.process_diagnostics.qcd_thresholds` defaults to
`[0.01,0.05,0.095,0.15,0.255]`, always compared with an uncut reference.
These are diagnostic candidates, not final working points. For each of ttLF,
ttc and ttb the MC-only shape plots vary only this strict QCD upper cut:
`score_ttHZ` has 50 bins over [0,1] (`score_bins`); regressed mass and optional
mSD reuse `regressed_mass_fine_binning.mass_range/mass_bin_width` (50-200 GeV,
5 GeV). mSD is read only if already cached, never substituted by regressed mass.
Each curve is divided by its positive in-range signed sumw, with negative bins
retained on linear y axes. The ratio is **normalized cut shape / normalized
uncut shape**, not kept/uncut efficiency. Only central ratios are drawn because
the samples overlap; sumw2 and effective statistics are saved. Nonpositive
normalizations/denominators produce explicit nulls, not epsilon replacements.

Public sideband outputs live in `plots/qcd_process_diagnostics/`:
`qcd_score__process_contributions__baseline__sidebands_blinded.png` and
`{ttLF,ttc,ttb}__{score_ttHZ,regressed_mass_generic,msoftdrop}__qcd_cut_shape.png`.
Summaries are `summaries/qcd_process_diagnostics.{json,txt}` (MC-only adds
`__mc_only`). They record full-baseline MC composition at each cut, per-bin
contributions, exact samples, weights, flows, nonpositive/empty bins and the
separate Data/MC selection. Private unblinded plots/summaries instead live in
`plots/qcd_data_mc/private_unblinded/qcd_process_diagnostics/`, using the same
0700 and verified EOS ACL protection as the existing unblinded workflow.

Both existing V5 MC cache and dedicated QCD-score data histogram cache are
reused without schema changes. The data cache must match source files,
trigger definition, binning and blinding; the mass-only data cache cannot
substitute for it. Missing/stale data cache skips the Data/MC plot but retains
MC shapes and prints an explicit preparation command. It never scans data
ROOT automatically. To prepare/refresh data explicitly, use the existing
workflow below with `--qcd-data-mc-selection baseline --refresh-qcd-data-cache`
and the matching blinding flags. This preparation reads data ROOT and also
regenerates the original baseline plot. No normalization is fitted to Data;
SF decomposability and incomplete-background limitations are unchanged.

### V5 QCD-score real Data/MC diagnostic

Run this separately from the MC-only QCD scan. The default creates both baseline
and `score_ttHZ >= 0.70` plots, with **no QCD-score cut**, no flavour categories,
and no postproc AR/VR/SR/CR selection. Reference lines at 0.01/0.095/0.255 are
annotations only (`qcd_data_mc.reference_thresholds`; use `[]` to hide them).

```bash
# Same mass sidebands for Data and MC: mass < 100 OR mass > 150 GeV.
python scripts/run_nn_study.py --config config/nn_study/nn_study_2024_0l_v5.json --from-cache --only qcd-data-mc --data-blinding sidebands

# Authorized private unblinding: no mass selection for either Data or MC.
python scripts/run_nn_study.py --config config/nn_study/nn_study_2024_0l_v5.json --from-cache --only qcd-data-mc --data-blinding unblinded --allow-unblinded-data
```

Use `--qcd-data-mc-selection baseline` or `tthz` to draw just one selection.
The histogram is 60 uniform bins of `log10(score_qcd)` from -6 to 0, with
expected yields, signed MC weights, Data statistical errors, both Data/nonQCD
and Data/allMC ratios, and an all-MC statistical band from sumw2. Zero,
negative, non-finite, underflow and overflow scores are reported in JSON.
Invalid ratio denominators are masked and counted; zero ratios are retained
in the summary but omitted on the logarithmic ratio axis.

Only originating QCD multijet samples belong to QCD. W/Z+jets remain non-QCD,
regardless of NN truth. TT stitching comes from the validated MC cache. The
current 39-sample V5 cache omits single top, additional ttV and inclusive ttH
non-bb beyond the dedicated ttHcc samples; available omitted directories are
listed in every summary. This is an incomplete prediction, not a closure fit.

This diagnostic alone uses `signed stored weight * lumi_fb * xsec_fb / gen_sumw`
with the current Pepper normalization and cross-section files. As inspected on
2026-10-29, Pepper uses **109.95 fb^-1**; existing NN studies/cache still use their
original luminosity and absolute weights. V5 process weights already contain
configured b-fragmentation, pileup, heavy-flavour tagging and trigger SFs. No
extra nominal SF was found in the V5 postprocessor; its score/category cuts are
not applied here. Individual corrections cannot be recovered from the cumulative
slim-cache weight. No systematic band or data-driven QCD scale factor is added.

Data come from V5 ParkingHH and JetMET. Pepper applies ParkingHH triggers first;
JetMET requires PFHT1050 and vetoes ParkingHH triggers. Each file is checked for
baseline process-stage provenance. An exact run/lumi/event audit removes repeats
within a stream and stops on any cross-stream overlap. Slim ROOT files have no
HLT branches, so the trigger decision relies on the process checkpoint and
inspected Pepper configuration, rather than re-evaluating HLT bits.

Sideband PNGs are in `plots/qcd_data_mc/`; corresponding JSON/TXT files are in
`summaries/qcd_data_mc/`. Filenames are
`qcd_score_data_mc__{baseline,ttHZ_ge_0p70}__sidebands_blinded.{png,json,txt}`.
Unblinded filenames end in `__unblinded` and all such PNGs, `summaries/` and
`cache/` reside under `plots/qcd_data_mc/private_unblinded/`, restricted to mode
0700 on the plot, summary and cache directories. On EOS, the workflow also
restricts inherited user grants through explicit read/browse denials and verifies
the effective ACL using the configured `private_eos_mgm`. This is required because
[EOS checks the direct parent and combines POSIX permissions with ACLs](https://eos-docs.web.cern.ch/diopside/manual/interfaces.html).
Unblinding requires the explicit CLI flag and collaboration permission;
outputs must remain private and must not be committed or published.

The MC cache is read without modification or MC ROOT access. Data are read once
per blinding mode into separate histogram caches: sidebands use
`cache/qcd_data_mc__sidebands.json`, unblinded data use the private directory's
`cache/data_histograms.json`. These are independent of the existing mass cache.
They fingerprint input files, streams/triggers, branches, bins, selection and
blinding mode. Repeated commands validate fingerprints and reuse histograms
without opening ROOT. Use `--refresh-qcd-data-cache` after data/settings change.
Sideband caches, logs and summaries never store signal-window observed counts.

### Prepared NN-study cache

For repeated studies, prepare one event-level cache containing every configured
score plus the union of analysis branches required by the enabled studies:

```bash
python scripts/run_nn_study.py \
  --config config/nn_study/nn_study_2024_0l_v2_predMass.json \
  --prepare-cache
```

The default payload is `<study.outdir>/cache/prepared_events.npz`, with
`prepared_events.metadata.json` beside it. The payload is an uncompressed NPZ:
this uses more space than compressed NPZ but avoids repeated decompression CPU
cost for interactive plotting. The metadata records the schema, stored arrays,
sample summaries, normalization, structural definition hash, discovered input
file list hash, event counts, and cache size.

All existing modes can then run without discovering or opening ROOT files:

```bash
python scripts/run_nn_study.py \
  --config config/nn_study/nn_study_2024_0l_v2_predMass.json \
  --from-cache \
  --only qcd-score-scan

python scripts/run_nn_study.py \
  --config config/nn_study/nn_study_2024_0l_v2_predMass.json \
  --from-cache \
  --only mass-sculpting

python scripts/run_nn_study.py \
  --config config/nn_study/nn_study_2024_0l_v2_predMass.json \
  --from-cache
```

Use `--cache-path PATH` to share a cache with an overridden output directory.
`--max-files-per-sample` is part of the cache definition, so it must match
between prepare and reuse. Re-running `--prepare-cache` reuses a compatible
payload after checking the discovered input file list; add `--force` to rebuild.

Changes to the input location/pattern, tree, event or sample selection, truth or
sample definitions, weight branch, luminosity, gen-sumw/xsec files, score branch
mapping, or required analysis branches invalidate the cache. Plot styling,
binning, thresholds (including `qcd_score_scan.reference_threshold`), scan-point
choices, plot groups, and output directory do not. `--from-cache` deliberately
does not stat or glob ROOT inputs; if a ROOT file is replaced in place under the
same filename, rebuild explicitly with `--prepare-cache --force`.

An lxplus 0L v2 smoke test with one valid file per sample selected 7,553 events
and produced a 1.85 MiB cache. Measured wall times were 23.35 s to prepare,
20.10 s for a direct-ROOT QCD scan versus 4.73 s from cache, and 22.05 s for a
direct-ROOT mass study versus 5.41 s from cache. These are smoke-test timings,
not full-production benchmarks.

The workflow writes per-class and auxiliary shape/expected-yield score PNGs, row/column
normalized confusion matrices, one pairwise ROC PNG per available signal truth
class, `pairwise_auc_matrix.png`, `nn_study_summary.json`, and
`nn_study_summary.txt`. Shape plots normalize each truth class to unit area.
Yield, confusion, and ROC/AUC products use:

```text
sample_norm = lumi_fb * xsec / gen_sumw
analysis_weight = sample_norm * abs(weight)
signed_bookkeeping_weight = sample_norm * weight
```

### Training-weight diagnostics

Both configs enable an independent diagnostic mode:

```bash
python scripts/run_nn_study.py \
  --config config/nn_study/nn_study_2024_1l_v1.json \
  --only weighting-diagnostics

python scripts/run_nn_study.py \
  --config config/nn_study/nn_study_2024_0l_v1.json \
  --only weighting-diagnostics
```

This mode reads only the persisted multiclass scores, truth and stitching
branches, raw event weight, and the configured training reweight variables
`MET_pt` and `MET_phi`. It writes:

- `confusion_truth__analysis_weighted.png` for
  `P(predicted class | truth class)` using the physical analysis weight
- `confusion_truth__unweighted.png` using one entry per event
- `confusion_truth__class_balanced.png`, where each truth class is rescaled to
  unit total analysis weight
- `confusion_pred__analysis_weighted.png` for the physical predicted-category
  composition `P(truth class | predicted class)`
- `pairwise_auc_matrix__{analysis_weighted,unweighted}.png`
- `summaries/weighting_diagnostics.{json,txt}` and
  `summaries/class_weight_comparison.{json,txt}`

The class-balanced truth matrix is expected to equal the analysis-weighted
truth matrix: row normalization cancels a class-wide scale. It is retained as
an explicit definition check and must not be called training-weighted.

The relevant standard implementation was traced through Weaver commit
`a57c362bb42891e7d7dc997fd802b4bd15d978c8`, immediately before model
deployment. The model-specific NanoTTH training checkout, command, network
config, and auto-generated YAML were not found locally. In the standard Weaver
path, class/bin sampling factors change DataLoader event multiplicities by
random acceptance and repetition. The sampling weight is not passed to the
default cross-entropy loss; accepted copies enter an unweighted loss that is
averaged over the batch. A model-specific custom loss cannot be excluded
without the missing network config.

For the configured single wide `MET_pt`/`MET_phi` bin, the deterministic
sampling score reduces to

```text
p_i = [class_weight[c] * abs(weight_i) / H[c]]
      / P99_training(class_weight[class(i)] * abs(weight_i) / H[class(i)])
```

where `H[c]` is the training-population sum of `abs(weight)` in class `c`.
With the default sampler, copies are accepted with probability
`min(p_i, 1)` and the per-fetch repeat count is stochastic and capped at 10.
Thus this is class-level flattening plus within-class `abs(weight)` sampling;
the expected class totals are proportional to the configured class weights
before clipping and fetch effects.

Exact training-effective contributions cannot be reconstructed from the
current NNeval ROOT files. The model-specific Weaver `.auto.yaml` reweight
histograms, exact training population and percentile, DataLoader fetch
partition, random seeds, and realized repeated indices are not available in
the model directory or ntuples. Therefore no file named `training_weighted`
is produced, and no class-balanced approximation is silently substituted.
The existing expected-yield, QCD scan, mass-sculpting, composition, and
physics ROC/AUC products continue to use `sample_norm * abs(weight)`.

### Score-cut significance scans

Both channels enable config-driven significance scans for the auxiliary
scores `score_ttX` and `score_ttLF`. The metric is strictly

```text
Z = S / sqrt(S + B)
```

For each curve, `S` is exactly one NN-study truth category (`ttHcc` or
`ttHbb`) and `B` is every other selected MC event. Thus ttHbb is background
for the ttHcc curve, ttHcc is background for the ttHbb curve, and all ttZ,
ttbar, QCD, and W/Z+jets contributions are also background. The weight for
both S and B is `sample_norm * abs(weight)`. No additional mass window is
applied beyond the current upstream/configured NN-study event population.

The configured scans are independent of the sparse mass-sculpting cuts:

- `score_ttX > cut`: 201 linear points over exactly `0 <= cut <= 1`
- `score_ttLF < cut`: 161 linear points over exactly `0 <= cut <= 0.8`
- 0L `score_qcd < cut`: the existing 121-point log scan over `1e-6` to `1`,
  augmented with the seven exact candidate thresholds

The no-score-cut baseline uses the full selected MC population before any
score requirement. In particular, `score_ttLF < 0.8` is not treated as the
uncut baseline. Scan maxima are diagnostics only and are never written back as
final working points.

All 0L/1L v1-v3 configs additionally define a shared significance region:

```json
"significance_mass_window": {
  "enabled": true,
  "branch": "TargetFatJet_regressed_mass_generic",
  "range": [100.0, 150.0]
}
```

The endpoints are inclusive. Existing inclusive significance scans and files
remain unchanged; each score also gets a second scan in which both the uncut
baseline and every score-cut point use only events satisfying
`100 <= TargetFatJet_regressed_mass_generic <= 150`. The mass-window plots are
named
`score_<name>__significance_s_over_sqrt_s_plus_b__mass_window_100_150.png`,
and their complete payload is stored under `mass_window_scans` in
`summaries/score_significance.json`.

Run only the ttX/ttLF scans with:

```bash
python scripts/run_nn_study.py \
  --config config/nn_study/nn_study_2024_1l_v1.json \
  --only score-significance
```

Outputs are
`plots/score_significance/score_tt{X,LF}__significance_s_over_sqrt_s_plus_b.png`
and `summaries/score_significance.{json,txt}`. The summaries store every scan
point's S, B, Z, relative significance, baseline, and numerical scan maximum.

For each signal/background pair, the discriminator is
`score_signal / (score_signal + score_background)`; a zero denominator maps
to 0.5. The reported AUC is the standard area of signal efficiency (TPR) versus
background efficiency (FPR), even though the displayed ROC axes are
`x = signal efficiency` and `y = background efficiency`.

The loader also retains `TargetFatJet_mass`, `TargetFatJet_msoftdrop`,
`TargetFatJet_regressed_mass_generic`, `TargetFatJet_regressed_mass_x2p`,
and `TargetFatJet_random_mass` during a full run.

The 1L config enables a config-driven mass-sculpting study of
`TargetFatJet_regressed_mass_generic`. It compares the uncut shape with:

- `score_ttX > 0.4, 0.5, 0.6, 0.7, 0.8, 0.85, 0.9`
- `score_ttLF < 0.01, 0.02, 0.05, 0.1`

The configs produce each scan for five populations: all selected MC, the
label-combined ttHcc sample, the label-combined ttHbb sample, the label-combined
ttZ sample, and all remaining configured background samples after excluding
those three labels. The three physics populations are kept separate. Curves use
`sample_norm * abs(weight)` and are independently
normalized to unit density over the plotted range. The range uses the weighted
`0.5%` and `99.5%` mass quantiles plus 4% padding, with 45 equal-width bins.
Each plot includes an uncut reference and a lower panel showing the retained
fraction per mass bin. Machine-readable and text diagnostics are written to
`summaries/mass_sculpting_summary.{json,txt}`.

Run only this study, without loading unrelated score/analysis branches or
computing score plots, confusion matrices, ROC curves, or AUCs:

```bash
python scripts/run_nn_study.py \
  --config config/nn_study/nn_study_2024_1l_v1.json \
  --only mass-sculpting
```

The 0L config runs the same `score_ttX` and `score_ttLF` scans and additionally
runs `score_qcd < 0.0001, 0.0005, 0.001, 0.005, 0.01, 0.05, 0.1`.

The `mass_sculpting.populations` entries support independent `samples`,
`sample_labels`, and `truth_categories` filters, plus corresponding exclusion
fields for sample-level complements.
Non-default populations are appended to output
filenames, for example
`mass_sculpting__TargetFatJet_regressed_mass_generic__score_ttX__ttHcc_sample.png`.
Together with `variables` and `scans`, this allows later category-specific or
0L extensions without adding a new script. Direct mode reads the selected ROOT
events; after `--prepare-cache`, use `--from-cache --only mass-sculpting` to
avoid that repeated ROOT scan.

Both configs set `study.sample_file_pattern` to
`{input_location}/{name}/*.root`; this global template replaces per-sample
`files` entries. For a future prediction production with the same directory
layout, update only `study.input_location`, `normalization.gen_sumw_file`, and
the desired `study.outdir`. Sample rows only define dataset names, labels, and
optional stitching selections.

The 0L config also enables a dedicated QCD-score working-point scan using the
actual `score_qcd` branch and the cut direction `score_qcd < cut`. It applies
no extra `nJet` requirement: the population is the same configured MC sample
set after the existing per-sample stitching and empty NN-study selection. The
named candidate thresholds are `0.0001, 0.0005, 0.001, 0.005, 0.01, 0.05,
0.1`, supplemented by a fine log-spaced scan from `1e-6` to `1`.

The main groups are `ttHcc`, QCD truth (`n_gentop == 0`), and `tt+X = ttLF +
ttcj + ttcc + tt2c + ttbj + ttbb + tt2b`. Consequently, the QCD truth group
also contains selected `Wto2Q`/`Zto2Q` sample events with `n_gentop == 0`.
Expected yields and efficiencies use `sample_norm * abs(weight)`. The current
scan is MC-only; data files are not mixed into normalized expected yields.

Run only the QCD-score scan, without regular score, confusion, ROC/AUC, or
mass-sculpting products:

```bash
python scripts/run_nn_study.py \
  --config config/nn_study/nn_study_2024_0l_v1.json \
  --only qcd-score-scan
```

It writes QCD-scan PNG diagnostics under `plots/qcd_score_scan/` and the complete
fine scan plus candidate table to `summaries/qcd_score_scan.{json,txt}`. The
diagnostics include weighted score/yield curves, ttHcc and QCD efficiencies,
QCD rejection, QCD/tt+X, a ROC-like working-point curve, and relative
`S/sqrt(B)` for `B=QCD` and `B=QCD+tt+X`. These significance values are
diagnostics only and do not select a working point automatically.

The same QCD workflow additionally writes
`plots/qcd_score_scan/qcd_cut_scan__significance_s_over_sqrt_s_plus_b.png`.
It contains separate ttHcc and ttHbb `S/sqrt(S+B)` curves using the
truth-category/everything-else definitions above, marks the seven configured
candidate cuts, and annotates each numerical scan maximum. The existing
QCD-scan JSON/text summary records the full curves, candidate-point S/B/Z, true
uncut baselines, and best-point metadata.

The shared `significance_mass_window` also applies to the 0L QCD
`S/sqrt(S+B)` scan without changing the inclusive QCD yield/efficiency plots.
Its additional output is
`plots/qcd_score_scan/qcd_cut_scan__significance_s_over_sqrt_s_plus_b__mass_window_100_150.png`.
The QCD summary records window-selected event counts, inclusive boundaries,
the full log scan, both signal definitions, and all seven exact candidate-cut
S/B/Z values under
`scan.score_significance_s_over_sqrt_s_plus_b_mass_window`.

The additional `qcd_score_distribution.png` compares independently normalized
weighted shapes for `ttHcc`, `tt+light`, `tt+>=1c`, `tt+>=1b`, and QCD using
logarithmic bins in the linear `score_qcd` value. Its vertical line and shaded
high-score rejected region are controlled only by
`qcd_score_scan.reference_threshold`; this is a visualization reference, not
a chosen final cut. `qcd_score_distribution__yield.png` provides the same
grouping without unit normalization.

## Environment

Clone the repository and set up your working environment:

```bash
git clone git@github.com:Waldeinsamkeit123/tthcc_an.git
cd tthcc_an
```

If you already use an alias like:

```bash
alias LCG108='source /cvmfs/sft.cern.ch/lcg/views/LCG_108/x86_64-el9-gcc15-opt/setup.sh'
```

then just run `LCG108` before launching the script.

For the boosted-study workflow, the minimal fallback Python dependencies are
listed in `requirements.txt`.

For the event-BDT prototype, the recommended environment is still `LCG108`,
because it provides the extra ML dependencies that the prototype expects:

- `xgboost`
- `scikit-learn`

## Signal Trigger-Efficiency Study

The trigger-efficiency workflow studies AK8/PFHT HLT paths on signal-only
Pepper ntuples where the baseline, mass-window, and fatjet-tagging selections
have already been applied upstream.

Run it with:

```bash
LCG108
cd /eos/user/h/hanw/ttHcc/tthcc_an

python scripts/run_trigger_efficiency.py \
  --config config/trigger_efficiency/signal_2024_hlt_v1.json
```

The default config uses only:

- `ttHbb`: `/eos/user/h/hanw/ttHcc/pepper_data/2024/HLT_v1_events/TTH-Hto2B_Par-M-125_TuneCP5_13p6TeV_powheg-pythia8`
- `ttHcc`: `/eos/user/h/hanw/ttHcc/pepper_data/2024/HLT_v1_events/TTH-Hto2C_Par-M-125_TuneCP5_13p6TeV_powheg-pythia8`

The denominator is the weighted signal yield in each x-axis bin after the
upstream Pepper baseline. The numerator is the same yield with the given HLT
path passing. The analysis weight is:

```text
sample_norm = lumi_fb * xsec / gen_sumw
analysis_weight = sample_norm * abs(weight)
```

The workflow produces efficiency curves versus:

- `TargetFatJet_pt`
- `genhiggs_pt`

Each plot overlays exactly two curves: `ttHbb` and `ttHcc`. The configured HLT
paths are grouped into:

- `ak8_inclusive`
- `ak8_softdrop`
- `ak8_pnetbb`
- `pfht_multijet_pnet`
- `or_summary`

Outputs are written under `outputs/trigger_efficiency_signal_2024_hlt_v1/`:

- `tables/trigger_efficiencies.csv`
- `summary.json`
- `plots/eff_vs_TargetFatJet_pt__*.png`
- `plots/eff_vs_genhiggs_pt__*.png`

For a quick validation run:

```bash
python scripts/run_trigger_efficiency.py \
  --config config/trigger_efficiency/signal_2024_hlt_v1.json \
  --max-files-per-sample 1 \
  --outdir outputs/trigger_efficiency_signal_2024_hlt_v1_smoke
```
