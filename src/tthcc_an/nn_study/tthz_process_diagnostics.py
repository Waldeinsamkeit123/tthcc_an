from __future__ import annotations

from dataclasses import replace
import json
from pathlib import Path
import shlex

import matplotlib.pyplot as plt
import mplhep as hep
import numpy as np

from tthcc_an.nn_study.cache import load_nn_cache, validate_nn_cache
from tthcc_an.nn_study.plotting import _save, _setup_style
from tthcc_an.nn_study.qcd_data_mc import (
    _mc_coverage, _data_histograms, _mc_weights, _nullable, _output_paths, _plot,
    _ratios, _restrict_private_directory, _selection_masks, _settings, _tthz_contexts,
)
from tthcc_an.nn_study.qcd_process_diagnostics import (
    MSD, _cut_compositions, _plot_shape, _process_groups, _score_histograms, _shape_study,
)
from tthcc_an.nn_study.reporting import write_json, write_text


def _tthz_settings(config):
    settings = config.qcd_data_mc.get("tthz_process_diagnostics")
    if settings is None:
        raise ValueError("tthz-process-diagnostics is not configured for this study.")
    for key in ("thresholds", "shape_thresholds"):
        values = settings[key]
        if not values or values != sorted(set(values)) or any(not 0 <= x < 1 for x in values):
            raise ValueError(f"{key} must be unique, increasing and in [0,1).")
    cut = settings["conditional_qcd_cut"]
    if cut is not None and not 0 < cut <= 1:
        raise ValueError("Conditional QCD threshold must be in (0,1] or null.")
    for key in ("score_bins", "qcd_shape_bins"):
        if int(settings[key]) != settings[key] or settings[key] <= 0:
            raise ValueError(f"{key} must be a positive integer.")
    low, high = map(float, config.regressed_mass_fine_binning["mass_range"])
    width = float(config.regressed_mass_fine_binning["mass_bin_width"])
    if not np.isfinite(low + high + width) or low >= high or width <= 0:
        raise ValueError("Invalid mass binning.")
    count = (high - low) / width
    if not np.isclose(count, round(count)):
        raise ValueError("Mass range must contain an integer number of bins.")
    return settings, np.linspace(0, 1, int(settings["score_bins"]) + 1), np.linspace(low, high, round(count) + 1)


def _paths(config, blinding, mc_only):
    root = config.outdir / "plots" / "ttHZ_process_diagnostics"
    summaries = config.outdir / "summaries"
    cache = config.outdir / "cache" / "tthz_data_mc__sidebands.json"
    if not mc_only and blinding == "unblinded":
        private, _, _ = _output_paths(config, blinding)
        root = private / "ttHZ_process_diagnostics"
        summaries = root / "summaries"
        cache = private / "cache" / "tthz_data_histograms.json"
        for directory in (root, summaries):
            _restrict_private_directory(directory, config.qcd_data_mc)
    return root, summaries, cache


def _plot_fractions(path, rows, definitions, context_label, config, note="Incomplete MC prediction"):
    _setup_style()
    fig, ax = plt.subplots(figsize=(10, 6.5), dpi=150)
    thresholds = [row["tthz_threshold"] for row in rows[1:]]
    x = [thresholds[0] - .08, *thresholds]
    for key, definition in definitions.items():
        if definition["status"] != "present":
            continue
        values = np.asarray([row["groups"][key]["fraction_allMC"] for row in rows], dtype=float)
        ax.plot(x, values, marker="o", markersize=3, color=definition["color"], label=definition["label"])
    ax.set_xticks(x, ["No cut", *[f"{t:g}" for t in thresholds]], rotation=45)
    ax.set_xlabel("score_ttHZ > threshold")
    ax.set_ylabel("Fraction of included MC yield")
    ax.legend(ncol=3, fontsize=9, frameon=False, loc="upper right")
    ax.text(.02, .97, context_label + "\n" + note, transform=ax.transAxes, va="top", fontsize=10)
    ax.margins(y=.3)
    ax.grid(alpha=.2)
    hep.cms.label(data=False, llabel="Simulation", ax=ax, year=config.year, com=config.energy_tev, fontsize=15)
    fig.subplots_adjust(left=.13, right=.97, bottom=.18, top=.90)
    _save(fig, path)


def _shape_statistics(study):
    reference = np.asarray(study["curves"][0]["normalized"], dtype=float)
    for curve in study["curves"]:
        sumw, sumw2 = np.asarray(curve["sumw"]), np.asarray(curve["sumw2"])
        effective = np.full(sumw.shape, np.nan)
        np.divide(sumw ** 2, sumw2, out=effective, where=sumw2 > 0)
        curve["bin_effective_events"] = _nullable(effective)
        curve["low_effective_statistics_bins"] = np.flatnonzero((sumw2 > 0) & (effective < 10)).tolist()
        difference = np.abs(np.asarray(curve["normalized"], dtype=float) - reference)
        curve["max_abs_bin_probability_difference"] = float(np.max(difference)) if np.all(np.isfinite(difference)) else None
    study["low_statistics_definition"] = "Populated bins with (sumw)^2/sumw2 < 10; diagnostic warning, not a selection"


def run_tthz_process_diagnostics(*, config, mc_cache_path, blinding="sidebands",
                                 allow_unblinded=False, mc_only=False, refresh_data_cache=False):
    options, _ = _settings(config, blinding, allow_unblinded)
    settings, score_edges, mass_edges = _tthz_settings(config)
    if mc_only and (refresh_data_cache or blinding != "sidebands" or allow_unblinded):
        raise ValueError("MC-only ttHZ diagnostics do not access or unblind data.")
    cache_config = replace(config, analysis_branches=[b for b in config.analysis_branches if b != MSD])
    metadata = validate_nn_cache(config=cache_config, cache_path=mc_cache_path, check_input_files=False)
    columns = metadata["stored_arrays"]["analysis_columns"]
    mass_branch = config.regressed_mass_branch
    extra_mass = config.regressed_mass_fine_binning.get("additional_mass_branch")
    branches = [mass_branch] + ([extra_mass] if extra_mass else []) + ([MSD] if MSD in columns else [])
    dataset, metadata = load_nn_cache(config=cache_config, cache_path=mc_cache_path,
                                      score_names=["qcd", "ttHZ"], analysis_branches=branches)
    weights, qcd, vjets, samples, lumi = _mc_weights(config, dataset, options)
    masks, definitions = _process_groups(config, dataset, qcd, vjets)
    coverage = _mc_coverage(config, samples)
    plot_dir, summary_dir, data_path = _paths(config, blinding, mc_only)
    data, data_status = None, {"status": "not_requested"}
    if not mc_only:
        command = (f"python scripts/run_nn_study.py --config {shlex.quote(str(config.config_path))} "
                   f"--outdir {shlex.quote(str(config.outdir))} --cache-path {shlex.quote(str(mc_cache_path))} "
                   "--from-cache --only tthz-process-diagnostics "
                   f"--data-blinding {blinding} --refresh-tthz-data-cache")
        if blinding == "unblinded":
            command += " --allow-unblinded-data"
        try:
            data = _data_histograms(config, options, score_edges, blinding, data_path, refresh_data_cache,
                                    cache_only=not refresh_data_cache, score_name="ttHZ")
            data_status = {"status": "prepared" if refresh_data_cache else "reused_validated_cache", "path": str(data_path)}
        except (FileNotFoundError, ValueError) as error:
            if refresh_data_cache:
                raise
            data_status = {"status": "unavailable", "reason": str(error), "prepare_command": command}
            print(f"ttHZ Data/MC plots skipped: {error}\nPrepare explicitly with: {command}", flush=True)
    score = np.asarray(dataset.scores["ttHZ"])
    contexts, plots = {}, []
    for name, context in _tthz_contexts(dataset.scores["qcd"], options).items():
        cut = None if name == "baseline" else settings["conditional_qcd_cut"]
        label = "Baseline; no QCD cut" if cut is None else f"score_qcd < {cut:g} (diagnostic)"
        rows = _cut_compositions(score, weights, masks, settings["thresholds"], direction=">", selection=context)
        for row in rows:
            if row["allMC"]["sumw"] > 0:
                np.testing.assert_allclose(sum(s["fraction_allMC"] for s in row["groups"].values()), 1, rtol=1e-9, atol=1e-9)
        histograms = _score_histograms(score, weights, masks, context, score_edges, logarithmic=False)
        suffix = "" if name == "baseline" else "__" + name
        path = plot_dir / f"ttHZ_cut__cumulative_process_fractions{suffix}.png"
        _plot_fractions(path, rows, definitions, label, config, note=coverage["mc_coverage_label"])
        plots.append(str(path))
        entry = {"label": label, "qcd_cut": cut, "tthz_histogram_cut": None,
                 "mc_selection": "process-stage baseline, no mass/flavour cut; optional QCD condition only",
                 "score_histograms": histograms, "cumulative_scan": rows, "fraction_plot": str(path), "data_mc": None}
        if data is not None:
            selected = context & _selection_masks(score, dataset.analysis_columns[mass_branch], options, blinding)["baseline"]
            hists = _score_histograms(score, weights, masks, selected, score_edges, logarithmic=False)
            observed = np.asarray(data["histograms"][name]["sumw"])
            ratios = {}
            for key in ("nonQCD_MC", "allMC"):
                ratio, error, band, valid = _ratios(observed, np.asarray(hists[key]["sumw"]), np.asarray(hists[key]["sumw2"]))
                ratios[key] = {"values": _nullable(ratio), "data_stat_error": _nullable(error),
                               "mc_relative_stat": _nullable(band), "invalid_bins": np.flatnonzero(~valid).tolist(),
                               "nonpositive_ratio_bins_omitted_on_log_axis": np.flatnonzero(valid & (ratio <= 0)).tolist()}
            low, high = options["blind_mass_range"]
            summary = {"mc_coverage_label": coverage["mc_coverage_label"], "blinding": blinding, "mass_branch": mass_branch, "selection_label": label, "score_bin_edges": score_edges.tolist(),
                       "mass_selection_label": (f"Mass sidebands only ({low:g}-{high:g} GeV excluded)" if blinding == "sidebands"
                                                else "PRIVATE: mass-inclusive, unblinded"),
                       "mass_selection": f"mass < {low:g} OR mass > {high:g}" if blinding == "sidebands" else "none",
                       "score_selection_label": "no ttHZ cut", "tthz_cut": None, "qcd_cut": cut, "flavour_cut": None,
                       "data_counts": observed.tolist(), "data_error": "sqrt(N), Pepper convention",
                       "data_score_quality": data["histograms"][name]["score_quality"],
                       "reference_thresholds": [], "luminosity_fb": lumi, **hists, "ratios": ratios}
            blind_tag = "sidebands_blinded" if blinding == "sidebands" else "unblinded"
            path = plot_dir / f"ttHZ_score__process_contributions__{name}__{blind_tag}.png"
            _plot(path, summary, replace(config, lumi_fb=lumi), process_curves=[
                {**hists[key], **definitions[key]} for key in masks if definitions[key]["status"] == "present"])
            summary["plot"] = str(path)
            plots.append(str(path))
            entry["data_mc"] = summary
        contexts[name] = entry
    shapes = {}
    variables = [(mass_branch.removeprefix("TargetFatJet_"), dataset.analysis_columns[mass_branch], mass_edges, config.regressed_mass_label),
                 ("score_qcd", dataset.scores["qcd"], np.linspace(0, 1, int(settings["qcd_shape_bins"]) + 1), "score_qcd")]
    if extra_mass:
        variables.append((extra_mass.removeprefix("TargetFatJet_"), dataset.analysis_columns[extra_mass],
                          mass_edges, "Target FatJet regressed mass (x2p) (GeV)"))
    if MSD in branches:
        variables.append(("msoftdrop", dataset.analysis_columns[MSD], mass_edges, "TargetFatJet soft-drop mass [GeV]"))
    for process in ("ttLF", "ttc", "ttb", "QCD_multijet"):
        shapes[process] = {}
        if not np.any(masks[process]):
            shapes[process]["status"] = "absent_from_cached_population; no plot produced"
            continue
        for name, values, edges, label in variables:
            study = _shape_study(np.asarray(values), score, weights, masks[process], edges,
                                 settings["shape_thresholds"], direction=">")
            _shape_statistics(study)
            stem = "qcd" if process == "QCD_multijet" else process
            path = plot_dir / f"{stem}__{name}__ttHZ_cut_shape.png"
            _plot_shape(path, study, definitions[process]["label"], label, config, lumi, score_name="ttHZ")
            study["plot"] = str(path)
            shapes[process][name] = study
            plots.append(str(path))
    payload = {
        "schema_version": 1, "operation": "tthz-process-diagnostics", "data_status": data_status,
        "blinding": None if mc_only else blinding, "score_branch": "score_ttHZ", "direction": ">",
        "thresholds": [None, *settings["thresholds"]], "shape_thresholds": [None, *settings["shape_thresholds"]],
        "thresholds_are_final_wp": False, "score_bin_edges": score_edges.tolist(), "xscale": "linear",
        "process_definitions": definitions,
        "source_grouping": "TTto*/TTTo*/TTBBto* family intersected with fine ttLF/c/b truth; ttH*, ttZ* and ST_/ST-/TBbarQ/TbarBQ/TWminus/TbarWplus by source; QCD-/QCD_ multijet only; W/Z+jets (hadronic, leptonic and invisible) are Vjets; all remaining events are Other non-QCD",
        "sum_definitions": "nonQCD_MC = all groups except QCD_multijet; allMC = nonQCD_MC + QCD_multijet; disjoint, exhaustive",
        "included_samples": samples, **coverage,
        "mc_weight": "signed stored process weight * lumi_fb * xsec_fb / gen_sumw; no data normalization",
        "weight_provenance": options["weight_provenance"], "correction_limitations": options["correction_limitations"],
        "luminosity_fb": lumi, "normalization_config": options["normalization_config"],
        "xsec_file": options["xsec_file"], "gen_sumw_file": config.gen_sumw_file,
        "mc_cache": str(mc_cache_path), "mc_cache_definition_hash": metadata["definition_hash"],
        "data_provenance": None if data is None else {"definition": data["definition"], "overlap_checks": data["overlap_checks"]},
        "contexts": contexts, "shapes": shapes,
        "shape_selection": "Full process-stage baseline MC; only ttHZ lower cut varied; no QCD/mass/flavour cut",
        "composition_selection": "Mass-inclusive MC in each context, independent of data blinding",
        "msoftdrop_status": "included" if MSD in branches else "not stored; skipped without rebuilding cache",
        "plots": plots, "plot_directory": str(plot_dir), "summary_directory": str(summary_dir),
    }
    json.dumps(payload, allow_nan=False)
    stem = "ttHZ_process_diagnostics" + ("__mc_only" if mc_only else "")
    json_path = summary_dir / f"{stem}.json"
    write_json(json_path, payload)
    lines = ["ttHZ process diagnostics: " + coverage["mc_coverage_label"] + "; no closure fit or chosen working point",
             payload["mc_weight"], "Data status: " + json.dumps(data_status),
             "Definitions: " + json.dumps(definitions), "Missing/limitations: " + "; ".join(coverage["missing_processes"] + options["correction_limitations"]),
             "Data and MC share the stated blinding mask in Data/MC panels; MC-only compositions and shapes retain mass SR.",
             "context ttHZ_cut process events sumw efficiency fraction_allMC fraction_nonQCD sumw2 Neff"]
    for name, entry in contexts.items():
        for row in entry["cumulative_scan"]:
            for key, stats in row["groups"].items():
                lines.append(f"{name} {row['tthz_threshold']} {key} {stats['events']} {stats['sumw']:.9g} "
                             f"{stats['weighted_efficiency']} {stats['fraction_allMC']} {row['fractions'].get(key + '/nonQCD_MC')} "
                             f"{stats['sumw2']:.9g} {stats['effective_events']}")
    lines.append("process variable ttHZ_cut events sumw efficiency sumw2 Neff normalization_range low_Neff_bins")
    for process, studies in shapes.items():
        for variable, study in studies.items():
            if variable == "status":
                lines.append(f"{process}: {study}")
                continue
            for curve in study["curves"]:
                stats = curve["selected_statistics"]
                lines.append(f"{process} {variable} {curve['tthz_threshold']} {stats['events']} {stats['sumw']:.9g} "
                             f"{curve['weighted_efficiency']} {stats['sumw2']:.9g} {stats['effective_events']} "
                             f"{curve['normalization_range']} {curve['low_effective_statistics_bins']}")
    lines.append("Signed bins, flows, shape ratios (not efficiencies), Data/MC tables and masked bins: see companion JSON.")
    text_path = json_path.with_suffix(".txt")
    write_text(text_path, "\n".join(lines) + "\n")
    return {"operation": "tthz-process-diagnostics", "plots": plots,
            "summaries": [str(json_path), str(text_path)], "data_status": data_status}
