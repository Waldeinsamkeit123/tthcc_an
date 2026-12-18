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
    _mc_coverage, _data_histograms, _histogram, _mc_weights, _nullable, _output_paths,
    _plot, _ratios, _restrict_private_directory, _selection_masks, _settings,
)
from tthcc_an.nn_study.reporting import write_json, write_text

MSD = "TargetFatJet_msoftdrop"
TT_TRUTHS = {"ttLF": ["ttLF"], "ttc": ["ttcj", "ttcc", "tt2c"],
             "ttb": ["ttbj", "ttbb", "tt2b"]}
GROUPS = {
    "ttLF": ("tt+LF", "blue"), "ttc": ("tt+>=1c", "#74ADD1"),
    "ttb": ("tt+>=1b", "darkgreen"), "QCD_multijet": ("QCD multijet", "black"),
    "Vjets": ("V+jets", "goldenrod"), "ttH": ("ttH", "orangered"),
    "ttZ": ("ttZ", "crimson"), "single_top": ("Single top", "tab:purple"),
    "other": ("Other non-QCD", "gray"),
}


def _process_groups(config, dataset, qcd, vjets):
    names = [row["name"] for row in dataset.sample_summaries]
    source_groups = []
    for name in names:
        lower = name.lower()
        if lower.startswith(("ttto", "ttbbto")):
            source_groups.append("ttbar")
        elif lower.startswith("tth"):
            source_groups.append("ttH")
        elif lower.startswith("ttz"):
            source_groups.append("ttZ")
        elif lower.startswith(("st_", "st-", "tbbarq", "tbarbq", "twminus", "tbarwplus")):
            source_groups.append("single_top")
        else:
            source_groups.append("other")
    source = np.asarray(source_groups)[dataset.sample_index]
    masks = {key: np.zeros(dataset.sample_index.shape, dtype=bool) for key in GROUPS}
    masks["QCD_multijet"], masks["Vjets"] = qcd.copy(), vjets.copy()
    truth_indices = {truth.name: index for index, truth in enumerate(config.truth_categories)}
    for key, truths in TT_TRUTHS.items():
        masks[key] = (source == "ttbar") & np.isin(dataset.truth_index, [truth_indices[t] for t in truths])
    for key in ("ttH", "ttZ", "single_top"):
        masks[key] = source == key
    assigned = np.sum([mask for key, mask in masks.items() if key != "other"], axis=0)
    if np.any(assigned > 1):
        raise ValueError("Overlapping process groups.")
    masks["other"] = assigned == 0
    definitions = {}
    for key, mask in masks.items():
        definitions[key] = {
            "label": GROUPS[key][0], "color": GROUPS[key][1],
            "truth_categories": TT_TRUTHS.get(key),
            "samples_with_events": [names[i] for i in np.unique(dataset.sample_index[mask])],
            "raw_events": int(np.sum(mask)),
            "status": "present" if np.any(mask) else "absent_from_cached_population",
        }
    definitions["other"]["ttbar_events_outside_flavour_groups"] = int(np.sum(masks["other"] & (source == "ttbar")))
    return masks, definitions


def _stats(weights):
    sumw, sumw2 = float(np.sum(weights)), float(np.sum(weights ** 2))
    return {"events": int(weights.size), "sumw": sumw, "sumw2": sumw2,
            "effective_events": sumw * sumw / sumw2 if sumw2 > 0 else None,
            "effective_events_status": "defined" if sumw2 > 0 else "zero_sumw2"}


def _fraction(numerator, denominator):
    return numerator / denominator if denominator > 0 else None


def _score_mask(score, threshold, direction="<"):
    if direction not in {"<", ">"}:
        raise ValueError("Score scan direction must be < or >.")
    if threshold is None:
        return np.ones(score.shape, dtype=bool)
    return np.isfinite(score) & ((score < threshold) if direction == "<" else (score > threshold))


def _cut_compositions(score, weights, masks, thresholds, *, direction="<", selection=None):
    baseline = np.ones(score.shape, dtype=bool) if selection is None else selection
    threshold_key = "qcd_threshold" if direction == "<" else "tthz_threshold"
    rows = []
    for threshold in [None, *thresholds]:
        keep = baseline & _score_mask(score, threshold, direction)
        groups = {key: _stats(weights[keep & mask]) for key, mask in masks.items()}
        nonqcd = _stats(weights[keep & ~masks["QCD_multijet"]])
        total = _stats(weights[keep])
        rows.append({threshold_key: threshold, "groups": groups, "nonQCD_MC": nonqcd, "allMC": total,
                     "fractions": {**{key + "/nonQCD_MC": _fraction(groups[key]["sumw"], nonqcd["sumw"])
                                       for key in TT_TRUTHS},
                                   **{key + "/allMC": _fraction(groups[key]["sumw"], total["sumw"])
                                      for key in ("QCD_multijet", "Vjets")}},
                     "undefined_fraction_policy": "null if denominator is nonpositive"})
        if direction == ">":
            for key, stats in groups.items():
                stats["weighted_efficiency"] = _fraction(stats["sumw"], rows[0]["groups"][key]["sumw"])
                stats["fraction_allMC"] = _fraction(stats["sumw"], total["sumw"])
                rows[-1]["fractions"][key + "/allMC"] = stats["fraction_allMC"]
    return rows


def _score_histograms(score, weights, masks, selection, edges, *, logarithmic=True):
    hists = {}
    for key, mask in {**masks, "nonQCD_MC": ~masks["QCD_multijet"],
                      "allMC": np.ones(score.shape, dtype=bool)}.items():
        keep = mask & selection
        hist = _histogram(score[keep], weights[keep], edges, logarithmic=logarithmic)
        hist["events"] = _histogram(score[keep], np.ones(np.sum(keep)), edges, logarithmic=logarithmic)["sumw"]
        values = np.asarray(hist["sumw"])
        hist["nonpositive_bins_omitted_on_log_axis"] = np.flatnonzero(values <= 0).tolist()
        hist["negative_bins"] = np.flatnonzero(values < 0).tolist()
        hist["empty_bins"] = np.flatnonzero(np.asarray(hist["events"]) == 0).tolist()
        hists[key] = hist
    for field in ("sumw", "sumw2"):
        np.testing.assert_allclose(np.sum([hists[k][field] for k in masks], axis=0),
                                   hists["allMC"][field], rtol=1e-9, atol=1e-6)
        np.testing.assert_allclose(np.asarray(hists["nonQCD_MC"][field]) + hists["QCD_multijet"][field],
                                   hists["allMC"][field], rtol=1e-9, atol=1e-6)
    return hists


def _shape_histogram(values, weights, edges):
    finite = np.isfinite(values)
    visible = finite & (values >= edges[0]) & (values <= edges[-1])
    counts = np.histogram(values[visible], bins=edges)[0]
    sumw = np.histogram(values[visible], bins=edges, weights=weights[visible])[0]
    sumw2 = np.histogram(values[visible], bins=edges, weights=weights[visible] ** 2)[0]
    total = float(np.sum(sumw))
    normalized = sumw / total if total > 0 else np.full(sumw.shape, np.nan)
    return {
        "sumw": sumw.tolist(), "sumw2": sumw2.tolist(), "events": counts.tolist(),
        "normalized": _nullable(normalized), "normalization_sumw": total,
        "normalization_status": "defined" if total > 0 else "nonpositive_sumw",
        "normalization_range": [float(edges[0]), float(edges[-1])],
        "empty_bins": np.flatnonzero(counts == 0).tolist(),
        "nonpositive_bins": np.flatnonzero(sumw <= 0).tolist(),
        "flows": {name: _stats(weights[mask]) for name, mask in {
            "underflow": finite & (values < edges[0]), "overflow": finite & (values > edges[-1]),
            "nonfinite": ~finite, "in_range": visible,
        }.items()},
    }


def _shape_study(values, score, weights, mask, edges, thresholds, *, direction="<"):
    before = _stats(weights[mask])
    curves = []
    for threshold in [None, *thresholds]:
        keep = mask & _score_mask(score, threshold, direction)
        stats = _stats(weights[keep])
        curves.append({("qcd_threshold" if direction == "<" else "tthz_threshold"): threshold, "selected_statistics": stats,
                       "weighted_efficiency": _fraction(stats["sumw"], before["sumw"]),
                       **_shape_histogram(values[keep], weights[keep], edges)})
    reference = np.asarray(curves[0]["normalized"], dtype=float)
    valid = np.isfinite(reference) & (reference > 0)
    for curve in curves:
        shape = np.asarray(curve["normalized"], dtype=float)
        ratio = np.full(reference.shape, np.nan)
        keep = valid & np.isfinite(shape)
        ratio[keep] = shape[keep] / reference[keep]
        curve["shape_ratio"] = _nullable(ratio)
        curve["invalid_ratio_bins"] = np.flatnonzero(~keep).tolist()
    return {"bin_edges": edges.tolist(), "curves": curves,
            "normalization": "Each signed weighted histogram divided by its own positive in-range sumw; negative bins retained",
            "ratio": "normalized cut shape / normalized no-cut shape; nonpositive reference bins masked",
            "efficiency": "signed yield after cut / signed no-cut yield over all masses and scores, not a shape ratio",
            "ratio_errors": "Central values only: cut and no-cut samples are correlated",
            "undefined_policy": "null for nonpositive normalization/denominator or zero sumw2"}


def _plot_shape(path, study, label, variable_label, config, lumi, *, score_name="qcd"):
    _setup_style()
    fig, (ax, ratio_ax) = plt.subplots(2, 1, sharex=True, figsize=(9, 7.5), dpi=150,
                                     gridspec_kw={"height_ratios": [3, 1.2], "hspace": .06})
    edges = np.asarray(study["bin_edges"])
    for index, curve in enumerate(study["curves"]):
        threshold = curve["qcd_threshold" if score_name == "qcd" else "tthz_threshold"]
        color = "black" if index == 0 else plt.get_cmap("tab10").colors[(index - 1) % 10]
        direction = "<" if score_name == "qcd" else ">"
        caption = ("No QCD cut" if score_name == "qcd" else "No ttHZ cut") if threshold is None else f"score_{score_name} {direction} {threshold:g}"
        if curve["normalization_status"] != "defined":
            ax.plot([], [], color=color, label=caption + " (nonpositive yield)")
            continue
        ax.stairs(np.asarray(curve["normalized"], dtype=float), edges, color=color, label=caption)
        ratio_ax.stairs(np.asarray(curve["shape_ratio"], dtype=float), edges, color=color)
    ax.set_ylabel("Fraction of weighted events")
    ax.legend(loc="upper right", ncol=2, fontsize=9, frameon=False)
    cut_label = "score_qcd upper" if score_name == "qcd" else "score_ttHZ lower"
    ax.text(.02, .97, f"MC process: {label}\nOnly {cut_label} cut is varied",
            transform=ax.transAxes, va="top", fontsize=10)
    ax.margins(y=.35)
    hep.cms.label(data=False, llabel="Simulation", ax=ax, year=config.year,
                  lumi=f"{lumi:g}", com=config.energy_tev, fontsize=15)
    ratio_ax.axhline(1, color="black", linestyle="--", linewidth=1)
    ratio_ax.set_ylabel("Shape / no cut", fontsize=12)
    ratio_ax.set_xlabel(variable_label)
    ratio_ax.set_xlim(edges[0], edges[-1])
    for axis in (ax, ratio_ax):
        axis.grid(alpha=.2)
    fig.subplots_adjust(left=.14, right=.97, bottom=.11, top=.90)
    _save(fig, path)


def _diagnostic_settings(config):
    settings = config.qcd_data_mc.get("process_diagnostics")
    if settings is None:
        raise ValueError("qcd-process-diagnostics is not configured for this study.")
    thresholds = [float(value) for value in settings["qcd_thresholds"]]
    if not thresholds or any(not 0 < t <= 1 for t in thresholds) or thresholds != sorted(set(thresholds)):
        raise ValueError("QCD thresholds must be unique, increasing and in (0, 1].")
    count = int(settings["score_bins"])
    low, high = map(float, config.regressed_mass_fine_binning["mass_range"])
    width = float(config.regressed_mass_fine_binning["mass_bin_width"])
    if count <= 0 or not np.isfinite(low + high + width) or low >= high or width <= 0:
        raise ValueError("Invalid shape binning.")
    bins = (high - low) / width
    if not np.isclose(bins, round(bins)):
        raise ValueError("Mass range must contain an integer number of bins.")
    return thresholds, np.linspace(0, 1, count + 1), np.linspace(low, high, round(bins) + 1)


def run_qcd_process_diagnostics(*, config, mc_cache_path, blinding="sidebands",
                                allow_unblinded=False, mc_only=False):
    options, log_edges = _settings(config, blinding, allow_unblinded)
    thresholds, score_edges, mass_edges = _diagnostic_settings(config)
    # mSD is optional here, even when the full study normally requests it.
    cache_config = replace(config, analysis_branches=[b for b in config.analysis_branches if b != MSD])
    try:
        metadata = validate_nn_cache(config=cache_config, cache_path=mc_cache_path, check_input_files=False)
    except (FileNotFoundError, ValueError) as error:
        command = (f"python scripts/run_nn_study.py --config {shlex.quote(str(config.config_path))} "
                   f"--outdir {shlex.quote(str(config.outdir))} --cache-path {shlex.quote(str(mc_cache_path))} "
                   "--prepare-cache --force")
        raise ValueError(f"MC cache unavailable: {error}\nAfter checking inputs, prepare explicitly with: {command}") from error
    columns = metadata["stored_arrays"]["analysis_columns"]
    mass_branch = config.regressed_mass_branch
    extra_mass = config.regressed_mass_fine_binning.get("additional_mass_branch")
    branches = [mass_branch] + ([extra_mass] if extra_mass else []) + ([MSD] if MSD in columns else [])
    if mass_branch not in columns or not {"qcd", "ttHZ"} <= set(metadata["stored_arrays"]["scores"]):
        raise ValueError("MC cache needs score_qcd, score_ttHZ and regressed mass; prepare it explicitly first.")
    dataset, metadata = load_nn_cache(config=cache_config, cache_path=mc_cache_path,
                                      score_names=["qcd", "ttHZ"], analysis_branches=branches)
    weights, qcd, vjets, samples, lumi = _mc_weights(config, dataset, options)
    masks, definitions = _process_groups(config, dataset, qcd, vjets)
    coverage = _mc_coverage(config, samples)
    plot_dir = config.outdir / "plots" / "qcd_process_diagnostics"
    summary_dir = config.outdir / "summaries"
    data, data_path, data_status = None, None, {"status": "not_requested"}
    if not mc_only:
        private_root, _, data_path = _output_paths(config, blinding)
        if blinding == "unblinded":
            plot_dir = private_root / "qcd_process_diagnostics"
            summary_dir = plot_dir / "summaries"
            for directory in (plot_dir, summary_dir):
                _restrict_private_directory(directory, options)
        command = (f"python scripts/run_nn_study.py --config {shlex.quote(str(config.config_path))} "
                   f"--outdir {shlex.quote(str(config.outdir))} --cache-path {shlex.quote(str(mc_cache_path))} "
                   f"--from-cache --only qcd-data-mc --qcd-data-mc-selection baseline --data-blinding {blinding} "
                   "--refresh-qcd-data-cache")
        if blinding == "unblinded":
            command += " --allow-unblinded-data"
        try:
            data = _data_histograms(config, options, log_edges, blinding, data_path, False, cache_only=True)
            data_status = {"status": "reused_validated_cache", "path": str(data_path)}
        except (FileNotFoundError, ValueError) as error:
            data_status = {"status": "unavailable", "reason": str(error), "prepare_command": command}
            print(f"Data/MC plot skipped: {error}\nPrepare explicitly with: {command}", flush=True)
    score = np.asarray(dataset.scores["qcd"])
    baseline = np.ones(score.shape, dtype=bool)
    baseline_hists = _score_histograms(score, weights, masks, baseline, log_edges)
    plots, shapes = [], {}
    variables = [("score_ttHZ", dataset.scores["ttHZ"], score_edges, "score_ttHZ"),
                 (mass_branch.removeprefix("TargetFatJet_"), dataset.analysis_columns[mass_branch], mass_edges, config.regressed_mass_label)]
    if extra_mass:
        variables.append((extra_mass.removeprefix("TargetFatJet_"), dataset.analysis_columns[extra_mass],
                          mass_edges, "Target FatJet regressed mass (x2p) (GeV)"))
    if MSD in branches:
        variables.append(("msoftdrop", dataset.analysis_columns[MSD], mass_edges, "TargetFatJet soft-drop mass [GeV]"))
    for process in TT_TRUTHS:
        shapes[process] = {}
        if not np.any(masks[process]):
            shapes[process]["status"] = "absent_from_cached_population; no plot produced"
            continue
        for name, values, edges, label in variables:
            study = _shape_study(np.asarray(values), score, weights, masks[process], edges, thresholds)
            path = plot_dir / f"{process}__{name}__qcd_cut_shape.png"
            _plot_shape(path, study, definitions[process]["label"], label, config, lumi)
            study["plot"] = str(path)
            shapes[process][name] = study
            plots.append(str(path))
    data_mc = None
    if data is not None:
        selection = _selection_masks(dataset.scores["ttHZ"], dataset.analysis_columns[mass_branch], options, blinding)["baseline"]
        hists = _score_histograms(score, weights, masks, selection, log_edges)
        observed = np.asarray(data["histograms"]["baseline"]["sumw"])
        ratios = {}
        for key in ("nonQCD_MC", "allMC"):
            ratio, error, band, valid = _ratios(observed, np.asarray(hists[key]["sumw"]), np.asarray(hists[key]["sumw2"]))
            ratios[key] = {"values": _nullable(ratio), "data_stat_error": _nullable(error),
                           "mc_relative_stat": _nullable(band), "invalid_bins": np.flatnonzero(~valid).tolist(),
                           "nonpositive_ratio_bins_omitted_on_log_axis": np.flatnonzero(valid & (ratio <= 0)).tolist()}
        low, high = options["blind_mass_range"]
        data_mc = {"mc_coverage_label": coverage["mc_coverage_label"], "blinding": blinding, "mass_branch": mass_branch, "selection_label": "Baseline", "log10_bin_edges": log_edges.tolist(),
                   "mass_selection_label": (f"Mass sidebands only ({low:g}-{high:g} GeV excluded)" if blinding == "sidebands"
                                            else "PRIVATE: mass-inclusive, unblinded"),
                   "selection": f"mass < {low:g} OR mass > {high:g}" if blinding == "sidebands" else "baseline only",
                   "qcd_cut": None, "tthz_cut": None, "flavour_cut": None,
                   "data_counts": observed.tolist(), "data_error": "sqrt(N), Pepper convention",
                   "data_score_quality": data["histograms"]["baseline"]["score_quality"],
                   "reference_thresholds": options["reference_thresholds"], "references_are_cuts": False,
                   "luminosity_fb": lumi, **hists, "ratios": ratios,
                   "trigger": data["definition"]["trigger"], "overlap_checks": data["overlap_checks"]}
        suffix = "sidebands_blinded" if blinding == "sidebands" else "unblinded"
        path = plot_dir / f"qcd_score__process_contributions__baseline__{suffix}.png"
        _plot(path, data_mc, replace(config, lumi_fb=lumi), process_curves=[
            {**hists[key], **definitions[key]} for key in masks if definitions[key]["status"] == "present"])
        data_mc["plot"] = str(path)
        plots.append(str(path))
    payload = {
        "schema_version": 1, "operation": "qcd-process-diagnostics", "data_status": data_status,
        "process_definitions": definitions,
        "source_grouping": "TTto*/TTTo*/TTBBto* family intersected with fine ttLF/c/b truth; ttH*, ttZ* and ST_/ST-/TBbarQ/TbarBQ/TWminus/TbarWplus by source; QCD-/QCD_ multijet only; W/Z+jets (hadronic, leptonic and invisible) are Vjets; all remaining events (including unmatched ttbar truth) are Other non-QCD",
        "sum_definitions": "nonQCD_MC = all groups except QCD_multijet; allMC = nonQCD_MC + QCD_multijet; groups disjoint and exhaustive",
        "included_samples": samples, **coverage,
        "correction_limitations": options["correction_limitations"], "weight_provenance": options["weight_provenance"],
        "mc_weight": "signed stored process weight * lumi_fb * xsec_fb / gen_sumw; no data normalization",
        "luminosity_fb": lumi, "normalization_config": options["normalization_config"],
        "xsec_file": options["xsec_file"], "gen_sumw_file": config.gen_sumw_file,
        "mc_cache": str(mc_cache_path), "mc_cache_definition_hash": metadata["definition_hash"],
        "mc_selection": "Full process-stage baseline including mass SR; existing TT stitching only; no postproc ttHZ, mass or flavour-tagging cut",
        "qcd_thresholds": [None, *thresholds], "thresholds_are_final_wp": False,
        "log10_bin_edges": log_edges.tolist(), "baseline_score_histograms": baseline_hists,
        "cut_compositions": _cut_compositions(score, weights, masks, thresholds),
        "composition_selection": "Full baseline MC, independent of Data blinding; all scores including under/overflow",
        "data_mc": data_mc, "shapes": shapes,
        "msoftdrop_status": "included" if MSD in branches else "not stored; skipped without rebuilding cache",
        "plots": plots,
    }
    json.dumps(payload, allow_nan=False)
    stem = "qcd_process_diagnostics" + ("__mc_only" if mc_only else "")
    json_path = summary_dir / f"{stem}.json"
    write_json(json_path, payload)
    lines = ["QCD process diagnostics: " + coverage["mc_coverage_label"] + ", no closure fit", payload["mc_selection"],
             payload["mc_weight"], "Data status: " + json.dumps(data_status),
             "Process definitions: " + json.dumps(definitions),
             "Missing/coverage limitations: " + "; ".join(coverage["missing_processes"] + options["correction_limitations"]),
             "msoftdrop: " + payload["msoftdrop_status"],
             "cut process raw_events sumw sumw2 Neff fraction_nonQCD fraction_allMC"]
    for row in payload["cut_compositions"]:
        for key, stats in row["groups"].items():
            lines.append(f"{row['qcd_threshold']} {key} {stats['events']} {stats['sumw']:.9g} {stats['sumw2']:.9g} "
                         f"{stats['effective_events']} {row['fractions'].get(key + '/nonQCD_MC')} {row['fractions'].get(key + '/allMC')}")
    lines.extend(["Shape normalization/ratios, bin-by-bin signed sumw/sumw2, flows and masked bins: see companion JSON.",
                  "MC-only shape selection never uses Data blinding; ratios are normalized shapes, not cut efficiencies."])
    lines.append("process variable cut raw_events signed_yield efficiency sumw2 Neff normalization_range in_range_sumw")
    for process, studies in shapes.items():
        for variable, study in studies.items():
            if variable == "status":
                lines.append(f"{process}: {study}")
                continue
            for curve in study["curves"]:
                stats = curve["selected_statistics"]
                lines.append(f"{process} {variable} {curve['qcd_threshold']} {stats['events']} {stats['sumw']:.9g} "
                             f"{curve['weighted_efficiency']} {stats['sumw2']:.9g} {stats['effective_events']} "
                             f"{curve['normalization_range']} {curve['normalization_sumw']:.9g}")
    text_path = json_path.with_suffix(".txt")
    write_text(text_path, "\n".join(lines) + "\n")
    return {"operation": "qcd-process-diagnostics", "plots": plots,
            "summaries": [str(json_path), str(text_path)], "data_status": data_status}
