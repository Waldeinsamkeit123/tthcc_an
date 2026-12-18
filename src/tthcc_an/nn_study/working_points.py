"""Baseline veto shapes and mass-inclusive ttHZ composition at selected working points."""
from dataclasses import replace
from pathlib import Path

import numpy as np

from tthcc_an.nn_study.config import NnQcdScoreGroup, load_nn_study_config
from tthcc_an.nn_study.plotting import plot_qcd_working_point_distribution
from tthcc_an.nn_study.qcd_data_mc import _mc_coverage, _mc_weights
from tthcc_an.nn_study.qcd_low_score import build_logx_distribution
from tthcc_an.nn_study.qcd_process_diagnostics import GROUPS, TT_TRUTHS, _process_groups, _score_mask
from tthcc_an.nn_study.tthz_process_diagnostics import _plot_fractions


def non_tt_distribution(config, dataset, reference_groups, bins, score, weights, eligible):
    non_tt = next(g for g in config.score_significance_2d.groups if g.name == "non_tt")
    groups = [replace(g, name=non_tt.name, label=non_tt.label,
                      truth_categories=non_tt.truth_categories) if g.name == "qcd" else g
              for g in reference_groups]
    shapes = {}
    for group in groups:
        indices = [config.truth_names.index(name) for name in group.truth_categories]
        mask = eligible & np.isin(dataset.truth_index, indices)
        counts = np.histogram(score[mask], bins=bins, weights=weights[mask])[0]
        shapes[group.name] = counts / counts.sum() if counts.sum() else counts
    return groups, shapes


def plot_working_points(config, dataset, score_name, wp):
    reference = config
    if score_name == "non_tt" and not config.analysis_regions.auto_veto:
        # Use the same colours and ttHZ thresholds as the companion 0L plots.
        reference = load_nn_study_config(
            Path(config.config_path).with_name(config.config_path.name.replace("_1l_", "_0l_")),
            config.repo_root, discover_sample_files=False)
    score = dataset.scores[score_name]
    weights = dataset.analysis_weight
    eligible = np.isfinite(score) & np.isfinite(weights) & (weights >= 0)
    if score_name == "non_tt" and config.analysis_regions.auto_veto:
        by_name = {group.name: group for group in config.score_significance_2d.groups}
        groups = [NnQcdScoreGroup(name, by_name[name].label, by_name[name].truth_categories, color)
                  for name, color in config.plot_options["veto_group_colors"].items()]
        thresholds = config.plot_options["tthz_process_thresholds"]
    else:
        groups = reference.qcd_score_scan.distribution_groups
        thresholds = reference.qcd_data_mc["tthz_process_diagnostics"]["thresholds"]
    if score_name == "qcd":
        bins, shapes, _ = build_logx_distribution(
            config=config, dataset=dataset, score=score, weights=weights, eligible=eligible)
        xlabel, cut_label = r"$\mathrm{score}_{\mathrm{QCD}}$", rf"keep $s_{{\mathrm{{QCD}}}} < {wp:g}$"
    else:
        bins = np.geomspace(1e-4, 1, 41)
        groups, shapes = non_tt_distribution(config, dataset, groups, bins, score, weights, eligible)
        operator = "<" if config.analysis_regions.auto_veto else r"\leq"
        xlabel, cut_label = "non-tt score", rf"keep $s_{{\mathrm{{non-tt}}}} {operator} {wp:g}$"
    plots = config.outdir / "plots"
    tag = f"{wp:g}".replace(".", "p")
    distribution = plots / f"{score_name}_score_scan" / f"{score_name}_score_distribution__logx_cut_{tag}.png"
    paths = [str(distribution)]
    plot_qcd_working_point_distribution(
        outpath=distribution,
        bins=bins, histograms=shapes, groups=groups, reference_threshold=wp,
        normalize=True, xscale="log", xlabel=xlabel, cut_label=cut_label, energy_tev=config.energy_tev)

    options = reference.qcd_data_mc
    if score_name == "qcd":
        signed, qcd, vjets, samples, _ = _mc_weights(config, dataset, options)
        masks, definitions = _process_groups(config, dataset, qcd, vjets)
        cuts = [wp]
        note = _mc_coverage(config, samples)["mc_coverage_label"]
    else:
        signed = dataset.signed_weight if config.analysis_regions.auto_veto else _mc_weights(config, dataset, options)[0]
        non_tt = next(g for g in groups if g.name == "non_tt")
        truths = {**TT_TRUTHS, "non_tt": non_tt.truth_categories, "ttH": ["ttHcc", "ttHbb"],
                  "ttZ": ["ttZqq", "ttZcc", "ttZbb"], "ttX": ["ttX"]}
        styles = {**GROUPS, "non_tt": (non_tt.label, non_tt.color), "ttX": ("ttX", "gray")}
        masks = {name: np.isin(dataset.truth_index, [config.truth_names.index(t) for t in members])
                 for name, members in truths.items()}
        definitions = {name: {"label": styles[name][0], "color": styles[name][1],
                              "status": "present" if mask.any() else "absent"} for name, mask in masks.items()}
        cuts = [wp] if config.analysis_regions.auto_veto else [0.09, wp]
        note = "1L baseline MC, all masses"
    if not np.all(np.sum(list(masks.values()), axis=0) == 1):
        raise ValueError("MC process groups do not partition the cached events")
    for cut in cuts:
        veto = _score_mask(score, cut, "<")
        rows = []
        for threshold in [None, *thresholds]:
            passed = veto & _score_mask(dataset.scores["ttHZ"], threshold, ">")
            total = signed[passed].sum()
            fractions = {name: {"fraction_allMC": signed[passed & mask].sum() / total if total > 0 else None}
                         for name, mask in masks.items()}
            if total > 0:
                np.testing.assert_allclose(sum(v["fraction_allMC"] for v in fractions.values()), 1.)
            rows.append({"tthz_threshold": threshold, "groups": fractions})
        tag = f"{cut:g}".replace(".", "p")
        path = plots / "ttHZ_process_diagnostics" / f"ttHZ_cut__cumulative_process_fractions__{score_name}_lt_{tag}.png"
        _plot_fractions(path, rows, definitions, f"score_{score_name} < {cut:g}", config, note=note)
        paths.append(str(path))
    return paths
