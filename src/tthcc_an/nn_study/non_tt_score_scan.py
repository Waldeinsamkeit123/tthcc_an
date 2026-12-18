from pathlib import Path

import matplotlib.pyplot as plt
import mplhep as hep
import numpy as np

from tthcc_an.nn_study.analysis_regions import build_ar_mask
from tthcc_an.nn_study.config import NnStudyConfig
from tthcc_an.nn_study.dataset import NnDataset
from tthcc_an.nn_study.plotting import _save, _setup_style, plot_score_significance
from tthcc_an.nn_study.reporting import write_json
from tthcc_an.nn_study.working_points import plot_working_points
from tthcc_an.nn_study.score_significance import (
    build_significance_mass_window_selection, calculate_score_significance_scan, mass_window_suffix,
)


def run_non_tt_score_scan(config: NnStudyConfig, dataset: NnDataset):
    scan = next(s for s in config.score_significance.scans if s.score_name == "non_tt")
    if scan.direction != "<":
        raise ValueError("The non-tt veto retains score_non_tt < cut.")
    thresholds = np.linspace(scan.scan_min, scan.scan_max, scan.scan_points)
    score = dataset.scores[scan.score_name]
    weights = dataset.analysis_weight
    plot_dir = config.outdir / "plots" / "non_tt_score_scan"
    plots = []
    groups = {}
    valid_weight = np.isfinite(weights) & (weights >= 0)
    for group in config.score_significance_2d.groups:
        if group.name not in {"ttHcc", "ttHbb", "ttZ", "ttjets", "non_tt"}:
            continue
        indices = [config.truth_names.index(name) for name in group.truth_categories]
        base = valid_weight & np.isin(dataset.truth_index, indices)
        eligible = base & np.isfinite(score)
        values = score[eligible]
        order = np.argsort(values)
        prefix = np.r_[0., np.cumsum(weights[eligible][order], dtype=float)]
        yields = prefix[np.searchsorted(values[order], thresholds, side="left")]
        total = float(np.sum(weights[base]))
        groups[group.name] = dict(label=group.label, truth_categories=group.truth_categories,
                                  baseline_yield=total, weighted_yield=yields.tolist(),
                                  efficiency=(yields / total).tolist() if total else None)
    for field, label in (("weighted_yield", "Expected events"), ("efficiency", "Weighted efficiency")):
        _setup_style()
        fig, ax = plt.subplots(figsize=(6.5, 4.8), dpi=150)
        for group in groups.values():
            if group["baseline_yield"] > 0:
                ax.plot(thresholds, group[field], label=group["label"])
        ax.set(xlabel="Upper cut on non-tt score", ylabel=label, xlim=(thresholds[0], thresholds[-1]))
        ax.legend(frameon=False)
        hep.cms.label(data=False, ax=ax, year=config.year, com=config.energy_tev)
        path = plot_dir / f"non_tt_cut_scan__{field}.png"
        _save(fig, path)
        plots.append(str(path))

    ar = build_ar_mask(config, dataset)
    ar_label = " & ".join(f"{cut.score_branch} {cut.direction} {cut.threshold:g}"
                          for cut in config.analysis_regions.ar_cuts)
    windows = {}
    for variant in (config, config.additional_mass_config()):
        if variant is None or not variant.significance_mass_window.enabled:
            continue
        mass, meta = build_significance_mass_window_selection(config=variant, dataset=dataset)
        selected = ar & mass
        label = f"{ar_label}, {meta['boundary_semantics']}"
        info = {"selection": label, "selected_events": int(selected.sum())}
        windows[meta["branch"]] = info
        if not np.any(selected & valid_weight & np.isfinite(score)):
            continue
        result = calculate_score_significance_scan(
            score=score[selected], weights=weights[selected], truth_index=dataset.truth_index[selected],
            truth_names=config.truth_names, signals=config.score_significance.signals,
            thresholds=thresholds, direction="<",
        )
        path = (variant.outdir / "plots" / "non_tt_score_scan"
                / f"non_tt_cut_scan__significance__AR__{mass_window_suffix(meta)}.png")
        plot_score_significance(
            outpath=path, thresholds=thresholds, signal_results=result["signals"],
            signal_styles={t.name: {"label": t.label, "color": t.color} for t in config.truth_categories},
            score_branch=scan.score_branch, direction="<", xscale="linear", selection_label=label,
        )
        plots.append(str(path))
        info.update(signals=result["signals"], plot=str(path))
    payload = dict(score=scan.score_branch, direction="<", thresholds=thresholds.tolist(),
                   weighting="sample_norm * abs(weight)", groups=groups, ar_mass_windows=windows)
    if config.analysis_regions.auto_veto:
        cut = config.regressed_mass_fine_binning["veto_cut"]
        paths = plot_working_points(config, dataset, "non_tt", cut)
        plots.extend(paths)
        payload["ar_veto"] = {"cut": cut, "keep": "score_non_tt < cut", "plots": paths}
    write_json(config.outdir / "summaries" / "non_tt_score_scan.json", payload)
    return plots, payload
