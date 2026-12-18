#!/usr/bin/env python3
"""Plot the V6 baseline veto distributions and mass-inclusive AR veto scans."""
import argparse
from pathlib import Path
import sys

import numpy as np

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO / "src"))

from tthcc_an.nn_study.cache import load_nn_cache, resolve_cache_path
from tthcc_an.nn_study.config import load_nn_study_config
from tthcc_an.nn_study.plotting import plot_qcd_working_point_distribution
from tthcc_an.nn_study.qcd_low_score import build_logx_distribution
from tthcc_an.nn_study.ar_veto import plot_ar_scan
from tthcc_an.nn_study.working_points import non_tt_distribution


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--channel", choices=("0l", "1l"), help="Redraw just this channel")
    args = parser.parse_args()
    configs = [load_nn_study_config(REPO / "config" / "nn_study" / f"nn_study_2024_{ch}_v6.json",
                                    REPO, discover_sample_files=False) for ch in ("0l", "1l")]
    reference_groups = configs[0].qcd_score_scan.distribution_groups
    for channel, config, score_name, cut in zip(("0l", "1l"), configs, ("qcd", "non_tt"), (0.075, 0.20)):
        if args.channel and args.channel != channel:
            continue
        dataset, _ = load_nn_cache(config=config, cache_path=resolve_cache_path(config, None),
                                   score_names=["ttHZ", score_name], analysis_branches=[])
        score = dataset.scores[score_name]
        weights = dataset.analysis_weight
        eligible = np.isfinite(score) & np.isfinite(weights) & (weights >= 0)
        groups = reference_groups
        if score_name == "qcd":
            bins, shapes, _ = build_logx_distribution(
                config=config, dataset=dataset, score=score, weights=weights, eligible=eligible)
            axis = "log"
            xlabel = r"$\mathrm{score}_{\mathrm{QCD}}$"
            cut_label = rf"keep $s_{{\mathrm{{QCD}}}} \leq {cut:g}$"
            folder = "qcd_score_scan"
            filename = f"qcd_score_distribution__logx_cut_{cut:g}"
        else:
            bins = np.linspace(0.0, 1.0, 41)
            groups, shapes = non_tt_distribution(config, dataset, reference_groups, bins, score, weights, eligible)
            axis = "linear"
            xlabel = "non-tt score"
            cut_label = rf"keep $s_{{\mathrm{{non-tt}}}} < {cut:.2f}$"
            folder = "non_tt_score_scan"
            filename = f"non_tt_score_distribution__linear_cut_{cut:.2f}"
        path = config.outdir / "plots" / folder / (filename.replace(".", "p") + ".png")
        for shape in shapes.values():
            if np.any(shape):
                np.testing.assert_allclose(shape.sum(), 1.0)
        plot_qcd_working_point_distribution(
            outpath=path, bins=bins, histograms=shapes, groups=groups, reference_threshold=cut,
            normalize=True, xscale=axis, xlabel=xlabel, cut_label=cut_label, energy_tev=config.energy_tev)
        print(path, flush=True)
        plot_ar_scan(config, dataset, score_name, folder)


if __name__ == "__main__":
    main()
