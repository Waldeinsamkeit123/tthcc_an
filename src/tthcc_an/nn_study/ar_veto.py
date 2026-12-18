"""Choose a mass-inclusive AR veto and propagate it to cut-dependent studies."""
import csv
from dataclasses import replace

import matplotlib.pyplot as plt
import mplhep as hep
import numpy as np

from tthcc_an.nn_study.analysis_regions import score_cut_mask
from tthcc_an.nn_study.plotting import _save, _setup_style
from tthcc_an.nn_study.score_significance import calculate_score_significance_scan


def scan_ar_veto(config, dataset, score_name):
    scan = next(s for s in config.score_significance.scans if s.score_name == score_name)
    thresholds = np.linspace(scan.scan_min, scan.scan_max, scan.scan_points)
    ar_cut, = [cut for cut in config.analysis_regions.ar_cuts
               if cut.score_branch == "score_ttHZ" and cut.direction == ">="]
    if scan.direction != "<":
        raise ValueError("The AR veto scan requires an upper score cut.")
    ar = score_cut_mask(dataset.scores[ar_cut.score_name], ar_cut)
    score = dataset.scores[score_name][ar]
    weight = dataset.analysis_weight[ar]
    truth = dataset.truth_index[ar]
    result = calculate_score_significance_scan(
        score=score, weights=weight, truth_index=truth, truth_names=config.truth_names,
        signals=config.score_significance.signals, thresholds=thresholds, direction="<",
    )
    best = result["signals"]["ttHcc"]
    if best["best_significance"] <= 0:
        raise ValueError("No positive ttHcc significance in the mass-inclusive AR veto scan.")
    point = best["points"][best["best_scan_index"]]
    keep = np.isfinite(weight) & (weight >= 0) & np.isfinite(score) & (score < point["cut"])
    signal = truth == config.truth_names.index("ttHcc")
    np.testing.assert_allclose(point["signal_weighted_yield"], weight[keep & signal].sum())
    np.testing.assert_allclose(point["background_weighted_yield"], weight[keep & ~signal].sum())
    result["working_point"] = {
        "signal": "ttHcc", "score": scan.score_branch, "direction": "<",
        "ar": f"score_ttHZ >= {ar_cut.threshold:g}", "mass_window": None,
        "weight": "sample_norm * abs(weight)", "metric": "S/sqrt(S+B)",
        "tie_break": "lowest threshold", **point,
    }
    return result


def plot_ar_scan(config, dataset, score_name, folder, *, result=None):
    if result is None:
        result = scan_ar_veto(config, dataset, score_name)
    ar_cut = next(cut for cut in config.analysis_regions.ar_cuts if cut.score_branch == "score_ttHZ")
    ar_label = f"{ar_cut.threshold:.2f}"
    score = dataset.scores[score_name][score_cut_mask(dataset.scores[ar_cut.score_name], ar_cut)]
    thresholds = result["thresholds"]
    ar_tag = ar_label.replace(".", "p")
    stem = f"{result['working_point']['score']}__significance__ttHZ_ge_{ar_tag}__mass_inclusive"
    table = config.outdir / "summaries" / (stem + ".csv")
    table.parent.mkdir(parents=True, exist_ok=True)
    _setup_style()
    fig, axes = plt.subplots(2, 1, sharex=True, figsize=(8, 6.5), dpi=150)
    fig.subplots_adjust(left=.13, right=.97, top=.88, bottom=.11, hspace=.12)
    with table.open("w", newline="") as handle:
        writer = csv.writer(handle)
        writer.writerow(["Signal", "Upper cut", "Signal yield", "Background yield",
                         "Signal acceptance (%)", "Background rejection (%)", "S/sqrt(S+B)"])
        for ax, (name, info), color in zip(axes, result["signals"].items(), ["#2166ac", "#a63b25"]):
            s0 = info["baseline_signal_weighted_yield"]
            b0 = info["baseline_background_weighted_yield"]
            writer.writerow([name, "No veto", s0, b0, 100, 0, info["baseline_significance"]])
            for point in info["points"]:
                s, b = point["signal_weighted_yield"], point["background_weighted_yield"]
                writer.writerow([name, point["cut"], s, b, 100*s/s0 if s0 else None,
                                 100*(1-b/b0) if b0 else None, point["significance"]])
            cut, z = info["best_threshold"], info["best_significance"]
            ax.plot(thresholds, [p["significance"] for p in info["points"]], color=color)
            ax.axhline(info["baseline_significance"], linestyle="--", color=".5", lw=1, label="No veto")
            ax.scatter(cut, z, color=color, zorder=3, label=f"{name}  best cut {cut:.3f},  Z = {z:.5f}")
            ax.legend(loc="lower right", frameon=False)
            ax.set_ylabel(r"$S/\sqrt{S+B}$")
            ax.set_ylim(bottom=0, top=z*1.12 if z else 1.0)
            ax.grid(alpha=.18)
    # Show the range where the veto still removes events; the CSV retains the full scan.
    axes[-1].set_xlim(0, min(1., max(.30, np.ceil(np.nanmax(score)*20)/20)))
    axes[-1].set_xlabel(f"Upper cut on {result['working_point']['score']}")
    fig.text(.13, .96, r"AR: $\mathrm{score}_{ttHZ} \geq " + ar_label + "$, all masses", fontsize=12)
    hep.cms.label(data=False, llabel="Simulation", loc=0, ax=axes[0],
                  rlabel=config.plot_options["study_label"] + f" ({config.energy_tev:g} TeV)", fontsize=12)
    path = config.outdir / "plots" / folder / (stem + ".png")
    _save(fig, path)
    result.update(plot=str(path), table=str(table))
    print(path, flush=True)
    return result["signals"]["ttHcc"]["best_threshold"]


def resolve_ar_veto(config, dataset):
    """Use the same grid and signal as the displayed scan, before any veto or mass cut."""
    score = config.mass_veto_score
    if len(config.analysis_regions.ar_cuts) != 1:
        raise ValueError("Automatic veto requires a single score_ttHZ >= cut as the AR.")
    result = scan_ar_veto(config, dataset, score.name)
    point = result["working_point"]
    cut = point["cut"]
    print(f"{point['ar']}, all masses: ttHcc best {score.branch} < {cut:g}, "
          f"S={point['signal_weighted_yield']:.6g}, B={point['background_weighted_yield']:.6g}, "
          f"Z={point['significance']:.6g}", flush=True)

    def with_cut(thresholds):
        return sorted(set(thresholds) | {cut})

    def include_veto(scans):
        return [replace(scan, thresholds=with_cut(scan.thresholds))
                if scan.score_name == score.name and scan.direction == "<" else scan
                for scan in scans]

    mass = config.mass_sculpting
    mass_options = dict(config.regressed_mass_fine_binning)
    mass_options["veto_cut" if "veto_score" in mass_options else "qcd_cut"] = cut
    config = replace(config, regressed_mass_fine_binning=mass_options,
                     mass_sculpting=replace(mass, scans=include_veto(mass.scans),
                                            summary_scans=include_veto(mass.summary_scans)))

    # Retain the comparison grids and include the selected veto as an explicit slice.
    grid = config.score_significance_2d
    if grid.enabled and grid.y_axis.score_name == score.name:
        ar = config.analysis_regions.ar_cuts[0].threshold
        points = grid.representative_points
        third = grid.third_cut
        if ar in grid.x_axis.thresholds:
            points = sorted(set(points) | {(ar, cut)})
            if third.enabled:
                third = replace(third, base_points=sorted(set(third.base_points) | {(ar, cut)}))
        grid = replace(grid, y_axis=replace(grid.y_axis, thresholds=with_cut(grid.y_axis.thresholds)),
                       representative_points=points, third_cut=third)
        config = replace(config, score_significance_2d=grid)
    if score.name == "qcd":
        regions = config.analysis_regions
        conditional = regions.conditional_qcd_veto
        conditional = replace(conditional, qcd_thresholds=with_cut(conditional.qcd_thresholds))
        options = dict(config.qcd_data_mc)
        if options.get("enabled"):
            diagnostics = options["process_diagnostics"]
            options.update(
                reference_thresholds=[cut], private_baseline_tight_cut=cut,
                tthz_threshold=regions.ar_cuts[0].threshold,
                process_diagnostics={**diagnostics, "qcd_thresholds": with_cut(diagnostics["qcd_thresholds"])},
                tthz_process_diagnostics={**options["tthz_process_diagnostics"], "conditional_qcd_cut": cut},
            )
        config = replace(config, qcd_data_mc=options,
                         analysis_regions=replace(regions, conditional_qcd_veto=conditional),
                         qcd_score_scan=replace(
                             config.qcd_score_scan, reference_threshold=cut,
                             candidate_thresholds=with_cut(config.qcd_score_scan.candidate_thresholds),
                         ))
    return config, result
