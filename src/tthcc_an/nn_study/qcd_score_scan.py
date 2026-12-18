from __future__ import annotations

from pathlib import Path
from typing import Any

import numpy as np

from tthcc_an.nn_study.analysis_regions import qcd_veto_threshold
from tthcc_an.nn_study.config import NnQcdScoreGroup, NnStudyConfig
from tthcc_an.nn_study.dataset import NnDataset
from tthcc_an.nn_study.qcd_low_score import (
    build_detailed_low_score_scan,
    build_logx_distribution,
    format_detailed_low_score_scan,
)
from tthcc_an.nn_study.plotting import (
    plot_qcd_analysis_region_distribution,
    plot_qcd_logx_distribution,
    plot_qcd_veto_distribution,
    plot_qcd_efficiencies,
    plot_qcd_expected_yields,
    plot_qcd_relative_significance,
    plot_qcd_roc_like,
    plot_qcd_score_distribution,
    plot_qcd_to_ttx_ratio,
    plot_qcd_working_point_distribution,
    plot_score_significance,
)
from tthcc_an.nn_study.reporting import write_json, write_text
from tthcc_an.nn_study.score_significance import (
    build_significance_mass_window_selection,
    calculate_score_significance_scan,
    mark_mass_window_result,
    mass_window_suffix,
)


_LOGX_CUT_THRESHOLD = 0.01


def _qcd_region_visualization_bins(veto_threshold: float | None) -> np.ndarray:
    if veto_threshold is None:
        bins = np.concatenate(
            (
                np.arange(0, 21, dtype=np.float64) / 100.0,
                np.arange(25, 101, 5, dtype=np.float64) / 100.0,
            )
        )
    else:
        bins = np.concatenate(
            (
                np.arange(0, 21, dtype=np.float64) * 0.005,
                np.arange(15, 101, 5, dtype=np.float64) / 100.0,
            )
        )
    widths = np.diff(bins)
    old_binning_valid = (
        veto_threshold is None
        and bins.size == 37
        and np.allclose(widths[:20], 0.01)
        and np.allclose(widths[20:], 0.05)
        and np.count_nonzero(bins == 0.20) == 1
    )
    veto_binning_valid = (
        veto_threshold is not None
        and 0.0 < veto_threshold <= 0.10
        and bins.size == 39
        and np.allclose(widths[:20], 0.005)
        and np.allclose(widths[20:], 0.05)
        and np.count_nonzero(
            np.isclose(bins, veto_threshold, rtol=0.0, atol=1e-12)
        ) == 1
    )
    if not (
        np.unique(bins).size == bins.size
        and (old_binning_valid or veto_binning_valid)
    ):
        raise ValueError("Invalid dedicated QCD region-visualization binning.")
    return bins


def _normalized_variable_bin_density(
    histogram: np.ndarray, widths: np.ndarray
) -> np.ndarray:
    histogram = np.asarray(histogram, dtype=np.float64)
    widths = np.asarray(widths, dtype=np.float64)
    if histogram.shape != widths.shape or np.any(widths <= 0.0):
        raise ValueError("Histogram and positive bin widths must have equal shape.")
    integral = float(np.sum(histogram))
    density = histogram / (integral * widths) if integral > 0.0 else np.zeros_like(histogram)
    if integral > 0.0 and not np.isclose(
        np.sum(density * widths), 1.0, rtol=0.0, atol=1e-12
    ):
        raise ValueError("Variable-bin density is not globally normalized.")
    return density


def _group_mask(
    config: NnStudyConfig, dataset: NnDataset, group: NnQcdScoreGroup
) -> np.ndarray:
    index_by_name = {
        truth.name: index for index, truth in enumerate(config.truth_categories)
    }
    return np.isin(
        dataset.truth_index,
        [index_by_name[name] for name in group.truth_categories],
    )


def _safe_ratio(numerator: float, denominator: float) -> float | None:
    if not np.isfinite(numerator) or not np.isfinite(denominator) or denominator <= 0.0:
        return None
    value = numerator / denominator
    return float(value) if np.isfinite(value) else None


def _significance(signal: float, background: float) -> float | None:
    if signal < 0.0 or background <= 0.0:
        return None
    value = signal / np.sqrt(background)
    return float(value) if np.isfinite(value) else None


def _as_plot_array(values: list[float | None]) -> np.ndarray:
    return np.asarray([np.nan if value is None else value for value in values])


def _nondecreasing(values: list[float]) -> bool:
    array = np.asarray(values, dtype=np.float64)
    tolerance = 1e-12 * max(float(np.max(np.abs(array))), 1.0)
    return bool(np.all(np.diff(array) >= -tolerance))


def _format_summary(payload: dict[str, Any]) -> str:
    lines = [
        "=== 0L QCD Score Scan ===",
        f"Channel: {payload['channel']}",
        f"Selection: {payload['selection'] or '<none after upstream Pepper selection>'}",
        f"Cut: {payload['score_branch']} {payload['direction']} threshold",
        "Weight: sample_norm * abs(weight)",
        "",
        "Groups:",
    ]
    for group in payload["groups"]:
        lines.append(
            f"  {group['name']}: {', '.join(group['truth_categories'])}"
        )
    working_point = payload["working_point_distribution"]
    lines.extend(
        [
            "",
            "Working-point distribution:",
            f"  score range: {working_point['score_range'][0]:g} to "
            f"{working_point['score_range'][1]:g}",
            f"  bins: {working_point['bins']}",
            "  reference threshold: "
            + (
                "none"
                if working_point["reference_threshold"] is None
                else f"{working_point['reference_threshold']:g}"
            ),
            f"  rejected side: {working_point['rejected_side']}",
        ]
    )
    for group in working_point["groups"]:
        integral = group["normalized_histogram_integral"]
        integral_text = "empty" if integral is None else f"{integral:.9g}"
        lines.append(
            f"  {group['label']}: {', '.join(group['truth_categories'])}; "
            f"normalized integral={integral_text}"
        )
    score = payload["score_diagnostics"]
    lines.extend(
        [
            "",
            "Score diagnostics:",
            f"  finite range: {score['finite_min']:.9g} to {score['finite_max']:.9g}",
            f"  finite/nonfinite/nonpositive: {score['finite_count']}/"
            f"{score['nonfinite_count']}/{score['nonpositive_count']}",
            "",
            "Candidate working points:",
            "cut         ttHcc yield before/after  ttHcc eff   "
            "QCD yield before/after    QCD eff   QCD rej   "
            "tt+X after   QCD/tt+X   N(ttHcc)  N(QCD)",
        ]
    )
    for row in payload["candidate_working_points"]:
        ratio = "n/a" if row["qcd_to_ttX_after_cut"] is None else f"{row['qcd_to_ttX_after_cut']:.5g}"
        lines.append(
            f"{row['cut']:<11.5g} "
            f"{row['ttHcc_weighted_yield_before_cut']:.6g}/"
            f"{row['ttHcc_weighted_yield_after_cut']:<11.6g} "
            f"{row['ttHcc_efficiency']:<10.5g} "
            f"{row['qcd_weighted_yield_before_cut']:.6g}/"
            f"{row['qcd_weighted_yield_after_cut']:<11.6g} "
            f"{row['qcd_efficiency']:<9.5g} "
            f"{row['qcd_rejection']:<9.5g} "
            f"{row['ttX_weighted_yield_after_cut']:<11.6g} "
            f"{ratio:<10s} "
            f"{row['ttHcc_event_count_after_cut']:<9d} "
            f"{row['qcd_event_count_after_cut']:<7d}"
        )
    score_significance = payload["scan"].get(
        "score_significance_s_over_sqrt_s_plus_b"
    )
    if score_significance is not None:
        lines.extend(
            [
                "",
                "Score significance (scan maximum; not a final working point):",
                "  Z = S / sqrt(S + B)",
                "  Signal = one target truth category",
                "  Background = every other selected MC event",
                "  Additional mass window: no",
            ]
        )
        for signal_name, result in score_significance["signals"].items():
            lines.append(
                f"  {signal_name}: baseline Z={result['baseline_significance']:.9g}; "
                f"best cut={result['best_threshold']:.9g}, "
                f"max Z={result['best_significance']:.9g}"
            )
        lines.extend(
            [
                "",
                "Candidate score significance:",
                "cut         signal   S              B              Z",
            ]
        )
        for row in payload["candidate_working_points"]:
            for signal_name, point in row["s_over_sqrt_s_plus_b"].items():
                lines.append(
                    f"{row['cut']:<11.5g} {signal_name:<8s} "
                    f"{point['signal_weighted_yield']:<14.7g} "
                    f"{point['background_weighted_yield']:<14.7g} "
                    f"{point['significance']:<14.7g}"
                )
    mass_window_significance = payload["scan"].get(
        "score_significance_s_over_sqrt_s_plus_b_mass_window"
    )
    if mass_window_significance is not None:
        mass_window = mass_window_significance["mass_window"]
        lines.extend(
            [
                "",
                "Mass-window score significance (scan maximum; not a final working point):",
                f"  Selection: {mass_window['boundary_semantics']}",
                "  Z = S / sqrt(S + B)",
                "  Signal = one target truth category",
                "  Background = every other mass-window selected MC event",
            ]
        )
        for signal_name, result in mass_window_significance["signals"].items():
            lines.append(
                f"  {signal_name}: baseline Z={result['baseline_significance']:.9g}; "
                f"best cut={result['best_threshold']:.9g}, "
                f"max Z={result['best_significance']:.9g}"
            )
        lines.extend(
            [
                "",
                "Candidate mass-window score significance:",
                "cut         signal   S              B              Z",
            ]
        )
        for row in payload["candidate_working_points"]:
            for signal_name, point in row[
                "s_over_sqrt_s_plus_b_mass_window"
            ].items():
                lines.append(
                    f"{row['cut']:<11.5g} {signal_name:<8s} "
                    f"{point['signal_weighted_yield']:<14.7g} "
                    f"{point['background_weighted_yield']:<14.7g} "
                    f"{point['significance']:<14.7g}"
                )
    ar_mass_window_significance = payload["scan"].get(
        "score_significance_s_over_sqrt_s_plus_b_ar_mass_window"
    )
    if ar_mass_window_significance is not None:
        selection = ar_mass_window_significance["ar_mass_window_selection"]
        lines.extend(
            [
                "",
                "AR + mass-window score significance "
                "(scan maximum; not a final working point):",
                f"  Selection: {selection['boundary_semantics']}",
                "  No score_qcd preselection and no flavour tagging",
                "  Z = S / sqrt(S + B)",
                "  Background = every other AR mass-window selected MC event",
            ]
        )
        for signal_name, result in ar_mass_window_significance["signals"].items():
            lines.append(
                f"  {signal_name}: baseline Z={result['baseline_significance']:.9g}; "
                f"best cut={result['best_threshold']:.9g}, "
                f"max Z={result['best_significance']:.9g}"
            )

    validation = payload["validation"]
    lines.extend(
        [
            "",
            "Validation:",
            f"  candidate thresholds exact: {validation['candidate_thresholds_exact']}",
            f"  event counts monotonic: {validation['event_counts_monotonic']}",
            f"  weighted yields monotonic: {validation['weighted_yields_monotonic']}",
            f"  efficiencies in [0, 1]: {validation['efficiencies_in_unit_interval']}",
            f"  finite JSON metrics: {validation['no_nonfinite_serialized_metrics']}",
        ]
    )
    detailed = payload.get("detailed_low_score_scan")
    if detailed is not None:
        lines.extend(format_detailed_low_score_scan(detailed))
    logx = payload.get("logx_distribution")
    if logx is not None:
        lines.extend(
            [
                "",
                "Log-x score_qcd distribution:",
                f"  range: {logx['plot_range'][0]:g} to "
                f"{logx['plot_range'][1]:g}",
                f"  logarithmic bins: {logx['bins']}",
                f"  nonpositive count/yield: "
                f"{logx['score_qcd_nonpositive_event_count']}/"
                f"{logx['score_qcd_nonpositive_weighted_yield']:.8g}",
                "  reference lines: " + ", ".join(f"{cut:g}" for cut in logx["reference_lines"]),
            ]
        )
    return "\n".join(lines) + "\n"


def run_qcd_score_scan(
    *,
    config: NnStudyConfig,
    dataset: NnDataset,
    plot_dir: Path,
    summary_dir: Path,
    plot_suffix: str,
) -> tuple[list[str], dict[str, Any]]:
    settings = config.qcd_score_scan
    score = np.asarray(dataset.scores[settings.score_name], dtype=np.float64)
    weights = np.asarray(dataset.analysis_weight, dtype=np.float64)
    finite_score = np.isfinite(score)
    finite_weight = np.isfinite(weights) & (weights >= 0.0)
    eligible = finite_score & finite_weight
    if not np.any(eligible):
        raise ValueError("QCD-score scan has no finite-score, finite-weight events.")
    auto_veto = config.analysis_regions.auto_veto
    veto_threshold = settings.reference_threshold if auto_veto else qcd_veto_threshold(config)
    logx_cut = veto_threshold if auto_veto else _LOGX_CUT_THRESHOLD

    base_thresholds = (
        np.linspace(
            settings.scan_min,
            settings.scan_max,
            settings.scan_points,
        )
        if settings.scan_scale == "linear"
        else np.logspace(
            np.log10(settings.scan_min),
            np.log10(settings.scan_max),
            settings.scan_points,
        )
    )
    thresholds = np.unique(
        np.concatenate(
            [
                base_thresholds,
                np.asarray(settings.candidate_thresholds, dtype=np.float64),
            ]
        )
    )
    group_masks = {
        group.name: _group_mask(config, dataset, group) & eligible
        for group in settings.groups
    }
    group_results: dict[str, dict[str, Any]] = {}
    for group in settings.groups:
        base = group_masks[group.name]
        before_yield = float(np.sum(weights[base]))
        before_count = int(np.sum(base))
        if before_yield <= 0.0:
            raise ValueError(
                f"QCD-score scan group '{group.name}' has zero weighted yield."
            )
        # Each event starts contributing at the first strictly larger threshold.
        start = np.searchsorted(thresholds, score[base], side="right")
        counts = np.bincount(start, minlength=thresholds.size + 1)
        yields = np.bincount(start, weights=weights[base], minlength=thresholds.size + 1)
        after_yields = np.cumsum(yields[:-1])
        efficiencies = after_yields / before_yield
        if np.any(efficiencies > 1.0 + 1e-10):
            raise ValueError(f"QCD-score efficiency above 1 for group '{group.name}'.")
        group_results[group.name] = {
            "weighted_yield_before_cut": before_yield,
            "event_count_before_cut": before_count,
            "weighted_yield_after_cut": after_yields.tolist(),
            "event_count_after_cut": np.cumsum(counts[:-1]).tolist(),
            "weighted_efficiency": np.clip(efficiencies, 0.0, 1.0).tolist(),
        }

    tthcc_yields = group_results["ttHcc"]["weighted_yield_after_cut"]
    qcd_yields = group_results["qcd"]["weighted_yield_after_cut"]
    ttx_yields = group_results["ttX"]["weighted_yield_after_cut"]
    qcd_to_ttx = [
        _safe_ratio(qcd_yield, ttx_yield)
        for qcd_yield, ttx_yield in zip(qcd_yields, ttx_yields)
    ]
    significance_qcd = [
        _significance(signal, background)
        for signal, background in zip(tthcc_yields, qcd_yields)
    ]
    significance_qcd_ttx = [
        _significance(signal, qcd + ttx)
        for signal, qcd, ttx in zip(tthcc_yields, qcd_yields, ttx_yields)
    ]
    baseline_qcd = _significance(
        group_results["ttHcc"]["weighted_yield_before_cut"],
        group_results["qcd"]["weighted_yield_before_cut"],
    )
    baseline_qcd_ttx = _significance(
        group_results["ttHcc"]["weighted_yield_before_cut"],
        group_results["qcd"]["weighted_yield_before_cut"]
        + group_results["ttX"]["weighted_yield_before_cut"],
    )
    relative_qcd = [
        _safe_ratio(value, baseline_qcd) if value is not None and baseline_qcd is not None else None
        for value in significance_qcd
    ]
    relative_qcd_ttx = [
        _safe_ratio(value, baseline_qcd_ttx)
        if value is not None and baseline_qcd_ttx is not None
        else None
        for value in significance_qcd_ttx
    ]

    score_significance: dict[str, Any] | None = None
    mass_window_score_significance: dict[str, Any] | None = None
    ar_mass_window_score_significance: dict[str, Any] | None = None
    if settings.significance_enabled:
        score_significance = calculate_score_significance_scan(
            score=score,
            weights=weights,
            truth_index=dataset.truth_index,
            truth_names=config.truth_names,
            signals=settings.significance_signals,
            thresholds=thresholds,
            direction=settings.direction,
        )
        score_significance.update(
            {
                "score_name": settings.score_name,
                "score_branch": settings.score_branch,
                "scan_min": settings.scan_min,
                "scan_max": settings.scan_max,
                "configured_log_points": settings.scan_points,
                "candidate_thresholds": settings.candidate_thresholds,
            }
        )
        for signal_name, result in score_significance["signals"].items():
            score_significance[f"{signal_name}_best_cut"] = result[
                "best_threshold"
            ]
            score_significance[f"{signal_name}_best_significance"] = result[
                "best_significance"
            ]
        mass_window_selection = build_significance_mass_window_selection(
            config=config,
            dataset=dataset,
        )
        if mass_window_selection is not None:
            mass_mask, mass_window_metadata = mass_window_selection
            mass_window_score_significance = calculate_score_significance_scan(
                score=score[mass_mask],
                weights=weights[mass_mask],
                truth_index=dataset.truth_index[mass_mask],
                truth_names=config.truth_names,
                signals=settings.significance_signals,
                thresholds=thresholds,
                direction=settings.direction,
            )
            mark_mass_window_result(
                mass_window_score_significance,
                mass_window_metadata,
            )
            mass_window_score_significance.update(
                {
                    "score_name": settings.score_name,
                    "score_branch": settings.score_branch,
                    "scan_min": settings.scan_min,
                    "scan_max": settings.scan_max,
                    "configured_log_points": settings.scan_points,
                    "candidate_thresholds": settings.candidate_thresholds,
                }
            )
            for signal_name, result in mass_window_score_significance[
                "signals"
            ].items():
                mass_window_score_significance[
                    f"{signal_name}_best_cut"
                ] = result["best_threshold"]
                mass_window_score_significance[
                    f"{signal_name}_best_significance"
                ] = result["best_significance"]

            tthz_ar_cuts = [
                cut
                for cut in config.analysis_regions.ar_cuts
                if cut.score_branch == "score_ttHZ" and cut.direction == ">="
            ]
            if len(tthz_ar_cuts) != 1:
                raise ValueError(
                    "AR mass-window QCD scan requires one score_ttHZ >= AR cut."
                )
            tthz_cut = tthz_ar_cuts[0]
            if tthz_cut.score_name not in dataset.scores:
                raise KeyError("AR mass-window QCD scan requires score_ttHZ.")
            score_tthz = np.asarray(
                dataset.scores[tthz_cut.score_name], dtype=np.float64
            )
            ar_mass_mask = (
                mass_mask
                & np.isfinite(score_tthz)
                & (score_tthz >= tthz_cut.threshold)
            )
            ar_mass_window_score_significance = calculate_score_significance_scan(
                score=score[ar_mass_mask],
                weights=weights[ar_mass_mask],
                truth_index=dataset.truth_index[ar_mass_mask],
                truth_names=config.truth_names,
                signals=settings.significance_signals,
                thresholds=thresholds,
                direction=settings.direction,
            )
            mark_mass_window_result(
                ar_mass_window_score_significance,
                mass_window_metadata,
            )
            ar_mass_selection = {
                "score_name": tthz_cut.score_name,
                "score_branch": tthz_cut.score_branch,
                "direction": tthz_cut.direction,
                "threshold": tthz_cut.threshold,
                "boundary_semantics": (
                    f"{tthz_cut.score_branch} {tthz_cut.direction} "
                    f"{tthz_cut.threshold:g} AND "
                    f"{mass_window_metadata['boundary_semantics']}"
                ),
                "selected_event_count": int(np.sum(ar_mass_mask)),
                "qcd_score_preselection_applied": False,
                "flavour_tagging_applied": False,
            }
            ar_mass_window_score_significance.update(
                {
                    "score_name": settings.score_name,
                    "score_branch": settings.score_branch,
                    "scan_min": settings.scan_min,
                    "scan_max": settings.scan_max,
                    "configured_log_points": settings.scan_points,
                    "candidate_thresholds": settings.candidate_thresholds,
                    "ar_mass_window_selection": ar_mass_selection,
                    "baseline_semantics": (
                        "AR ttHZ and mass-window selected MC population before "
                        "any score_qcd cut."
                    ),
                    "scan_population": (
                        "AR ttHZ and mass-window selected MC population with "
                        "finite score_qcd and finite non-negative analysis weight."
                    ),
                }
            )
            for signal_name, result in ar_mass_window_score_significance[
                "signals"
            ].items():
                ar_mass_window_score_significance[
                    f"{signal_name}_best_cut"
                ] = result["best_threshold"]
                ar_mass_window_score_significance[
                    f"{signal_name}_best_significance"
                ] = result["best_significance"]
                result["signal_definition"] = (
                    f"AR mass-window selected truth category == {signal_name}"
                )
                result["background_definition"] = (
                    "all other AR mass-window selected MC events "
                    f"(truth category != {signal_name})"
                )

    candidate_rows: list[dict[str, Any]] = []
    candidate_indices: list[int] = []
    for cut in settings.candidate_thresholds:
        matches = np.flatnonzero(thresholds == cut)
        if len(matches) != 1:
            raise ValueError(f"Candidate threshold {cut:g} is not exact in the scan grid.")
        index = int(matches[0])
        candidate_indices.append(index)
        tthcc_eff = group_results["ttHcc"]["weighted_efficiency"][index]
        qcd_eff = group_results["qcd"]["weighted_efficiency"][index]
        row: dict[str, Any] = {
                "cut": cut,
                "ttHcc_weighted_yield_before_cut": group_results["ttHcc"]["weighted_yield_before_cut"],
                "ttHcc_weighted_yield_after_cut": tthcc_yields[index],
                "ttHcc_efficiency": tthcc_eff,
                "qcd_weighted_yield_before_cut": group_results["qcd"]["weighted_yield_before_cut"],
                "qcd_weighted_yield_after_cut": qcd_yields[index],
                "qcd_efficiency": qcd_eff,
                "qcd_rejection": 1.0 - qcd_eff,
                "ttX_weighted_yield_after_cut": ttx_yields[index],
                "qcd_to_ttX_after_cut": qcd_to_ttx[index],
                "ttHcc_event_count_after_cut": group_results["ttHcc"]["event_count_after_cut"][index],
                "qcd_event_count_after_cut": group_results["qcd"]["event_count_after_cut"][index],
                "significance_s_over_sqrt_qcd": significance_qcd[index],
                "significance_s_over_sqrt_qcd_plus_ttX": significance_qcd_ttx[index],
                "relative_significance_qcd": relative_qcd[index],
                "relative_significance_qcd_plus_ttX": relative_qcd_ttx[index],
            }
        if score_significance is not None:
            row["s_over_sqrt_s_plus_b"] = {
                signal_name: score_significance["signals"][signal_name]["points"][
                    index
                ]
                for signal_name in settings.significance_signals
            }
        if mass_window_score_significance is not None:
            row["s_over_sqrt_s_plus_b_mass_window"] = {
                signal_name: mass_window_score_significance["signals"][
                    signal_name
                ]["points"][index]
                for signal_name in settings.significance_signals
            }
        if ar_mass_window_score_significance is not None:
            row["s_over_sqrt_s_plus_b_ar_mass_window"] = {
                signal_name: ar_mass_window_score_significance["signals"][
                    signal_name
                ]["points"][index]
                for signal_name in settings.significance_signals
            }
        candidate_rows.append(row)

    distribution_bins = (
        np.linspace(
            settings.scan_min,
            settings.scan_max,
            settings.distribution_bins + 1,
        )
        if settings.scan_scale == "linear"
        else np.linspace(
            settings.distribution_log10_range[0],
            settings.distribution_log10_range[1],
            settings.distribution_bins + 1,
        )
    )
    histograms: dict[str, np.ndarray] = {}
    for name in ("ttHcc", "qcd", "ttX"):
        positive = group_masks[name] & (
            np.ones(score.shape, dtype=bool)
            if settings.scan_scale == "linear"
            else score > 0.0
        )
        distribution_values = (
            score[positive]
            if settings.scan_scale == "linear"
            else np.log10(score[positive])
        )
        histograms[name] = np.histogram(
            distribution_values,
            bins=distribution_bins,
            weights=weights[positive],
        )[0].astype(np.float64)

    working_point_bins = (
        np.linspace(
            settings.working_point_score_range[0],
            settings.working_point_score_range[1],
            settings.working_point_bins + 1,
        )
        if settings.working_point_scale == "linear"
        else np.geomspace(
            settings.working_point_score_range[0],
            settings.working_point_score_range[1],
            settings.working_point_bins + 1,
        )
    )
    working_point_yields: dict[str, np.ndarray] = {}
    working_point_shapes: dict[str, np.ndarray] = {}
    normalized_integrals: dict[str, float | None] = {}
    for group in settings.distribution_groups:
        mask = _group_mask(config, dataset, group) & eligible
        histogram = np.histogram(
            score[mask], bins=working_point_bins, weights=weights[mask]
        )[0].astype(np.float64)
        integral = float(np.sum(histogram))
        working_point_yields[group.name] = histogram
        if integral > 0.0:
            shape = histogram / integral
            working_point_shapes[group.name] = shape
            normalized_integrals[group.name] = float(np.sum(shape))
        else:
            working_point_shapes[group.name] = np.zeros_like(histogram)
            normalized_integrals[group.name] = None

    detailed_low_score_scan: dict[str, Any] | None = None
    logx_bins: np.ndarray | None = None
    logx_histograms: dict[str, np.ndarray] | None = None
    logx_metadata: dict[str, Any] | None = None
    if veto_threshold is not None:
        detailed_low_score_scan = build_detailed_low_score_scan(
            config=config,
            dataset=dataset,
            score=score,
            weights=weights,
            eligible=eligible,
        )
        logx_bins, logx_histograms, logx_metadata = build_logx_distribution(
            config=config,
            dataset=dataset,
            score=score,
            weights=weights,
            eligible=eligible,
        )

    if auto_veto:
        # Preserve the fine low-score bins and split a bin if the optimum falls inside it.
        edges = _qcd_region_visualization_bins(0.10)
        aligned = np.isclose(edges, veto_threshold, rtol=0, atol=1e-12)
        analysis_region_bins = np.sort(np.append(edges[~aligned], veto_threshold))
    else:
        analysis_region_bins = _qcd_region_visualization_bins(veto_threshold)
    analysis_region_widths = np.diff(analysis_region_bins)
    analysis_region_densities: dict[str, np.ndarray] = {}
    for group in settings.distribution_groups:
        mask = _group_mask(config, dataset, group) & eligible
        histogram = np.histogram(
            score[mask], bins=analysis_region_bins, weights=weights[mask]
        )[0].astype(np.float64)
        analysis_region_densities[group.name] = _normalized_variable_bin_density(
            histogram, analysis_region_widths
        )

    qcd_plot_dir = plot_dir / "qcd_score_scan"
    plot_paths = {
        "score_distribution": qcd_plot_dir / (
            f"score_qcd{plot_suffix}"
            if settings.scan_scale == "linear"
            else f"log10_score_qcd{plot_suffix}"
        ),
        "expected_yields": qcd_plot_dir / f"expected_yield_vs_cut{plot_suffix}",
        "efficiencies": qcd_plot_dir / f"efficiency_vs_cut{plot_suffix}",
        "roc_like": qcd_plot_dir / f"qcd_efficiency_vs_tthcc_efficiency{plot_suffix}",
        "qcd_to_ttX": qcd_plot_dir / f"qcd_to_ttx_ratio_vs_cut{plot_suffix}",
        "relative_significance": qcd_plot_dir / f"relative_significance_improvement_vs_cut{plot_suffix}",
        "working_point_distribution": qcd_plot_dir / f"qcd_score_distribution{plot_suffix}",
        "working_point_distribution_yield": qcd_plot_dir / f"qcd_score_distribution__yield{plot_suffix}",
        "analysis_region_distribution": qcd_plot_dir / (
            f"qcd_score_distribution__analysis_regions{plot_suffix}"
        ),
    }
    if logx_metadata is not None:
        plot_paths["logx_distribution"] = (
            qcd_plot_dir / f"qcd_score_distribution__logx{plot_suffix}"
        )
        tag = f"{logx_cut:g}".replace(".", "p")
        plot_paths["logx_cut_distribution"] = (
            qcd_plot_dir / f"qcd_score_distribution__logx_cut_{tag}{plot_suffix}"
        )
    if score_significance is not None:
        plot_paths["significance_s_over_sqrt_s_plus_b"] = qcd_plot_dir / (
            f"qcd_cut_scan__significance_s_over_sqrt_s_plus_b{plot_suffix}"
        )
    if mass_window_score_significance is not None:
        plot_paths[
            "significance_s_over_sqrt_s_plus_b_mass_window"
        ] = qcd_plot_dir / (
            "qcd_cut_scan__significance_s_over_sqrt_s_plus_b__"
            f"{mass_window_suffix(mass_window_score_significance['mass_window'])}"
            f"{plot_suffix}"
        )
    if ar_mass_window_score_significance is not None:
        ar_selection = ar_mass_window_score_significance[
            "ar_mass_window_selection"
        ]
        threshold_token = f"{ar_selection['threshold']:g}".replace(".", "p")
        plot_paths[
            "significance_s_over_sqrt_s_plus_b_ar_mass_window"
        ] = qcd_plot_dir / (
            "qcd_cut_scan__significance_s_over_sqrt_s_plus_b__"
            f"score_ttHZ_ge_{threshold_token}__"
            f"{mass_window_suffix(ar_mass_window_score_significance['mass_window'])}"
            f"{plot_suffix}"
        )
    plot_qcd_score_distribution(
        outpath=plot_paths["score_distribution"],
        bins=distribution_bins,
        histograms=histograms,
        groups=settings.groups,
        xscale="linear",
    )
    plot_qcd_expected_yields(
        outpath=plot_paths["expected_yields"],
        thresholds=thresholds,
        yields={name: np.asarray(group_results[name]["weighted_yield_after_cut"]) for name in ("ttHcc", "qcd", "ttX")},
        groups=settings.groups,
        xscale=settings.scan_scale,
    )
    tthcc_efficiency = np.asarray(group_results["ttHcc"]["weighted_efficiency"])
    qcd_efficiency = np.asarray(group_results["qcd"]["weighted_efficiency"])
    plot_qcd_efficiencies(
        outpath=plot_paths["efficiencies"],
        thresholds=thresholds,
        tthcc_efficiency=tthcc_efficiency,
        qcd_efficiency=qcd_efficiency,
        groups=settings.groups,
        xscale=settings.scan_scale,
    )
    plot_qcd_roc_like(
        outpath=plot_paths["roc_like"],
        tthcc_efficiency=tthcc_efficiency,
        qcd_efficiency=qcd_efficiency,
        candidate_points=candidate_rows,
    )
    plot_qcd_to_ttx_ratio(
        outpath=plot_paths["qcd_to_ttX"],
        thresholds=thresholds,
        ratio=_as_plot_array(qcd_to_ttx),
        xscale=settings.scan_scale,
    )
    plot_qcd_relative_significance(
        outpath=plot_paths["relative_significance"],
        thresholds=thresholds,
        qcd_only=_as_plot_array(relative_qcd),
        qcd_plus_ttx=_as_plot_array(relative_qcd_ttx),
        xscale=settings.scan_scale,
    )
    if score_significance is not None:
        truths_by_name = {
            truth.name: truth for truth in config.truth_categories
        }
        plot_score_significance(
            outpath=plot_paths["significance_s_over_sqrt_s_plus_b"],
            thresholds=thresholds,
            signal_results=score_significance["signals"],
            signal_styles={
                name: {
                    "label": truths_by_name[name].label,
                    "color": truths_by_name[name].color,
                }
                for name in settings.significance_signals
            },
            score_branch=settings.score_branch,
            direction=settings.direction,
            xscale=settings.scan_scale,
            candidate_thresholds=settings.candidate_thresholds,
        )
    if mass_window_score_significance is not None:
        truths_by_name = {
            truth.name: truth for truth in config.truth_categories
        }
        plot_score_significance(
            outpath=plot_paths[
                "significance_s_over_sqrt_s_plus_b_mass_window"
            ],
            thresholds=thresholds,
            signal_results=mass_window_score_significance["signals"],
            signal_styles={
                name: {
                    "label": truths_by_name[name].label,
                    "color": truths_by_name[name].color,
                }
                for name in settings.significance_signals
            },
            score_branch=settings.score_branch,
            direction=settings.direction,
            xscale=settings.scan_scale,
            candidate_thresholds=settings.candidate_thresholds,
            selection_label=mass_window_score_significance["mass_window"][
                "boundary_semantics"
            ],
        )
    if ar_mass_window_score_significance is not None:
        truths_by_name = {
            truth.name: truth for truth in config.truth_categories
        }
        plot_score_significance(
            outpath=plot_paths[
                "significance_s_over_sqrt_s_plus_b_ar_mass_window"
            ],
            thresholds=thresholds,
            signal_results=ar_mass_window_score_significance["signals"],
            signal_styles={
                name: {
                    "label": truths_by_name[name].label,
                    "color": truths_by_name[name].color,
                }
                for name in settings.significance_signals
            },
            score_branch=settings.score_branch,
            direction=settings.direction,
            xscale=settings.scan_scale,
            candidate_thresholds=settings.candidate_thresholds,
            selection_label=ar_mass_window_score_significance[
                "ar_mass_window_selection"
            ]["boundary_semantics"],
        )
    plot_qcd_working_point_distribution(
        outpath=plot_paths["working_point_distribution"],
        bins=working_point_bins,
        histograms=working_point_shapes,
        groups=settings.distribution_groups,
        reference_threshold=settings.reference_threshold,
        normalize=True,
        xscale=settings.working_point_scale,
    )
    plot_qcd_working_point_distribution(
        outpath=plot_paths["working_point_distribution_yield"],
        bins=working_point_bins,
        histograms=working_point_yields,
        groups=settings.distribution_groups,
        reference_threshold=settings.reference_threshold,
        normalize=False,
        xscale=settings.working_point_scale,
    )
    if (
        logx_metadata is not None
        and logx_bins is not None
        and logx_histograms is not None
    ):
        plot_qcd_logx_distribution(
            outpath=plot_paths["logx_distribution"],
            bins=logx_bins,
            histograms=logx_histograms,
            groups=settings.distribution_groups,
            reference_lines=logx_metadata["reference_lines"],
            working_point=logx_cut if auto_veto else None,
        )
        plot_qcd_working_point_distribution(
            outpath=plot_paths["logx_cut_distribution"],
            bins=logx_bins,
            histograms=logx_histograms,
            groups=settings.distribution_groups,
            reference_threshold=logx_cut,
            cut_label=rf"keep $s_{{\mathrm{{QCD}}}} < {logx_cut:g}$" if auto_veto else None,
            energy_tev=config.energy_tev if auto_veto else None,
            normalize=True,
            xscale="log",
        )
    if auto_veto and veto_threshold == 1.0:
        plot_qcd_working_point_distribution(
            outpath=plot_paths["analysis_region_distribution"], bins=working_point_bins,
            histograms=working_point_shapes, groups=settings.distribution_groups,
            reference_threshold=veto_threshold, normalize=True, xscale="linear",
            energy_tev=config.energy_tev, cut_label="keep score_qcd < 1",
        )
    elif veto_threshold is None:
        plot_qcd_analysis_region_distribution(
            outpath=plot_paths["analysis_region_distribution"],
            bins=analysis_region_bins,
            histograms=analysis_region_densities,
            groups=settings.distribution_groups,
            ar_upper=0.10,
            vr_upper=0.20,
        )
    else:
        plot_qcd_veto_distribution(
            outpath=plot_paths["analysis_region_distribution"],
            bins=analysis_region_bins,
            histograms=analysis_region_densities,
            groups=settings.distribution_groups,
            veto_threshold=veto_threshold,
        )

    weighted_monotonic = all(
        _nondecreasing(group_results[name]["weighted_yield_after_cut"])
        for name in group_results
    )
    count_monotonic = all(
        np.all(np.diff(group_results[name]["event_count_after_cut"]) >= 0)
        for name in group_results
    )
    efficiencies_valid = all(
        np.all(
            (np.asarray(group_results[name]["weighted_efficiency"]) >= 0.0)
            & (np.asarray(group_results[name]["weighted_efficiency"]) <= 1.0)
        )
        for name in group_results
    )
    normalized_shapes_valid = all(
        integral is None or np.isclose(integral, 1.0, rtol=0.0, atol=1e-12)
        for integral in normalized_integrals.values()
    )
    if not weighted_monotonic or not count_monotonic or not efficiencies_valid:
        raise ValueError("QCD-score scan failed monotonicity or efficiency validation.")

    finite_values = score[finite_score]
    payload: dict[str, Any] = {
        "schema_version": 1,
        "channel": config.channel,
        "score_name": settings.score_name,
        "score_branch": settings.score_branch,
        "direction": settings.direction,
        "selection": config.selection,
        "event_population": (
            "Configured MC samples after per-sample stitching and the NN-study selection; "
            "no additional QCD-scan physics selection. Scan metrics require finite score_qcd "
            "and finite non-negative analysis weight."
        ),
        "weighting": "sample_norm * abs(raw event weight)",
        "significance_mass_window": (
            None
            if mass_window_score_significance is None
            else mass_window_score_significance["mass_window"]
        ),
        "data_comparison": {
            "included": False,
            "reason": "Data normalization and trigger compatibility are not configured; this expected-yield scan is MC-only.",
        },
        "groups": [
            {
                "name": group.name,
                "label": group.label,
                "truth_categories": group.truth_categories,
            }
            for group in settings.groups
        ],
        "score_diagnostics": {
            "total_count": int(score.size),
            "finite_count": int(np.sum(finite_score)),
            "nonfinite_count": int(np.sum(~finite_score)),
            "nonpositive_count": int(np.sum(finite_score & (score <= 0.0))),
            "finite_min": float(np.min(finite_values)),
            "finite_max": float(np.max(finite_values)),
            "distribution_axis": settings.scan_scale,
            "distribution_range": [settings.scan_min, settings.scan_max],
            "distribution_bins": settings.distribution_bins,
            "log10_distribution_range": list(settings.distribution_log10_range),
        },
        "working_point_distribution": {
            "score_range": list(settings.working_point_score_range),
            "bins": settings.working_point_bins,
            "bin_edges": working_point_bins.tolist(),
            "binning": f"{settings.working_point_scale.capitalize()} edges in score_qcd.",
            "normalization": (
                "Each non-empty displayed group is independently normalized to unit "
                "weighted integral over the plotted score range."
            ),
            "weighting": "sample_norm * abs(raw event weight)",
            "reference_threshold": settings.reference_threshold,
            "reference_threshold_semantics": (
                "Mass-inclusive AR ttHcc maximum of S/sqrt(S+B)." if auto_veto else
                "Visualization setting only; not a selected final working point."
            ),
            "kept_side": (
                "not visualized"
                if settings.reference_threshold is None
                else "score_qcd < reference_threshold"
            ),
            "rejected_side": (
                "not visualized"
                if settings.reference_threshold is None
                else f"score_qcd {'>=' if auto_veto else '>'} reference_threshold"
            ),
            "groups": [
                {
                    "name": group.name,
                    "label": group.label,
                    "truth_categories": group.truth_categories,
                    "weighted_yield_in_plot_range": float(
                        np.sum(working_point_yields[group.name])
                    ),
                    "normalized_histogram_integral": normalized_integrals[group.name],
                }
                for group in settings.distribution_groups
            ],
        },
        "qcd_veto_visualization": {
            "plot": str(plot_paths["analysis_region_distribution"]),
            "role": (
                "legacy AR/VR visualization"
                if veto_threshold is None
                else "standalone QCD veto"
            ),
            "veto_threshold": veto_threshold,
            "accepted_side": (
                None if veto_threshold is None else "score_qcd < qcd_veto_threshold"
            ),
            "rejected_side": (
                None if veto_threshold is None else "score_qcd >= qcd_veto_threshold"
            ),
            "bin_edges": analysis_region_bins.tolist(),
            "low_score_bin_width": (
                None if veto_threshold is None else 0.005
            ),
            "high_score_bin_width": (
                None if veto_threshold is None else 0.05
            ),
            "normalization": (
                "One global weighted normalization per group over [0, 1], followed "
                "by division by each variable bin width. Both panels show slices of "
                "the same normalized-density histogram."
            ),
            "contains_ar_or_vr_labels": False if veto_threshold is not None else True,
        },
        "candidate_thresholds": settings.candidate_thresholds,
        "scan": {
            "configured_min": settings.scan_min,
            "configured_max": settings.scan_max,
            "configured_log_points": settings.scan_points,
            "configured_points": settings.scan_points,
            "scale": settings.scan_scale,
            "thresholds": thresholds.tolist(),
            "groups": group_results,
            "qcd_to_ttX": qcd_to_ttx,
            "significance": {
                "definition": "S/sqrt(B), with S=ttHcc; diagnostic only.",
                "baseline_no_cut_qcd": baseline_qcd,
                "baseline_no_cut_qcd_plus_ttX": baseline_qcd_ttx,
                "qcd": significance_qcd,
                "qcd_plus_ttX": significance_qcd_ttx,
                "relative_qcd": relative_qcd,
                "relative_qcd_plus_ttX": relative_qcd_ttx,
            },
            "score_significance_s_over_sqrt_s_plus_b": score_significance,
            "score_significance_s_over_sqrt_s_plus_b_mass_window": (
                mass_window_score_significance
            ),
            "score_significance_s_over_sqrt_s_plus_b_ar_mass_window": (
                ar_mass_window_score_significance
            ),
        },
        "candidate_working_points": candidate_rows,
        "validation": {
            "candidate_thresholds_exact": [thresholds[index] for index in candidate_indices] == settings.candidate_thresholds,
            "event_counts_monotonic": count_monotonic,
            "weighted_yields_monotonic": weighted_monotonic,
            "efficiencies_in_unit_interval": efficiencies_valid,
            "working_point_bin_edges_positive": bool(np.all(working_point_bins > 0.0)),
            "working_point_bin_edges_valid_for_scale": bool(
                np.all(working_point_bins > 0.0)
                if settings.working_point_scale == "log"
                else np.all(working_point_bins >= 0.0)
            ),
            "working_point_histograms_normalized": normalized_shapes_valid,
            "working_point_rejected_side_is_high_score": (
                None if settings.reference_threshold is None else True
            ),
            "score_significance": (
                None
                if score_significance is None
                else score_significance["validation"]
            ),
            "score_significance_mass_window": (
                None
                if mass_window_score_significance is None
                else mass_window_score_significance["validation"]
            ),
            "score_significance_ar_mass_window": (
                None
                if ar_mass_window_score_significance is None
                else ar_mass_window_score_significance["validation"]
            ),
            "no_nonfinite_serialized_metrics": True,
        },
        "plots": {name: str(path) for name, path in plot_paths.items()},
    }
    if auto_veto:
        payload["ar_ttHcc_best_cut"] = veto_threshold
    if detailed_low_score_scan is not None:
        payload["detailed_low_score_scan"] = detailed_low_score_scan
    if logx_metadata is not None:
        logx_metadata["plot"] = str(plot_paths["logx_distribution"])
        logx_metadata["cut_visualization"] = {
            "plot": str(plot_paths["logx_cut_distribution"]),
            "threshold": logx_cut,
            "kept_side": f"score_qcd < {logx_cut:g}",
            "rejected_side": f"score_qcd >= {logx_cut:g}",
        }
        payload["logx_distribution"] = logx_metadata

    json_path = summary_dir / "qcd_score_scan.json"
    text_path = summary_dir / "qcd_score_scan.txt"
    write_json(json_path, payload)
    write_text(text_path, _format_summary(payload))
    return [str(path) for path in plot_paths.values()], payload
