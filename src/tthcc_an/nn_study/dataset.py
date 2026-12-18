from __future__ import annotations

from ast import literal_eval
from collections import Counter
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import awkward as ak
import numpy as np
import uproot

from tthcc_an.config_loader import load_json_maybe_with_comments
from tthcc_an.nn_study.config import NnSample, NnStudyConfig, load_pepper_json, pepper_xsec_fb
from tthcc_an.nn_study.definitions import classify_truth_categories, evaluate_mask


@dataclass(frozen=True)
class NnDataset:
    scores: dict[str, np.ndarray]
    truth_index: np.ndarray
    prediction_truth_index: np.ndarray
    truth_match_count: np.ndarray
    prediction_truth_match_count: np.ndarray
    diagnostic_truth_masks: dict[str, np.ndarray]
    sample_index: np.ndarray
    raw_weight: np.ndarray
    analysis_weight: np.ndarray
    signed_weight: np.ndarray
    analysis_columns: dict[str, np.ndarray]
    sample_summaries: list[dict[str, Any]]
    totals: dict[str, int]

    def score_matrix(self, names: list[str]) -> np.ndarray:
        return np.column_stack([self.scores[name] for name in names])


def _load_normalization_metadata(config: NnStudyConfig) -> tuple[dict[str, float], dict[str, float]]:
    gen_sumw_path = Path(config.gen_sumw_file)
    xsec_path = Path(config.xsec_file)
    if not gen_sumw_path.exists():
        raise FileNotFoundError(f"gen_sumw file does not exist: {gen_sumw_path}")
    if not xsec_path.exists():
        raise FileNotFoundError(f"Cross-section file does not exist: {xsec_path}")
    gen_sumw_payload = load_json_maybe_with_comments(gen_sumw_path)
    xsec_payload = load_pepper_json(xsec_path)
    gen_sumw_map = {
        str(dataset): float(value["gen_sumw"] if isinstance(value, dict) else value)
        for dataset, value in gen_sumw_payload.items()
    }
    xsec_map = {s.dataset: pepper_xsec_fb(xsec_payload, s.dataset) for s in config.samples if s.dataset in xsec_payload}
    return gen_sumw_map, xsec_map


def _sample_normalization(
    sample: NnSample,
    config: NnStudyConfig,
    gen_sumw_map: dict[str, float],
    xsec_map: dict[str, float],
) -> tuple[float, float, float]:
    if sample.dataset not in gen_sumw_map:
        raise KeyError(f"Missing gen_sumw for dataset '{sample.dataset}'.")
    if sample.dataset not in xsec_map:
        raise KeyError(f"Missing cross section for dataset '{sample.dataset}'.")
    gen_sumw = gen_sumw_map[sample.dataset]
    xsec_fb = xsec_map[sample.dataset]
    if gen_sumw == 0:
        raise ValueError(f"gen_sumw is zero for dataset '{sample.dataset}'.")
    return config.lumi_fb * xsec_fb / gen_sumw, gen_sumw, xsec_fb


def _to_numpy(values: ak.Array, *, flatten_first: bool) -> np.ndarray:
    if flatten_first:
        values = ak.fill_none(ak.firsts(values), np.nan)
    result = np.asarray(ak.to_numpy(values))
    if result.ndim != 1:
        raise ValueError("NN-study branches must be scalar or configured in flatten_first_branches.")
    return result


def _empty_dataset(
    config: NnStudyConfig,
    score_names: list[str],
    analysis_branches: list[str],
) -> NnDataset:
    return NnDataset(
        scores={name: np.array([], dtype=np.float64) for name in score_names},
        truth_index=np.array([], dtype=np.int16),
        prediction_truth_index=np.array([], dtype=np.int16),
        truth_match_count=np.array([], dtype=np.int16),
        prediction_truth_match_count=np.array([], dtype=np.int16),
        diagnostic_truth_masks={
            truth.name: np.array([], dtype=bool)
            for truth in config.diagnostic_truth_categories
        },
        sample_index=np.array([], dtype=np.int16),
        raw_weight=np.array([], dtype=np.float64),
        analysis_weight=np.array([], dtype=np.float64),
        signed_weight=np.array([], dtype=np.float64),
        analysis_columns={
            name: np.array([], dtype=np.float64) for name in analysis_branches
        },
        sample_summaries=[],
        totals={
            "files_discovered": 0,
            "files_zero_bytes": 0,
            "files_attempted": 0,
            "files_processed": 0,
            "files_missing_tree": 0,
            "events_read": 0,
            "events_selected": 0,
            "events_classified": 0,
            "events_unclassified": 0,
            "fine_events_classified": 0,
            "fine_events_unclassified": 0,
            "fine_events_multiply_assigned": 0,
            "coarse_events_classified": 0,
            "coarse_events_unclassified": 0,
            "coarse_events_multiply_assigned": 0,
        },
    )


def _update_unclassified_diagnostics(
    counter: Counter[tuple[Any, ...]],
    columns: dict[str, np.ndarray],
    mask: np.ndarray,
    branches: list[str],
) -> None:
    indices = np.flatnonzero(mask)
    for index in indices:
        counter[tuple(np.asarray(columns[name])[index].item() for name in branches)] += 1


def _format_unclassified_diagnostics(
    counter: Counter[tuple[Any, ...]], branches: list[str]
) -> list[dict[str, Any]]:
    return [
        {
            "count": count,
            "truth_variables": dict(zip(branches, values)),
        }
        for values, count in counter.most_common(20)
    ]


def load_nn_dataset(
    config: NnStudyConfig,
    *,
    score_names: list[str] | None = None,
    analysis_branches: list[str] | None = None,
) -> NnDataset:
    loaded_score_names = list(
        config.all_score_names if score_names is None else score_names
    )
    loaded_analysis_branches = list(
        config.analysis_branches
        if analysis_branches is None
        else analysis_branches
    )
    gen_sumw_map, xsec_map = _load_normalization_metadata(config)
    merged = config.merged_weight_normalization
    merged_xsecs = load_pepper_json(merged["xsec_file"]) if merged else None
    requested = config.requested_branches_for(
        score_names=loaded_score_names,
        analysis_branches=loaded_analysis_branches,
    )
    flatten_first = set(config.flatten_first_branches)
    score_by_name = {score.name: score for score in config.all_scores}
    score_by_branch = {
        score_by_name[name].branch: name for name in loaded_score_names
    }

    score_buffers: dict[str, list[np.ndarray]] = {
        name: [] for name in loaded_score_names
    }
    truth_buffers: list[np.ndarray] = []
    prediction_truth_buffers: list[np.ndarray] = []
    truth_match_count_buffers: list[np.ndarray] = []
    prediction_truth_match_count_buffers: list[np.ndarray] = []
    diagnostic_truth_buffers: dict[str, list[np.ndarray]] = {
        truth.name: [] for truth in config.diagnostic_truth_categories
    }
    sample_index_buffers: list[np.ndarray] = []
    raw_weight_buffers: list[np.ndarray] = []
    analysis_weight_buffers: list[np.ndarray] = []
    signed_weight_buffers: list[np.ndarray] = []
    analysis_buffers: dict[str, list[np.ndarray]] = {
        name: [] for name in loaded_analysis_branches
    }
    sample_summaries: list[dict[str, Any]] = []
    totals = _empty_dataset(
        config, loaded_score_names, loaded_analysis_branches
    ).totals.copy()

    for sample_number, sample in enumerate(config.samples, start=1):
        sample_norm, gen_sumw, xsec_fb = _sample_normalization(
            sample, config, gen_sumw_map, xsec_map
        )
        summary: dict[str, Any] = {
            "name": sample.name,
            "dataset": sample.dataset,
            "label": sample.label,
            "sample_selection": sample.selection,
            "files_discovered": len(sample.files),
            "zero_byte_paths": [],
            "files_attempted": 0,
            "files_processed": 0,
            "files_missing_tree": 0,
            "events_read": 0,
            "events_selected": 0,
            "events_classified": 0,
            "events_unclassified": 0,
            "fine_events_classified": 0,
            "fine_events_unclassified": 0,
            "fine_events_multiply_assigned": 0,
            "coarse_events_classified": 0,
            "coarse_events_unclassified": 0,
            "coarse_events_multiply_assigned": 0,
            "sample_norm": float(sample_norm),
            "gen_sumw": float(gen_sumw),
            "xsec_fb": float(xsec_fb),
            "analysis_weight_sum": 0.0,
            "signed_weight_sum": 0.0,
        }
        if merged:
            merge_factor = merged["lumi_fb"] * pepper_xsec_fb(merged_xsecs, sample.dataset) / gen_sumw
            if not np.isfinite(merge_factor) or merge_factor == 0:
                raise ValueError(f"Invalid merged MC normalization for {sample.dataset}")
            summary["input_merge_factor"] = merge_factor
        fine_unclassified: Counter[tuple[Any, ...]] = Counter()
        coarse_unclassified: Counter[tuple[Any, ...]] = Counter()
        print(
            f"[{sample_number}/{len(config.samples)}] {sample.name}: "
            f"{len(sample.files)} files discovered",
            flush=True,
        )
        seen_chunks = {}
        if config.deduplicate_pepper_chunks:
            summary["duplicate_event_files"] = []
        valid_files = 0
        for path in sample.files:
            if config.max_files_per_sample is not None and valid_files >= config.max_files_per_sample:
                break
            summary["files_attempted"] += 1
            totals["files_attempted"] += 1
            try:
                source = uproot.open(path)
            except OSError as error:
                # Stat only failed opens to avoid an extra EOS lookup for every good file.
                if error.errno is not None or Path(path).stat().st_size != 0:
                    raise
                summary["zero_byte_paths"].append(str(path))
                totals["files_zero_bytes"] += 1
                print(f"Skipping zero-byte ROOT file: {path}", flush=True)
                continue
            with source as root_file:
                if config.tree_name not in root_file:
                    summary["files_missing_tree"] += 1
                    totals["files_missing_tree"] += 1
                    continue
                tree = root_file[config.tree_name]
                if config.deduplicate_pepper_chunks and tree.num_entries:
                    source_name, start, stop = literal_eval(str(root_file["identifier"]))
                    # Redirectors can differ for the same CMS logical file.
                    prefix, marker, suffix = source_name.partition("/store/")
                    chunk = (marker + suffix if marker else prefix, start, stop)
                    if chunk in seen_chunks:
                        if seen_chunks[chunk] != tree.num_entries:
                            raise ValueError(f"Inconsistent event counts for duplicate chunk in {path}")
                        summary["duplicate_event_files"].append(str(path))
                        continue
                    seen_chunks[chunk] = tree.num_entries
                valid_files += 1
                summary["files_processed"] += 1
                totals["files_processed"] += 1
                missing = sorted(set(requested) - set(tree.keys()))
                if missing:
                    raise KeyError(f"Missing branches in {path}: {', '.join(missing)}")

                for arrays in tree.iterate(requested, library="ak", how=dict, step_size=config.uproot_step_size):
                    size = len(arrays[requested[0]])
                    summary["events_read"] += size
                    totals["events_read"] += size
                    columns = {
                        branch: _to_numpy(arrays[branch], flatten_first=branch in flatten_first)
                        for branch in requested
                    }
                    mask = evaluate_mask(sample.selection, columns, size)
                    mask &= evaluate_mask(config.selection, columns, size)
                    if not np.any(mask):
                        continue
                    selected_columns = {name: values[mask] for name, values in columns.items()}
                    selected = int(np.sum(mask))
                    truth_columns = {**selected_columns, "sample_label": np.asarray(sample.label)}
                    truth_index, truth_match_count, _ = classify_truth_categories(
                        config.truth_categories, truth_columns, selected
                    )
                    if config.uses_distinct_prediction_truth:
                        (
                            prediction_truth_index,
                            prediction_truth_match_count,
                            _,
                        ) = classify_truth_categories(
                            config.prediction_truth_categories,
                            truth_columns,
                            selected,
                        )
                    else:
                        prediction_truth_index = truth_index.copy()
                        prediction_truth_match_count = truth_match_count.copy()
                    diagnostic_masks: dict[str, np.ndarray] = {}
                    if config.diagnostic_truth_categories:
                        _, _, diagnostic_masks = classify_truth_categories(
                            config.diagnostic_truth_categories,
                            truth_columns,
                            selected,
                        )
                    classified = truth_index >= 0
                    n_classified = int(np.sum(classified))
                    n_unclassified = selected - n_classified
                    n_multiply_assigned = int(np.sum(truth_match_count > 1))
                    coarse_classified = prediction_truth_index >= 0
                    n_coarse_classified = int(np.sum(coarse_classified))
                    n_coarse_unclassified = selected - n_coarse_classified
                    n_coarse_multiply_assigned = int(
                        np.sum(prediction_truth_match_count > 1)
                    )
                    _update_unclassified_diagnostics(
                        fine_unclassified,
                        selected_columns,
                        ~classified,
                        config.truth_branches,
                    )
                    _update_unclassified_diagnostics(
                        coarse_unclassified,
                        selected_columns,
                        ~coarse_classified,
                        config.truth_branches,
                    )

                    raw_weight = np.asarray(
                        selected_columns[config.weight_branch], dtype=np.float64
                    )
                    if merged:
                        # Pepper's merged weight already includes its own luminosity and cross section.
                        raw_weight = raw_weight / merge_factor
                    analysis_weight = sample_norm * np.abs(raw_weight)
                    signed_weight = sample_norm * raw_weight
                    for branch, score_name in score_by_branch.items():
                        score_buffers[score_name].append(
                            np.asarray(selected_columns[branch], dtype=np.float64)
                        )
                    truth_buffers.append(truth_index)
                    prediction_truth_buffers.append(prediction_truth_index)
                    truth_match_count_buffers.append(truth_match_count)
                    prediction_truth_match_count_buffers.append(
                        prediction_truth_match_count
                    )
                    for name, diagnostic_mask in diagnostic_masks.items():
                        diagnostic_truth_buffers[name].append(diagnostic_mask)
                    sample_index_buffers.append(
                        np.full(selected, sample_number - 1, dtype=np.int16)
                    )
                    raw_weight_buffers.append(raw_weight)
                    analysis_weight_buffers.append(analysis_weight)
                    signed_weight_buffers.append(signed_weight)
                    for branch in loaded_analysis_branches:
                        analysis_buffers[branch].append(np.asarray(selected_columns[branch]))

                    summary["events_selected"] += selected
                    summary["events_classified"] += n_classified
                    summary["events_unclassified"] += n_unclassified
                    summary["fine_events_classified"] += n_classified
                    summary["fine_events_unclassified"] += n_unclassified
                    summary["fine_events_multiply_assigned"] += n_multiply_assigned
                    summary["coarse_events_classified"] += n_coarse_classified
                    summary["coarse_events_unclassified"] += n_coarse_unclassified
                    summary["coarse_events_multiply_assigned"] += (
                        n_coarse_multiply_assigned
                    )
                    summary["analysis_weight_sum"] += float(np.sum(analysis_weight[classified]))
                    summary["signed_weight_sum"] += float(np.sum(signed_weight[classified]))
                    totals["events_selected"] += selected
                    totals["events_classified"] += n_classified
                    totals["events_unclassified"] += n_unclassified
                    totals["fine_events_classified"] += n_classified
                    totals["fine_events_unclassified"] += n_unclassified
                    totals["fine_events_multiply_assigned"] += n_multiply_assigned
                    totals["coarse_events_classified"] += n_coarse_classified
                    totals["coarse_events_unclassified"] += n_coarse_unclassified
                    totals["coarse_events_multiply_assigned"] += (
                        n_coarse_multiply_assigned
                    )

        if sample.files and len(summary["zero_byte_paths"]) == len(sample.files):
            raise ValueError(f"All ROOT inputs for {sample.name} are zero bytes.")
        totals["files_discovered"] += len(sample.files)
        summary["fine_unclassified_diagnostics"] = _format_unclassified_diagnostics(
            fine_unclassified, config.truth_branches
        )
        summary["coarse_unclassified_diagnostics"] = _format_unclassified_diagnostics(
            coarse_unclassified, config.truth_branches
        )
        sample_summaries.append(summary)

    if not truth_buffers:
        raise ValueError("No events passed the configured sample and event selections.")
    return NnDataset(
        scores={name: np.concatenate(parts) for name, parts in score_buffers.items()},
        truth_index=np.concatenate(truth_buffers),
        prediction_truth_index=np.concatenate(prediction_truth_buffers),
        truth_match_count=np.concatenate(truth_match_count_buffers),
        prediction_truth_match_count=np.concatenate(
            prediction_truth_match_count_buffers
        ),
        diagnostic_truth_masks={
            name: np.concatenate(parts) if parts else np.array([], dtype=bool)
            for name, parts in diagnostic_truth_buffers.items()
        },
        sample_index=np.concatenate(sample_index_buffers),
        raw_weight=np.concatenate(raw_weight_buffers),
        analysis_weight=np.concatenate(analysis_weight_buffers),
        signed_weight=np.concatenate(signed_weight_buffers),
        analysis_columns={
            name: np.concatenate(parts) if parts else np.array([], dtype=np.float64)
            for name, parts in analysis_buffers.items()
        },
        sample_summaries=sample_summaries,
        totals=totals,
    )
