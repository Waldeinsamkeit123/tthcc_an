from dataclasses import replace
import json
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import awkward as ak
import numpy as np
import uproot

from tthcc_an.nn_study.config import load_nn_study_config
from tthcc_an.nn_study.definitions import classify_truth_categories
from tthcc_an.nn_study.non_tt_score_scan import run_non_tt_score_scan
from tthcc_an.nn_study.regressed_mass_fine_binning import load_data_cache, prepare_data_cache


def config(tmp_path):
    repo = Path(__file__).resolve().parents[1]
    return load_nn_study_config(repo / "config/nn_study/nn_study_2024_1l_v6.json", repo,
                                outdir=tmp_path, discover_sample_files=False)


def test_source_labels_and_linear_veto(tmp_path):
    cfg = config(tmp_path)
    assert "sample_label" not in cfg.requested_branches
    labels = ["single top", "ttX", "tt+LF/c", "ttHcc", "W+jets"]
    fine, coarse = [], []
    for label in labels:
        columns = dict(sample_label=np.asarray(label), z_decay=np.array([0]),
                       tt_hf_flavor=np.array([0]), tt_hf_count=np.array([0]))
        for cats, result in [(cfg.truth_categories, fine), (cfg.prediction_truth_categories, coarse)]:
            index, count, _ = classify_truth_categories(cats, columns, 1)
            assert count[0] == 1
            result.append(index[0])
    assert [cfg.truth_names[i] for i in fine] == ["single_top", "ttX", "ttLF", "ttHcc", "Wjets"]
    assert [cfg.prediction_truth_names[i] for i in coarse] == ["non_tt", "ttjets", "ttjets", "ttHZ", "non_tt"]
    mass = cfg.regressed_mass_branch
    x2p = cfg.additional_mass_config().regressed_mass_branch
    ds = SimpleNamespace(
        scores={"non_tt": np.array([0., .1, .2, .05, .25]), "ttHZ": np.array([.7, .8, .7, .9, .65])},
        truth_index=np.asarray(fine), analysis_weight=np.array([2., 2., 3., 4., 6.]),
        analysis_columns={mass: np.array([100., 110., 150., 90., 120.]),
                          x2p: np.array([99., 110., 151., 150., 120.])})
    paths, result = run_non_tt_score_scan(cfg, ds)
    cut = result["thresholds"].index(.25)
    assert result["groups"]["non_tt"]["weighted_yield"][cut] == 2
    assert result["groups"]["non_tt"]["efficiency"][cut] == .25
    assert result["ar_mass_windows"][mass]["selected_events"] == 3
    assert result["ar_mass_windows"][x2p]["selected_events"] == 2
    assert len(paths) == 4 and all(Path(path).is_file() for path in paths)


def test_private_mass_cache_reads_each_stream_once(tmp_path):
    cfg = replace(config(tmp_path), input_location=str(tmp_path))
    generic = cfg.regressed_mass_branch
    x2p = cfg.additional_mass_config().regressed_mass_branch
    trigger = tmp_path / "trigger.json"
    trigger.write_text('{"dataset_trigger_order":["Muon","EGamma"],'
                       '"dataset_trigger_map":{"Muon":["HLT_mu"],"EGamma":["HLT_e"]}}')
    cfg = replace(cfg, regressed_mass_fine_binning={**cfg.regressed_mass_fine_binning,
                                                    "data_trigger_config": str(trigger)})
    for name in ["Muon", "EGamma"]:
        with uproot.recreate(tmp_path / f"{name}_merged_0.root") as root:
            root["dsname"] = name
            root["Cutnames"] = str(["Trigger", "HasTargetFatJet", "NNEvaluation"])
            root["Events"] = {"weight": np.ones(3), "score_non_tt": np.array([.1, .2, .3]),
                              "score_ttHZ": np.array([.8, .75, .65]),
                              generic: ak.Array([[90.], [120.], [80.]]),
                              x2p: ak.Array([[100.], [150.], [70.]])}
    with patch("uproot.open", wraps=uproot.open) as opened:
        prepare_data_cache(cfg)
        assert opened.call_count == 2
        result = prepare_data_cache(cfg)
        assert result["cache_reused"] and result["additional_mass_study"]["cache_reused"]
        assert opened.call_count == 2
    assert result["data_blinding"] == "unblinded"
    alternate = cfg.additional_mass_config()
    generic_counts = load_data_cache(cfg)
    x2p_counts = load_data_cache(alternate)
    assert np.all(np.isfinite(generic_counts)) and np.all(np.isfinite(x2p_counts))
    assert generic_counts[0, [8, 14]].tolist() == [2, 2]  # 90, 120 GeV
    assert x2p_counts[0, [10, 20]].tolist() == [2, 2]   # 100, 150 GeV
    prepare_data_cache(cfg, unblinded=False)
    assert np.nansum(load_data_cache(cfg, unblinded=False)[0]) == 2
    assert np.nansum(load_data_cache(alternate, unblinded=False)[0]) == 0
    assert generic_counts[0].sum() == load_data_cache(cfg)[0].sum() == 4

    from tthcc_an.nn_study.regressed_mass_fine_binning import run_regressed_mass_fine_binning
    ds = SimpleNamespace(
        sample_index=np.array([0]), sample_summaries=[{"label": "single top"}],
        truth_index=np.array([cfg.truth_names.index("single_top")]),
        scores={"ttHZ": np.array([.85]), "non_tt": np.array([.1])},
        analysis_columns={generic: np.array([120.])}, analysis_weight=np.array([2.]))
    cfg = replace(cfg, regressed_mass_fine_binning={**cfg.regressed_mass_fine_binning,
                                                   "mcstat_detailed_cuts": []})
    paths, public = run_regressed_mass_fine_binning(
        config=cfg, dataset=ds, plot_dir=cfg.outdir / "plots",
        summary_dir=cfg.outdir / "summaries", plot_suffix=".png")
    assert set(public) == {"private_summary"}
    private = Path(public["private_summary"])
    assert all("private_unblinded" in Path(path).parts and Path(path).is_file() for path in paths)
    assert private.parent.stat().st_mode & 0o077 == 0
    summary = json.loads(private.read_text())
    assert summary["observed_data_blind_rule"] is None
    assert summary["thresholds"]["0.30"]["data_regions"]["full"]["N_data"] == 4
    assert summary["thresholds"]["0.30"]["data_regions"]["signal_window"]["N_data"] == 2


def test_mass_stack_uses_non_tt_veto_and_fine_backgrounds(tmp_path):
    from tthcc_an.nn_study.regressed_mass_fine_binning import _mc_histograms, _settings

    cfg = config(tmp_path)
    alt = cfg.additional_mass_config()
    ds = SimpleNamespace(
        sample_index=np.array([0, 0, 1]),
        sample_summaries=[{"label": "single top"}, {"label": "W+jets"}],
        truth_index=np.array([cfg.truth_names.index(k) for k in ["single_top", "single_top", "Wjets"]]),
        scores={"ttHZ": np.array([.75, .65, .8]), "non_tt": np.array([.1, .3, .05])},
        analysis_columns={cfg.regressed_mass_branch: np.array([92., 120., 92.]),
                          alt.regressed_mass_branch: np.array([122., 90., 152.])},
        analysis_weight=np.array([2., 3., 4.]),
    )
    for variant, peak in [(cfg, 90), (alt, 120)]:
        opts, bins, _ = _settings(variant, validate_data=False)
        _, _, hists = _mc_histograms(variant, ds, bins, opts)
        selected = hists[.5]
        assert selected["single_top"]["sumw"].sum() == 2
        assert selected["single_top"]["sumw"][bins[:-1] == peak].item() == 2
        assert selected["Wjets"]["sumw"].sum() == 4
