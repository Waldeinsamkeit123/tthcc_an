from dataclasses import replace
import json
from pathlib import Path
from types import SimpleNamespace
import unittest
from unittest.mock import patch

import numpy as np

from tests import test_nn_qcd_data_mc as fixtures
from tthcc_an.nn_study.cli import _build_parser, run
from tthcc_an.nn_study.cache import cache_definition
from tthcc_an.nn_study.config import NnSample
from tthcc_an.nn_study.qcd_data_mc import (
    MASS, _data_histograms, _histogram, _mc_weights, _output_paths, _selection_masks,
)
from tthcc_an.nn_study.qcd_process_diagnostics import (
    MSD, _cut_compositions, _diagnostic_settings, _process_groups,
    _score_histograms, _shape_study, run_qcd_process_diagnostics,
)

MODULE = "tthcc_an.nn_study.qcd_process_diagnostics"
DATA_MODULE = "tthcc_an.nn_study.qcd_data_mc"
CONFIG = fixtures.CONFIG


class QcdProcessTest(unittest.TestCase):
    def setUp(self):
        fixture = fixtures.QcdDataMcTest()
        fixture.setUp()
        self.addCleanup(fixture.doCleanups)
        self.root, self.config, self.edges = fixture.root, fixture.config, fixture.edges
        names = [s.name for s in self.config.samples] + ["TTBBto4Q", "ttH-test", "ttZ-test", "ST_test", "TTW-test"]
        options = self.config.qcd_data_mc
        Path(options["xsec_file"]).write_text(json.dumps({n: 2.0 for n in names}))
        Path(self.config.gen_sumw_file).write_text(json.dumps({n: 20.0 for n in names}))
        self.config = replace(self.config, samples=[NnSample(n, n, n, [], "") for n in names])
        truth = {t.name: i for i, t in enumerate(self.config.truth_categories)}
        self.mc = SimpleNamespace(
            sample_index=np.array([0, 1, 2, 3, 3, 3, 3, 3, 4, 5, 6, 7, 8]),
            sample_summaries=[{"name": n} for n in names],
            truth_index=np.array([truth[t] for t in ["qcd", "qcd", "qcd", "ttLF", "ttLF", "ttLF", "ttLF",
                                                    "ttcj", "ttbb", "ttLF", "ttLF", "ttLF", "ttLF"]]),
            raw_weight=np.array([2., 3., 4., 1., 2., -0.5, 4., 2., 3., 1., 1., 1., 1.]),
            scores={"qcd": np.array([.9, .8, .05, .001, .02, .04, .8, .001, .001, .9, .9, .9, .9]),
                    "ttHZ": np.array([.1, .2, .3, .05, .25, .45, .95, .1, .2, .1, .1, .1, .1])},
            analysis_columns={MASS: np.array([90., 120., 150., 125., 40., 160., 210., 130., 125., 80., 80., 80., 80.]),
                              MSD: np.arange(13, dtype=float) * 10 + 50},
        )
        self.metadata = {"definition_hash": "synthetic", "stored_arrays": {
            "scores": {"qcd": {}, "ttHZ": {}}, "analysis_columns": {MASS: {}, MSD: {}},
        }}

    def groups(self):
        weights, qcd, vjets, _, _ = _mc_weights(self.config, self.mc, self.config.qcd_data_mc)
        masks, definitions = _process_groups(self.config, self.mc, qcd, vjets)
        return weights, masks, definitions

    def invoke(self, **kwargs):
        with patch(MODULE + ".validate_nn_cache", return_value=self.metadata), patch(
            MODULE + ".load_nn_cache", return_value=(self.mc, self.metadata)
        ), patch(DATA_MODULE + ".uproot.open", side_effect=AssertionError("No ROOT reading")):
            return run_qcd_process_diagnostics(config=self.config, mc_cache_path=self.root / "mc.npz", **kwargs)

    def data_cache(self, mode="sidebands"):
        _, _, path = _output_paths(self.config, mode)
        return _data_histograms(self.config, self.config.qcd_data_mc, self.edges, mode, path, False)

    def test_groups_are_origin_first_disjoint_and_exhaustive(self):
        weights, masks, definitions = self.groups()
        np.testing.assert_array_equal(np.sum(list(masks.values()), axis=0), np.ones(13))
        self.assertEqual(np.flatnonzero(masks["ttLF"]).tolist(), [3, 4, 5, 6])
        self.assertEqual(np.flatnonzero(masks["ttc"]).tolist(), [7])
        self.assertEqual(np.flatnonzero(masks["ttb"]).tolist(), [8])
        self.assertEqual(np.flatnonzero(masks["QCD_multijet"]).tolist(), [0])
        self.assertEqual(np.flatnonzero(masks["Vjets"]).tolist(), [1, 2])
        self.assertEqual(definitions["single_top"]["samples_with_events"], ["ST_test"])
        hists = _score_histograms(self.mc.scores["qcd"], weights, masks, np.ones(13, dtype=bool), self.edges)
        direct = _histogram(self.mc.scores["qcd"], weights, self.edges)
        for field in ("sumw", "sumw2"):
            np.testing.assert_allclose(hists["allMC"][field], direct[field])
        self.assertGreater(hists["QCD_multijet"]["sumw"][-1], 0)  # score .9 survives: no pre-veto

    def test_shape_ratio_is_not_efficiency_signed_bins_and_flows(self):
        study = _shape_study(np.array([.1, .2, .3, .8, -.1, 1.1, np.nan]),
                             np.array([.001, .1, .001, .1, .001, .001, .001]),
                             np.array([2., 2., -1., 2., 3., 4., 5.]),
                             np.ones(7, dtype=bool), np.array([0., .25, .5, 1.]), [.01])
        base, cut = study["curves"]
        self.assertIsNone(base["qcd_threshold"])
        np.testing.assert_allclose(base["sumw"], [4, -1, 2])
        np.testing.assert_allclose(base["sumw2"], [8, 1, 4])
        np.testing.assert_allclose(cut["normalized"], [2, -1, 0])
        self.assertAlmostEqual(sum(base["normalized"]), 1)
        self.assertAlmostEqual(sum(cut["normalized"]), 1)
        self.assertAlmostEqual(cut["shape_ratio"][0], 2.5)
        self.assertIsNone(cut["shape_ratio"][1])
        self.assertNotEqual(cut["shape_ratio"][0], cut["weighted_efficiency"])
        self.assertEqual(cut["selected_statistics"]["events"], 5)
        self.assertEqual(cut["flows"]["underflow"]["sumw"], 3)
        self.assertEqual(cut["flows"]["overflow"]["sumw"], 4)
        self.assertEqual(cut["flows"]["nonfinite"]["events"], 1)
        self.assertEqual(base["selected_statistics"]["sumw2"], 63)
        json.dumps(study, allow_nan=False)

    def test_nonpositive_normalization_and_zero_statistics(self):
        study = _shape_study(np.array([.1, .9]), np.array([.001, .2]), np.array([-2., 1.]),
                             np.ones(2, dtype=bool), np.linspace(0, 1, 3), [.01])
        for row in study["curves"]:
            self.assertEqual(row["normalization_status"], "nonpositive_sumw")
            self.assertEqual(row["normalized"], [None, None])
            self.assertIsNone(row["weighted_efficiency"])
        empty = _shape_study(np.array([]), np.array([]), np.array([]), np.array([], dtype=bool),
                             np.linspace(0, 1, 3), [.01])
        self.assertIsNone(empty["curves"][0]["selected_statistics"]["effective_events"])
        json.dumps([study, empty], allow_nan=False)

    def test_cut_compositions_have_no_hidden_tthz_or_mass_cuts(self):
        weights, masks, _ = self.groups()
        rows = _cut_compositions(self.mc.scores["qcd"], weights, masks, [.01, .05])
        self.assertEqual(rows[0]["groups"]["ttLF"]["events"], 4)
        self.assertEqual(rows[1]["groups"]["ttLF"]["events"], 1)  # ttHZ=.05, mass=125 retained
        self.assertEqual(rows[2]["groups"]["ttLF"]["events"], 3)
        for row in rows:
            self.assertAlmostEqual(sum(s["sumw"] for s in row["groups"].values()), row["allMC"]["sumw"])

    def test_cache_only_never_reads_root_even_when_missing(self):
        with patch(DATA_MODULE + ".uproot.open", side_effect=AssertionError("No ROOT")):
            with self.assertRaisesRegex(FileNotFoundError, "ROOT reading is disabled"):
                _data_histograms(self.config, self.config.qcd_data_mc, self.edges, "sidebands",
                                 self.root / "missing.json", False, cache_only=True)
        result = self.invoke()
        self.assertEqual(result["data_status"]["status"], "unavailable")
        self.assertIn("--only qcd-data-mc", result["data_status"]["prepare_command"])
        self.assertEqual(len(result["plots"]), 9)

    def test_missing_mc_cache_reports_explicit_prepare_command(self):
        with patch(MODULE + ".validate_nn_cache", side_effect=FileNotFoundError("missing MC cache")), patch(
            MODULE + ".load_nn_cache", side_effect=AssertionError("No event loading")
        ):
            with self.assertRaisesRegex(ValueError, "prepare explicitly with: python.*--prepare-cache --force"):
                run_qcd_process_diagnostics(config=self.config, mc_cache_path=self.root / "mc.npz", mc_only=True)

    def test_sidebands_match_old_numeric_path_and_shapes_stay_inclusive(self):
        data = self.data_cache()
        result = self.invoke()
        self.assertEqual(len(result["plots"]), 10)
        payload = json.loads(Path(result["summaries"][0]).read_text())
        weights, masks, _ = self.groups()
        selected = _selection_masks(self.mc.scores["ttHZ"], self.mc.analysis_columns[MASS],
                                    self.config.qcd_data_mc, "sidebands")["baseline"]
        for key, group in {"nonQCD_MC": ~masks["QCD_multijet"], "allMC": np.ones(13, dtype=bool)}.items():
            old = _histogram(self.mc.scores["qcd"][selected & group], weights[selected & group], self.edges)
            for field in ("sumw", "sumw2"):
                np.testing.assert_allclose(payload["data_mc"][key][field], old[field])
        self.assertEqual(payload["data_mc"]["data_counts"], data["histograms"]["baseline"]["sumw"])
        self.assertEqual(payload["shapes"]["ttLF"]["score_ttHZ"]["curves"][0]["selected_statistics"]["events"], 4)
        self.assertEqual(payload["shapes"]["ttLF"]["regressed_mass_generic"]["curves"][1]["flows"]["in_range"]["events"], 1)
        self.assertEqual(payload["msoftdrop_status"], "included")
        self.assertIsNone(payload["data_mc"]["qcd_cut"])
        self.assertIsNone(payload["data_mc"]["tthz_cut"])
        for path in result["plots"]:
            self.assertGreater(Path(path).stat().st_size, 1000)

    def test_private_optin_and_output_paths(self):
        with self.assertRaisesRegex(ValueError, "requires --allow-unblinded"):
            self.invoke(blinding="unblinded")
        self.data_cache("unblinded")
        with patch(MODULE + "._plot_shape"), patch(MODULE + "._plot"):
            result = self.invoke(blinding="unblinded", allow_unblinded=True)
        for path in result["plots"] + result["summaries"]:
            self.assertIn("private_unblinded", path)
            self.assertEqual(Path(path).parent.stat().st_mode & 0o777, 0o700)
        self.assertFalse((self.config.outdir / "summaries/qcd_process_diagnostics.json").exists())

    def test_mc_only_no_data_access_and_optional_msd(self):
        self.metadata["stored_arrays"]["analysis_columns"].pop(MSD)
        with patch(MODULE + "._data_histograms", side_effect=AssertionError("No data access")), patch(
            MODULE + "._output_paths", side_effect=AssertionError("No data paths")
        ), patch(MODULE + "._plot_shape"):
            result = self.invoke(mc_only=True)
        self.assertEqual(len(result["plots"]), 6)
        self.assertIn("__mc_only.json", result["summaries"][0])
        payload = json.loads(Path(result["summaries"][0]).read_text())
        self.assertIsNone(payload["data_mc"])
        self.assertIn("not stored", payload["msoftdrop_status"])

    def test_settings_do_not_invalidate_mc_cache_and_cli_dispatches_only_new_mode(self):
        old_options = {k: v for k, v in self.config.qcd_data_mc.items() if k != "process_diagnostics"}
        self.assertEqual(cache_definition(self.config),
                         cache_definition(replace(self.config, qcd_data_mc=old_options)))
        args = _build_parser().parse_args(["--config", str(CONFIG), "--from-cache",
                                           "--only", "qcd-process-diagnostics", "--qcd-process-mc-only"])
        with patch("tthcc_an.nn_study.cli._load_config", return_value=self.config), patch(
            "tthcc_an.nn_study.cli.run_qcd_process_diagnostics", return_value={"operation": "test"}
        ) as diagnostic, patch("tthcc_an.nn_study.cli.run_qcd_data_mc") as old:
            self.assertEqual(run(args), {"operation": "test"})
            self.assertTrue(diagnostic.call_args.kwargs["mc_only"])
            self.assertEqual(diagnostic.call_args.kwargs["blinding"], "sidebands")
            old.assert_not_called()

    def test_stale_cache_is_not_rebuilt(self):
        self.data_cache()
        _, _, path = _output_paths(self.config, "sidebands")
        payload = json.loads(path.read_text())
        payload["definition"]["log10_bin_edges"] = [-5, 0]
        path.write_text(json.dumps(payload))
        before = path.read_bytes()
        with patch(MODULE + "._plot_shape"):
            result = self.invoke()
        self.assertEqual(result["data_status"]["status"], "unavailable")
        self.assertIn("cache inputs/settings changed", result["data_status"]["reason"])
        self.assertEqual(path.read_bytes(), before)

    def test_cli_isolation_and_configurable_thresholds(self):
        for tail in (["--only", "qcd-process-diagnostics"],
                     ["--from-cache", "--only", "qcd-process-diagnostics", "qcd-score-scan"],
                     ["--from-cache", "--only", "qcd-process-diagnostics", "--qcd-data-mc-selection", "tthz"],
                     ["--from-cache", "--only", "qcd-process-diagnostics", "--refresh-qcd-data-cache"],
                     ["--from-cache", "--only", "qcd-process-diagnostics", "--selection", "score_qcd<.1"],
                     ["--from-cache", "--only", "qcd-process-diagnostics", "--qcd-process-mc-only", "--data-blinding", "unblinded"],
                     ["--from-cache", "--only", "qcd-data-mc", "--qcd-process-mc-only"]):
            args = _build_parser().parse_args(["--config", str(CONFIG), *tail])
            with self.assertRaises(ValueError):
                run(args)
        opts = {**self.config.qcd_data_mc, "process_diagnostics": {"qcd_thresholds": [.02, .2], "score_bins": 40}}
        thresholds, score, mass = _diagnostic_settings(replace(self.config, qcd_data_mc=opts))
        self.assertEqual(thresholds, [.02, .2])
        self.assertEqual(len(score), 41)
        np.testing.assert_allclose(mass, np.arange(50, 201, 5))
        opts["process_diagnostics"]["qcd_thresholds"] = [.2, .1]
        with self.assertRaises(ValueError):
            _diagnostic_settings(replace(self.config, qcd_data_mc=opts))


if __name__ == "__main__":
    unittest.main()
