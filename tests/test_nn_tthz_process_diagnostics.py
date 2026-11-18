from dataclasses import replace
import json
from pathlib import Path
import unittest
from unittest.mock import patch

import numpy as np

from tests import test_nn_qcd_process_diagnostics as fixtures
from tthcc_an.nn_study.cli import _build_parser, run
from tthcc_an.nn_study.qcd_data_mc import MASS, _data_histograms, _histogram, _selection_masks, _tthz_contexts
from tthcc_an.nn_study.qcd_process_diagnostics import _cut_compositions, _score_mask, _shape_study
from tthcc_an.nn_study.tthz_process_diagnostics import _paths, _tthz_settings, run_tthz_process_diagnostics

MODULE = "tthcc_an.nn_study.tthz_process_diagnostics"
DATA_MODULE = "tthcc_an.nn_study.qcd_data_mc"


class TthzProcessTest(unittest.TestCase):
    def setUp(self):
        self.fixture = fixtures.QcdProcessTest()
        self.fixture.setUp()
        self.addCleanup(self.fixture.doCleanups)
        self.config, self.root, self.mc = self.fixture.config, self.fixture.root, self.fixture.mc
        self.settings, self.edges, self.mass_edges = _tthz_settings(self.config)

    def invoke(self, *, draw=False, **kwargs):
        with patch(MODULE + ".validate_nn_cache", return_value=self.fixture.metadata), patch(
            MODULE + ".load_nn_cache", return_value=(self.mc, self.fixture.metadata)
        ), patch(DATA_MODULE + ".uproot.open", side_effect=AssertionError("No ROOT access during cached run")):
            if draw:
                return run_tthz_process_diagnostics(config=self.config, mc_cache_path=self.root / "mc.npz", **kwargs)
            with patch(MODULE + "._plot_shape"), patch(MODULE + "._plot_fractions"), patch(MODULE + "._plot"):
                return run_tthz_process_diagnostics(config=self.config, mc_cache_path=self.root / "mc.npz", **kwargs)

    def prepare(self, mode):
        _, _, path = _paths(self.config, mode, False)
        return _data_histograms(self.config, self.config.qcd_data_mc, self.edges, mode, path, True, score_name="ttHZ")

    def test_strict_greater_cut_and_nested_thresholds(self):
        scores = np.array([0, .2, .3, .7, .9, 1, np.nan])
        np.testing.assert_array_equal(_score_mask(scores, .7, ">"), [False, False, False, False, True, True, False])
        previous = _score_mask(scores, None, ">")
        self.assertTrue(previous.all())
        for threshold in self.settings["thresholds"]:
            current = _score_mask(scores, threshold, ">")
            self.assertFalse(np.any(current & ~previous))
            previous = current
        with self.assertRaises(ValueError):
            _score_mask(scores, .5, "<=")

    def test_linear_score_histogram_includes_zero_and_one(self):
        score = np.array([0., .25, 1., -.01, 1.01, np.nan])
        weights = np.array([2., -3., 4., 5., 6., 7.])
        hist = _histogram(score, weights, np.array([0., .5, 1.]), logarithmic=False)
        np.testing.assert_allclose(hist["sumw"], [-1, 4])
        np.testing.assert_allclose(hist["sumw2"], [13, 16])
        self.assertEqual(hist["score_quality"]["in_range"]["events"], 3)
        self.assertEqual(hist["score_quality"]["underflow"]["events"], 1)
        self.assertEqual(hist["score_quality"]["overflow"]["events"], 1)

    def test_context_baselines_efficiencies_fractions_and_source_groups(self):
        weights, masks, _ = self.fixture.groups()
        for name, context in _tthz_contexts(self.mc.scores["qcd"], self.config.qcd_data_mc).items():
            rows = _cut_compositions(self.mc.scores["ttHZ"], weights, masks, [.2, .5, .7],
                                     direction=">", selection=context)
            self.assertEqual(rows[0]["allMC"]["events"], int(context.sum()))
            for row in rows:
                for key, stats in row["groups"].items():
                    if rows[0]["groups"][key]["sumw"] > 0:
                        self.assertAlmostEqual(stats["weighted_efficiency"], stats["sumw"] / rows[0]["groups"][key]["sumw"])
                if row["allMC"]["sumw"] > 0:
                    self.assertAlmostEqual(sum(g["fraction_allMC"] for g in row["groups"].values()), 1)
                self.assertAlmostEqual(row["allMC"]["sumw"], row["nonQCD_MC"]["sumw"] + row["groups"]["QCD_multijet"]["sumw"])
            if name == "baseline":
                self.assertEqual(rows[0]["groups"]["QCD_multijet"]["events"], 1)
                self.assertEqual(rows[0]["groups"]["Vjets"]["events"], 2)
            else:
                self.assertEqual(rows[0]["groups"]["ttLF"]["events"], 1)  # low ttHZ=.05 retained, mass=125

    def test_mass_and_qcd_ratios_are_normalized_shapes(self):
        for values, edges in [(np.array([80., 80., 120., 120.]), np.array([50., 100., 150.])),
                              (np.array([.1, .1, .9, .9]), np.array([0., .5, 1.]))]:
            study = _shape_study(values, np.array([.2, .7, .3, .8]), np.array([1., 3., 4., 2.]),
                                 np.ones(4, dtype=bool), edges, [.5], direction=">")
            before, after = study["curves"]
            self.assertIsNone(before["tthz_threshold"])
            np.testing.assert_allclose(before["shape_ratio"], [1, 1])
            np.testing.assert_allclose(after["shape_ratio"], [1.5, 2 / 3])
            self.assertEqual(after["weighted_efficiency"], .5)
            self.assertAlmostEqual(sum(after["normalized"]), 1)
            np.testing.assert_allclose(after["sumw2"], [9, 4])

    def test_sidebands_cache_and_mc_apply_identical_selections_without_score_pre_cut(self):
        data = self.prepare("sidebands")
        self.assertEqual(sum(data["histograms"]["baseline"]["sumw"]), 4)
        self.assertEqual(sum(data["histograms"]["qcd_lt_0p01"]["sumw"]), 2)
        # The only data at ttHZ=.9 are in the blinded mass window.
        index = np.searchsorted(self.edges, .9, side="right") - 1
        self.assertEqual(data["histograms"]["baseline"]["sumw"][index], 0)
        result = self.invoke(draw=True)
        self.assertEqual(len(result["plots"]), 16)
        summary = json.loads(Path(result["summaries"][0]).read_text())
        weights, masks, _ = self.fixture.groups()
        for name, context in _tthz_contexts(self.mc.scores["qcd"], self.config.qcd_data_mc).items():
            entry = summary["contexts"][name]
            self.assertIsNone(entry["tthz_histogram_cut"])
            self.assertEqual(entry["data_mc"]["data_counts"], data["histograms"][name]["sumw"])
            selected = context & _selection_masks(self.mc.scores["ttHZ"], self.mc.analysis_columns[MASS],
                                                 self.config.qcd_data_mc, "sidebands")["baseline"]
            for key, group in {"allMC": np.ones(13, dtype=bool), "nonQCD_MC": ~masks["QCD_multijet"]}.items():
                expected = _histogram(self.mc.scores["ttHZ"][selected & group], weights[selected & group], self.edges, logarithmic=False)
                for field in ("sumw", "sumw2"):
                    np.testing.assert_allclose(entry["data_mc"][key][field], expected[field])
            self.assertAlmostEqual(sum(entry["score_histograms"]["allMC"]["sumw"]), weights[context].sum())
        self.assertEqual(summary["shapes"]["ttLF"]["regressed_mass_generic"]["curves"][0]["selected_statistics"]["events"], 4)
        for path in result["plots"]:
            self.assertGreater(Path(path).stat().st_size, 1000)
        json.dumps(summary, allow_nan=False)

    def test_cache_is_distinct_and_incompatible_histograms_never_reconstructed(self):
        self.fixture.data_cache()
        self.prepare("sidebands")
        _, _, tthz_cache = _paths(self.config, "sidebands", False)
        qcd_cache = self.config.outdir / "cache/qcd_data_mc__sidebands.json"
        self.assertNotEqual(qcd_cache, tthz_cache)
        old = qcd_cache.read_bytes()
        with patch(DATA_MODULE + ".uproot.open", side_effect=AssertionError("No ROOT")):
            self.assertEqual(_data_histograms(self.config, self.config.qcd_data_mc, self.edges, "sidebands",
                                              tthz_cache, False, cache_only=True, score_name="ttHZ")["definition"]["score_branch"], "score_ttHZ")
            with self.assertRaisesRegex(ValueError, "refresh-tthz-data-cache"):
                _data_histograms(self.config, self.config.qcd_data_mc, self.edges, "sidebands", qcd_cache,
                                 False, cache_only=True, score_name="ttHZ")
        self.assertEqual(qcd_cache.read_bytes(), old)

    def test_unblinded_optin_private_output_and_cache_protection(self):
        with self.assertRaisesRegex(ValueError, "requires --allow-unblinded"):
            self.invoke(blinding="unblinded")
        data = self.prepare("unblinded")
        self.assertEqual(sum(data["histograms"]["baseline"]["sumw"]), 7)
        result = self.invoke(blinding="unblinded", allow_unblinded=True)
        for path in result["plots"] + result["summaries"]:
            self.assertIn("private_unblinded", path)
            self.assertEqual(Path(path).parent.stat().st_mode & 0o777, 0o700)
        self.assertFalse((self.config.outdir / "summaries/ttHZ_process_diagnostics.json").exists())
        _, _, cache = _paths(self.config, "unblinded", False)
        self.assertEqual(cache.parent.stat().st_mode & 0o777, 0o700)

    def test_missing_data_continues_mc_without_root_and_mc_only_never_accesses_data(self):
        result = self.invoke()
        self.assertEqual(result["data_status"]["status"], "unavailable")
        self.assertIn("--refresh-tthz-data-cache", result["data_status"]["prepare_command"])
        self.assertEqual(len(result["plots"]), 14)
        with patch(MODULE + "._data_histograms", side_effect=AssertionError("No Data")), patch(
            MODULE + "._output_paths", side_effect=AssertionError("No Data paths")
        ):
            result = self.invoke(mc_only=True)
        summary = json.loads(Path(result["summaries"][0]).read_text())
        self.assertIn("__mc_only.json", result["summaries"][0])
        self.assertNotIn("data_counts", json.dumps(summary))
        self.assertEqual(summary["msoftdrop_status"], "included")

    def test_optional_msd_and_configurable_condition(self):
        self.fixture.metadata["stored_arrays"]["analysis_columns"].pop(fixtures.MSD)
        options = {**self.config.qcd_data_mc, "tthz_process_diagnostics": {
            **self.settings, "conditional_qcd_cut": None, "score_bins": 40}}
        self.config = replace(self.config, qcd_data_mc=options)
        result = self.invoke(mc_only=True)
        summary = json.loads(Path(result["summaries"][0]).read_text())
        self.assertEqual(list(summary["contexts"]), ["baseline"])
        self.assertEqual(len(summary["score_bin_edges"]), 41)
        self.assertEqual(len(result["plots"]), 9)
        self.assertIn("not stored", summary["msoftdrop_status"])

    def test_cli_isolation_and_explicit_refresh(self):
        prefix = ["--config", str(fixtures.CONFIG)]
        for tail in (["--only", "tthz-process-diagnostics"],
                     ["--from-cache", "--only", "tthz-process-diagnostics", "scores"],
                     ["--from-cache", "--only", "tthz-process-diagnostics", "--selection", "score_ttHZ>.7"],
                     ["--from-cache", "--only", "tthz-process-diagnostics", "--refresh-qcd-data-cache"],
                     ["--from-cache", "--only", "tthz-process-diagnostics", "--tthz-process-mc-only", "--refresh-tthz-data-cache"],
                     ["--from-cache", "--only", "qcd-process-diagnostics", "--refresh-tthz-data-cache"]):
            with self.assertRaises(ValueError):
                run(_build_parser().parse_args(prefix + tail))
        args = _build_parser().parse_args(prefix + ["--from-cache", "--only", "tthz-process-diagnostics",
                                                   "--refresh-tthz-data-cache", "--data-blinding", "unblinded", "--allow-unblinded-data"])
        with patch("tthcc_an.nn_study.cli._load_config", return_value=self.config), patch(
            "tthcc_an.nn_study.cli.run_tthz_process_diagnostics", return_value={}
        ) as diagnostic:
            run(args)
            self.assertTrue(diagnostic.call_args.kwargs["refresh_data_cache"])
            self.assertTrue(diagnostic.call_args.kwargs["allow_unblinded"])


if __name__ == "__main__":
    unittest.main()
