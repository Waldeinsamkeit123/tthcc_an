"""Run the MC-only V6, V7 or V7.1 NN study and compare mass-inclusive AR working points."""
import argparse
import csv
from pathlib import Path
import subprocess
import sys

from plot_nn_v6_veto_distributions import REPO, plot_ar_scan
from tthcc_an.nn_study.cache import load_nn_cache, resolve_cache_path
from tthcc_an.nn_study.config import load_nn_study_config


def compare_scans(original, updated, score, working_point, *,
                  labels=("V6", "V6 + cleaned-jet cuts"), wp_label="V6 WP"):
    filename = f"score_{score}__significance__ttHZ_ge_0p70__mass_inclusive.csv"
    lines = []
    metric = "S/sqrt(S+B)"
    for label, folder in zip(labels, (original, updated), strict=True):
        with (folder / "summaries" / filename).open() as handle:
            rows = [row for row in csv.DictReader(handle) if row["Upper cut"] != "No veto"]
        for signal in dict.fromkeys(row["Signal"] for row in rows):
            scan = [row for row in rows if row["Signal"] == signal]
            fixed, = [row for row in scan if abs(float(row["Upper cut"]) - working_point) < 1e-10]
            best = max(scan, key=lambda r: float(r[metric]))
            for point, row in [(wp_label, fixed), ("Scan maximum", best)]:
                lines.append([label, signal, point, row["Upper cut"], row["Signal yield"],
                              row["Background yield"], row[metric]])
    headers = ["Baseline", "Signal", "Point", "Upper cut", "Signal yield", "Background yield", metric]
    output = updated / "summaries" / "ar_veto_working_point_comparison.csv"
    with output.open("w", newline="") as handle:
        writer = csv.writer(handle)
        writer.writerow(headers)
        writer.writerows(lines)
    print(output, flush=True)
    for row in lines:
        print(f"{row[0]:24} {row[1]:6} {row[2]:13} cut {float(row[3]):.3f}  "
              f"S {float(row[4]):.4f}  B {float(row[5]):.2f}  Z {float(row[6]):.6f}", flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("channel", choices=["0l", "1l"])
    campaign = parser.add_mutually_exclusive_group()
    campaign.add_argument("--v7-1", dest="v71", action="store_true",
                          help="V7.1 DTqq pretrainGenFlat with the mass-inclusive AR ttHcc veto.")
    campaign.add_argument("--v7-1-20261217", dest="v71_20261217", action="store_true",
                          help="Run the 20261217 V7.1 models with separate MC caches.")
    campaign.add_argument("--v7-1-wjets-limited", dest="v71_wjets_limited", action="store_true",
                          help="Run the 1L WjetsLimited version of V7.1 with its own MC cache.")
    parser.add_argument("--from-cache", action="store_true",
                        help="Reuse the prepared MC cache without discovering ROOT files.")
    campaign.add_argument("--v7-sgtop", action="store_true",
                          help="Run the retrained 0L V7 model with the SGtop AR definition.")
    campaign.add_argument("--v7", action="store_true",
                          help="Run V7 DTqq GenMassReweight and compare with V6 DTqq.")
    campaign.add_argument("--dtqq", action="store_true",
                        help="Run DTqq WP + DTqq NN and compare with D0 cleaned-jet.")
    args = parser.parse_args()
    channel = args.channel
    nominal = f"nn_study_2024_{channel}_v6"
    score = "qcd" if channel == "0l" else "non_tt"
    if args.v71_wjets_limited:
        if channel != "1l":
            parser.error("--v7-1-wjets-limited is only available for 1l.")
        study = "nn_study_2024_1l_v7p1_dtqqwp_pretraingenflat_wjetslimited"
    elif args.v71_20261217:
        study = f"nn_study_2024_{channel}_v7p1_dtqqwp_pretraingenflat_20261217"
    elif args.v71:
        study = f"nn_study_2024_{channel}_v7p1_dtqqwp_pretraingenflat"
    elif args.v7_sgtop:
        if channel != "0l":
            parser.error("--v7-sgtop is only available for 0l.")
        study = "nn_study_2024_0l_v7_dtqqwp_genmassreweight_sgtop"
    elif args.v7:
        study = f"nn_study_2024_{channel}_v7_dtqqwp_genmassreweight"
        reference = nominal + "_dtqqwp_dtqqnn"
        labels = ("V6 DTqq", "V7 DTqq GenMassReweight")
        wp_label, wp = "V6 DTqq WP", (0.065 if channel == "0l" else 0.15)
    elif args.dtqq:
        study, reference = nominal + "_dtqqwp_dtqqnn", nominal + "_d0_cleanedjet"
        labels = ("D0 cleaned-jet", "DTqq WP + DTqq NN")
        wp_label, wp = "D0 cleaned-jet WP", (0.045 if channel == "0l" else 0.26)
    else:
        study, reference = nominal + "_d0_cleanedjet", nominal
        labels = ("V6", "V6 + cleaned-jet cuts")
        wp_label, wp = "V6 WP", (0.045 if channel == "0l" else 0.09)
    config_path = REPO / "config" / "nn_study" / f"{study}.json"
    config = load_nn_study_config(config_path, REPO, discover_sample_files=False)
    cli = [sys.executable, str(REPO / "scripts/run_nn_study.py"), "--config", str(config_path)]
    if not args.from_cache:
        subprocess.run([*cli, "--prepare-cache"], check=True)
    if not config.analysis_regions.auto_veto:
        data, _ = load_nn_cache(config=config, cache_path=resolve_cache_path(config, None),
                                score_names=["ttHZ", score], analysis_branches=[])
        best_wp = plot_ar_scan(config, data, score, f"{score}_score_scan")
        if args.v7_sgtop:
            wp = best_wp
        if args.dtqq or args.v7 or args.v7_sgtop:
            from plot_nn_v6_working_points import plot_working_points
            plot_working_points(config, data, score, wp)
        if not args.v7_sgtop:
            compare_scans(REPO / "outputs" / reference, config.outdir, score, wp,
                          labels=labels, wp_label=wp_label)
        del data
    cached = [*cli, "--from-cache"]
    subprocess.run(cached, check=True)
    if not config.analysis_regions.auto_veto:
        subprocess.run([*cached, "--only", "fine-truth-stacks", "regressed-mass-mcstat"], check=True)
    if channel == "0l":
        for mode, flag in [("qcd-process-diagnostics", "--qcd-process-mc-only"),
                           ("tthz-process-diagnostics", "--tthz-process-mc-only")]:
            subprocess.run([*cached, "--only", mode, flag], check=True)


if __name__ == "__main__":
    main()
