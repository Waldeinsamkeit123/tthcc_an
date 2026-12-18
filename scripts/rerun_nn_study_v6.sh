#!/usr/bin/env bash
# Rebuild one channel's V6 caches and regenerate its nominal and private diagnostics.
set -e
case "${1:-}" in
    0l|1l) channel=$1 ;;
    *) echo "Usage: bash $0 {0l|1l}" >&2; exit 2 ;;
esac
cd "$(dirname "$0")/.."
nn=(python scripts/run_nn_study.py --config "config/nn_study/nn_study_2024_${channel}_v6.json")

"${nn[@]}" --prepare-cache --force
"${nn[@]}" --prepare-data-cache --force
"${nn[@]}" --from-cache
"${nn[@]}" --from-cache --only fine-truth-stacks regressed-mass-mcstat
"${nn[@]}" --from-cache --only regressed-mass-fine-binning
python scripts/plot_nn_v6_veto_distributions.py --channel "$channel"

if [[ $channel == 0l ]]; then
    for mode in sidebands unblinded; do
        flags=(--data-blinding "$mode")
        if [[ $mode == unblinded ]]; then
            flags+=(--allow-unblinded-data)
        fi
        "${nn[@]}" --from-cache --only qcd-data-mc "${flags[@]}" --refresh-qcd-data-cache
        "${nn[@]}" --from-cache --only qcd-process-diagnostics "${flags[@]}"
        "${nn[@]}" --from-cache --only tthz-process-diagnostics "${flags[@]}" --refresh-tthz-data-cache
    done
fi
