"""Compatibility entry point for V6/V7 working-point plots."""
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from tthcc_an.nn_study.working_points import plot_working_points
