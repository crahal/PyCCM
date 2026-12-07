"""Reproduce the Colombian DANE-methods study and its figures with one command."""

import os
from pathlib import Path
import subprocess
import sys

from data_loaders import _load_config


def main():
    root = Path(__file__).resolve().parents[1]
    config = root / "config.dane.yaml"
    _, paths = _load_config(root, config)
    study = root / "results_dane"
    env = {
        **os.environ,
        "OPENBLAS_NUM_THREADS": "1",
        "MKL_NUM_THREADS": "1",
        "OMP_NUM_THREADS": "1",
        "PYCCM_RESULTS_DIR": paths["results_dir"],
        "PYCCM_DATA_DIR": paths["data_dir"],
        "PYCCM_FIGURES_DIR": str(study / "figures"),
    }
    subprocess.run([sys.executable, "src/main_compute.py", "--config", str(config)],
                   cwd=root, env=env, check=True)
    subprocess.run([
        sys.executable, "-m", "nbconvert", "--to", "notebook", "--execute",
        "--ExecutePreprocessor.timeout=600", f"--output-dir={study}",
        "--output=analysis.ipynb", "src/figures_static.ipynb",
    ], cwd=root, env=env, check=True)
    print(f"Tables: {paths['results_dir']}\nFigures: {study / 'figures'}\nNotebook: {study / 'analysis.ipynb'}")


if __name__ == "__main__":
    main()
