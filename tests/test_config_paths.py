import os
import shutil
import subprocess
import sys
from pathlib import Path

import pytest

SRC = Path(__file__).resolve().parents[1] / "src"
sys.path.insert(0, str(SRC))

from config_paths import validate_config_paths


def paths_for(root, output):
    return {
        "data_dir": str(root / "data"),
        "results_dir": str(output),
        "target_tfr_csv": None,
        "midpoints_csv": None,
        "mortality_improvements_csv": None,
    }


@pytest.mark.parametrize("location", [".", "..", "src", "tests", "data", ".git/objects"])
def test_clean_run_protects_project_and_data(tmp_path, location):
    root = tmp_path / "project"
    root.mkdir()
    paths = paths_for(root, os.path.abspath(root / location))
    with pytest.raises(ValueError, match=r"paths\.results_dir.*maintenance\.clean_run"):
        validate_config_paths(root, {"maintenance": {"clean_run": True}}, paths)


def test_clean_run_accepts_external_or_nested_results(tmp_path):
    root = tmp_path / "project"
    root.mkdir()
    for results_dir in [tmp_path / "experiments" / "baseline", root / "data" / "results"]:
        results_dir.mkdir(parents=True)
        (results_dir / "all_projections.csv").write_text("previous run")
        (results_dir / "_scenarios").mkdir()
        (results_dir / "unabridged").mkdir()
        (results_dir / "projections").mkdir()
        validate_config_paths(root, {"maintenance": {"clean_run": True}},
                              paths_for(root, results_dir))
        assert (results_dir / "all_projections.csv").is_file()


def test_clean_run_cannot_delete_unrelated_material(tmp_path):
    results = tmp_path / "shared"
    results.mkdir()
    (results / "all_asfr.parquet").touch()
    (results / "field-notes.txt").write_text("original")
    paths = paths_for(tmp_path, results)
    with pytest.raises(ValueError, match="field-notes[.]txt"):
        validate_config_paths(tmp_path, {"maintenance": {"clean_run": True}}, paths)
    validate_config_paths(tmp_path, {"maintenance": {"clean_run": False}}, paths)
    assert (results / "field-notes.txt").read_text() == "original"


def test_clean_run_checks_inputs_through_symlinks(tmp_path):
    root = tmp_path / "project"
    root.mkdir()
    external = tmp_path / "shared-results"
    subdir = external / "subdir"
    subdir.mkdir(parents=True)
    alias = root / "alias"
    alias.symlink_to(subdir, target_is_directory=True)
    files = paths_for(root, external)
    files["midpoints_csv"] = str(alias / "midpoints.csv")
    with pytest.raises(ValueError, match="paths.midpoints_csv"):
        validate_config_paths(root, {"maintenance": {"clean_run": True}}, files)

    # The CSV target lives outside results, but cleanup would delete the link used to read it.
    source = root / "midpoints.csv"
    source.touch()
    (subdir / "midpoints.csv").symlink_to(source)
    with pytest.raises(ValueError, match="paths.midpoints_csv"):
        validate_config_paths(root, {"maintenance": {"clean_run": True}}, files)

    files["midpoints_csv"] = None
    with pytest.raises(ValueError, match="configuration file"):
        validate_config_paths(root, {"maintenance": {"clean_run": True}}, files,
                              config_path=external / "custom-config.yaml")


def test_results_symlink_supports_runs_without_cleanup(tmp_path):
    results = tmp_path / "results"
    results.mkdir()
    alias = tmp_path / "alias"
    alias.symlink_to(results, target_is_directory=True)
    paths = paths_for(tmp_path, alias)
    validate_config_paths(tmp_path, {}, paths)
    with pytest.raises(ValueError, match="symlink"):
        validate_config_paths(tmp_path, {"maintenance": {"clean_run": True}}, paths)


def test_output_cannot_overwrite_an_input(tmp_path):
    paths = paths_for(tmp_path, tmp_path / "results")
    paths["target_tfr_csv"] = str(tmp_path / "results" / "all_projections.csv")
    with pytest.raises(ValueError, match="paths.target_tfr_csv"):
        validate_config_paths(tmp_path, {}, paths)


def test_output_symlink_cannot_overwrite_an_external_file(tmp_path):
    results = tmp_path / "results"
    results.mkdir()
    notes = tmp_path / "notes.csv"
    notes.write_text("original")
    (results / "all_projections.csv").symlink_to(notes)
    with pytest.raises(ValueError, match="outside paths[.]results_dir"):
        validate_config_paths(tmp_path, {}, paths_for(tmp_path, results))
    assert notes.read_text() == "original"


def test_path_types_and_invalid_parents(tmp_path):
    plain_file = tmp_path / "ordinary"
    plain_file.touch()
    paths = paths_for(tmp_path, tmp_path / "results")
    for key, path in (("data_dir", plain_file), ("results_dir", plain_file / "child"),
                      ("target_tfr_csv", tmp_path)):
        with pytest.raises(ValueError, match=f"paths[.]{key}"):
            validate_config_paths(tmp_path, {}, {**paths, key: str(path)})


def test_cli_rejects_cleanup_before_touching_input_directory(tmp_path):
    project = tmp_path / "project"
    script_dir = project / "src"
    script_dir.mkdir(parents=True)
    for module in SRC.glob("*.py"):
        shutil.copyfile(module, script_dir / module.name)
    (project / "config.yaml").write_text(
        "paths:\n  data_dir: ./inputs\n  results_dir: ./inputs\n"
        "maintenance:\n  clean_run: true\n"
    )
    inputs = project / "inputs"
    inputs.mkdir()
    census = inputs / "conteos.rds"
    census.write_bytes(b"original input")

    command = subprocess.run([sys.executable, str(script_dir / "main_compute.py")], cwd=project,
                             text=True, capture_output=True)
    assert command.returncode != 0
    assert "paths.results_dir" in command.stderr
    assert "maintenance.clean_run" in command.stderr
    assert census.read_bytes() == b"original input"
