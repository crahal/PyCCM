"""Exercise config.yaml through the same loader and entry point as a projection."""

from pathlib import Path
import shutil
import subprocess
import sys

import pytest

SRC = Path(__file__).resolve().parents[1] / "src"
sys.path.insert(0, str(SRC))
from data_loaders import ConfigError, _load_config


def test_explicit_config_must_exist(tmp_path):
    missing = tmp_path / "absent.yaml"
    run = subprocess.run([sys.executable, str(SRC / "main_compute.py"), "--config", str(missing)],
                         capture_output=True, text=True)
    assert run.returncode != 0
    assert f"configuration file does not exist: {missing}" in run.stderr


@pytest.mark.parametrize("document, message", [
    ("[]", "mapping"), ("false", "mapping"), ("null", "mapping"),
    ("mortality: [", "line"),
    ("runs:\n  mode: draws\n  mode: no_draws", "line 3, column 3: duplicate setting 'mode'"),
    ("paths: null", "paths must be a mapping"),
    ("mortality: {improvment_total: 0.2}", "improvement_total"),
    ("maintenance: {clean_run: 'false'}", "maintenance.clean_run"),
    ("parallel: {processes: true}", "parallel.processes"),
    ("projections: {death_choices: EEVV}", "projections.death_choices"),
    ("projections: {start_year: 2018.5}", "projections.start_year"),
    ("paths: {data_dir: '  '}", "paths.data_dir"),
    ("fertility: {default_tfr_target: .nan}", "fertility.default_tfr_target"),
    ("mortality: {improvement_total_range: {start: 0, stop: .inf}}", "improvement_total_range.stop"),
    ("mortality: {smoother: {kind: exponential}}", "mortality.smoother.kind"),
    ("fertility: {smoother: {logistic: {steepness: -1}}}", "fertility.smoother.logistic.steepness"),
    ("fertility: {smoother: {kind: logistic, logistic: {mid_frac: 1.2}}}", "logistic.mid_frac"),
    ("runs: {no_draws_tasks: [mid]}", "runs.no_draws_tasks[0]"),
    ("runs: {no_draws_tasks: [{sample_type: low}]}", "runs.no_draws_tasks[0].label"),
])
def test_invalid_file_names_the_error(tmp_path, document, message):
    path = tmp_path / "config.yaml"
    path.write_text(document)
    with pytest.raises(ConfigError) as exc:
        _load_config(tmp_path, path)
    assert str(path) in str(exc.value)
    assert message in str(exc.value)
    assert not (tmp_path / "results").exists()


def test_anchors_merge_keys_null_csvs_and_partial_defaults(tmp_path):
    path = tmp_path / "config.yaml"
    path.write_text(
        "fertility:\n"
        "  smoother: &curve {kind: logistic, converge_frac: 0.95}\n"
        "mortality:\n"
        "  smoother: {<<: *curve, kind: exp}\n"
        "paths: {target_tfr_csv: null}\n"
    )
    cfg, paths = _load_config(tmp_path, path)
    assert cfg["fertility"]["smoother"]["kind"] == "logistic"
    assert cfg["mortality"]["smoother"]["kind"] == "exp"
    assert cfg["mortality"]["smoother"]["converge_frac"] == 0.95
    assert cfg["mortality"]["smoother"]["logistic"]["steepness"] is None
    assert paths["target_tfr_csv"] is None


def test_cli_draw_mode_validated_before_outputs_change(tmp_path):
    script_dir = tmp_path / "src"
    script_dir.mkdir()
    for module in SRC.glob("*.py"):
        shutil.copyfile(module, script_dir / module.name)
    output = tmp_path / "results"
    output.mkdir()
    previous = output / "all_projections.csv"
    previous.write_text("last successful run")
    (tmp_path / "config.yaml").write_text(
        "maintenance: {clean_run: true}\n"
        "runs: {mode: no_draws, draws: {num_draws: 2, label_pattern: same}}\n"
    )
    result = subprocess.run([sys.executable, str(script_dir / "main_compute.py"), "draws"],
                            cwd=tmp_path, text=True, capture_output=True)
    assert result.returncode != 0
    assert "config.yaml" in result.stderr and "runs.draws.label_pattern" in result.stderr
    assert "Traceback" not in result.stderr
    assert previous.read_text() == "last successful run"
