import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from projection_output import ProjectionOutput


def test_streamed_results_match_serial_format_and_order(tmp_path):
    results = tmp_path / "results"
    places = ["Chocó", "Bogotá, D.C.", "B", "A"]
    values = [0.0, 0.1 + 0.2, np.nan, 1.2345678901234567]
    projection = pd.DataFrame({"VALOR_corrected": values, "DPTO_NOMBRE": places})
    life = pd.DataFrame({"n": [1., 5., 5., np.nan], "age": [0, 1, 90, np.nan],
                         "qx": [np.nan, 0.2, 1.0 - 1e-10, 1.0]})
    asfr = pd.DataFrame({"asfr": values, "DPTO_NOMBRE": places})
    leslie = pd.DataFrame({"value": values, "DPTO_NOMBRE": places})
    frames = {"projections": projection, "lifetables": life, "asfr": asfr, "leslie": leslie}
    with ProjectionOutput(results) as output:
        for start in [0, 2]:
            output.append({key: frame.iloc[start:start + 2] for key, frame in frames.items()})
        output.publish()

    expected = {
        "all_projections": pd.DataFrame({"DPTO_NOMBRE": places, "population": values}),
        "all_asfr": asfr[["DPTO_NOMBRE", "asfr"]],
        "all_leslie_matrices": leslie[["DPTO_NOMBRE", "value"]],
        "all_lifetables": pd.DataFrame({"EDAD": ["0", "1-5", "90+", "NA"],
                                         "n": life["n"], "qx": life["qx"].fillna(0.0)}),
    }
    for stem, reference in expected.items():
        assert (results / f"{stem}.csv").read_bytes() == reference.to_csv(index=False).encode()
        pd.testing.assert_frame_equal(pd.read_parquet(results / f"{stem}.parquet"),
                                      reference, check_exact=True)


@pytest.mark.parametrize("clean", [True, False])
def test_failed_run_preserves_prior_results(tmp_path, clean):
    results = tmp_path / "results"
    results.mkdir()
    previous = results / "all_asfr.csv"
    previous.write_bytes(b"previous run")
    with pytest.raises(RuntimeError, match="job failed"):
        with ProjectionOutput(results, clean=clean) as output:
            output.append({"asfr": pd.DataFrame({"asfr": [0.1]})})
            raise RuntimeError("job failed")

    assert list(tmp_path.iterdir()) == [results]
    assert list(results.iterdir()) == [previous]
    assert previous.read_bytes() == b"previous run"


@pytest.mark.parametrize("clean", [True, False])
def test_publish_replaces_optional_artifacts_only_when_clean(tmp_path, clean):
    results = tmp_path / "results"
    results.mkdir()
    stale = results / "all_lifetables.csv"
    stale.write_text("old")
    with ProjectionOutput(results, clean=clean) as output:
        output.append({"projections": pd.DataFrame({"VALOR_corrected": [3.5]}), "asfr": None})
        output.publish()

    assert stale.exists() == (not clean)
    assert (results / "all_projections.csv").read_text() == "population\n3.5\n"
    assert not (results / "all_asfr.parquet").exists()


def test_concurrent_staging_keeps_clean_ownership_check_and_publication_separate(tmp_path):
    from config_paths import validate_config_paths

    results = tmp_path / "results"
    results.mkdir()
    paths = {"data_dir": str(tmp_path / "data"), "results_dir": str(results)}
    config = {"maintenance": {"clean_run": True}}
    with ProjectionOutput(results) as first, ProjectionOutput(results, clean=True) as second:
        for writer, population in [(first, 2.0), (second, 3.0)]:
            writer.append({"projections": pd.DataFrame({"VALOR_corrected": [population]})})

        def check_before_cleanup():
            validate_config_paths(tmp_path, config, paths)
            with pytest.raises(RuntimeError, match="Another run is publishing"):
                first.publish()

        second.publish(check_before_cleanup)
        assert (results / "all_projections.csv").read_text() == "population\n3.0\n"
        first.publish()
    assert (results / "all_projections.csv").read_text() == "population\n2.0\n"
    assert list(tmp_path.iterdir()) == [results]


@pytest.mark.parametrize("clean", [True, False])
def test_failed_install_restores_previous_files(tmp_path, clean, monkeypatch):
    results = tmp_path / "results"
    results.mkdir()
    for ext in ("csv", "parquet"):
        (results / f"all_asfr.{ext}").write_bytes(b"previous")
    replace = Path.replace

    def fail_install(source, target):
        if source.name == "outputs" or (source.parent.name == "outputs" and source.suffix == ".csv"):
            raise OSError("failed to install")
        return replace(source, target)

    with ProjectionOutput(results, clean=clean) as output:
        output.append({"asfr": pd.DataFrame({"asfr": [0.2]})})
        monkeypatch.setattr(Path, "replace", fail_install)
        with pytest.raises(OSError, match="failed to install"):
            output.publish()

    assert list(tmp_path.iterdir()) == [results]
    for ext in ("csv", "parquet"):
        assert (results / f"all_asfr.{ext}").read_bytes() == b"previous"
