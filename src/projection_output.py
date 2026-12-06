"""Stream ordered projection results into the consolidated CSV and Parquet files."""

from contextlib import ExitStack
from os.path import ismount
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
import pandas as pd
import pyarrow as pa
import pyarrow.parquet as pq


_COMMON = [
    "DPTO_NOMBRE", "death_choice", "scenario", "default_tfr_target",
    "improvement_total", "ma_window", "year",
]
_OUTPUTS = {
    "lifetables": ("all_lifetables", _COMMON + [
        "Sex", "EDAD", "n", "mx", "ax", "qx", "px", "lx", "dx", "Lx", "Tx", "ex",
    ]),
    "asfr": ("all_asfr", _COMMON + ["Sex", "EDAD", "population", "births", "asfr"]),
    "projections": ("all_projections", _COMMON + ["Sex", "EDAD", "population"]),
    "leslie": ("all_leslie_matrices", _COMMON + ["row_EDAD", "col_EDAD", "matrix_type", "value"]),
}


def _life_table_labels(frame):
    frame = frame.copy()
    for col in ("age", "n", "qx"):
        frame[col] = pd.to_numeric(frame.get(col, np.nan), errors="coerce")
    frame["qx"] = frame["qx"].fillna(0.0)

    labels = []
    for age, interval, qx in zip(frame["age"], frame["n"], frame["qx"]):
        try:
            start, width = int(age), int(interval)
        except (ValueError, TypeError, OverflowError):
            labels.append(str(age) if pd.notna(age) else "NA")
            continue
        if qx >= 1.0 - 1e-9:
            labels.append(f"{start}+")
        elif width <= 1:
            labels.append(f"{start}")
        else:
            labels.append(f"{start}-{start + width - 1}")
    frame["EDAD"] = labels
    return frame


class ProjectionOutput:
    """Stage one run on the output filesystem, publishing only after every job succeeds."""

    def __init__(self, results_dir, *, clean=False):
        self.results = Path(results_dir)
        self.clean = clean
        self._writers = {}
        self._handles = ExitStack()

    def __enter__(self):
        # Clean-run ownership checks inspect every entry in the existing results directory.
        destination = self.results.resolve()
        parent = destination.parent
        parent.mkdir(parents=True, exist_ok=True)
        if not self.clean and ismount(destination):
            parent = destination
        try:
            self._temp = TemporaryDirectory(prefix=".pyccm-", dir=parent)
        except PermissionError:
            # An existing writable results directory may have a read-only parent.
            if self.clean or not destination.is_dir():
                raise
            parent = destination
            self._temp = TemporaryDirectory(prefix=".pyccm-", dir=parent)
        self._publish_lock = parent / f".{destination.name}.pyccm-publish.lock"
        self._stage = Path(self._temp.name) / "outputs"
        self._stage.mkdir()
        return self

    def append(self, result):
        """Append one job in serial order, keeping just its frames in memory."""
        for kind, (stem, columns) in _OUTPUTS.items():
            frame = result.get(kind)
            if frame is None:
                continue
            if kind == "lifetables":
                frame = _life_table_labels(frame)
            elif kind == "projections":
                frame = frame.rename(columns={"VALOR_corrected": "population"})
            frame = frame[[column for column in columns if column in frame]]
            table = pa.Table.from_pandas(frame, preserve_index=False)
            first = kind not in self._writers
            if first:
                writer = pq.ParquetWriter(self._stage / f"{stem}.parquet", table.schema)
                self._writers[kind] = self._handles.enter_context(writer)
            self._writers[kind].write_table(table)
            frame.to_csv(self._stage / f"{stem}.csv", mode="a", index=False, header=first)

    def publish(self, validate=None):
        """Recheck ownership and install a complete run under one publication lock."""
        self._handles.close()
        try:
            self._publish_lock.mkdir()
        except FileExistsError:
            raise RuntimeError(
                f"Another run is publishing to {self.results} ({self._publish_lock})."
            ) from None
        try:
            if validate is not None:
                validate()
            self._install()
        finally:
            self._publish_lock.rmdir()

    def _install(self):
        backup = Path(self._temp.name) / "previous"
        if not self.results.exists():
            self._stage.replace(self.results)
        elif self.clean:
            self.results.replace(backup)
            try:
                self._stage.replace(self.results)
            except BaseException:
                backup.replace(self.results)
                raise
        else:
            backup.mkdir()
            installed = []
            originals = []
            try:
                for source in self._stage.iterdir():
                    # A validated output can be a symlink to a file inside results_dir.
                    target = (self.results / source.name).resolve()
                    if target.exists():
                        saved = target.replace(backup / source.name)
                        originals.append((saved, target))
                    source.replace(target)
                    installed.append(target)
            except BaseException:
                for target in reversed(installed):
                    target.unlink()
                for saved, target in originals:
                    saved.replace(target)
                raise

    def __exit__(self, exc_type, exc_value, traceback):
        try:
            self._handles.close()
        finally:
            self._temp.cleanup()
