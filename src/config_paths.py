"""Validate input and output locations before the projection CLI changes any files."""

from pathlib import Path


_OUTPUT_FILES = {
    f"{stem}.{ext}"
    for stem in ("all_projections", "all_leslie_matrices", "all_lifetables", "all_asfr")
    for ext in ("csv", "parquet")
}
_LEGACY_OUTPUT_DIRS = {"_scenarios", "asfr", "lifetables", "projections", "unabridged"}


def _check_location(key, path, *, directory):
    try:
        resolved = path.resolve()
    except (OSError, RuntimeError) as exc:
        raise ValueError(f"{key} cannot be resolved: {path} ({exc})") from exc
    if path.exists() or path.is_symlink():
        valid = path.is_dir() if directory else path.is_file()
        if not valid:
            kind = "directory" if directory else "file"
            raise ValueError(f"{key} must name a {kind}: {path}")
    else:
        for parent in path.parents:
            if (parent.exists() or parent.is_symlink()) and not parent.is_dir():
                raise ValueError(f"{key} has a parent that is not a directory: {parent}")
    return resolved


def validate_config_paths(root_dir, cfg, paths, *, config_path=None):
    """Check existing path types, output collisions and recursive cleanup boundaries."""
    data = Path(paths["data_dir"])
    results = Path(paths["results_dir"])
    root = Path(root_dir)
    config = Path(config_path) if config_path is not None else root / "config.yaml"
    clean = cfg.get("maintenance", {}).get("clean_run", False)

    _check_location("paths.data_dir", data, directory=True)
    output = _check_location("paths.results_dir", results, directory=True)
    inputs = {
        "configuration file": config,
        "paths.data_dir/conteos.rds": data / "conteos.rds",
    }
    inputs.update({f"paths.{key}": Path(value) for key, value in paths.items()
                   if key.endswith("_csv") and value is not None})
    resolved_inputs = {}
    for key, path in inputs.items():
        resolved = _check_location(key, path, directory=False)
        if output.is_relative_to(resolved):
            raise ValueError(f"paths.results_dir overlaps the input file {key}: {path}")
        resolved_inputs[resolved] = key

    if clean:
        if results.is_symlink():
            raise ValueError("maintenance.clean_run cannot remove a symlink at paths.results_dir")
        protected = {
            "project directory": root,
            "project source": root / "src",
            "project tests": root / "tests",
            "paths.data_dir": data,
            **inputs,
        }
        for key, path in protected.items():
            # Removing an ancestor can also break a configured symlink to an external input.
            if any(prefix.resolve().is_relative_to(output) for prefix in (path, *path.parents)):
                raise ValueError(
                    f"Choose another paths.results_dir because maintenance.clean_run "
                    f"would remove {key} ({path})"
                )
        if output.is_relative_to((root / ".git").resolve()):
            raise ValueError(
                "Choose another paths.results_dir because maintenance.clean_run would remove "
                "Git metadata"
            )
        if results.is_dir():
            for entry in results.iterdir():
                if entry.name in _OUTPUT_FILES and entry.is_file():
                    continue
                if entry.name in _LEGACY_OUTPUT_DIRS and entry.is_dir():
                    continue
                raise ValueError(
                    f"paths.results_dir contains an unrecognized entry ({entry.name!r}). "
                    "Use a dedicated output directory or set maintenance.clean_run to false."
                )
    else:
        targets = {}
        for name in sorted(_OUTPUT_FILES):
            artifact = results / name
            target = _check_location("paths.results_dir output", artifact, directory=False)
            if not target.is_relative_to(output):
                raise ValueError(f"Output {name} points outside paths.results_dir ({target})")
            if target in resolved_inputs:
                raise ValueError(f"Output {artifact} in paths.results_dir would overwrite {resolved_inputs[target]}")
            if target in targets:
                raise ValueError(f"Outputs {name} and {targets[target]} in paths.results_dir point to the same file")
            targets[target] = name
