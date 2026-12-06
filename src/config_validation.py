"""Read configuration YAML and check the types of user-supplied options."""

from difflib import get_close_matches
import math
import sys

import yaml


class ConfigError(ValueError):
    """An error in a user's configuration file."""


class _ConfigLoader(yaml.SafeLoader):
    def compose_mapping_node(self, anchor):
        # Check the written keys before SafeLoader expands YAML merge keys.
        # This preserves deliberate overrides of anchored mappings.
        node = super().compose_mapping_node(anchor)
        seen = set()
        for key, _ in node.value:
            if key.tag not in ("tag:yaml.org,2002:str", "tag:yaml.org,2002:merge"):
                raise yaml.constructor.ConstructorError(
                    None, None, "configuration keys must be strings", key.start_mark
                )
            identity = (key.tag, key.value)
            if identity in seen:
                raise yaml.constructor.ConstructorError(
                    None, None, f"duplicate setting {key.value!r}", key.start_mark
                )
            seen.add(identity)
        return node


def read_config_yaml(stream):
    loader = _ConfigLoader(stream)
    try:
        node = loader.get_single_node()
        if node is None or (node.tag == "tag:yaml.org,2002:null" and node.value == ""):
            return {}
        if node.tag != "tag:yaml.org,2002:map":
            raise ValueError("expected a YAML mapping of configuration sections")
        return loader.construct_document(node)
    except yaml.MarkedYAMLError as error:
        mark = error.problem_mark
        location = f"line {mark.line + 1}, column {mark.column + 1}: " if mark else ""
        raise ValueError(f"{location}{error.problem}") from error
    finally:
        loader.dispose()


def _check_value(value, example, field):
    if field in ("age_bins.expected_bins", "age_bins.order"):
        # Projection validation also understands the documented delimited forms.
        return
    if value is None and (example is None or field.endswith("_range")
                          or (field.startswith("paths.") and field.endswith("_csv"))):
        return
    if isinstance(example, dict):
        if not isinstance(value, dict):
            raise ValueError(f"{field} must be a mapping of settings")
        for key, item in value.items():
            name = f"{field}.{key}" if field else key
            if key not in example:
                match = get_close_matches(key, example, n=1)
                hint = f"; did you mean {match[0]!r}?" if match else ""
                if name == "housekeeping":
                    hint = "; use 'maintenance' for clean_run"
                raise ValueError(f"unknown setting {name!r}{hint}")
            _check_value(item, example[key], name)
    elif isinstance(example, list):
        if not isinstance(value, list):
            raise ValueError(f"{field} must be a list")
        for index, item in enumerate(value):
            _check_value(item, example[0], f"{field}[{index}]")
    elif isinstance(example, bool):
        if type(value) is not bool:
            raise ValueError(f"{field} must be a YAML boolean (true or false)")
    elif isinstance(example, int):
        if type(value) is not int or not -sys.maxsize - 1 <= value <= sys.maxsize:
            raise ValueError(f"{field} must be an integer in the platform's supported range")
    elif isinstance(example, float) or field.endswith(".steepness"):
        try:
            finite = type(value) in (int, float) and math.isfinite(value)
        except OverflowError:
            finite = False
        if not finite:
            raise ValueError(f"{field} must be a finite number")
    else:
        if not isinstance(value, str) or not value.strip() or "\x00" in value:
            raise ValueError(f"{field} must be a nonempty string without NUL characters")
        try:
            value.encode("utf-8")
        except UnicodeEncodeError as exc:
            raise ValueError(f"{field} must be valid UTF-8 text") from exc


def validate_config_structure(user, defaults):
    # Defaults define the recognized fields and their scalar/list types. Sweep
    # bounds have no defaults: omission means to run with the scalar setting.
    shape = dict(defaults)
    numeric_range = {"start": 0.0, "stop": 0.0, "step": 1.0}
    shape["fertility"] = dict(defaults["fertility"], default_tfr_target_range=numeric_range)
    shape["mortality"] = dict(
        defaults["mortality"],
        improvement_total_range=numeric_range,
        ma_window_range={"start": 1, "stop": 1, "step": 1},
    )
    _check_value(user, shape, "")
