"""Shared JSON configuration support for Trainer command line entry points."""

from __future__ import annotations

import argparse
from enum import Enum
import json
from pathlib import Path
import sys
from typing import Any, Mapping, Sequence


_CONFIG_GROUPS = ("input", "training", "paths")
_RESERVED_DESTS = {"config", "command", "handler", "help"}


def _subparsers(parser: argparse.ArgumentParser) -> list[argparse.ArgumentParser]:
    children: list[argparse.ArgumentParser] = []
    for action in parser._actions:
        if isinstance(action, argparse._SubParsersAction):
            for child in action.choices.values():
                children.append(child)
                children.extend(_subparsers(child))
    return children


def _ensure_config_option(parser: argparse.ArgumentParser) -> None:
    """Expose --config on a parser and all of its subcommands."""

    for target in (parser, *_subparsers(parser)):
        if any(option == "--config" for item in target._actions for option in item.option_strings):
            continue
        target.add_argument(
            "--config",
            type=Path,
            help="JSON configuration file with input/training/paths sections",
        )


def _config_path(
    argv: Sequence[str], parser: argparse.ArgumentParser
) -> tuple[Path | None, list[str]]:
    """Remove --config from argv so required options can be supplied by JSON."""

    path: Path | None = None
    remaining: list[str] = []
    index = 0
    while index < len(argv):
        token = argv[index]
        if token == "--config":
            if path is not None or index + 1 >= len(argv):
                parser.error("--config requires exactly one JSON path")
            path = Path(argv[index + 1])
            index += 2
            continue
        if token.startswith("--config="):
            if path is not None or not token.partition("=")[2]:
                parser.error("--config requires exactly one JSON path")
            path = Path(token.partition("=")[2])
            index += 1
            continue
        remaining.append(token)
        index += 1
    return path, remaining


def _selected_parser(
    parser: argparse.ArgumentParser, cli: Sequence[str]
) -> argparse.ArgumentParser:
    for action in parser._actions:
        if isinstance(action, argparse._SubParsersAction):
            for token in cli:
                if token in action.choices:
                    return action.choices[token]
    return parser


def _actions_by_dest(parser: argparse.ArgumentParser) -> dict[str, argparse.Action]:
    result: dict[str, argparse.Action] = {}
    for action in parser._actions:
        if not action.option_strings or action.dest in _RESERVED_DESTS:
            continue
        result.setdefault(action.dest, action)
    return result


def _insert_after_subcommand(
    parser: argparse.ArgumentParser,
    config_tokens: list[str],
    cli: list[str],
) -> list[str]:
    choices: set[str] = set()
    for action in parser._actions:
        if isinstance(action, argparse._SubParsersAction):
            choices.update(action.choices)
    for index, token in enumerate(cli):
        if token in choices:
            return [*cli[: index + 1], *config_tokens, *cli[index + 1 :]]
    return [*config_tokens, *cli]


def _load_config(path: Path, parser: argparse.ArgumentParser) -> dict[str, Any]:
    try:
        payload = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as exc:
        parser.error(f"cannot read JSON config {path}: {exc}")
    if not isinstance(payload, Mapping):
        parser.error("JSON config must be an object with input/training/paths sections")
    unknown_groups = sorted(set(payload) - set(_CONFIG_GROUPS))
    if unknown_groups:
        parser.error(f"unknown config section(s): {', '.join(unknown_groups)}")
    merged: dict[str, Any] = {}
    for group in _CONFIG_GROUPS:
        values = payload.get(group, {})
        if not isinstance(values, Mapping):
            parser.error(f"config section {group!r} must be an object")
        for key, value in values.items():
            if not isinstance(key, str):
                parser.error(f"config key in section {group!r} must be a string")
            if key in merged:
                parser.error(f"config key {key!r} appears in more than one section")
            merged[key] = value
    return merged


def _option(action: argparse.Action) -> str:
    long_options = [item for item in action.option_strings if item.startswith("--")]
    return long_options[0] if long_options else action.option_strings[0]


def _config_tokens(
    values: Mapping[str, Any],
    actions: Mapping[str, argparse.Action],
    parser: argparse.ArgumentParser,
) -> list[str]:
    tokens: list[str] = []
    for key, value in values.items():
        action = actions.get(key)
        if action is None:
            parser.error(f"unknown config key: {key!r}")
        if value is None:
            # None means use the parser default, which is also how optional
            # widths such as tcr_max_len request level-derived defaults.
            continue
        flag = _option(action)
        if isinstance(action, (argparse._StoreTrueAction, argparse._StoreFalseAction)):
            expected = True if isinstance(action, argparse._StoreTrueAction) else False
            if not isinstance(value, bool):
                parser.error(f"config key {key!r} must be boolean")
            if value == expected:
                tokens.append(flag)
            continue
        if action.nargs in ("*", "+") or (isinstance(action.nargs, int) and action.nargs != 1):
            if not isinstance(value, (list, tuple)):
                parser.error(f"config key {key!r} must be an array")
            tokens.extend([flag, *[str(item) for item in value]])
            continue
        if isinstance(value, (Mapping, list, tuple)):
            parser.error(f"config key {key!r} must be a scalar")
        tokens.extend([flag, str(value)])
    return tokens


def parse_config_args(
    parser: argparse.ArgumentParser, argv: Sequence[str] | None = None
) -> argparse.Namespace:
    """Parse CLI arguments with optional grouped JSON configuration.

    JSON values are converted into parser options before normal argparse
    parsing.  Therefore argparse applies declared types, choices, required
    flags, and defaults consistently.  Explicit CLI tokens come last and
    override JSON values.
    """

    _ensure_config_option(parser)
    raw = list(sys.argv[1:] if argv is None else argv)
    config_path, cli = _config_path(raw, parser)
    config_values = _load_config(config_path, parser) if config_path else {}
    selected = _selected_parser(parser, cli)
    config_tokens = _config_tokens(config_values, _actions_by_dest(selected), parser)
    args = parser.parse_args(_insert_after_subcommand(parser, config_tokens, cli))
    setattr(args, "config", config_path)
    return args


def _jsonable(value: Any) -> Any:
    if isinstance(value, Path):
        return str(value)
    if isinstance(value, Enum):
        return _jsonable(value.value)
    if isinstance(value, argparse.Namespace):
        return {key: _jsonable(item) for key, item in vars(value).items()}
    if isinstance(value, Mapping):
        return {str(key): _jsonable(item) for key, item in value.items()}
    if isinstance(value, (list, tuple)):
        return [_jsonable(item) for item in value]
    if callable(value):
        return getattr(value, "__qualname__", repr(value))
    return value


def write_resolved_config(args: argparse.Namespace, path: Path) -> Path:
    """Write the fully parsed Namespace, including CLI-over-JSON resolution."""

    target = Path(path)
    target.parent.mkdir(parents=True, exist_ok=True)
    values = {key: value for key, value in vars(args).items() if key != "handler"}
    target.write_text(
        json.dumps(_jsonable(values), indent=2, ensure_ascii=False, sort_keys=True) + "\n",
        encoding="utf-8",
    )
    return target
