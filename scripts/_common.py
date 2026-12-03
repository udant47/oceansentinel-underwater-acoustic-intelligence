"""Shared CLI plumbing for scripts: config flags, logging setup and seeding."""

from __future__ import annotations

import argparse

from oceansentinel.utils.config import Config, load_config
from oceansentinel.utils.logging import setup_logging
from oceansentinel.utils.seed import set_seed


def base_parser(description: str) -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(description=description)
    p.add_argument("--config", default=None, help="Base config (default: configs/default.yaml)")
    p.add_argument("--override", action="append", default=[], help="Extra YAML merged on top (repeatable)")
    p.add_argument("--set", action="append", default=[], dest="sets", help="Dotted override key=value (repeatable)")
    return p


def init(args: argparse.Namespace, run_name: str) -> Config:
    cfg = load_config(args.config, overrides=args.override, sets=args.sets)
    lg = cfg.get("logging")
    setup_logging(lg["level"], cfg.path("logs"), console=lg["console"], json_file=lg["json_file"], run_name=run_name)
    set_seed(cfg.get("project.seed"), cfg.get("project.deterministic"))
    return cfg
