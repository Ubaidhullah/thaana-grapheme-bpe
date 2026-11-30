#!/usr/bin/env python3
"""
Shared Experiment Utilities for Dhivehi-Bench v2.0 (TALLIP-26-0797 Resubmission)
Provides deterministic seed locking, structured logging, YAML config loading,
and CUDA/MPS VRAM peak tracking.
"""
import argparse
import json
import logging
import os
import random
import time
from pathlib import Path
from typing import Any, Dict

import numpy as np
import yaml

try:
    import torch
except ImportError:
    torch = None


def set_deterministic_seed(seed: int = 42) -> None:
    """Lock all random seeds across Python, NumPy, and PyTorch."""
    random.seed(seed)
    np.random.seed(seed)
    os.environ["PYTHONHASHSEED"] = str(seed)
    if torch is not None:
        torch.manual_seed(seed)
        if torch.cuda.is_available():
            torch.cuda.manual_seed_all(seed)
            torch.backends.cudnn.deterministic = True
            torch.backends.cudnn.benchmark = False


def setup_logger(script_name: str, log_dir: str = "results/logs") -> logging.Logger:
    """Configure console + file logger with ISO-8601 timestamps."""
    Path(log_dir).mkdir(parents=True, exist_ok=True)
    log_path = Path(log_dir) / f"{script_name}.log"
    logger = logging.getLogger(script_name)
    logger.setLevel(logging.INFO)
    logger.handlers.clear()

    fmt = logging.Formatter("[%(asctime)s] [%(levelname)s] [%(name)s] %(message)s", "%Y-%m-%dT%H:%M:%S")
    ch = logging.StreamHandler()
    ch.setFormatter(fmt)
    fh = logging.FileHandler(log_path, encoding="utf-8")
    fh.setFormatter(fmt)
    logger.addHandler(ch)
    logger.addHandler(fh)
    return logger


def load_yaml_config(config_path: str) -> Dict[str, Any]:
    """Load and parse a YAML experiment configuration file."""
    with open(config_path, "r", encoding="utf-8") as f:
        return yaml.safe_load(f)


def get_vram_stats() -> Dict[str, float]:
    """Return current and peak GPU VRAM usage in GB (CUDA or Apple MPS)."""
    if torch is not None and torch.cuda.is_available():
        return {
            "allocated_gb": round(torch.cuda.memory_allocated() / (1024 ** 3), 3),
            "reserved_gb": round(torch.cuda.memory_reserved() / (1024 ** 3), 3),
            "max_allocated_gb": round(torch.cuda.max_memory_allocated() / (1024 ** 3), 3),
        }
    return {"allocated_gb": 0.0, "reserved_gb": 0.0, "max_allocated_gb": 0.0}


def build_base_parser(description: str, default_config: str) -> argparse.ArgumentParser:
    """Standard CLI argument parser across all WP1-WP5 scripts."""
    parser = argparse.ArgumentParser(description=description)
    parser.add_argument("--config", type=str, default=default_config, help="Path to YAML config file.")
    parser.add_argument("--seed", type=int, default=42, help="Deterministic random seed (default: 42).")
    parser.add_argument("--dry-run", action="store_true", help="Run fast verification on a small sample without heavy compute.")
    parser.add_argument("--max-samples", type=int, default=None, help="Optional cap on samples processed.")
    parser.add_argument("--device", type=str, default="auto", choices=["auto", "cuda", "mps", "cpu"], help="Execution device.")
    return parser
