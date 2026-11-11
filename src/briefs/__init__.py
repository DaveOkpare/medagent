"""Rewrites every chat segment's director's brief on Anthropic's Message Batches API."""

from pathlib import Path

SRC_DIR = Path(__file__).resolve().parents[1]
DATA_DIR = SRC_DIR / "data"
