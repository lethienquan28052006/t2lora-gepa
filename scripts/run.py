#!/usr/bin/env python3
"""Compatibility entry point for a checkout without the console script."""

from gepa_repro.cli import main

if __name__ == "__main__":
    raise SystemExit(main(["run", *__import__("sys").argv[1:]]))
