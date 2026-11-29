#!/usr/bin/env python3
"""Generate run reports without contacting the model endpoint."""

from gepa_repro.cli import main

if __name__ == "__main__":
    raise SystemExit(main(["summarize", *__import__("sys").argv[1:]]))
