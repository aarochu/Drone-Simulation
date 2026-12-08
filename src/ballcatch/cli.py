"""Command-line entry point: ``uv run ballcatch <command>``."""

import argparse


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(prog="ballcatch")
    parser.add_subparsers(dest="command", required=True)
    parser.parse_args(argv)
    return 0
