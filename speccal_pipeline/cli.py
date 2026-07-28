from __future__ import annotations

import argparse
import json

from .config import load_config
from .runner import PipelineRunner


def main() -> None:
    parser = argparse.ArgumentParser(
        description=(
            "Unified SpecCal pipeline: choose a base model, dataset type, "
            "direct test, and optional SpecCal candidate calibration."
        )
    )
    parser.add_argument("--config", required=True, help="Path to YAML config file")
    parser.add_argument(
        "--print-summary",
        action="store_true",
        help="Print full summary JSON to stdout",
    )
    args = parser.parse_args()

    loaded = load_config(args.config)
    summary = PipelineRunner(loaded).run()

    if args.print_summary:
        print(json.dumps(summary, indent=2, ensure_ascii=False))
    else:
        print(f"[Done] Summary written to: {summary['output_dir']}/run_summary.json")


if __name__ == "__main__":
    main()
