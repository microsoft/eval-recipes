# Copyright (c) Microsoft. All rights reserved.

"""Semantic comparison script to run inside a container.

This script is copied into the container and executed there to compare multiple agents' outputs.
It reads its inputs from a JSON file and writes the comparison result to a JSON file.
"""

import argparse
import asyncio
import json
from pathlib import Path

from eval_recipes.benchmarking.evaluation.semantic_test_comparison import semantic_test_comparison


async def run_comparison(input_path: Path, output_path: Path, log_path: Path) -> None:
    """Run the semantic comparison inside the container and write the result.

    Args:
        input_path: JSON file with "task_instructions", "guidelines", and "directories"
        output_path: Path to write the ComparisonResult JSON to
        log_path: Path to write Claude SDK messages to
    """
    comparison_input = json.loads(input_path.read_text(encoding="utf-8"))

    result = await semantic_test_comparison(
        original_task=comparison_input["task_instructions"],
        directories=[Path(directory) for directory in comparison_input["directories"]],
        guidelines=comparison_input.get("guidelines"),
        log_file=log_path,
    )

    output_path.write_text(result.model_dump_json(), encoding="utf-8")
    print(f"Comparison result written to {output_path}")


def main() -> None:
    parser = argparse.ArgumentParser(description="Run a semantic comparison inside a container")
    parser.add_argument("--input-path", required=True, type=Path, help="Path to the comparison input JSON")
    parser.add_argument("--output-path", required=True, type=Path, help="Path to write the comparison result JSON")
    parser.add_argument("--log-path", required=True, type=Path, help="Path to write the comparison log")
    args = parser.parse_args()

    asyncio.run(run_comparison(args.input_path, args.output_path, args.log_path))


if __name__ == "__main__":
    main()
