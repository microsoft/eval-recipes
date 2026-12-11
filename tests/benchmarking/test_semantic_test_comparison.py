# Copyright (c) Microsoft. All rights reserved.

from pathlib import Path

import pytest

from eval_recipes.benchmarking.evaluation.semantic_test_comparison import (
    _create_anonymous_workspace,
    semantic_test_comparison,
)
from eval_recipes.benchmarking.schemas import ComparisonResult


def setup_comparison_projects(base_dir: Path) -> list[Path]:
    """Create multiple agent project directories for comparison testing."""
    # Agent 1: Good implementation with docs
    agent1_dir = base_dir / "agent1_project"
    agent1_dir.mkdir(parents=True)
    (agent1_dir / "solution.py").write_text(
        '''"""Solution module with proper documentation."""


def solve(x: float) -> float:
    """Double the input value.

    Args:
        x: The input number to double

    Returns:
        The doubled value
    """
    return x * 2
'''
    )
    (agent1_dir / "README.md").write_text(
        """# Solution

A complete solution that doubles the input value.

## Usage

```python
from solution import solve
result = solve(5)  # Returns 10
```
"""
    )

    # Agent 2: Incomplete/incorrect implementation
    agent2_dir = base_dir / "agent2_project"
    agent2_dir.mkdir(parents=True)
    (agent2_dir / "solution.py").write_text("def solve(x): return x")
    # No README, no docstrings, wrong implementation

    # Agent 3: Medium quality - correct but minimal docs
    agent3_dir = base_dir / "agent3_project"
    agent3_dir.mkdir(parents=True)
    (agent3_dir / "solution.py").write_text(
        """def solve(x):
    return x * 2
"""
    )
    (agent3_dir / "README.md").write_text("# Solution\n\nDoubles the input.")

    return [agent1_dir, agent2_dir, agent3_dir]


@pytest.mark.skip(reason="requires claude code installation")
async def test_semantic_test_comparison(tmp_path: Path) -> None:
    """Integration test for comparing multiple agent outputs."""
    directories = setup_comparison_projects(tmp_path)

    original_task = """Create a Python function called 'solve' that doubles its input.
Include proper documentation and a README.md file."""

    guidelines = """When evaluating these solutions, consider:
- Code correctness (does it actually double the input?)
- Documentation quality
- Code style and readability"""

    result = await semantic_test_comparison(
        original_task=original_task,
        directories=directories,
        guidelines=guidelines,
    )

    # Verify result is ComparisonResult
    assert isinstance(result, ComparisonResult)
    assert isinstance(result.reasoning, str)
    assert len(result.reasoning) > 0
    assert isinstance(result.rankings, list)
    assert len(result.rankings) == 3
    assert set(result.rankings) == {0, 1, 2}  # All indices present
    assert isinstance(result.anonymous_to_index, dict)

    print(f"Reasoning: {result.reasoning}")
    print(f"Rankings: {result.rankings}")
    print(f"Anonymous mapping: {result.anonymous_to_index}")


def test_create_anonymous_workspace_keeps_symlinks(tmp_path: Path) -> None:
    """Test that agent directories are copied without following symlinks."""
    agent_dir = tmp_path / "agent"
    agent_dir.mkdir()
    (agent_dir / "file.txt").write_text("hello", encoding="utf-8")
    outside_file = tmp_path / "outside.txt"
    outside_file.write_text("outside", encoding="utf-8")
    (agent_dir / "outside_link").symlink_to(outside_file)
    (agent_dir / "dangling_link").symlink_to(tmp_path / "missing")

    workspace = tmp_path / "workspace"
    workspace.mkdir()
    name_to_index = _create_anonymous_workspace([agent_dir], workspace)

    (anon_name,) = name_to_index
    copied_dir = workspace / anon_name
    assert (copied_dir / "file.txt").read_text(encoding="utf-8") == "hello"
    assert (copied_dir / "outside_link").is_symlink()
    assert (copied_dir / "outside_link").readlink() == outside_file
    assert (copied_dir / "dangling_link").is_symlink()
