# Copyright (c) Microsoft. All rights reserved.

"""Job for performing blind semantic comparisons of multiple agents' outputs on the same task."""

import json
from pathlib import Path
from typing import Any
import uuid

import docker
from loguru import logger

from eval_recipes.benchmarking.docker_manager import DockerManager, collect_eval_recipes_package
from eval_recipes.benchmarking.job_framework.base import Job, JobContext, JobResult, JobStatus
from eval_recipes.benchmarking.jobs.comparison.comparison_trial_job import ComparisonTrialJob
from eval_recipes.benchmarking.jobs.execute_agent_job import _build_dockerfile
from eval_recipes.benchmarking.schemas import ComparisonResult, SemanticComparisonJobInput, SemanticComparisonJobOutput


class SemanticComparisonJob(Job[SemanticComparisonJobOutput]):
    """Job that performs blind semantic comparison of multiple agents' outputs on the same task."""

    output_model = SemanticComparisonJobOutput

    def __init__(
        self,
        job_input: SemanticComparisonJobInput,
        comparison_trial_jobs: list[ComparisonTrialJob],
    ) -> None:
        """
        Initialize the semantic comparison job.

        Args:
            job_input: Configuration for the comparison
            comparison_trial_jobs: List of ComparisonTrialJob instances (one per agent)
        """
        self._input = job_input
        self._comparison_trial_jobs = comparison_trial_jobs

        # Build agent_id list in the same order as comparison_trial_jobs for later mapping
        self._agent_ids = [job._input.agent.id for job in comparison_trial_jobs]

    @property
    def job_id(self) -> str:
        agent_ids_str = "_".join(sorted(self._agent_ids))
        return f"semantic_comparison:{self._input.task_name}:{agent_ids_str}:run{self._input.comparison_run_number}"

    @property
    def dependencies(self) -> list[Job[Any]]:
        return list(self._comparison_trial_jobs)

    async def run(self, context: JobContext) -> JobResult[SemanticComparisonJobOutput]:
        output_dir: Path = context.config.get("output_dir", Path.cwd() / ".benchmark_results_v2")
        environment: dict[str, str] = context.config.get("environment", {})

        logger.info(f"Starting job: {self.job_id}")

        # Collect project directories from comparison trial job outputs
        # Maintain order to preserve index mapping
        directories: list[Path] = []
        index_to_agent_id: dict[int, str] = {}

        for i, trial_job in enumerate(self._comparison_trial_jobs):
            trial_output = context.get_output(trial_job)
            directories.append(Path(trial_output.project_dir))
            index_to_agent_id[i] = trial_output.agent_id

        # Create output directory for comparison results
        comparison_output_dir = output_dir / "comparisons" / self._input.task_name
        comparison_output_dir.mkdir(parents=True, exist_ok=True)

        log_file = comparison_output_dir / f"comparison_{self._input.comparison_run_number}.log"

        try:
            # Run the semantic comparison
            comparison_result = self._run_comparison_in_container(
                directories=directories,
                comparison_output_dir=comparison_output_dir,
                log_file=log_file,
                environment=environment,
            )

            # Convert index-based rankings to agent_id-based rankings
            # rankings is a list of indices ordered best to worst
            rankings: dict[str, int] = {}
            for rank, index in enumerate(comparison_result.rankings, start=1):
                agent_id = index_to_agent_id[index]
                rankings[agent_id] = rank

            # Build anonymous_to_agent_id mapping
            anonymous_to_agent_id: dict[str, str] = {}
            for anon_name, index in comparison_result.anonymous_to_index.items():
                anonymous_to_agent_id[anon_name] = index_to_agent_id[index]

            output = SemanticComparisonJobOutput(
                task_name=self._input.task_name,
                comparison_run_number=self._input.comparison_run_number,
                reasoning=comparison_result.reasoning,
                rankings=rankings,
                anonymous_to_agent_id=anonymous_to_agent_id,
            )

            # Save result JSON
            result_file = comparison_output_dir / f"result_{self._input.comparison_run_number}.json"
            result_file.write_text(output.model_dump_json(indent=2), encoding="utf-8")

            logger.info(f"Semantic comparison completed: {self.job_id}")
            logger.info(f"Rankings: {rankings}")

            return JobResult(status=JobStatus.COMPLETED, output=output)

        except Exception as e:
            error_msg = f"Semantic comparison failed: {e}"
            logger.exception(error_msg)

            # Write error to a file for debugging
            error_file = comparison_output_dir / f"error_{self._input.comparison_run_number}.txt"
            error_file.write_text(error_msg, encoding="utf-8")

            return JobResult(status=JobStatus.FAILED, error=error_msg)

    def _run_comparison_in_container(
        self,
        directories: list[Path],
        comparison_output_dir: Path,
        log_file: Path,
        environment: dict[str, str],
    ) -> ComparisonResult:
        """Run the semantic comparison inside a fresh container built for the task without an agent.

        Projects are copied in under their index only, so agent ids never enter the container.

        Returns:
            ComparisonResult with rankings and anonymous names mapped to indices of directories
        """
        run_number = self._input.comparison_run_number
        runner_path = Path(__file__).parents[2] / "evaluation" / "comparison_runner.py"
        image_tag = f"benchmark-comparison-{self._input.task_name}-run{run_number}-{uuid.uuid4().hex[:8]}".lower()

        docker_manager = DockerManager(
            log_dir=comparison_output_dir,
            dockerfile=_build_dockerfile(None, self._input.task),
            image_tag=image_tag,
            container_env=environment,
        )
        client = docker.from_env()
        docker_manager.client = client

        try:
            _image, _build_logs, docker_manager.actual_image_tag = docker_manager._build_image(
                dockerfile=docker_manager.dockerfile,
                image_tag=docker_manager.image_tag,
                log_filename=f"comparison_{run_number}_build.log",
            )
            container, docker_manager.container_id = docker_manager._run_container(
                image_tag=docker_manager.actual_image_tag,
                container_env=docker_manager.container_env,
            )
            docker_manager.container = container
            logger.info(f"Container {docker_manager.container_id} started for {self.job_id}")

            container_directories: list[str] = []
            for i, directory in enumerate(directories):
                container_directory = f"/comparison_inputs/{i}"
                docker_manager.copy_directory_to_container(container, directory, container_directory)
                container_directories.append(container_directory)

            container.exec_run(["mkdir", "-p", "/project/_eval_recipes"])
            runtime_files = collect_eval_recipes_package()
            docker_manager.copy_files_to_container(
                container=container,
                files=runtime_files,
                dest_path="/project/_eval_recipes",
            )

            comparison_input = {
                "task_instructions": self._input.task_instructions,
                "guidelines": self._input.guidelines,
                "directories": container_directories,
            }
            docker_manager.copy_files_to_container(
                container=container,
                files={
                    "comparison_runner.py": runner_path.read_bytes(),
                    "comparison_input.json": json.dumps(comparison_input).encode("utf-8"),
                },
                dest_path="/project",
            )

            comparison_command = [
                "uv",
                "run",
                "--project",
                "/project/_eval_recipes",
                "/project/comparison_runner.py",
                "--input-path",
                "/project/comparison_input.json",
                "--output-path",
                "/project/comparison_result.json",
                "--log-path",
                "/project/comparison.log",
            ]
            logger.info(f"Running comparison inside container: {' '.join(comparison_command)}")
            exec_result, _comparison_output = docker_manager.exec_command(
                container=container,
                command=comparison_command,
                log_filename=f"comparison_{run_number}_runner.log",
                timeout=self._input.task.timeout,
                environment={
                    "PYTHONPATH": "/project/_eval_recipes",
                },
                workdir="/project",
            )

            log_bytes = docker_manager.read_file_from_container(container, "/project/comparison.log")
            if log_bytes is not None:
                log_file.write_bytes(log_bytes)

            result_bytes = docker_manager.read_file_from_container(container, "/project/comparison_result.json")
            if result_bytes is None:
                raise RuntimeError(f"Comparison result not found in container (exit code {exec_result.exit_code})")
            return ComparisonResult.model_validate_json(result_bytes)

        finally:
            if docker_manager.container is not None:
                docker_manager._remove_container(docker_manager.container)
            if docker_manager.actual_image_tag is not None:
                docker_manager._remove_image(docker_manager.actual_image_tag)
            client.close()
