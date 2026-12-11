# Copyright (c) Microsoft. All rights reserved.

import importlib.metadata
import io
from io import BytesIO
from pathlib import Path
import re
import tarfile
import threading
import uuid

import docker
import docker.errors
from docker.models.containers import Container, ExecResult
from docker.models.images import Image
import pathspec


class DockerManager:
    def __init__(
        self,
        log_dir: Path,
        dockerfile: str,
        image_tag: str | None = None,
        container_env: dict[str, str] | None = None,
        build_context_files: dict[str, bytes] | None = None,
        **container_kwargs,
    ):
        self.log_dir = log_dir
        self.dockerfile = dockerfile
        self.image_tag = image_tag
        self.container_env = container_env or {}
        self.build_context_files = build_context_files or {}
        self.container_kwargs = container_kwargs

        self.client: docker.DockerClient | None = None
        self.container: Container | None = None
        self.container_id: str | None = None
        self.actual_image_tag: str | None = None

    def __enter__(self) -> "DockerManager":
        """Enter context manager, creating Docker client, building image, and starting container."""
        self.client = docker.from_env()
        _image, _build_logs, self.actual_image_tag = self._build_image(
            dockerfile=self.dockerfile, image_tag=self.image_tag
        )
        self.container, self.container_id = self._run_container(
            image_tag=self.actual_image_tag, container_env=self.container_env, **self.container_kwargs
        )
        return self

    def __exit__(self, exc_type, exc_val, exc_tb) -> None:
        """Exit context manager, cleaning up container, image, and closing Docker client."""
        if self.container:
            self._remove_container(self.container)

        if self.actual_image_tag:
            self._remove_image(self.actual_image_tag)

        if self.client:
            self.client.close()
            self.client = None

    def _get_client(self) -> docker.DockerClient:
        """Get Docker client, raising error if not initialized."""
        if self.client is None:
            raise RuntimeError("DockerManager must be used as a context manager (with DockerManager(...) as manager:)")
        return self.client

    def _create_build_context_tar(self, dockerfile: str, context_files: dict[str, bytes]) -> BytesIO:
        """
        Create a tar archive containing Dockerfile and build context files.

        Args:
            dockerfile: Dockerfile content as a string
            context_files: Dictionary mapping relative paths to file contents

        Returns:
            BytesIO containing the tar archive
        """
        tar_stream = BytesIO()
        with tarfile.open(fileobj=tar_stream, mode="w") as tar:
            # Add Dockerfile
            dockerfile_info = tarfile.TarInfo(name="Dockerfile")
            dockerfile_bytes = dockerfile.encode("utf-8")
            dockerfile_info.size = len(dockerfile_bytes)
            tar.addfile(dockerfile_info, BytesIO(dockerfile_bytes))

            # Add context files
            for file_path, file_content in context_files.items():
                file_info = tarfile.TarInfo(name=file_path)
                file_info.size = len(file_content)
                tar.addfile(file_info, BytesIO(file_content))

        tar_stream.seek(0)
        return tar_stream

    def _build_image(
        self, dockerfile: str, image_tag: str | None = None, log_filename: str = "build_image.log"
    ) -> tuple[Image, str, str]:
        """
        Builds a Docker image from the specified Dockerfile.

        Args:
            dockerfile: Dockerfile content as a string
            image_tag: Optional tag for the image. If None, Docker will auto-generate.
            log_filename: Name of the log file to write build logs to (default: "build_image.log")

        Returns:
            A tuple containing the built Image object, the logs from the build process, and the actual image tag.
        """
        client = self._get_client()
        self.log_dir.mkdir(parents=True, exist_ok=True)
        log_file = self.log_dir / log_filename

        try:
            # If there are build context files, create a tar archive with Dockerfile and context files
            if self.build_context_files:
                fileobj = self._create_build_context_tar(dockerfile, self.build_context_files)
                custom_context = True
            else:
                fileobj = BytesIO(dockerfile.encode())
                custom_context = False

            image, build_logs_generator = client.images.build(
                fileobj=fileobj,
                tag=image_tag,
                rm=True,
                custom_context=custom_context,
                nocache=True,
                pull=True,
            )

            # Stream logs to file and collect them
            complete_logs = ""
            with log_file.open("w", encoding="utf-8") as f:
                for chunk in build_logs_generator:
                    if isinstance(chunk, dict) and "stream" in chunk:
                        text = chunk["stream"]
                        if isinstance(text, str):
                            f.write(text)
                            complete_logs += text

            # Get the actual tag assigned to the image
            if image.tags:
                actual_tag = image.tags[0]
            elif image.id:
                actual_tag = image.id
            else:
                raise RuntimeError("Built image has no tags or ID")

            return (image, complete_logs, actual_tag)

        except docker.errors.BuildError as e:
            # Save build logs even on failure
            with log_file.open("w", encoding="utf-8") as f:
                for log_entry in e.build_log:
                    if isinstance(log_entry, dict):
                        if "stream" in log_entry:
                            f.write(log_entry["stream"])
                        elif "error" in log_entry:
                            f.write(f"ERROR: {log_entry['error']}\n")
                        elif "errorDetail" in log_entry:
                            f.write(f"ERROR DETAIL: {log_entry['errorDetail']}\n")
            raise

    def _run_container(
        self,
        image_tag: str,
        container_env: dict[str, str] | None = None,
        **kwargs,
    ) -> tuple[Container, str]:
        """
        Runs a Docker container.

        Args:
            image_tag: The image tag to run
            container_env: Environment variables to pass to the container
            **kwargs: Additional keyword arguments to pass to client.containers.run()

        Returns:
            A tuple containing the Container object and the container ID.
        """
        client = self._get_client()
        run_params = {
            "image": image_tag,
            "environment": container_env or {},
            "detach": True,
            "tty": True,
            "stdin_open": True,
        }
        # Override with any user-provided kwargs
        run_params.update(kwargs)
        container = client.containers.run(**run_params)

        if not container:
            raise RuntimeError("Failed to create container")

        container_id = container.id
        if not container_id:
            raise RuntimeError("Container created but has no ID")

        return (container, container_id)

    def _remove_container(self, container: Container | str, force: bool = True) -> bool:
        """
        Removes a Docker container with graceful error handling.
        """
        client = self._get_client()
        try:
            container_obj = client.containers.get(container) if isinstance(container, str) else container
            container_obj.remove(force=force)
            return True
        except Exception:
            return False

    def _remove_image(self, image_tag: str, force: bool = True) -> bool:
        """
        Removes a Docker image with graceful error handling.
        """
        client = self._get_client()
        try:
            client.images.remove(image_tag, force=force)
            return True
        except Exception:
            return False

    def exec_command(
        self,
        container: Container,
        command: str | list[str],
        log_filename: str | None = None,
        timeout: int = 180,
        **kwargs,
    ) -> tuple[ExecResult, str]:
        """
        Executes a command in a running container.

        Args:
            container: The container to execute the command in
            command: Command to execute (string or list of strings)
            log_filename: Optional name for the log file. If None, auto-generates from command.
            timeout: Timeout in seconds (default: 180 seconds). If the command exceeds this
                    duration, it will be terminated and a timeout message will be logged.
            **kwargs: Additional keyword arguments for exec_create (e.g., workdir, environment, user)
                     or exec_start (e.g., socket). Supported exec_create params: stdout, stderr, stdin,
                     tty, privileged, user, environment, workdir.

        Returns:
            A tuple containing the ExecResult and the logs from the execution.
            If timeout occurs, exit_code will be 124 and output will contain timeout message.
        """
        self.log_dir.mkdir(parents=True, exist_ok=True)

        # Generate log filename if not provided
        if log_filename is None:
            command_str = " ".join(command) if isinstance(command, list) else command
            sanitized_cmd = re.sub(r"[^a-zA-Z0-9]", "_", command_str[:20])
            unique_id = str(uuid.uuid4())[:8]
            log_filename = f"exec_{sanitized_cmd}_{unique_id}.log"

        log_file = self.log_dir / log_filename

        exec_params = {
            "cmd": command,
            "stdout": True,
            "stderr": True,
            "stdin": False,
            "tty": False,
        }

        # Parameters that go to exec_create
        exec_create_keys = ["stdout", "stderr", "stdin", "tty", "privileged", "user", "environment", "workdir"]
        for key in exec_create_keys:
            if key in kwargs:
                exec_params[key] = kwargs.pop(key)

        client = self._get_client()
        exec_id = client.api.exec_create(container.id, **exec_params)["Id"]

        # Start streaming with demux - remaining kwargs go here (like 'socket')
        stream_params = {"stream": True, "demux": True}
        stream_params.update(kwargs)
        output_stream = client.api.exec_start(exec_id, **stream_params)

        # Stream output to file and collect logs with timeout
        # Use threading to handle timeout for blocking streams
        complete_logs = ""
        stream_exception = None

        def read_stream():
            nonlocal complete_logs, stream_exception
            try:
                with log_file.open("wb") as f:
                    for chunk in output_stream:
                        if chunk:
                            if isinstance(chunk, tuple):
                                # demux=True returns (stdout, stderr) tuples
                                stdout, stderr = chunk
                                if stdout:
                                    f.write(stdout)
                                    complete_logs += stdout.decode("utf-8", errors="ignore")
                                if stderr:
                                    f.write(stderr)
                                    complete_logs += stderr.decode("utf-8", errors="ignore")
                            else:
                                f.write(chunk)
                                complete_logs += chunk.decode("utf-8", errors="ignore")
            except Exception as e:
                stream_exception = e

        # Start stream reading in a separate thread
        stream_thread = threading.Thread(target=read_stream)
        stream_thread.daemon = True
        stream_thread.start()

        # Wait for stream thread with timeout
        stream_thread.join(timeout=timeout)

        # Check if thread is still alive (timeout occurred)
        if stream_thread.is_alive():
            command_str = " ".join(command) if isinstance(command, list) else command
            timeout_msg = f"Command {command_str} timed out after {timeout / 60:.1f} minutes\n"

            # Append timeout message to log file
            with log_file.open("ab") as f:
                f.write(timeout_msg.encode("utf-8"))
            complete_logs += timeout_msg

            exec_result = ExecResult(exit_code=124, output=complete_logs)
            return (exec_result, complete_logs)

        # Check if there was an exception in the stream thread
        if stream_exception:
            raise stream_exception

        # Get exit code after stream completes (non-timeout case)
        exec_info = client.api.exec_inspect(exec_id)
        exit_code = exec_info["ExitCode"]

        # Create ExecResult-like object
        exec_result = ExecResult(exit_code=exit_code, output=complete_logs)
        return (exec_result, complete_logs)

    def copy_files_to_container(
        self,
        container: Container,
        files: dict[str, bytes],
        dest_path: str,
        executable_files: set[str] | None = None,
    ) -> None:
        """
        Copies files to a container by creating a tar archive.

        Args:
            container: Container to copy files to
            files: Dictionary mapping filename to file content (bytes)
            dest_path: Destination path in container
            executable_files: Optional set of filenames to mark as executable
        """
        executable_files = executable_files or set()

        # Create tar archive
        tar_stream = io.BytesIO()
        with tarfile.open(fileobj=tar_stream, mode="w") as tar:
            for filename, content in files.items():
                tarinfo = tarfile.TarInfo(name=filename)
                tarinfo.size = len(content)
                if filename in executable_files:
                    tarinfo.mode = 0o755
                tar.addfile(tarinfo, io.BytesIO(content))
        tar_stream.seek(0)

        container.put_archive(dest_path, tar_stream)

    def copy_directory_to_container(self, container: Container, src_path: Path, dest_path: str) -> None:
        """
        Copies the contents of a local directory to a container, keeping symlinks as links.

        Args:
            container: Container to copy the directory to
            src_path: Local directory whose contents are copied
            dest_path: Destination directory in container, created if it does not exist
        """
        tar_stream = io.BytesIO()
        with tarfile.open(fileobj=tar_stream, mode="w") as tar:
            tar.add(src_path, arcname=".")
        tar_stream.seek(0)

        container.exec_run(["mkdir", "-p", dest_path])
        container.put_archive(dest_path, tar_stream)

    def read_file_from_container(self, container: Container, file_path: str) -> bytes | None:
        """
        Reads a file from a container using exec cat command.

        Returns:
            File contents as bytes, or None if file could not be read
        """
        result = container.exec_run(["cat", file_path])
        if result.exit_code == 0:
            return result.output
        return None

    def extract_directory_from_container(
        self,
        container: Container,
        src_path: str,
        dest_path: Path,
        exclude_dotfiles: bool = True,
        exclude_paths: list[str] | None = None,
    ) -> None:
        """Extract a directory from container to local filesystem.

        Uses container.get_archive() to get a tar stream, then extracts it
        filtering out dotfiles/dotdirs if requested.

        Args:
            container: Container to extract from
            src_path: Path inside container (e.g., "/project")
            dest_path: Local destination path
            exclude_dotfiles: If True, skip files/dirs starting with "."
            exclude_paths: List of directory/file names to exclude (e.g., ["eval_recipes"])
        """
        dest_path.mkdir(parents=True, exist_ok=True)
        exclude_paths = exclude_paths or []

        # get_archive returns (data_generator, stat_info)
        data_stream, _ = container.get_archive(src_path)

        # Combine chunks into a single bytes object
        tar_data = b"".join(data_stream)

        # Extract from tar archive
        with tarfile.open(fileobj=io.BytesIO(tar_data), mode="r") as tar:
            for member in tar.getmembers():
                # The archive includes the base directory name (e.g., "project/")
                # We need to strip it to extract contents directly
                parts = Path(member.name).parts
                if len(parts) <= 1:
                    # This is the root directory itself, skip it
                    continue

                # Get path relative to the base directory
                relative_path = Path(*parts[1:])

                # Check if any part of the path starts with "."
                if exclude_dotfiles and any(part.startswith(".") for part in relative_path.parts):
                    continue

                # Check if path starts with any excluded directory
                if any(relative_path.parts[0] == excluded for excluded in exclude_paths):
                    continue

                # Set the name to the relative path for extraction
                member.name = str(relative_path)

                # Skip members the filter rejects, such as links pointing outside dest_path,
                # so that one bad entry does not fail the whole extraction
                try:
                    tar.extract(member, dest_path, filter="data")
                except tarfile.FilterError:
                    continue


def collect_eval_recipes_package() -> dict[str, bytes]:
    """Collect eval_recipes package files for copying to container.

    Works for both local development and installed packages.
    - Development: Uses .gitignore for filtering, copies project root
    - Installed: Copies only eval_recipes/, generates minimal pyproject.toml

    Returns:
        Dictionary mapping relative paths to file contents as bytes.
    """
    # Find eval_recipes package directory
    eval_recipes_dir = Path(__file__).parents[1]
    dev_project_root = eval_recipes_dir.parent
    pyproject_path = dev_project_root / "pyproject.toml"

    if pyproject_path.exists():
        # Development mode: copy entire project with gitignore filtering
        project_root = dev_project_root
        gitignore_path = project_root / ".gitignore"
        base_patterns = [".git/"]
        if gitignore_path.exists():
            patterns = base_patterns + gitignore_path.read_text(encoding="utf-8").splitlines()
            spec = pathspec.PathSpec.from_lines("gitwildmatch", patterns)
        else:
            spec = pathspec.PathSpec.from_lines("gitwildmatch", [*base_patterns, "__pycache__/", "*.pyc"])
    else:
        # Installed package mode: only copy eval_recipes directory
        project_root = eval_recipes_dir
        spec = pathspec.PathSpec.from_lines("gitwildmatch", ["__pycache__/", "*.pyc"])

    files: dict[str, bytes] = {}
    is_installed_mode = not pyproject_path.exists()

    for file_path in project_root.rglob("*"):
        if not file_path.is_file():
            continue
        rel_path = file_path.relative_to(project_root)
        if not spec.match_file(str(rel_path)):
            # In installed mode, prefix with eval_recipes/ to maintain package structure
            # This ensures hatchling can find the package directory
            if is_installed_mode:
                rel_path = Path("eval_recipes") / rel_path
            files[str(rel_path)] = file_path.read_bytes()

    # In installed mode, generate pyproject.toml for uv to resolve dependencies
    if is_installed_mode:
        pyproject_content = _generate_minimal_pyproject()
        files["pyproject.toml"] = pyproject_content.encode("utf-8")

    return files


def _generate_minimal_pyproject() -> str:
    """Generate minimal pyproject.toml for installed package mode.

    Uses importlib.metadata to extract version and dependencies from
    the installed eval_recipes package.

    Returns:
        A minimal pyproject.toml content string that allows uv to resolve dependencies.
    """
    try:
        version = importlib.metadata.version("eval_recipes")
        requires = importlib.metadata.requires("eval_recipes") or []
        # Filter to only direct dependencies (no extras, no markers we can't handle)
        deps = [r.split(";")[0].strip() for r in requires if "extra ==" not in r]
    except importlib.metadata.PackageNotFoundError:
        version = "0.0.0"
        deps = []

    deps_str = ",\n    ".join(f'"{d}"' for d in deps)
    return f'''[project]
name = "eval_recipes"
version = "{version}"
requires-python = ">=3.11"
dependencies = [
    {deps_str}
]

[build-system]
requires = ["hatchling"]
build-backend = "hatchling.build"
'''
