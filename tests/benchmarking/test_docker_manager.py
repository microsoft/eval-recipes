# Copyright (c) Microsoft. All rights reserved.

from pathlib import Path

from eval_recipes.benchmarking.docker_manager import DockerManager


def test_docker_manager_lifecycle(tmp_path: Path) -> None:
    """Test that DockerManager builds image, starts container, and cleans up automatically."""
    log_dir = tmp_path / "logs"
    dockerfile = """FROM ubuntu:24.04
RUN echo "Hello from Docker build"
"""
    image_tag = "test-docker-manager-lifecycle"
    with DockerManager(log_dir=log_dir, dockerfile=dockerfile, image_tag=image_tag) as manager:
        # Verify container and image were created
        assert manager.container is not None
        assert manager.container_id is not None
        assert manager.actual_image_tag is not None
        assert image_tag in manager.actual_image_tag
        assert manager.container.status in ["created", "running"]

        build_log_file = log_dir / "build_image.log"
        assert build_log_file.exists()


def test_exec_command(tmp_path: Path) -> None:
    """Test that exec_command executes commands in the container."""
    log_dir = tmp_path / "logs"

    dockerfile = """FROM ubuntu:24.04
"""
    with DockerManager(log_dir=log_dir, dockerfile=dockerfile) as manager:
        assert manager.container is not None

        exec_result, logs = manager.exec_command(
            container=manager.container, command=["echo", "Hello from exec_command"]
        )

        assert exec_result is not None
        assert exec_result.exit_code == 0
        assert isinstance(logs, str)
        assert "Hello from exec_command" in logs

        # Verify log file was created
        log_files = list(log_dir.glob("exec_echo_Hello_from_e*.log"))
        assert len(log_files) == 1


def test_copy_files_to_container(tmp_path: Path) -> None:
    """Test that copy_files_to_container copies files correctly."""
    log_dir = tmp_path / "logs"

    dockerfile = """FROM ubuntu:24.04
"""
    with DockerManager(log_dir=log_dir, dockerfile=dockerfile) as manager:
        assert manager.container is not None

        # Prepare test files
        files = {
            "test.txt": b"Hello World",
            "script.sh": b"#!/bin/bash\necho 'Script executed'",
        }
        executable_files = {"script.sh"}

        # Copy files to container
        manager.copy_files_to_container(
            container=manager.container, files=files, dest_path="/tmp", executable_files=executable_files
        )

        # Verify files were copied
        result = manager.read_file_from_container(manager.container, "/tmp/test.txt")
        assert result == b"Hello World"

        # Verify executable file
        exec_result, logs = manager.exec_command(manager.container, ["bash", "/tmp/script.sh"])
        assert exec_result.exit_code == 0
        assert "Script executed" in logs


def test_read_file_from_container(tmp_path: Path) -> None:
    """Test that read_file_from_container reads files correctly."""
    log_dir = tmp_path / "logs"

    dockerfile = """FROM ubuntu:24.04
"""
    with DockerManager(log_dir=log_dir, dockerfile=dockerfile) as manager:
        assert manager.container is not None

        # Create a test file in container
        test_content = "Test file content"
        manager.exec_command(manager.container, ["bash", "-c", f"echo '{test_content}' > /tmp/testfile.txt"])

        # Read the file
        result = manager.read_file_from_container(manager.container, "/tmp/testfile.txt")
        assert result is not None
        assert test_content in result.decode("utf-8")

        # Test reading non-existent file
        result = manager.read_file_from_container(manager.container, "/tmp/nonexistent.txt")
        assert result is None


def test_container_env_variables(tmp_path: Path) -> None:
    """Test that container environment variables are set correctly."""
    log_dir = tmp_path / "logs"

    dockerfile = """FROM ubuntu:24.04
"""
    with DockerManager(log_dir=log_dir, dockerfile=dockerfile, container_env={"TEST_VAR": "test_value"}) as manager:
        assert manager.container is not None

        # Verify environment variable is set
        _exec_result, logs = manager.exec_command(manager.container, ["bash", "-c", "echo $TEST_VAR"])
        assert "test_value" in logs


def test_exec_command_timeout(tmp_path: Path) -> None:
    """Test that exec_command respects timeout and logs timeout message."""
    log_dir = tmp_path / "logs"

    dockerfile = """FROM ubuntu:24.04
"""
    with DockerManager(log_dir=log_dir, dockerfile=dockerfile) as manager:
        assert manager.container is not None

        # Execute a command that sleeps longer than timeout
        exec_result, logs = manager.exec_command(
            container=manager.container,
            command=["sleep", "60"],
            log_filename="timeout_test.log",
            timeout=25,  # 25 seconds
        )

        # Verify timeout occurred
        assert exec_result.exit_code == 124  # Timeout exit code
        assert "timed out after" in logs
        assert "25" in logs or "0.4" in logs  # Should mention timeout duration

        # Verify log file contains timeout message
        log_file = log_dir / "timeout_test.log"
        assert log_file.exists()
        log_content = log_file.read_text()
        assert "timed out after" in log_content


def test_extract_directory_skips_links_outside_destination(tmp_path: Path) -> None:
    """Test that extract_directory_from_container skips links pointing outside the destination."""
    log_dir = tmp_path / "logs"
    dest_dir = tmp_path / "project"

    dockerfile = """FROM ubuntu:24.04
"""
    with DockerManager(log_dir=log_dir, dockerfile=dockerfile) as manager:
        assert manager.container is not None

        manager.exec_command(
            manager.container,
            [
                "bash",
                "-c",
                "mkdir -p /project/sub && echo hello > /project/sub/file.txt"
                " && ln -s /etc/hostname /project/absolute_link"
                " && ln -s ../../etc/hostname /project/outside_link"
                " && ln -s sub/file.txt /project/inside_link",
            ],
        )

        manager.extract_directory_from_container(manager.container, "/project", dest_dir)

    assert (dest_dir / "sub" / "file.txt").read_text(encoding="utf-8") == "hello\n"
    assert (dest_dir / "inside_link").is_symlink()
    assert (dest_dir / "inside_link").read_text(encoding="utf-8") == "hello\n"
    assert not (dest_dir / "absolute_link").is_symlink()
    assert not (dest_dir / "outside_link").is_symlink()


def test_copy_directory_to_container_keeps_symlinks(tmp_path: Path) -> None:
    """Test that copy_directory_to_container copies symlinks as links instead of their targets."""
    log_dir = tmp_path / "logs"
    src_dir = tmp_path / "src"
    (src_dir / "sub").mkdir(parents=True)
    (src_dir / "sub" / "file.txt").write_text("hello", encoding="utf-8")
    (src_dir / "absolute_link").symlink_to("/etc/hostname")
    (src_dir / "relative_link").symlink_to("sub/file.txt")

    dockerfile = """FROM ubuntu:24.04
"""
    with DockerManager(log_dir=log_dir, dockerfile=dockerfile) as manager:
        assert manager.container is not None

        manager.copy_directory_to_container(manager.container, src_dir, "/dest/inner")

        assert manager.read_file_from_container(manager.container, "/dest/inner/sub/file.txt") == b"hello"
        _exec_result, logs = manager.exec_command(
            manager.container, ["readlink", "/dest/inner/absolute_link", "/dest/inner/relative_link"]
        )
        assert logs.splitlines() == ["/etc/hostname", "sub/file.txt"]
