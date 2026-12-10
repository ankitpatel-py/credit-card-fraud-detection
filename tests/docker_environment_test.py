import subprocess

from src.config import BASE_DIR


def execute(command):

    result = subprocess.run(
        command,
        cwd=BASE_DIR,
        capture_output=True,
        text=True,
        check=True,
        timeout=300
    )

    return result.stdout.strip()


def main():

    print("\nDOCKER ENVIRONMENT VERIFICATION")
    print("=" * 65)

    version = execute([
        "docker", "--version"
    ])

    print("PASS: Docker CLI")
    print(version)

    execute([
        "docker", "info"
    ])

    print("PASS: Docker Engine accessible")

    compose_version = execute([
        "docker", "compose", "version"
    ])

    print("PASS: Docker Compose")
    print(compose_version)

    execute([
        "docker", "buildx", "version"
    ])

    print("PASS: Docker Buildx")

    output = execute([
        "docker", "run", "--rm", "hello-world"
    ])

    assert "Hello from Docker!" in output

    print("PASS: Hello-world container")

    python_version = execute([
        "docker", "run", "--rm",
        "python:3.14-slim",
        "python", "--version"
    ])

    assert "Python 3.14" in python_version

    print("PASS: Python 3.14 container")
    print(python_version)

    execute([
        "docker", "image", "inspect",
        "fraud-docker-hello:1.0"
    ])

    print("PASS: Custom image available")

    output = execute([
        "docker", "run", "--rm",
        "fraud-docker-hello:1.0"
    ])

    assert (
        "PASS: Python application running inside Docker"
        in output
    )

    print("PASS: Custom application container")

    execute([
        "docker", "compose",
        "-f", "docker/hello/compose.yaml",
        "config"
    ])

    print("PASS: Compose configuration valid")

    output = execute([
        "docker", "compose",
        "-f", "docker/hello/compose.yaml",
        "run", "--rm", "hello"
    ])

    assert (
        "PASS: Python application running inside Docker"
        in output
    )

    print("PASS: Compose service execution")

    print("\n" + "=" * 65)

    print("ALL 10 DOCKER ENVIRONMENT TESTS PASSED")

    print("=" * 65)


if __name__ == "__main__":
    main()
