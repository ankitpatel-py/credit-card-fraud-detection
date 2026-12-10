import json
import subprocess

from importlib.metadata import version

from src.config import BASE_DIR


IMAGES = {

    "api": {

        "image": "fraud-api-runtime:1.0.0",

        "packages": {

            "fastapi": "fastapi",
            "uvicorn": "uvicorn",
            "numpy": "numpy",
            "pandas": "pandas",
            "scipy": "scipy",
            "scikit-learn": "sklearn",
            "lightgbm": "lightgbm",
            "joblib": "joblib",
            "sqlalchemy": "sqlalchemy",
            "psycopg": "psycopg",
            "pydantic": "pydantic",
            "python-dotenv": "dotenv",
            "pyarrow": "pyarrow"
        }
    },

    "dashboard": {

        "image": "fraud-dashboard-runtime:1.0.0",

        "packages": {

            "streamlit": "streamlit",
            "plotly": "plotly",
            "pandas": "pandas",
            "numpy": "numpy",
            "requests": "requests",
            "pydantic": "pydantic"
        }
    },

    "mlflow": {

        "image": "fraud-mlflow-runtime:1.0.0",

        "packages": {

            "mlflow": "mlflow",
            "numpy": "numpy",
            "pandas": "pandas",
            "scipy": "scipy",
            "lightgbm": "lightgbm",
            "scikit-learn": "sklearn",
            "joblib": "joblib",
            "cloudpickle": "cloudpickle"
        }
    }
}


def execute(command):

    result = subprocess.run(

        command,

        cwd=BASE_DIR,

        capture_output=True,

        text=True,

        timeout=180
    )

    if result.returncode != 0:

        raise RuntimeError(

            f"Command failed: {' '.join(command)}\n"

            + result.stdout

            + "\n"

            + result.stderr
        )

    return result.stdout.strip()


def main():

    print("\nDOCKER RUNTIME VERIFICATION")
    print("=" * 65)

    passed = 0

    for service, config in IMAGES.items():

        image = config["image"]

        packages = config["packages"]

        print(f"\n{service.upper()} RUNTIME")
        print("-" * 65)

        # TEST 1: Image exists

        execute([

            "docker", "image", "inspect",

            image
        ])

        print("PASS: Runtime image exists")

        passed += 1

        # TEST 2: Dependency integrity

        execute([

            "docker", "run", "--rm",

            "--network", "none",

            image,

            "python", "-m", "pip", "check"
        ])

        print("PASS: Dependency integrity")

        passed += 1

        # Inspect dependencies and user inside Docker.

        script = f"""
import json
import os
import importlib

from importlib.metadata import version

packages = {packages!r}

for module in packages.values():

    importlib.import_module(module)

print(json.dumps({{

    "uid": os.getuid(),

    "versions": {{

        package: version(package)

        for package in packages

    }}

}}))
"""

        output = execute([

            "docker", "run", "--rm",

            "--network", "none",

            image,

            "python", "-c", script
        ])

        result = json.loads(
            output.splitlines()[-1]
        )

        # TEST 3: Non-root user

        assert result["uid"] != 0, (
            f"{service} runs as root"
        )

        print("PASS: Non-root runtime user")

        passed += 1

        # TEST 4: Actual package imports
        # and dependency version parity

        for package in packages:

            expected = version(package)

            actual = result["versions"][package]

            assert expected == actual, (

                f"{package}: "

                f"host={expected}, "

                f"container={actual}"
            )

        print("PASS: Package imports and dependency parity")

        passed += 1

        print("\nVerified package versions:")

        for name, value in result["versions"].items():

            print(f"  {name:25s}: {value}")

    assert passed == 12

    print("\n" + "=" * 65)

    print(f"ALL {passed} DOCKER RUNTIME TESTS PASSED")

    print("=" * 65)


if __name__ == "__main__":

    main()
