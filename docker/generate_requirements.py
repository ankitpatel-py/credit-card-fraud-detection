import ast
import sys

from pathlib import Path
from importlib.metadata import (
    version,
    distributions,
    PackageNotFoundError,
    packages_distributions
)


BASE_DIR = Path(__file__).resolve().parent.parent

REQUIREMENTS_DIR = BASE_DIR / "requirements"

REQUIREMENTS_DIR.mkdir(
    parents=True,
    exist_ok=True
)


SERVICE_PACKAGES = {

    "api": [

        "pyarrow",

        "fastapi",
        "uvicorn",
        "pydantic",
        "numpy",
        "pandas",
        "scipy",
        "scikit-learn",
        "lightgbm",
        "joblib",
        "sqlalchemy",
        "psycopg[binary]",
        "python-dotenv",
        "alembic"
    ],

    "dashboard": [

        "streamlit",
        "plotly",
        "pandas",
        "numpy",
        "requests",
        "pydantic"
    ],

    "mlflow": [

        "mlflow",
        "numpy",
        "pandas",
        "scipy",
        "scikit-learn",
        "lightgbm",
        "joblib",
        "cloudpickle"
    ]
}


SERVICE_DIRECTORIES = {

    "api": [
        "api",
        "src",
        "database",
        "monitoring"
    ],

    "dashboard": [
        "dashboard",
        "api/schemas.py",
        "src/config.py"
    ],

    "mlflow": [
        "experiments"
    ]
}


def find_imports(paths):

    imports = set()

    for item in paths:

        path = BASE_DIR / item

        files = (
            [path]
            if path.is_file()
            else path.rglob("*.py")
        )

        for file in files:

            tree = ast.parse(
                file.read_text()
            )

            for node in ast.walk(tree):

                if isinstance(node, ast.Import):

                    for alias in node.names:

                        imports.add(
                            alias.name.split(".")[0]
                        )

                elif isinstance(
                    node, ast.ImportFrom
                ):

                    if node.level == 0 and node.module:

                        imports.add(
                            node.module.split(".")[0]
                        )

    return imports


def write_constraints():

    installed = {}

    for distribution in distributions():

        name = distribution.metadata["Name"]

        installed[name.lower()] = (
            f"{name}=={distribution.version}"
        )

    # Exclude packaging tools that are not
    # required runtime constraints.

    for name in ["pip", "setuptools", "wheel"]:

        installed.pop(name, None)

    path = REQUIREMENTS_DIR / "constraints.txt"

    path.write_text(

        "\n".join(

            installed[key]

            for key in sorted(installed)

        ) + "\n"
    )

    print(
        f"PASS: {len(installed)} version constraints"
    )


def write_service_requirements(name, packages):

    lines = [
        "-c constraints.txt"
    ]

    for package in packages:

        distribution_name = package.split("[")[0]

        try:

            installed_version = version(
                distribution_name
            )

        except PackageNotFoundError:

            raise RuntimeError(
                f"Package not installed: {package}"
            )

        lines.append(
            f"{package}=={installed_version}"
        )

    path = (
        REQUIREMENTS_DIR / f"{name}.txt"
    )

    path.write_text(
        "\n".join(lines) + "\n"
    )

    print(f"\nPASS: {path.name}")

    for line in lines:
        print("  ", line)


def audit_imports():

    mappings = packages_distributions()

    local_modules = {

        "api",
        "src",
        "dashboard",
        "database",
        "monitoring",
        "experiments",
        "tests"
    }

    for service, paths in SERVICE_DIRECTORIES.items():

        imports = find_imports(paths)

        external = {

            name: mappings.get(name, [])

            for name in sorted(imports)

            if name not in sys.stdlib_module_names

            and name not in local_modules
        }

        print(f"\n{service.upper()} IMPORT AUDIT")
        print("-" * 50)

        for module, packages in external.items():

            print(
                f"{module:25s} -> "
                f"{', '.join(packages) or 'Review required'}"
            )


def main():

    print("\nDEPENDENCY CONFIGURATION")
    print("=" * 60)

    write_constraints()

    for name, packages in SERVICE_PACKAGES.items():

        write_service_requirements(
            name,
            packages
        )

    audit_imports()

    print("\nALL REQUIREMENT FILES GENERATED")


if __name__ == "__main__":

    main()
