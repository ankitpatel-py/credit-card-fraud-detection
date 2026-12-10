import hashlib
import json
import math
import re
import subprocess
import sys
import platform

from collections.abc import Mapping
from numbers import Real
from importlib.metadata import version, PackageNotFoundError

import numpy as np

from src.config import BASE_DIR


# ==========================================
# ARTIFACT HASHING
# ==========================================

def file_sha256(path):

    digest = hashlib.sha256()

    with open(path, "rb") as f:

        for chunk in iter(
            lambda: f.read(1024 * 1024),
            b""
        ):

            digest.update(chunk)

    return digest.hexdigest()


# ==========================================
# JSON SERIALIZATION
# ==========================================

def make_json_safe(value):

    if isinstance(value, np.generic):

        return make_json_safe(value.item())

    if isinstance(value, np.ndarray):

        return make_json_safe(value.tolist())

    if isinstance(value, Mapping):

        return {
            str(key): make_json_safe(item)
            for key, item in value.items()
        }

    if isinstance(value, (list, tuple)):

        return [
            make_json_safe(item)
            for item in value
        ]

    if isinstance(value, float):

        return value if math.isfinite(value) else None

    if value is None or isinstance(
        value, (str, int, bool)
    ):

        return value

    return str(value)


# ==========================================
# NUMERICAL METRIC EXTRACTION
# ==========================================

def flatten_metrics(data, prefix=""):

    if not isinstance(data, Mapping):

        raise TypeError(
            "Expected a mapping of evaluation metrics"
        )

    metrics = {}

    for key, value in data.items():

        name = f"{prefix}.{key}" if prefix else str(key)

        name = re.sub(
            r"[^a-zA-Z0-9_.\-/ ]",
            "_",
            name
        )

        if isinstance(value, Mapping):

            nested = flatten_metrics(
                value,
                prefix=name
            )

            if metrics.keys() & nested.keys():

                raise ValueError("Duplicate metric name")

            metrics.update(nested)

        elif isinstance(value, Real) and not isinstance(
            value, (bool, np.bool_)
        ):

            number = float(value)

            if math.isfinite(number):

                if name in metrics:

                    raise ValueError("Duplicate metric name")

                metrics[name] = number

    return metrics


# ==========================================
# GIT METADATA
# ==========================================

def git_command(*args):

    try:

        return subprocess.check_output(

            ["git", *args],

            cwd=BASE_DIR,

            text=True,

            stderr=subprocess.DEVNULL

        ).strip()

    except (
        subprocess.CalledProcessError,
        FileNotFoundError
    ):

        return None


def get_git_metadata():

    status = git_command(
        "status",
        "--porcelain"
    )

    return {

        "commit": git_command("rev-parse", "HEAD"),

        "branch": git_command(
            "branch", "--show-current"
        ),

        "working_tree_dirty": (
            bool(status)
            if status is not None
            else None
        )
    }


# ==========================================
# ENVIRONMENT METADATA
# ==========================================

def get_environment_metadata():

    packages = [

        "mlflow",
        "numpy",
        "pandas",
        "scipy",
        "scikit-learn",
        "lightgbm",
        "joblib",
        "fastapi",
        "streamlit",
        "sqlalchemy"
    ]

    versions = {}

    for package in packages:

        try:

            versions[package] = version(package)

        except PackageNotFoundError:

            versions[package] = None

    return {

        "python_version": platform.python_version(),

        "platform": platform.platform(),

        "architecture": platform.machine(),

        "packages": versions
    }
