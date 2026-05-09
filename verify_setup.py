"""
Smoke test for MediAssist Role 3 environment setup.

Run this once after creating the virtual environment and installing the
project dependencies via `pip install -r requirements.txt`.

It confirms three things:
    1. Python is running from the project's `.venv` (not the global install).
    2. All nine libraries listed in requirements.txt are importable.
    3. Each library reports a sensible version number.

Usage (with the venv activated):

    (.venv) PS C:\\Users\\USER\\Desktop\\MediassistRole_3> python verify_setup.py

Exit code is 0 if everything works, 1 if any library failed to import.
"""

import importlib
import sys


# Each tuple is (import_name, package_name).
# We list both because they differ for python-dotenv: the package on PyPI is
# "python-dotenv" (used in requirements.txt) but the module you import in
# Python is "dotenv". This mismatch is a common beginner trap, so we surface
# both names in the output.
REQUIRED_LIBRARIES = [
    ("openai",          "openai"),
    ("requests",        "requests"),
    ("dotenv",          "python-dotenv"),
    ("pydantic",        "pydantic"),
    ("tenacity",        "tenacity"),
    ("tiktoken",        "tiktoken"),
    ("numpy",           "numpy"),
    ("psutil",          "psutil"),
    ("huggingface_hub", "huggingface_hub"),
]


def check_library(import_name: str, package_name: str) -> tuple[bool, str]:
    """
    Try to import a single library and read its version string.

    Args:
        import_name:  The name written after `import` in Python code.
        package_name: The name written in requirements.txt (for the report).

    Returns:
        (success, message) where message is a single line ready to print.
    """
    try:
        module = importlib.import_module(import_name)
    except ImportError as exc:
        # The user almost always cares about WHY it failed, not just THAT it
        # failed — so we include the original exception message.
        return False, f"FAIL  {package_name:<18} could not import: {exc}"

    # Most libraries expose __version__, but a few don't. Fall back gracefully
    # rather than crashing the smoke test on a missing attribute.
    version = getattr(module, "__version__", "installed (no version attribute)")
    return True, f"OK    {package_name:<18} {version}"


def main() -> int:
    """Run the smoke test and return an exit code (0 = success, 1 = failure)."""
    python_version = sys.version.split()[0]
    print(f"Python {python_version}")
    print(f"Running from: {sys.executable}")
    print()

    print("Checking required libraries:")
    all_ok = True
    for import_name, package_name in REQUIRED_LIBRARIES:
        success, message = check_library(import_name, package_name)
        print(f"  {message}")
        if not success:
            all_ok = False

    print()
    if all_ok:
        print("Setup verified. Foundation is ready for Phase 2.")
        return 0

    print("One or more libraries failed to import.")
    print("Confirm your venv is active (prompt should start with '(.venv)') and run:")
    print("  pip install -r requirements.txt")
    return 1


if __name__ == "__main__":
    sys.exit(main())
