import subprocess
import sys
from pathlib import Path

from langchain_google_genai import __all__

EXPECTED_ALL = [
    "ChatGoogleGenerativeAI",
    "ComputerUse",
    "Environment",
    "GoogleGenAIClassifier",
    "GoogleGenerativeAI",
    "GoogleGenerativeAIEmbeddings",
    "HarmBlockThreshold",
    "HarmCategory",
    "MediaResolution",
    "Modality",
    "__version__",
    "create_context_cache",
]


def test_all_imports() -> None:
    assert sorted(EXPECTED_ALL) == sorted(__all__)


def _check_imports(root: Path, *files: str) -> subprocess.CompletedProcess[str]:
    script = Path(__file__).resolve().parents[2] / "scripts" / "check_imports.py"
    return subprocess.run(
        [sys.executable, "-I", script, *files],
        cwd=root,
        capture_output=True,
        text=True,
        check=False,
    )


def test_check_imports_preserves_package_context(tmp_path: Path) -> None:
    package = tmp_path / "example"
    package.mkdir()
    (package / "__init__.py").write_text("assert __name__ == 'example'\n")
    (package / "value.py").write_text("answer = 42\n")
    (package / "nested.py").write_text(
        "from .value import answer\nassert answer == 42\n"
    )

    result = _check_imports(tmp_path, "example/__init__.py", "example/nested.py")

    assert result.returncode == 0, result.stderr
    assert "Traceback" not in result.stderr


def test_check_imports_reports_all_failures(tmp_path: Path) -> None:
    (tmp_path / "first.py").write_text("raise ImportError('first failure')\n")
    (tmp_path / "last.py").write_text("raise RuntimeError('last failure')\n")

    result = _check_imports(tmp_path, "first.py", "last.py")

    assert result.returncode == 1
    assert "ImportError: first failure" in result.stderr
    assert "RuntimeError: last failure" in result.stderr


def test_check_imports_rejects_a_different_module(tmp_path: Path) -> None:
    # The interpreter has already imported traceback before it checks the files.
    (tmp_path / "traceback.py").write_text("answer = 42\n")

    result = _check_imports(tmp_path, "traceback.py")

    assert result.returncode == 1
    assert "Expected to import" in result.stderr
