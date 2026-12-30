"""Check imports from the package root, reporting every failure."""

import sys
import traceback
from importlib import import_module
from pathlib import Path

if __name__ == "__main__":
    root = Path.cwd()
    sys.path.insert(0, str(root))
    has_failure = False
    for file in sys.argv[1:]:
        try:
            source = Path(file).resolve(strict=True)
            name = source.relative_to(root).with_suffix("")
            if name.name == "__init__":
                name = name.parent
            module = import_module(".".join(name.parts))
            if not module.__file__ or not source.samefile(module.__file__):
                msg = f"Expected to import {source}, got {module.__file__}"
                raise ImportError(msg)
        except Exception:
            has_failure = True
            traceback.print_exc()

    sys.exit(1 if has_failure else 0)
