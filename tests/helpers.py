import importlib.util
import os

REPO_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))


def load_module(relpath: str, name: str):
    """Load a module directly from a file path.

    Used to import individual files (e.g. openmedreason/dataset/format.py,
    train/GRPO/rewards.py, evaluation/eval_pkr.py) without triggering
    ``openmedreason/__init__.py``, which imports torch.
    """
    path = os.path.join(REPO_ROOT, relpath)
    spec = importlib.util.spec_from_file_location(name, path)
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module
