import os
import sys

# Make ``train/SFT/`` importable (so ``import jsonio`` works in tests, the same
# way it resolves when a script is run as ``python train/SFT/<name>.py``).
_REPO_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
for _p in (
    _REPO_ROOT,
    os.path.join(_REPO_ROOT, "train", "SFT"),  # jsonio
    os.path.join(_REPO_ROOT, "train", "GRPO"),  # rewards
    os.path.join(_REPO_ROOT, "evaluation"),  # judge (imported by eval_pkr)
):
    if _p not in sys.path:
        sys.path.insert(0, _p)
