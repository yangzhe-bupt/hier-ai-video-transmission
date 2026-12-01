"""Shared output policy for the REDS experiments."""

from pathlib import Path


HERE = Path(__file__).resolve().parent
PROJECT = HERE.parent
PROJECT_OUTPUTS = PROJECT / "outputs"
OUTPUTS = PROJECT_OUTPUTS / "REDS"


def output_directory(path):
    target = Path(path).resolve()
    if target.is_relative_to(PROJECT_OUTPUTS.resolve()):
        return target
    if target.is_relative_to(HERE):
        return OUTPUTS / target.relative_to(HERE)
    if target.is_relative_to(HERE.parent):
        return OUTPUTS / target.relative_to(HERE.parent)
    raise ValueError(f"实验输出目录须位于 {PROJECT_OUTPUTS}")


def checkpoint_path(path):
    resolved = Path(path).resolve()
    if not resolved.exists() and resolved.is_relative_to(HERE):
        return OUTPUTS / resolved.relative_to(HERE)
    return resolved
