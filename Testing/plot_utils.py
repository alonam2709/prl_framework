"""Plotting and file-saving utilities for benchmark experiments."""

from pathlib import Path
import matplotlib.pyplot as plt


def get_unique_filepath(filename: str, folder: str = "Graphs") -> Path:
    """Return a unique Path in ``folder`` so existing graphs are never overwritten.

    If ``Graphs/Graph_A.png`` already exists, it returns ``Graphs/Graph_A_1.png``,
    then ``Graphs/Graph_A_2.png``, and so on.
    """
    directory = Path(folder)
    directory.mkdir(parents=True, exist_ok=True)

    path = directory / filename
    if not path.exists():
        return path

    stem = path.stem
    suffix = path.suffix
    counter = 1
    while path.exists():
        path = directory / f"{stem}_{counter}{suffix}"
        counter += 1
    return path


def save_figure(fig, filename: str, folder: str = "Graphs", **kwargs) -> Path:
    """Save a figure to ``folder`` with a non-colliding filename and high resolution.

    Args:
        fig: Matplotlib Figure or module (e.g. ``plt`` or ``fig``).
        filename: Target filename (e.g. ``"Graph_A.png"``).
        folder: Destination folder (defaults to ``"Graphs"``).
        **kwargs: Extra arguments passed to ``savefig`` (defaults to dpi=300, bbox_inches='tight').

    Returns:
        Path: The unique filepath where the figure was saved.
    """
    path = get_unique_filepath(filename, folder=folder)
    kwargs.setdefault("dpi", 300)
    kwargs.setdefault("bbox_inches", "tight")
    fig.savefig(path, **kwargs)
    print(f"Saved: {path}")
    return path
