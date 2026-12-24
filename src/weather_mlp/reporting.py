"""Helpers shared by the scripts that create figures and LaTeX tables."""

from collections.abc import Sequence
from pathlib import Path

import matplotlib.pyplot as plt


def save_figure(fig: plt.Figure, path: Path) -> None:
    """Write the figure, creating its directory, and close it."""
    path.parent.mkdir(parents=True, exist_ok=True)
    # No creation date, so that rerunning the script gives identical PDF files.
    metadata = {"CreationDate": None} if path.suffix == ".pdf" else None
    fig.savefig(path, metadata=metadata)
    plt.close(fig)
    print(f"Saved {path}")


def style_axes(ax: plt.Axes, grid_axis: str = "both") -> None:
    ax.grid(axis=grid_axis, color="#e4e4e4", lw=0.6)
    ax.set_axisbelow(True)
    ax.spines[["top", "right"]].set_visible(False)
    ax.tick_params(labelsize=8)


def format_number(value: float, places: int) -> str:
    # Adding zero turns a negative zero into a positive one.
    return f"{round(value, places) + 0.0:.{places}f}"


def latex_table(header: Sequence[str], rows: Sequence[Sequence[str]]) -> str:
    """Return a booktabs table with the first column aligned to the left."""
    lines = [
        rf"\begin{{tabular}}{{l{'r' * (len(header) - 1)}}}",
        r"  \toprule",
        f"  {' & '.join(header)} \\\\",
        r"  \midrule",
        *(f"  {' & '.join(cells)} \\\\" for cells in rows),
        r"  \bottomrule",
        r"\end{tabular}",
    ]
    return "\n".join(lines) + "\n"
