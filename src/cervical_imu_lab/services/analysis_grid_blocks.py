"""Stable supplementary recording blocks; grouping never changes with selection."""

from dataclasses import dataclass

PARENT_TITLES = {
    "comparison_angle_grid": "Individual external angle trajectories",
    "comparison_chain_grid": "Individual external chain configurations",
}


@dataclass(frozen=True)
class GridBlock:
    parent: str
    code: str
    trial_ids: tuple[str, ...]
    label: str

    @property
    def supplementary_code(self):
        # Keep legacy artwork codes separate from Methods' internal S1–S4 IDs.
        index = int(self.code.rsplit("-", 1)[1])
        return f"S{index + (6 if self.parent == 'comparison_chain_grid' else 0)}"

    @property
    def title(self):
        return f"{PARENT_TITLES[self.parent]} · {self.label}"

    @property
    def tiff_name(self):
        return f"Figure_{self.supplementary_code}.tiff"


GRID_BLOCKS = {
    f"{parent}_block_{index}": GridBlock(
        parent, f"{code}-{index}",
        tuple(f"E{bout}_{movement}" for movement in range(first, last + 1)),
        f"E{bout} M{first}–{last}",
    )
    for parent, code in (("comparison_angle_grid", "A3"), ("comparison_chain_grid", "A5"))
    for index, (bout, first, last) in enumerate(
        ((1, 1, 4), (1, 5, 7), (2, 1, 4), (2, 5, 7), (3, 1, 4), (3, 5, 8)), 1
    )
}


def grid_parent(figure_id):
    return GRID_BLOCKS[figure_id].parent if figure_id in GRID_BLOCKS else figure_id


def block_metadata(figure_id):
    if figure_id not in GRID_BLOCKS:
        return {}
    block = GRID_BLOCKS[figure_id]
    return {"grid_block": {
        "parent_figure_id": block.parent, "code": block.code,
        "trial_ids": list(block.trial_ids), "columns": 2,
        "scale_scope": "Full selected parent cohort, separately per estimator branch",
    }}
