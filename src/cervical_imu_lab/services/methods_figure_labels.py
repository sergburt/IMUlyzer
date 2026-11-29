"""Presentation numbering only; persisted Methods figure IDs stay unchanged."""

METHODS_DISPLAY_FIGURES = {
    "IMU-C3": ("C1", "Parameter sensitivity · Joint effects"),
    "IMU-C4": ("C2", "Trial configuration envelope"),
    "IMU-C8": ("C3", "Completion/failure matrix"),
    "IMU-C9": ("C4", "Trial outcomes across parameter configurations"),
}


def methods_figure_label(figure_id, title=None):
    number, default_title = METHODS_DISPLAY_FIGURES[figure_id]
    return f"{number} · {title or default_title}"
