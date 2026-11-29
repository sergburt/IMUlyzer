"""PySide6 desktop workbench public surface."""

from .parameter_panel import ParameterPanel
from .plotting import (
    EndpointBoxPlotWidget,
    PlotSeries,
    ScientificPlotWidget,
    SensorDisplacementBoxPlotWidget,
    plotting_capabilities,
)
from .workbench import WorkbenchWindow, run_workbench

__all__ = [
    "EndpointBoxPlotWidget",
    "ParameterPanel",
    "PlotSeries",
    "ScientificPlotWidget",
    "SensorDisplacementBoxPlotWidget",
    "WorkbenchWindow",
    "plotting_capabilities",
    "run_workbench",
]
