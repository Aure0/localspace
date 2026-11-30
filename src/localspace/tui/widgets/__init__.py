"""TUI widgets for LocalSpace."""

from localspace.tui.widgets.category_rail import CategoryRail, CategoryRailItem
from localspace.tui.widgets.hardware_view import HardwareView
from localspace.tui.widgets.header_bar import TopBar
from localspace.tui.widgets.models_view import ModelsView
from localspace.tui.widgets.running_view import RunningView
from localspace.tui.widgets.settings_view import SettingsView
from localspace.tui.widgets.space_detail import SpaceDetailPanel
from localspace.tui.widgets.space_list import SpaceListItem

__all__ = [
    "CategoryRail",
    "CategoryRailItem",
    "HardwareView",
    "ModelsView",
    "RunningView",
    "SettingsView",
    "SpaceDetailPanel",
    "SpaceListItem",
    "TopBar",
]
