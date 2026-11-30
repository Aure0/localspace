"""Core execution engine: installer, model vault, process supervisor, and terminal media."""

from localspace.engine.installer import InstallError, install_space, uninstall_space
from localspace.engine.media import render_image_halfblock, render_wav_waveform
from localspace.engine.models import (
    delete_model,
    download_model,
    get_expected_model_path,
    get_vault_disk_usage_bytes,
    is_model_downloaded,
    select_model_for_space,
)
from localspace.engine.process import (
    ManagedProcess,
    ProcessSupervisor,
    find_free_port,
    resolve_launch_command,
    terminate_process_tree,
)

__all__ = [
    "InstallError",
    "ManagedProcess",
    "ProcessSupervisor",
    "delete_model",
    "download_model",
    "find_free_port",
    "get_expected_model_path",
    "get_vault_disk_usage_bytes",
    "install_space",
    "is_model_downloaded",
    "render_image_halfblock",
    "render_wav_waveform",
    "resolve_launch_command",
    "select_model_for_space",
    "terminate_process_tree",
    "uninstall_space",
]
