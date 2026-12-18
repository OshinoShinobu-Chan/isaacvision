"""IsaacVision controller tooling (step 3).

Submodules:
- ``paths``: shared paths/constants
- ``capabilities``: capability manifest loader and argument validation
- ``install``: install controller_mod into a mods directory
- ``transport``: chunked log transport and data-only bridge request files
- ``validation``: observer snapshot summaries and cross-validation rules
- ``engine``: unified Controller interface, command log, retry convention
- ``cli``: install / capabilities / execute / validate-log CLI
"""

from .capabilities import (
    capability_manifest,
    load_capabilities,
    operation_names,
    summarize_capabilities,
    validate_operation_args,
)
from .cli import main
from .engine import Controller, live_capability_check
from .errors import ControllerError
from .install import install_controller
from .paths import (
    BRIDGE_DIR_NAME,
    CAPABILITIES_PATH,
    DEFAULT_LOG_DIR,
    DEFAULT_MODS_DIR,
    MOD_DIR,
    ROOT,
    default_command_log_path,
    instance_mods_dir,
)
from .transport import (
    BridgeTransport,
    ControllerMessageAssembler,
    ReceivedResponse,
    checksum32,
)
from .validation import snapshot_digest, snapshot_ref, summarize_snapshot, validate_operation

__all__ = [
    "CAPABILITIES_PATH",
    "DEFAULT_LOG_DIR",
    "DEFAULT_MODS_DIR",
    "BRIDGE_DIR_NAME",
    "MOD_DIR",
    "ROOT",
    "default_command_log_path",
    "instance_mods_dir",
    "Controller",
    "ControllerError",
    "live_capability_check",
    "load_capabilities",
    "capability_manifest",
    "operation_names",
    "summarize_capabilities",
    "validate_operation_args",
    "install_controller",
    "BridgeTransport",
    "ControllerMessageAssembler",
    "ReceivedResponse",
    "checksum32",
    "snapshot_digest",
    "snapshot_ref",
    "summarize_snapshot",
    "validate_operation",
    "main",
]
