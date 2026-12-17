"""Approval listener: asks the user to allow a tool call before it runs.

Kept apart from the display listeners because approval is its own concern: the agent
reads the returned bool as the answer to ``PermissionRequest``, and a missing approval
listener is therefore read as a denial.
"""

from __future__ import annotations

from functools import partial
from typing import TYPE_CHECKING

from src.events import PermissionRequest
from src.listeners import ListenerRegistry

if TYPE_CHECKING:
    from src.ui.view import OpheliaView

CONFIRM_TITLE = "Permission required"


def describe(event: PermissionRequest) -> str:
    """Return the dialog body describing what the user is approving."""
    return f"Tool: {event.tool_name}\nArguments: {event.args}"


async def on_permission_request(view: OpheliaView, event: PermissionRequest) -> bool:
    """Ask the user whether the pending tool call may run."""
    return await view.confirm(CONFIRM_TITLE, describe(event))


def register_approval_listener(registry: ListenerRegistry, view: OpheliaView) -> None:
    """Register the approval listener on ``registry``, bound to ``view``."""
    registry.register(PermissionRequest, partial(on_permission_request, view))
