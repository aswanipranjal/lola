"""Bounded tool metadata for Lola's planner."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any


@dataclass(frozen=True)
class ToolSpec:
    name: str
    description: str
    args_schema: dict[str, Any]
    risk_level: str = "low"


class ToolRegistry:
    def __init__(self, tools: tuple[ToolSpec, ...]) -> None:
        self._tools = tools
        self._by_name = {tool.name: tool for tool in tools}

    @property
    def names(self) -> tuple[str, ...]:
        return tuple(tool.name for tool in self._tools)

    def get(self, name: str) -> ToolSpec | None:
        return self._by_name.get(name)

    def planner_tools(self, allowed: tuple[str, ...] | None = None) -> list[dict[str, Any]]:
        allowed_names = set(allowed or self.names)
        return [
            {
                "name": tool.name,
                "description": tool.description,
                "args_schema": tool.args_schema,
                "risk_level": tool.risk_level,
            }
            for tool in self._tools
            if tool.name in allowed_names
        ]

    def prompt_block(self, allowed: tuple[str, ...] | None = None) -> str:
        lines: list[str] = []
        for tool in self.planner_tools(allowed):
            lines.append(
                f"- {tool['name']}: {tool['description']} "
                f"Args schema: {tool['args_schema']}. Risk: {tool['risk_level']}."
            )
        return "\n".join(lines)


DEFAULT_TOOL_REGISTRY = ToolRegistry(
    (
        ToolSpec(
            name="open_app",
            description=(
                "Open or focus an installed macOS application. Use for generic app "
                "requests such as opening Safari, Slack, Terminal, Obsidian, or Chrome."
            ),
            args_schema={
                "type": "object",
                "properties": {"app": {"type": "string"}},
                "required": ["app"],
                "additionalProperties": False,
            },
        ),
        ToolSpec(
            name="open_brave_browser",
            description=(
                "Open or focus Brave Browser only. Use this when the user asks for "
                "Brave or Brave Browser and does not ask for a website."
            ),
            args_schema={"type": "object", "properties": {}, "additionalProperties": False},
        ),
        ToolSpec(
            name="open_tab",
            description=(
                "Open a specific http or https URL, optionally in a named browser. "
                "Use when the user asks to open a website or a concrete URL."
            ),
            args_schema={
                "type": "object",
                "properties": {
                    "url": {"type": "string"},
                    "browser": {"type": "string"},
                },
                "required": ["url"],
                "additionalProperties": False,
            },
        ),
        ToolSpec(
            name="open_gmail",
            description=(
                "Open Gmail in Brave Browser. Use only when the user explicitly asks "
                "for Gmail, email, or mail."
            ),
            args_schema={"type": "object", "properties": {}, "additionalProperties": False},
        ),
        ToolSpec(
            name="open_obsidian_note",
            description=(
                "Open Obsidian and create a new note. Optional text becomes the first "
                "content in the note."
            ),
            args_schema={
                "type": "object",
                "properties": {"text": {"type": "string"}},
                "additionalProperties": False,
            },
        ),
        ToolSpec(
            name="dictate_append",
            description=(
                "Append dictated text to the currently focused Obsidian note or text "
                "field. Use only when the user is clearly dictating text to add."
            ),
            args_schema={
                "type": "object",
                "properties": {"text": {"type": "string"}},
                "required": ["text"],
                "additionalProperties": False,
            },
        ),
        ToolSpec(
            name="type_text",
            description=(
                "Paste text into the currently focused UI element. Use only when the "
                "user asks to type, write, paste, or enter exact text."
            ),
            args_schema={
                "type": "object",
                "properties": {"text": {"type": "string"}},
                "required": ["text"],
                "additionalProperties": False,
            },
            risk_level="medium",
        ),
        ToolSpec(
            name="observe_screen",
            description=(
                "Capture the current UI state with Peekaboo and return visible labels, "
                "roles, a snapshot id, and ranked relevant_elements for the active "
                "request. Use before clicking when the visible target is not already known."
            ),
            args_schema={
                "type": "object",
                "properties": {
                    "app": {"type": "string"},
                },
                "additionalProperties": False,
            },
        ),
        ToolSpec(
            name="click_ui",
            description=(
                "Click a visible UI target using Peekaboo. Prefer element_id plus "
                "snapshot when available from observe_screen; otherwise use a clear "
                "visible target label."
            ),
            args_schema={
                "type": "object",
                "properties": {
                    "target": {"type": "string"},
                    "element_id": {"type": "string"},
                    "snapshot": {"type": "string"},
                    "app": {"type": "string"},
                },
                "additionalProperties": False,
            },
            risk_level="medium",
        ),
        ToolSpec(
            name="press_hotkey",
            description=(
                "Press a keyboard shortcut through Peekaboo, such as cmd,t or cmd,l. "
                "Use only when the shortcut is explicitly useful for the requested UI action."
            ),
            args_schema={
                "type": "object",
                "properties": {
                    "keys": {"type": "string"},
                    "app": {"type": "string"},
                },
                "required": ["keys"],
                "additionalProperties": False,
            },
            risk_level="medium",
        ),
        ToolSpec(
            name="click",
            description=(
                "Legacy alias for click_ui. Prefer click_ui for new plans."
            ),
            args_schema={
                "type": "object",
                "properties": {"target": {"type": "string"}},
                "required": ["target"],
                "additionalProperties": False,
            },
            risk_level="medium",
        ),
    )
)
