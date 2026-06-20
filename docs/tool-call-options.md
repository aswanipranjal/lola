# Tool Call Options

How the LLM-generated `tool_plan` intent gets turned into real actions on the
host, and how that design compares to Claude's computer use.

## Current state

- `OllamaIntentParser` returns `Intent(name="tool_plan", slots={steps: [{tool, args}, ...]})`,
  validated against an allowlist (`open_app`, `open_brave_browser`, `open_tab`,
  `open_gmail`, `click`, `type_text`).
- `DryRunToolExecutor` understands `tool_plan` and prints the steps.
- `AppleScriptToolExecutor` does **not** understand `tool_plan` at all — it only
  handles single-step intents (`open_app`, `type_text`, `click`, `noop`). A real
  plan hits `unknown intent: tool_plan` and never executes.

So the missing piece is plan-aware execution: iterate steps and dispatch each by
tool name.

## How to actually do things on macOS

Three primitives, picked per action by what's most reliable:

1. **`/usr/bin/open -a "<App>"`** — canonical macOS launcher. Activates the app,
   launches it if not running. Fastest, no AppleScript round-trip.
2. **`/usr/bin/open -a "<App>" <url>`** — same call also opens a URL in that
   specific browser. One shell call covers `open_brave_browser`, `open_tab`,
   and `open_gmail` without needing keystroke injection (`cmd+t`, type URL,
   enter), which is fragile because it depends on the browser window being
   focus-ready.
3. **AppleScript `tell application "X" to activate` / `keystroke "v" using
   command down`** — keep AppleScript for things `open` can't do:
   clipboard-paste typing, future click-by-coordinates, system-level keystrokes.

Per-tool mapping:

| tool | implementation |
| --- | --- |
| `open_app` | `open -a "<resolved app name>"` (reuse `_title_app` alias table) |
| `open_brave_browser` | `open -a "Brave Browser"` |
| `open_tab` | `open [-a <browser>] <url>` with `http(s)://` allowlist |
| `open_gmail` | `open -a "Brave Browser" https://mail.google.com` (macro) |
| `type_text` | AppleScript clipboard + cmd+V (current impl) |
| `click` | unimplemented — needs target resolver (Talon / AX API), return `not_yet_implemented` cleanly |

## Architecture

```
ToolExecutor (Protocol)
├─ DryRunToolExecutor  (existing)
└─ MacToolExecutor     (new — replaces AppleScriptToolExecutor)
    ├─ handles `tool_plan` intent by iterating steps
    ├─ dispatches each step by tool name to a handler
    └─ aggregates per-step ToolResult into one ToolResult for the plan
```

`AppleScriptToolExecutor` is no longer an accurate name once half the calls
are shell `open`. Rename to `MacToolExecutor` (AppleScript becomes one of
several backends it uses internally).

## Design decisions

1. **Macros vs generic tools.** `open_gmail` is a hardcoded macro for
   `open_tab(url=https://mail.google.com, browser=brave)`. Keep it for now —
   smaller surface for the LLM to choose correctly, and the Ollama system
   prompt is already written around it. `open_tab` covers everything else.

2. **Executor-internal plan iteration.** `DryRunToolExecutor` already iterates
   `tool_plan.steps` internally; `MacToolExecutor` should follow that pattern
   rather than having `IntentToolOrchestrator` unroll the plan. Reason: each
   backend owns its own sequencing / cancellation / confirmation policy. The
   LiveKit runtime already cancels the active tool task on new speech, so the
   plan loop should check a cancel signal between steps.

3. **Per-tool arg validation at execution time.** The Ollama validator only
   checks `tool ∈ allowlist`; args are an open dict. Add per-tool arg
   validation in the executor right before dispatch:
   - `open_tab` requires `url`, must be `http://` or `https://`
   - `type_text` requires non-empty `text`
   - `open_app` requires `app`
   A bad-args failure aborts the plan with a clean `ToolResult`.

4. **Failure semantics.** If step 2 of 3 fails, abort remaining steps and
   return one aggregated `ToolResult` listing which steps ran and which
   failed. User can just say the command again — no retry/continue logic.

5. **`needs_confirmation`.** The Ollama schema exposes it; nothing honors it.
   Cheapest first move: if `needs_confirmation=True`, dry-run the steps and
   log the `clarifying_question` instead of executing. Real spoken
   confirmation needs TTS we don't have yet.

6. **Security on `open_tab(url)`.** The LLM could produce `file://`,
   `javascript:`, or `data:` URLs. Allowlist schemes to `http` / `https`
   only and reject otherwise.

## How Claude's computer use compares

For reference, the opposite end of the design axis. Claude's computer use
(docs: `https://platform.claude.com/docs/en/agents-and-tools/tool-use/computer-use-tool`)
is **client-hosted** — Anthropic ships the model and tool definition, you
provide the desktop environment and the harness that executes actions.

**Tool declaration** (Anthropic-defined, schema-less from your side):

```json
{
  "type": "computer_20251124",
  "name": "computer",
  "display_width_px": 1024,
  "display_height_px": 768,
  "display_number": 1,
  "enable_zoom": false
}
```

Behind beta header `computer-use-2025-11-24` (or `computer_20250124` /
`computer-use-2025-01-24` for older models). Composes with the bash and
text_editor tools as siblings — same request can declare all three and the
model picks per step.

**Action primitives are intentionally low-level — no app-specific actions:**

- `screenshot` — capture the display
- `left_click` / `right_click` / `middle_click` / `double_click` / `triple_click` at `[x, y]`
- `left_click_drag` between coords
- `mouse_move` to coords
- `left_mouse_down` / `left_mouse_up` — fine-grained click
- `type` (text string), `key` (combo like `ctrl+s`), `hold_key` (with duration)
- `scroll` with `scroll_direction` + `scroll_amount`
- `wait`, `cursor_position`
- `zoom` (only when `enable_zoom: true` is set on the newer tool version)
- Modifier keys ride on click/scroll via a `text: "shift"` parameter

No `open_brave_browser`, no `open_gmail`. The model navigates the UI by looking
at screenshots.

**Agent loop is standard tool use:**

```
user message → model emits tool_use (e.g. screenshot)
             → harness executes, returns tool_result (often an image block)
             → model emits next tool_use (e.g. left_click [x,y])
             → ... loop until stop_reason == "end_turn"
```

Reference implementation: Docker container with Xvfb (virtual X11) + xdotool
at `anthropic-quickstarts/computer-use-demo`.

## Where Lola sits on this axis

| | Lola (tool_plan today) | Claude computer use |
| --- | --- | --- |
| Primitives | High-level named macros (`open_brave_browser`, `open_gmail`) | Low-level mouse/keyboard/screenshot |
| Decision input | Voice transcript | Screenshots |
| Validation | LLM output validated against allowlist | None — model can click anywhere |
| Execution | Deterministic shell/AppleScript per macro | Coordinate-level OS automation |
| Cost per action | One shell call | Round-trip to LLM with image tokens, every step |
| Generality | Limited to enumerated actions | Anything visible on screen |

Structural pattern is identical: model emits a structured tool call → harness
dispatches by name → returns a result → repeat. The `IntentToolOrchestrator` +
tool-name → handler map is the same shape as Anthropic's reference harness.

## Layered path forward

Don't copy computer use wholesale. Layer:

1. **Named macros for the common cases (what we have).** Cheap, deterministic,
   voice-friendly, no vision tokens, runs in milliseconds. Covers most "open
   X" / "go to Y" intents.
2. **Add a `computer_use`-style fallback tool later** — when the user wants
   something not pre-named ("click the 'unsubscribe' link in this Gmail
   message"). The Ollama plan schema already supports this — `tool_plan`
   steps are `{tool, args}`, so a `computer` tool with `{action, x, y, ...}`
   args would slot in alongside the existing allowlist.

Don't build this yet. Wire the named-macro execution (the `MacToolExecutor`
above) first, live with it, add the coordinate-level fallback only when a
real task requires it.

## Agent loop, later

Current Lola is one-shot: voice → plan → execute steps → done. Claude's
agent loop (model returns tool_use → execute → return tool_result → re-prompt)
is more powerful for multi-step tasks where step N depends on what step N-1
returned ("read the latest email and reply to it"). Worth keeping in mind,
not worth building until there's a concrete task that requires it.
