# Tool Call Options

This document describes how Lola turns an LLM-generated plan into local macOS
actions, and how that relates to computer-use style agents.

## Current Shape

```text
transcript
-> planner returns tool_plan JSON
-> validator checks bounded tool registry
-> AgentRuntime executes one step
-> ToolExecutor performs local side effect
-> result returns to planner context
```

The planner does not get arbitrary shell, arbitrary AppleScript, or raw
coordinate-click access.

## Active Tool Surface

The bounded tools are defined in `lola/tool_registry.py`:

| Tool | Purpose |
| --- | --- |
| `open_app(app)` | Open or focus an installed macOS app. |
| `open_brave_browser()` | Open/focus Brave Browser. |
| `open_tab(url, browser?)` | Open an http/https URL, optionally in a named browser. |
| `open_gmail()` | Open Gmail in Brave Browser. |
| `open_obsidian_note(text?)` | Open Obsidian and create a new note. |
| `dictate_append(text)` | Append dictated text to the current text target. |
| `type_text(text)` | Paste text into the current focused UI element. |
| `observe_screen(app?)` | Capture UI state with Peekaboo. |
| `click_ui(target?, element_id?, snapshot?, app?)` | Click a visible UI element through Peekaboo. |
| `press_hotkey(keys, app?)` | Press a keyboard shortcut. |
| `click(target)` | Legacy alias; prefer `click_ui`. |

## Executors

| Executor | CLI flag | Use |
| --- | --- | --- |
| Dry run | `--tools dry-run` | Debug planning without side effects. |
| Peekaboo | `--tools peekaboo` | Active UI automation path. |
| AppleScript | `--tools applescript` | Legacy/simple macOS automation path. |

Peekaboo is the current primary executor because it can observe UI structure
and target elements by id/snapshot, not just fire blind keystrokes.

## Runtime Policies

The LLM decides intent and next tool. The runtime enforces generic policies:

- Execute one visual step at a time.
- Force `observe_screen` after `click_ui`.
- Block `type_text` unless text entry appears ready.
- Ignore stale observations from the wrong app.
- Require native confirmation before sending drafted messages.
- Force Enter after successful search text when the task frame is search-like.

These are guardrails, not deterministic app flows.

## App-Specific Tools vs App-Specific Flows

App-specific tools can be acceptable when they are stable, bounded shortcuts:

- `open_gmail()` opens a known URL in Brave.
- `open_obsidian_note(text?)` creates a note through the local app path.

Avoid app-specific flows such as:

```text
if WhatsApp then click element X, type Y, press Enter
```

Those overfit quickly. The preferred pattern is:

```text
observe
-> LLM chooses one step
-> execute
-> observe
-> LLM chooses next step
```

## Claude Computer-Use Inspiration

Claude's computer-use approach is lower-level:

```text
model asks for screenshot
-> harness returns image
-> model chooses click/key/type/scroll
-> harness executes
-> repeat
```

Its primitives are things like:

- screenshot
- click at coordinates
- type text
- press key
- scroll
- wait

Lola currently sits one level higher:

- It uses accessibility/Peekaboo observations instead of raw screenshots by
  default.
- It targets UI elements by id/snapshot when possible.
- It keeps a smaller, safer tool registry.
- It only uses local side effects exposed by the chosen executor.

The useful idea from computer use is the loop:

```text
observe -> act -> observe -> act
```

That is now the core of `AgentRuntime`.

## Future Screenshot/OCR Fallback

Some apps expose weak accessibility trees. Spotify is an example: Peekaboo may
see generic groups and menu items but not the search box or song result.

The next fallback layer should be explicit and bounded:

- `screenshot`
- `wait`
- `scroll`
- `click_coordinate`
- `double_click_coordinate`

Coordinate tools should require a fresh screenshot/observation and must be
followed by another observation. Do not give the model unrestricted coordinate
control as the default path.

## Privacy

Peekaboo observations can contain names, message previews, email subjects, URLs,
and app labels. OpenAI planning currently receives compressed observation text,
not raw screenshots. Before adding screenshot/OCR fallback or using this on
sensitive screens, add a local redaction layer.
