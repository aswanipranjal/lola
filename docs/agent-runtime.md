# Agent Runtime Scaffold

Lola now has the scaffold for a bounded agent loop:

```text
ASR transcript
-> AgentRuntime
-> OllamaIntentParser or OpenAIIntentParser with current context + tool registry descriptions
-> structured tool_plan intent
-> ToolExecutor
-> ToolResult recorded back into AgentContext
```

When `--agent-max-steps` is greater than `1`, Lola runs a bounded
observe-act loop:

```text
ASR transcript
-> planner chooses one tool step
-> executor runs it
-> result/observation is recorded into context
-> planner chooses the next single tool step
-> stop when planner returns no action, a failure happens, or max steps is hit
```

The active request stays in planner context as `remaining_goal` on every loop
iteration. This is important for multi-action commands:

```text
open Spotify and play In The End
```

Opening Spotify is only a prerequisite. The planner should continue with
`observe_screen(app="Spotify")`, then use visible UI targets, typing, or
hotkeys to search for and play the requested track. `should_act=false` should
mean the whole active request is complete, not merely that the last tool
returned success.

## Current Pieces

- `lola/tool_registry.py`
  - Defines the safe tool surface using `ToolSpec`.
  - Each tool has a name, description, JSON-style args schema, and risk level.
  - The planner receives tool descriptions from this registry instead of a
    manually duplicated prompt list.

- `lola/intent.py`
  - `OllamaIntentParser` is the default local planner.
  - `OpenAIIntentParser` is available with `--intent-provider openai`.
  - It receives a context snapshot before each final transcript is parsed.
  - It returns a validated `tool_plan` or `unknown`.
  - Rule-based fallback is disabled.

- `lola/agent_runtime.py`
  - Owns short-term `AgentContext`.
  - Stores recent transcripts and tool results.
  - Passes context into the planner before planning.
  - Executes only validated intents through the configured executor.
  - In multi-step mode, executes only the first planned step per iteration so
    the planner must observe before choosing UI clicks.
  - After a successful `click` or `click_ui`, forces a fresh `observe_screen`
    before the planner can choose another action.
  - Records execution results back into context for the next turn.

- `lola/tools.py`
  - Still owns local side effects.
  - Supports dry-run, AppleScript/macOS execution, and Peekaboo execution for
    the current safe tools.

## Active Safe Tools

- `open_app(app)`
- `open_brave_browser()`
- `open_tab(url, browser?)`
- `open_gmail()`
- `open_obsidian_note(text?)`
- `dictate_append(text)`
- `type_text(text)`
- `observe_screen(app?)`
- `click_ui(target?, element_id?, snapshot?, app?)`
- `press_hotkey(keys, app?)`
- `click(target)` legacy alias; prefer `click_ui`.

The LLM does not get arbitrary shell, AppleScript, or coordinate-click access.

## Running Peekaboo

Console mode is the fastest way to test the planner before involving ASR:

```bash
uv run lola --input console \
  --tools peekaboo \
  --agent-max-steps 6 \
  --ollama-model qwen2.5:14b
```

Microphone mode uses the same executor:

```bash
uv run lola --input mic --asr-provider moonshine \
  --moonshine-model small-streaming \
  --stream-segments \
  --tools peekaboo \
  --agent-max-steps 6 \
  --device 0
```

`observe_screen` returns compact structured JSON with a Peekaboo snapshot id,
ranked relevant elements, task hints, and a smaller fallback element list. The
executor ranks visible elements against the active transcript before returning
them to the planner:

```json
{
  "type": "peekaboo_observation",
  "snapshot": "snap-1",
  "app": "WhatsApp",
  "query": "open whatsapp and text hi to pallavi",
  "task_hints": {
    "intent_family": "send_message",
    "message_text": "hi",
    "recipient": "pallavi",
    "active_context": {
      "label": "Pallavi (DM)",
      "reason": "screen title or main container matches requested recipient"
    }
  },
  "relevant_elements": [
    {
      "label": "Sent to Pallavi",
      "id": "elem_22",
      "role": "button",
      "matched_terms": ["pallavi"]
    }
  ],
  "elements": []
}
```

The planner prompt tells the model to prefer `relevant_elements` before the
broader `elements` list, and to use `click_ui(element_id=..., snapshot=...)`
after observation when an exact element id is available. For send-message
commands, `task_hints` are extracted with conservative regex-style parsing from
the active transcript and current observation. They expose the requested
recipient, exact message text, input candidates, and whether the current screen
already appears to be the requested chat. They are hints, not hidden commands:
the model still has to choose the next bounded tool call. For Slack, if the
requested recipient is not visible, the hints include a bounded navigation
suggestion using Slack's quick switcher before typing the message.

Peekaboo action results are also compacted before entering planner context.
For example, a successful click becomes a small `peekaboo_action` summary with
the clicked element, app, element id, and snapshot instead of the full Peekaboo
debug payload.

In multi-step mode Lola still replans after visual actions. If the model returns
a multi-step continuation such as:

```text
click_ui(contact) -> type_text("Hi") -> press_hotkey("enter")
```

the runtime executes only the first step:

```text
click_ui(contact)
```

After that click succeeds, Lola forces:

```text
observe_screen(...)
```

Only then does it call the planner again. The model must use the latest
observation to decide whether the next action should be `type_text`,
`press_hotkey`, another `click_ui`, or no action. This prevents the runtime from
blindly typing after a click that may have opened the wrong panel, profile, or
surface.

For send-message requests, once the planner chooses `type_text(message_text)`,
the runtime forces `press_hotkey(keys="enter")` as the next step when there is
step budget left. This avoids spending the final turn on another observation
after the message text has already been pasted.

Use `--debug-intent` while tuning. Lola prints the raw Ollama plan before
validation/execution, which makes it easier to distinguish planner issues from
Peekaboo execution issues.

The default Ollama timeout is now 30 seconds. This is intentionally slower but
more reliable for local 14B planner models such as `qwen2.5:14b`; an 8 second
timeout made valid local plans look like `unknown command`.

## Peekaboo Recovery

Peekaboo UI state can drift between observation and action. Lola now handles
two common transient cases inside `PeekabooToolExecutor`:

- `SNAPSHOT_STALE`
  - Happens when Brave or another app changes window bounds between
    `observe_screen` and `click_ui`.
  - Lola retries the click by visible target text when the planner supplied
    both `element_id` and `target`.

- `WINDOW_NOT_FOUND`
  - Happens when an app process is running but has no open window/dialog.
  - Lola launches/focuses the app and retries `observe_screen`.

These recoveries keep the bounded tool surface intact. The planner still cannot
run arbitrary shell, arbitrary AppleScript, or unrestricted coordinate clicks.

## Hackathon Next Steps

1. Validate one app workflow end-to-end:
   - Start with Brave or Spotify.
   - Use console input first.
   - Watch whether the model uses the forced post-click observation before
     choosing the next action.

2. Add typed-action readiness checks:
   - Before `type_text`, require evidence that a visible/focused input,
     composer, or search field is ready.
   - If readiness is unclear, ask the planner/verifier for another observation
     or return `unknown command`.

3. Add confirmation behavior:
   - If `needs_confirmation=true`, print the planner's `clarifying_question`
     instead of executing.
   - Later wire spoken yes/no confirmation.

4. Improve tool result detail:
   - Record which step failed.
   - Return the command argv or app/url in debug mode.
   - Keep this local-only for safety.

5. Improve stop detection:
   - Right now the loop stops when the planner returns no action, a failure
     happens, or max steps is hit.
   - Add an explicit `done` signal if local models keep repeating actions.

6. Keep screenshot/click automation bounded:
   - Use it for tasks that cannot be represented as named tools.
   - Do not expose arbitrary shell, arbitrary AppleScript, or unconstrained
     coordinate clicking to the planner.
