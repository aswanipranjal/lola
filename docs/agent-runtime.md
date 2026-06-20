# Agent Runtime

Lola's runtime turns one transcript into a bounded sequence of planner-selected
tool calls.

```text
ASR transcript
-> AgentRuntime
-> planner with current context + tool registry
-> one structured tool step
-> executor
-> result/observation recorded into context
-> planner chooses next step
```

The goal is not a pile of app-specific recipes. The LLM owns intent and next
action selection. The runtime owns safety, sequencing, context, and readiness
checks.

## Runtime Loop

When `--agent-max-steps` is greater than `1`, Lola runs an observe/act loop:

```text
transcript
-> plan one step
-> execute step
-> record result
-> force observe after visual actions
-> replan from latest context
-> stop on done, error, or max steps
```

This matters for commands like:

```text
send Hi to Pranjal on Slack
```

Opening Slack is only a prerequisite. The planner must continue from the latest
UI state, not assume the first click found the final input field.

## Planner Context

Before every planner call, the runtime provides a compact context snapshot:

- Recent transcripts.
- Recent tool results.
- Active task frame.
- Tool registry descriptions.
- App capability hints where relevant.
- Latest compressed Peekaboo observation when available.

The planner may return a `task_frame`:

```json
{
  "type": "send_message",
  "app": "Slack",
  "recipient": "Pranjal",
  "message": "Hi"
}
```

The runtime carries this frame across steps so the model does not have to
rediscover the user's goal after every observation.

## Tool Registry

The planner can only call tools in `lola/tool_registry.py`:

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
- `click(target)` legacy alias

There is no arbitrary shell, arbitrary AppleScript, or unrestricted coordinate
click tool.

## Guardrails

The runtime applies deterministic guardrails around model-selected actions.
These are not full app flows; they are execution safety rules.

### Click Then Observe

After a successful `click_ui`, Lola forces a fresh `observe_screen` before the
planner can choose another visual or typing action.

This prevents:

```text
click contact -> blindly type -> blindly press enter
```

when the click may have opened a profile panel, menu, or wrong surface.

### Type Readiness

Before executing `type_text`, Lola checks whether typing is currently plausible.
Typing is allowed when one of these is true:

- Latest observation exposes an input, composer, text field, or search field.
- Previous action opened a known text-entry surface, such as `cmd+k`, `cmd+f`,
  or `cmd+l`.
- The user directly asked to type/dictate into the current focus.

If the latest observation is missing or stale, the runtime asks the planner to
observe the relevant app first. If an observation exists but shows no ready text
surface, `type_text` is blocked.

### Search Submit

For search-oriented task frames, after successful `type_text(query)`, Lola can
force `press_hotkey(keys="enter")` if there is step budget. This is a generic
search completion rule, not a Gmail/Finder/Spotify-specific recipe.

### Send Confirmation

For send-message task frames, after `type_text(message)`, Lola asks for native
macOS confirmation before pressing Enter.

Disable this only for explicit demos:

```bash
--no-confirm-send
```

### Stale Observation Handling

If the active task targets one app but the latest observation came from another
app, the runtime ignores that stale observation and first asks for
`observe_screen(app=<task app>)`.

Browser-hosted apps are treated specially: a Gmail task can validly observe
Brave/Chrome/Safari.

## App Affordances

Some apps have generic text-entry shortcuts that the planner can use when the
accessibility tree does not expose a search field:

- Finder: `cmd+f`
- Spotify: `cmd+k`

These are capability hints. The runtime does not force full deterministic
flows like "open Finder -> cmd+f -> type -> enter". The LLM still decides which
tool to call next.

## Peekaboo Observations

`observe_screen` returns compact JSON:

```json
{
  "type": "peekaboo_observation",
  "snapshot": "snap-1",
  "app": "Slack",
  "query": "send Hi to Pranjal on Slack",
  "input_candidates": [],
  "relevant_elements": [
    {
      "label": "Pranjal (DM) - Proximity - Slack",
      "id": "elem_1",
      "role": "group"
    }
  ],
  "elements": []
}
```

The planner is told to prefer `relevant_elements` and to use
`click_ui(element_id=..., snapshot=...)` when an exact id is available.

Peekaboo action results are compacted before entering context. A successful
click is stored as a small action summary instead of a full debug payload.

## Current CLI

Console:

```bash
uv run lola --input console \
  --intent-provider openai \
  --openai-model gpt-4.1-mini \
  --tools peekaboo \
  --agent-max-steps 8 \
  --debug-intent
```

Microphone:

```bash
uv run lola --input mic \
  --asr-provider parakeet \
  --intent-provider openai \
  --openai-model gpt-4.1-mini \
  --tools peekaboo \
  --agent-max-steps 8 \
  --vad-mode silero \
  --debug-audio \
  --debug-intent \
  --device 0
```

## Failure Pattern

The main generic failure pattern is:

```text
model chooses plausible UI element
-> click succeeds
-> app state changes to something unexpected
-> model needs the new observation before continuing
```

The current loop addresses this by forcing observation after visual actions and
blocking unsafe typing.

The next improvement is a narrow verifier:

```json
{
  "progress": true,
  "ready_for": "type_text",
  "reason": "the message composer is focused"
}
```

or:

```json
{
  "progress": false,
  "reason": "the contact profile opened instead of the chat composer"
}
```

That verifier should be LLM-led and generic, not a WhatsApp/Slack-specific
branch.

## Privacy

OpenAI planning currently sends transcript and compressed UI context. It does
not send raw screenshots by default. Add a `PrivacyFilter` before using remote
planning on sensitive screens.
