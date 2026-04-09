# CLAUDE.md

This file provides context for Claude Code and other AI assistants working on the ColabTracker project.

## What is ColabTracker?

ColabTracker is an open-source Python package that monitors Google Colab notebooks from inside the runtime. It sends Telegram notifications on completion/errors, tracks ML training metrics (loss, accuracy, epochs), detects anomalies (loss spikes, NaN, stalls), lets users stop training or disconnect GPU from their phone, and uses any LLM provider (including free ones) to auto-diagnose and patch errors.

Target audience: students and indie ML developers who can't afford to waste Colab compute units.

The entire system runs inside the Colab runtime via code injection — no browser extension, no local server, no external infrastructure. Users add 2 lines to their notebook and everything works.

## Quick start for development

```bash
# Clone and install in development mode
git clone https://github.com/YOUR_USERNAME/colab-tracker.git
cd colab-tracker
pip install -e ".[dev,ai,anthropic]"

# Run tests
pytest tests/ -v

# Lint
ruff check src/
ruff format src/

# Type check
mypy src/colab_tracker/
```

## Project structure

```
src/colab_tracker/
├── __init__.py              # Public API: start(), stop(), log(), done(), should_stop()
├── core/
│   ├── monitor.py           # ColabMonitor — IPython cell hooks
│   ├── tracker.py           # TrainingTracker — metric aggregation, ETA
│   ├── anomaly.py           # AnomalyDetector — loss spike/NaN/stall rules
│   ├── classifier.py        # ErrorClassifier — safe/unsafe categorization
│   ├── gpu.py               # GPU stats (nvidia-smi) + runtime.unassign()
│   ├── completion.py        # Run completion detection (atexit + idle timeout)
│   └── state.py             # SharedState — singleton holding all runtime state
├── frameworks/
│   ├── __init__.py          # detect_framework() — auto-detection
│   ├── keras_hook.py        # Keras Callback + model.fit() monkey-patch
│   ├── hf_hook.py           # HuggingFace TrainerCallback + Trainer.train() patch
│   ├── lightning_hook.py    # PyTorch Lightning Callback
│   ├── pytorch_hook.py      # stdout regex parser (background thread)
│   └── manual.py            # colab_tracker.log() API for custom training loops
├── ai/
│   ├── provider.py          # LLMProvider ABC + PROVIDERS registry dict
│   ├── openai_compat.py     # OpenAICompatProvider — universal adapter
│   ├── anthropic_native.py  # AnthropicProvider — native SDK
│   ├── ollama_local.py      # OllamaProvider — local model
│   ├── fallback.py          # AutoProvider — free-first fallback chain
│   └── prompts.py           # SYSTEM_PROMPT + build_user_prompt()
├── notifications/
│   ├── bot.py               # Telegram bot engine (runs in background thread)
│   ├── notify.py            # Simple message sender (no bot, just HTTP POST)
│   ├── formatters.py        # HTML formatting + Telegram message splitting
│   ├── handlers.py          # Command handlers + callback query handlers
│   ├── charts.py            # Matplotlib chart generation (loss/accuracy)
│   └── summary.py           # Session/daily summary generator
├── control/
│   ├── modes.py             # Mode management (notify / suggest / auto)
│   ├── interrupt.py         # Remote stop via _thread.interrupt_main()
│   ├── actions.py           # Apply patch / reject / rollback
│   └── polling.py           # Telegram update polling
└── config/
    ├── settings.py          # ColabTrackerSettings (Pydantic BaseSettings)
    └── secrets.py           # get_secret() — Colab userdata + env var fallback
```

## Architecture principles

### Everything runs inside the Colab runtime

This is the foundational design decision. There is NO external server, NO browser extension, NO local daemon required for the core product. The Colab runtime has full outbound internet access, so calling Telegram Bot API and LLM APIs directly from inside the notebook is trivial.

### Never crash the user's notebook

ALL ColabTracker code must be wrapped in try/except. If ColabTracker itself errors, it should log to stderr with a `[ColabTracker]` prefix and continue silently. A monitoring tool that kills the user's 3-hour training run is worse than no monitoring at all.

```python
# CORRECT
try:
    send_telegram_notification(message)
except Exception as e:
    print(f"[ColabTracker] Notification failed: {e}", file=sys.stderr)

# WRONG — this would kill the user's cell execution
send_telegram_notification(message)  # unhandled exception = notebook crash
```

### Provider-agnostic AI layer

The AI patcher supports 10+ LLM providers through a single abstract interface. Most providers use the OpenAI-compatible API format (same SDK, different base_url). The `openai` Python SDK is the universal adapter.

Key providers and their base URLs:
- Groq: `https://api.groq.com/openai/v1` (free)
- Gemini: `https://generativelanguage.googleapis.com/v1beta/openai/` (free)
- Cerebras: `https://api.cerebras.ai/v1` (free)
- OpenRouter: `https://openrouter.ai/api/v1` (free models available)
- DeepSeek: `https://api.deepseek.com/v1` ($0.14/M tokens)
- OpenAI: `https://api.openai.com/v1` ($0.40/M tokens)
- Ollama: `http://localhost:11434/v1` (free, local)

Anthropic (Claude) uses its own SDK and has a separate adapter in `anthropic_native.py`.

The `AutoProvider` tries free providers first in a fallback chain before giving up.

### Safe vs unsafe error classification

This is the most important product decision. Not all errors should be auto-fixed.

**Safe (auto-fixable):** ModuleNotFoundError, ImportError, NameError, FileNotFoundError, SyntaxError, IndentationError — mechanical mistakes with obvious fixes.

**Unsafe (always needs user approval):** CUDA OOM, shape mismatches, training logic errors, auth/billing errors, file mutations — anything that could change model behavior or touch credentials.

The classifier in `core/classifier.py` uses regex patterns to categorize errors. It runs BEFORE any LLM call to save API costs.

### Three user modes

- `notify` — show errors on Telegram, no AI involvement
- `suggest` — send to AI, show fix, wait for user to tap [Apply] or [Reject]
- `auto` — auto-fix safe errors, still require approval for unsafe errors

### Monkey-patching safety

Framework hooks (Keras, HuggingFace, Lightning) work by monkey-patching `model.fit()` / `Trainer.train()` to inject callbacks. Rules:

1. Always save original: `_original_fit = keras.Model.fit`
2. Restore on `colab_tracker.stop()`: `keras.Model.fit = _original_fit`
3. Only patch if framework is actually loaded (`'keras' in sys.modules`)
4. Never patch twice (use a `_patched` flag)
5. The patched function must call the original with all args/kwargs unchanged

## Key APIs and patterns

### Public API (`__init__.py`)

```python
def start(provider="auto", mode="suggest", auto_disconnect=True, **kwargs):
    """Initialize ColabTracker monitoring. Call at top of notebook."""

def stop():
    """Stop monitoring, restore monkey-patches, cleanup threads."""

def log(epoch=None, loss=None, accuracy=None, val_loss=None, **metrics):
    """Manually report training metrics (for custom PyTorch loops)."""

def done():
    """Signal notebook completion. Sends notification + disconnects GPU."""

def should_stop() -> bool:
    """Check if user requested stop from Telegram. Use in training loops."""
```

### Secrets access (`config/secrets.py`)

```python
def get_secret(key: str) -> Optional[str]:
    """Read from Colab Secrets first, fall back to env vars."""
    try:
        from google.colab import userdata
        return userdata.get(key)
    except Exception:
        return os.environ.get(key)
```

Expected secret names:
- `TELEGRAM_BOT_TOKEN` (required)
- `TELEGRAM_CHAT_ID` (required)
- `GROQ_API_KEY`, `GEMINI_API_KEY`, `CEREBRAS_API_KEY`, etc. (optional, depends on chosen provider)
- `ANTHROPIC_API_KEY` (optional, only if using Claude)

### Telegram messaging (`notifications/notify.py`)

Use HTML parse mode for all messages. Telegram limits messages to 4096 characters — the `formatters.py` module handles splitting.

Only `<`, `>`, and `&` need escaping in HTML mode (much simpler than MarkdownV2).

### LLM provider interface (`ai/provider.py`)

```python
class LLMProvider(ABC):
    @abstractmethod
    def diagnose(self, cell_source: str, traceback: str, context: dict) -> Optional[dict]:
        """Returns {"fixed_code": str, "explanation": str, "confidence": str} or None."""
```

All providers implement this single method. The prompt template in `prompts.py` is model-agnostic — no Claude-specific XML tags, no GPT-specific system message tricks. Plain text that works everywhere.

The response must be valid JSON. If the LLM returns markdown-wrapped JSON (```json ... ```), strip the fences before parsing.

### GPU disconnect (`core/gpu.py`)

```python
from google.colab import runtime
runtime.unassign()  # Immediately releases GPU, stops billing
```

This is the official Google API. Never call it while training is in progress — always check `state.is_training` first.

### Remote stop (`control/interrupt.py`)

```python
import _thread
_thread.interrupt_main()  # Sends KeyboardInterrupt to main thread
```

For framework-specific stops:
- Keras: `model.stop_training = True`
- HuggingFace: `control.should_training_stop = True`
- PyTorch: user checks `colab_tracker.should_stop()` in their loop

## Threading model

```
Main thread     → IPython cell execution (user's code)
Thread 1        → Telegram bot polling (daemon)
Thread 2        → GPU/resource monitor, runs every 30s (daemon)
Thread 3        → PyTorch stdout parser, only when PyTorch detected (daemon)
```

All threads are daemon threads — they die when the main thread exits. The Telegram bot runs its own asyncio event loop in Thread 1:

```python
def _run_bot_in_thread(token, handlers):
    loop = asyncio.new_event_loop()
    asyncio.set_event_loop(loop)
    app = Application.builder().token(token).build()
    for cmd, fn in handlers.items():
        app.add_handler(CommandHandler(cmd, fn))
    app.add_handler(CallbackQueryHandler(handle_callback))
    loop.run_until_complete(app.run_polling())

threading.Thread(target=_run_bot_in_thread, args=(...), daemon=True).start()
```

## Coding conventions

### Python version

Target Python 3.9+ (Colab's minimum). Don't use 3.10+ syntax (match/case, X | Y union types in annotations). Use `Optional[X]` and `Union[X, Y]` from typing.

### Style

- Formatter: `ruff format` (Black-compatible)
- Linter: `ruff check` with default rules
- Type checker: `mypy --strict` for `ai/` and `config/`, `mypy` (non-strict) elsewhere
- Max line length: 100 characters
- Imports: `ruff` handles sorting (isort-compatible)

### Naming

- Classes: `PascalCase` (`ColabMonitor`, `TrainingTracker`, `LLMProvider`)
- Functions/methods: `snake_case` (`send_notification`, `detect_framework`)
- Constants: `UPPER_SNAKE` (`SAFE_ERRORS`, `PROVIDERS`, `SYSTEM_PROMPT`)
- Private methods: single underscore prefix (`_on_cell_start`, `_parse_stdout`)
- Files: `snake_case.py`
- Package import: `import colab_tracker` or `from colab_tracker import start`

### Dataclasses over dicts

Use `@dataclass` for structured data, not raw dicts:

```python
@dataclass
class TrainingMetrics:
    epoch: int
    loss: float
    val_loss: Optional[float] = None
    accuracy: Optional[float] = None
```

### Error handling

```python
# Pattern for all external calls (Telegram, LLM APIs, GPU)
try:
    result = external_api_call()
except Exception as e:
    logger.warning(f"[ColabTracker] {operation} failed: {e}")
    return None  # graceful degradation, never crash
```

### Logging

Use Python's `logging` module with a `[ColabTracker]` prefix. Default level: WARNING. Users can enable debug with `colab_tracker.start(debug=True)`.

```python
import logging
logger = logging.getLogger("colab_tracker")
```

## Dependencies

### Required (base package)
- `python-telegram-bot>=22.0` — Telegram bot with inline keyboards
- `httpx>=0.27.0` — HTTP client (bundled with python-telegram-bot)
- `pydantic>=2.0` — Settings validation
- `matplotlib>=3.5` — Training charts

### Optional
- `openai>=1.50.0` — OpenAI-compatible SDK (covers Groq, Gemini, Cerebras, OpenRouter, DeepSeek, Mistral, OpenAI, Ollama)
- `anthropic>=0.40.0` — Native Anthropic SDK for Claude

### Available in Colab (no install needed)
- `IPython` — cell hooks, execution
- `google.colab` — `runtime.unassign()`, `userdata.get()`
- `torch`, `tensorflow`, `keras`, `transformers` — detected, not imported by us
- `subprocess` — nvidia-smi
- `threading`, `asyncio`, `atexit`, `traceback`, `re`, `json`, `time`, `io`, `sys`

## Testing

### Validation gates (the 4-layer test pyramid)

ColabTracker has four test layers, each catching a different class of bug.
**Layers 1–3 must pass on every commit. Layer 4 is a release gate.**

| Layer | What | Speed | Command | Catches |
|---|---|---|---|---|
| 1 | Unit tests | <5s | `pytest tests/ -v --ignore=tests/integration --ignore=tests/e2e` | logic bugs in single units |
| 2 | Local smoke script | <10s | `python tests/e2e/smoke_local.py` | import breakage, dataclass shape drift, public-API regressions |
| 3 | Mocked-Colab integration | <30s | `pytest tests/integration/ -v` | wiring bugs, hook dispatch, end-to-end Telegram flow with mocks |
| 4 | Live Colab notebooks | manual | open `tests/e2e/phase1_e2e.ipynb`, `phase2_e2e.ipynb`, `stress_e2e.ipynb` in Colab | real IPython, real GPU, real Telegram delivery |

Plus lint: `ruff check src/` (zero errors required).

The smoke script (Layer 2) is intentionally a standalone Python file, not a
pytest target — `pyproject.toml` excludes `tests/e2e` from pytest collection.

### Running tests
```bash
pytest tests/ -v
pytest tests/test_monitor.py -v  # single module
pytest tests/ -k "test_safe_error" -v  # single test
```

### Test environment

Tests mock the Colab environment since they run locally:

```python
# conftest.py provides these fixtures:
@pytest.fixture
def mock_ipython():
    """Mock IPython with event registration."""

@pytest.fixture
def mock_colab_runtime():
    """Mock google.colab.runtime.unassign()."""

@pytest.fixture
def mock_telegram():
    """Mock Telegram Bot API responses."""

@pytest.fixture
def mock_llm_provider():
    """Mock LLM API with predefined fix responses."""
```

### What to test

- `test_monitor.py` — IPython hooks fire correctly, cell tracking works
- `test_tracker.py` — Each framework hook captures metrics correctly
- `test_anomaly.py` — Each anomaly rule triggers at the right threshold
- `test_classifier.py` — Safe/unsafe classification for 20+ error types
- `test_provider.py` — Provider factory, fallback chain, JSON parsing
- `test_bot.py` — Command handlers return correct responses

## Common tasks

### Adding a new LLM provider

1. Add entry to `PROVIDERS` dict in `ai/provider.py` with base_url, model, env_key
2. If it's OpenAI-compatible (most are), no new code needed — `OpenAICompatProvider` handles it
3. If it has a custom SDK, create a new adapter file in `ai/` implementing `LLMProvider`
4. Add to `AutoProvider.CHAIN` in `ai/fallback.py` if it has a free tier
5. Add setup instructions to `docs/providers.md`
6. Add to the provider table in README

### Adding a new ML framework hook

1. Create `frameworks/{name}_hook.py` with a callback/hook class
2. Add detection logic to `detect_framework()` in `frameworks/__init__.py`
3. Implement monkey-patching with save/restore pattern
4. The hook must call `tracker.report()` with a `TrainingMetrics` dataclass
5. Add restore logic to `colab_tracker.stop()`
6. Write tests in `tests/test_tracker.py`

**Lazy hook installation:** Framework hooks install both eagerly (during
`activate()`) AND lazily at each cell boundary via IPython's `pre_run_cell`
event. `monitor._on_cell_start` re-calls `install_hooks()` if no framework
has been detected yet. `install_hooks()` is idempotent (guarded by
`_patches_applied` per-framework), so the cost per cell is one `sys.modules`
scan. The no-framework-detected path is silent — it used to emit a DEBUG
log line per call, which with `debug=True` flooded the notebook with
hundreds of lines during tensorflow init.

**Known limitation:** if the user does `import tensorflow as tf;
model.fit(...)` in the SAME cell that first loads the framework,
auto-detection won't fire for that `fit()` call — `pre_run_cell` runs
BEFORE the imports. Workaround: split imports into a prior cell (best
practice in Colab anyway), or call `colab_tracker.log()` manually inside
the training loop.

**We deliberately do NOT patch `builtins.__import__`.** That approach
was shipped once and immediately reverted: `__import__` fires during
library-internal init sequences and races with half-initialized classes.
Concretely, on Keras 3 (`keras.Model is tf.keras.Model`), capturing
`keras.Model.fit` mid-tf-init froze a half-wired class and produced
`AttributeError: module 'keras.src.backend' has no attribute 'numpy'`
on the user's later `fit()` call. `pre_run_cell` is the safe seam
because prior imports have fully settled by the time it fires.

### Adding a new Telegram command

1. Add handler function in `notifications/handlers.py`
2. Register in `notifications/bot.py` with `app.add_handler(CommandHandler(...))`
3. Add to the `/help` text
4. Add to the commands table in `docs/telegram-commands.md`

### Adding a new anomaly detection rule

1. Add rule to `AnomalyDetector` in `core/anomaly.py`
2. Define severity: INFO (include in next update), WARNING (immediate alert), CRITICAL (alert + optional auto-stop)
3. Add configurable threshold to `AnomalyConfig`
4. Write test case in `tests/test_anomaly.py`

## Important constraints

### Colab-specific

- Colab free tier: max 12h runtime, idle timeout ~90min
- Colab Pro: max 24h, better GPUs
- `runtime.unassign()` is immediate and irreversible — always warn before calling
- Colab Secrets (`userdata.get()`) is the secure way to store API keys — never hardcode them
- Colab has full outbound internet — calling external APIs is fine
- The Colab VM resets between sessions — no persistent local storage (use Google Drive if needed)

### Telegram-specific

- Messages capped at 4096 characters — split longer messages
- Use HTML parse mode (escape `<`, `>`, `&` only)
- Rate limit: 30 messages/second per chat — batch during high-frequency training
- Inline keyboard callback data max 64 bytes — use short IDs
- Bot must be initialized by user via @BotFather before first use

### LLM-specific

- Prompts must be model-agnostic — no XML tags, no model-specific tricks
- Always parse JSON responses defensively — strip markdown fences, handle malformed JSON
- Implement timeout (30s default) on all LLM calls
- Never send more than the failing cell + traceback + minimal context — keep prompts small for free tier limits
- The `response_format={"type": "json_object"}` parameter works on OpenAI and Groq but NOT all providers — always have a regex fallback for JSON extraction

## Files that should NOT be edited

- `pyproject.toml` — only update for version bumps or dependency changes
- `LICENSE` — MIT, do not change
- `.github/workflows/` — CI config, update carefully

## Validation & Testing

### Validation loop (mandatory for every phase)

Every feature or phase is only considered complete after passing all three gates:

1. **Unit tests** — `pytest tests/ -v` must pass. `ruff check src/` must show zero errors.
2. **Local smoke** — Run `python -c "from colab_tracker import start, stop, log, should_stop, done; print('API OK')"` to confirm the public API imports cleanly.
3. **Colab e2e test** — Upload and run the current phase's e2e notebook (`tests/e2e/`) in a real Google Colab environment with live Telegram credentials. Verify all checklist items manually.

Never mark a phase done without completing Gate 3. Unit tests do not cover the Colab runtime environment.

### E2E test notebooks

Each phase has its own e2e notebook in `tests/e2e/`:

- `tests/e2e/phase2_e2e.ipynb` — Phase 2: auto-detection, metric updates, anomaly alerts, `/chart`, `/save`, remote stop

### Phase 2 test files

- `test_tracker.py` — TrainingTracker metric aggregation, rate limiting, best metrics
- `test_anomaly.py` — NaN/Inf/spike/accuracy-drop/plateau detection
- `test_charts.py` — matplotlib PNG generation, figure cleanup
- `test_frameworks.py` — detect_framework(), install/remove hooks
- `test_downloader.py` — find_result_files(), Drive zip and save
- `test_interrupt.py` — TrainingInterruptor stop/reset/framework-stop

### Phase 3 test files

- `test_classifier.py` — safe/unsafe classification for 20+ error types, priority rules
- `test_provider.py` — provider factory, registry, DiagnosisResult fields
- `test_openai_compat.py` — OpenAI-compatible provider with mocked client
- `test_fallback.py` — AutoProvider chain order, rate-limit/auth fallback
- `test_json_parser.py` — 4-strategy JSON extraction, validation
- `test_modes.py` — mode switching, should_use_ai/should_auto_apply logic
- `test_actions.py` — PatchManager create/apply/reject, retry limits, diffs
- `test_prompts.py` — prompt building, context extraction from state

## Settings defaults (worth knowing)

- `idle_timeout` defaults to **1800s (30 min)**, not 60s. Colab's own idle GPU
  disconnect kicks in after ~90 min on the free tier, so anything higher is
  wasted budget; 30 min is long enough that no human-driven interactive flow
  will trip it. Bounds: `ge=10, le=86400`. The phase1 e2e idle test passes
  `idle_timeout=20` explicitly.
- `auto_disconnect` defaults to True for production, but ALL e2e notebooks
  pass `auto_disconnect=False, idle_timeout=1800` explicitly so a careful
  human walkthrough never trips the 5-minute auto-disconnect timer.

## Current status

Phase 3 complete: AI patcher with multi-provider LLM support (10 providers including Groq, Gemini, Cerebras, OpenRouter, Mistral, OpenAI, Claude, Ollama), error classification (safe/unsafe), three patching modes (notify/suggest/auto), patch approval workflow via Telegram with Apply/Reject/Diff buttons, free-first provider fallback chain, and cost tracking. 248 unit tests + 62 integration tests passing.

Phase 4 is next: interactive Telegram control (ConversationHandler for multi-step flows), /config command, /history command, state persistence to Google Drive, resource alerts, error batching.
