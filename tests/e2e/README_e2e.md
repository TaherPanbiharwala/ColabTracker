# Phase 2 browser-automation e2e

End-to-end test for `tests/e2e/phase2_e2e.ipynb` driven by **Playwright MCP**
(browser UI) + **Telethon** (Telegram user-account client).

Claude Code walks `phase2_runbook.py` step by step: Telegram and sleep steps
run inline via `tools/telethon_verify.py`; browser steps are emitted as JSON
instructions that Claude executes via Playwright MCP tool calls, then
confirms with `driver.py confirm`.

## One-time bootstrap

You only do this once per developer machine. It is **not** automated —
Google auth and Colab trust dialogs cannot be scripted reliably.

### 1. Chrome profile for Playwright MCP

```bash
mkdir -p ~/.colabtracker-e2e/chrome-profile
```

Configure Playwright MCP to launch Chromium headed against that profile.
With the official `@playwright/mcp` server that's:

```
npx @playwright/mcp@latest \
  --browser chromium \
  --user-data-dir ~/.colabtracker-e2e/chrome-profile \
  --headless=false
```

First launch — do this by hand in the Chromium window:
1. Sign into the Google account you use for Colab.
2. Visit `https://colab.research.google.com` once so the session persists.
3. Visit `https://drive.google.com` once and accept any first-run prompts
   (prevents Drive OAuth popping up during `/save` in cell 9).

### 2. Telethon session

Telethon needs a user-account login. Follow the header of
`tools/telegram_tail.py`:

1. Create an app at <https://my.telegram.org> → API development tools.
   You get an `api_id` (int) and `api_hash` (string).
2. Write `.env` at the repo root:
   ```
   TELETHON_API_ID=12345678
   TELETHON_API_HASH=abcd1234...
   TELETHON_PHONE=+1XXXXXXXXXX
   TELEGRAM_CHAT_ID=<same chat the bot writes to>
   ```
3. First run prompts for the SMS/Telegram code:
   ```bash
   python tools/telegram_tail.py --once
   ```
   Writes `tools/.telegram_tail.session`, which `telethon_verify.py` reuses.

Verify it works:
```bash
python tools/telethon_verify.py list --limit 5
```
Should print a JSON line with the last 5 messages from the chat.

### 3. Build the wheel

```bash
python -m build
```
Produces `dist/colab_tracker-<ver>-py3-none-any.whl`. You'll upload this
into Colab on every run.

## Per-run procedure

### A. Operator manual prep (in the Playwright-opened Chromium)

1. Open `tests/e2e/phase2_e2e.ipynb`. You can either drag-drop the local
   file into Colab's upload panel, or push the branch and open via
   `colab.research.google.com/github/...`. The driver doesn't care.
2. If Colab shows the "Warning: this notebook was not authored by Google"
   dialog, click **Run anyway**.
3. Upload the wheel into the notebook's `/content/` directory.
4. Set Colab Secrets (🔑 in the left sidebar):
   - `TELEGRAM_BOT_TOKEN`
   - `TELEGRAM_CHAT_ID`
   Grant the notebook access to both.
5. Edit **cell 1** from `!pip install colab-tracker -q` to
   `!pip install /content/colab_tracker-*.whl -q`. Run it manually. Wait
   for the install to finish (green checkmark).
6. Pre-flight: check Colab → **Manage sessions**; there must be exactly
   one active runtime (the current one). A stale runtime elsewhere will
   cause a polling conflict on cell 1 of the driver run.

You are now at a known-good state: wheel installed, secrets granted,
no stale runtime. Hand off to Claude.

### B. Claude-driven runbook execution

```bash
python tests/e2e/driver.py init
python tests/e2e/driver.py next
```

`next` auto-runs telegram/sleep steps and stops on the first browser
step, printing something like:

```json
{"ok": true, "blocked_on_browser": true, "step_index": 0,
 "instruction": {"kind": "browser.run_cell",
                 "args": {"index": 1, "timeout_s": 30},
                 "label": "run cell 1 (start)"}, "total_steps": 51}
```

Claude translates the instruction into Playwright MCP tool calls using
the selectors pinned in `colab_selectors.py`. When the browser action is
complete:

```bash
python tests/e2e/driver.py confirm
# or, for browser.assert_cell_output_contains:
python tests/e2e/driver.py confirm --cell-output "$(cat scraped_output.txt)"
```

`confirm` records the browser step as passed and auto-runs `next` to
continue. Repeat until `next` prints `{"done": true, ...}`.

If Claude encounters an unrecoverable failure during a browser step
(e.g., runtime disconnect that won't recover):
```bash
python tests/e2e/driver.py fail --reason "runtime disconnected during cell 3b"
```

### C. Report

```bash
python tests/e2e/driver.py report
```

Emits:
- `tests/e2e/artifacts/run_<timestamp>/report.md` — human-readable
  executive summary, feature matrix, bugs with suggested fixes, timing
  profile, known carve-outs.
- `tests/e2e/artifacts/run_<timestamp>/report.json` — machine-readable
  twin for diffing across runs.
- `tests/e2e/artifacts/latest` — symlink to the just-rotated run.

The live `current/` dir is copied into the timestamped dir; rerunning
`init` wipes `current/` so the next run starts clean.

## Step reference

The runbook lives in `tests/e2e/phase2_runbook.py`. Cell indices match
the .ipynb (0-based; the operator runs cell 0 manually during prep, so
the driver starts at cell 1). Each step is tagged with feature IDs from
`phase2_runbook.ALL_FEATURES`; the report's feature matrix is derived by
grouping results per feature.

## Failure modes (quick triage)

| Symptom | Likely cause | Fix |
|---|---|---|
| Step 0 (`wait for 🟢`) times out, nothing in `telegram.cursor.log` | Bot polling conflict — another runtime holds `getUpdates`, or the bot failed to start | Colab → Manage sessions → terminate stale runtimes; or inspect cell 1 stdout for `Conflict: terminated by other getUpdates` |
| `telethon_verify` exits 4 (`auth failed`) | Telethon session expired | `rm tools/.telegram_tail.session && python tools/telegram_tail.py --once` to re-auth |
| `wait_cell_done` hangs on cell 3 | TensorFlow import slow, or CPU runtime | Extend the `timeout_s` for that step in `phase2_runbook.py`; don't increase per-message timeouts |
| `assert_has_buttons` reports missing labels | Formatter drift in `src/colab_tracker/notifications/formatters.py` | Compare observed grid in the error payload to the formatter source; button labels match by substring so small renames survive |
| Cell 9 (`/save`) stalls >90s | First-time Drive OAuth popup | Handle interactively in the Chromium window; subsequent runs should reuse the profile's token |
| Runbook fails at first browser step after a UI change | Colab UI drift | Re-pin selectors in `tests/e2e/colab_selectors.py`, update the "Last verified" date at the top of that file |

## Artifacts hygiene

`tests/e2e/artifacts/` is gitignored. Keep only the `latest` symlink and
maybe the two or three most recent `run_*` dirs; delete the rest
periodically.
