# Error Log

Defects discovered and fixed in this codebase. See the Prevention rules
before modifying the listed files.

### Release workflow never triggered by tags — 2026-06-13

- **Severity:** High
- **Category:** Configuration
- **File(s):** `.github/workflows/ci.yaml`
- **Pattern:** A workflow job conditioned on `refs/tags/*` inside a workflow whose `on.push` filter only lists branches. Tag pushes don't match a `branches:` filter, so the workflow never starts and the job is dead code.
- **Root cause:** The release job's `if:` condition was added without extending the workflow-level trigger to include tags.
- **Fix applied:** Added `tags: ['v*']` to `on.push`.
- **Prevention rule:** Whenever a job has an `if:` referencing `github.ref` tags, verify the workflow-level `on:` block actually fires for tag pushes.

### Shallow config merge crashed on partial settings block — 2026-06-13

- **Severity:** High
- **Category:** Logic
- **File(s):** `ros2_diag_tui/diag_tui.py`
- **Pattern:** Merging a user-supplied nested config with defaults at the top level only, then accessing nested keys with `dict['key']`. Any partial nested section (e.g. `settings:` missing one key) raises `KeyError` at startup.
- **Root cause:** The defaults merge only filled in missing top-level keys; consumers indexed nested keys directly.
- **Fix applied:** Added `merge_config()` which deep-merges the `settings` section, and switched per-entry reads (`expected_hz`, `critical`, `description`) to `.get()` with defaults.
- **Prevention rule:** User-editable config files must never be able to crash startup: deep-merge nested sections against defaults and use `.get()` with a default for every optional key.

### Lifecycle node state frozen forever by a dead service — 2026-06-13

- **Severity:** High
- **Category:** Concurrency
- **File(s):** `ros2_diag_tui/diag_tui.py`
- **Pattern:** Storing an async service future and skipping re-issue while it is pending, with no timeout. If the target node dies after `call_async`, the future never completes and the status silently stops updating — the worst failure mode for a diagnostics tool.
- **Root cause:** The pending-future check only handled the `done()` case.
- **Fix applied:** Futures are stored with an issue timestamp; pending futures older than 2x the check interval are cancelled, the state set to `error`, and the next cycle re-issues.
- **Prevention rule:** Every stored async future must have a timeout/abandon path; never let "still pending" block retries indefinitely.

### Timers in a ReentrantCallbackGroup can race themselves — 2026-06-13

- **Severity:** Medium
- **Category:** Concurrency
- **File(s):** `ros2_diag_tui/diag_tui.py`
- **Pattern:** Putting periodic timers in a `ReentrantCallbackGroup` on a `MultiThreadedExecutor`. If one cycle runs longer than the period (TF lookups with per-frame timeouts can), the executor starts a second concurrent invocation that races the first on shared state.
- **Root cause:** One callback group was reused for both service clients (which need reentrancy) and timers (which must not re-enter).
- **Fix applied:** Timers moved to a dedicated `MutuallyExclusiveCallbackGroup`.
- **Prevention rule:** Timers whose callbacks touch shared state go in a `MutuallyExclusiveCallbackGroup`; reserve `ReentrantCallbackGroup` for callbacks that must overlap (e.g. async service clients).

### Wall clock used for interval and staleness math — 2026-06-13

- **Severity:** Medium
- **Category:** Logic
- **File(s):** `ros2_diag_tui/diag_tui.py`
- **Pattern:** Using `time.time()` for rate windows, staleness checks, and cache TTLs. An NTP step (common on robots shortly after boot) makes rates negative or marks everything stale.
- **Root cause:** Wall-clock time used uniformly for both displayed timestamps and elapsed-time math.
- **Fix applied:** All interval/staleness/TTL math switched to `time.monotonic()`; wall clock retained only for displayed timestamps (event log, snapshot header).
- **Prevention rule:** `time.monotonic()` for durations and timeouts; `time.time()` only for values displayed or persisted as calendar time. Never compare timestamps from the two clocks.

### Blocking calls in the curses draw loop — 2026-06-13

- **Severity:** Medium
- **Category:** Concurrency
- **File(s):** `ros2_diag_tui/diag_tui.py`
- **Pattern:** Calling TF lookups (50 ms timeout per frame) and subprocesses (`ip`, up to 5 s timeout) synchronously inside the UI render loop, freezing the interface.
- **Root cause:** Data fetching added incrementally to draw methods rather than to the node's timer or a worker thread.
- **Fix applied:** Map-overlay robot pose is now cached by the node's TF timer; network interface/neighbor fetches run on a background daemon thread.
- **Prevention rule:** Draw methods may only read cached state; anything that can block (TF, subprocess, DNS, file IO) belongs on a timer callback or background thread.

### Removing tests_require broke colcon test discovery — 2026-06-13

- **Severity:** Medium
- **Category:** Configuration
- **File(s):** `setup.py`
- **Pattern:** Removing `tests_require=['pytest']` from an ament_python package's setup.py because setuptools deprecated it. colcon uses that exact field to decide whether to run tests with pytest; without it, colcon falls back to unittest discovery, collects zero tests, and the package fails with exit code 5.
- **Root cause:** A setuptools deprecation was treated as dead code, but colcon-core still reads the field for test-runner selection.
- **Fix applied:** Restored `tests_require=['pytest']`.
- **Prevention rule:** In ament_python packages, keep `tests_require=['pytest']` in setup.py regardless of setuptools deprecation warnings, and verify with `colcon test` (not bare pytest) after touching packaging metadata.

### Curses TTY detection checked stdout only — 2026-06-13

- **Severity:** Low
- **Category:** Logic
- **File(s):** `ros2_diag_tui/diag_tui.py`
- **Pattern:** Gating curses mode on `os.isatty(stdout)` alone; with stdin redirected, curses starts but keyboard input misbehaves.
- **Root cause:** Only the output side of the terminal was considered.
- **Fix applied:** Curses mode now requires both stdout and stdin to be TTYs.
- **Prevention rule:** Interactive terminal UIs must verify both stdin and stdout are TTYs before initializing.
