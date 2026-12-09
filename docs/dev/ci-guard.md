# Red master: automatic revert and retry

For: people who change the scheduler or CI. The code is in `scripts/agents/master_guard.py`. The scheduler (`scripts/agents/scheduler.py`) runs it every 2 minutes.

## Kinds of failure

The guard reads the check runs of master's newest commit with a finished push run (`Tekton CI / insurgency-mapgen-push-`). It sorts a failed run into one of these kinds:

- Test failure: a `stage: <name>` check run failed and its report shows a test result: a `FAILED` or `ERROR` line with a test node ID or, for a collection error such as an `ImportError` in a test file, the test file (`ERROR tests/build/test_x.py - ImportError: ...`), or a pytest summary line with failures (`N failed, M passed in ...s`). Only such stages count, and only they are reverted for. A summary line without a named test counts too, with one exception: the stage report shows `stage stopped after its hang guard`. Other stages that failed at the same time do not change this: one import error fails lint, unit and sim stages within seconds, and each is a test failure. The 1,800 s hang guard stops pytest with SIGINT, so pytest still prints the `FAILED` lines of the tests that failed before the guard. The guard can also stop pytest after it printed a summary, so a stopped stage counts only when it names a failing test. The stop also makes pytest print the test that was running as `FAILED`, with a `KeyboardInterrupt`. That test did not fail: the guard drops the last test named in a stopped stage that shows a `KeyboardInterrupt`, and any named test whose line shows one. A stopped stage with no other named test is infrastructure.
- Infrastructure failure: the report of the run or of a failed stage shows `SidecarOOM`, `OOMKilled`, `Evicted`, `PipelineRunTimeout`, `ImagePullBackOff`, `ErrImagePull` or a queue timeout (`INFRA: build queued`). A run that failed before any stage reported is also an infrastructure failure, unless its report shows the run has only started (the text "is running" or "CI has Started", or equal start and end times): Pipelines-as-Code can post a `failure` conclusion for a run that still runs, so the guard counts it as pending and looks again on a later poll. So is a run where every failed stage shows no test result: for example stages killed together at the stage hang guard (`stage stopped after its hang guard of 1800 s`) or by memory pressure, with no pytest summary line.
- Superseded: a push run whose pod started after a newer commit became `master`'s head runs no stage (`superseded-check` in `ci.yaml`, `scripts/ci/run-superseded.sh`). Its stage check runs end as `skipped` (the push check run itself can end as `success`), and the report says `superseded: superseded by <sha12>`. The guard counts a run as superseded when every stage check run says so, whatever the push check run says, and counts it as cancelled, because it proves nothing about its commit. It is never retried, and a later test failure can still be tied to its merge. The stage-time watcher leaves it out.
- Cancelled: the run has the conclusion `cancelled`. A running `master` push run is never cancelled by a newer push (`.tekton/push.yaml` has no `cancel-in-progress`), so a cancelled run is rare: an operator or a timeout cause it. If a stage of the run finished as `failure` before the cancel and its report shows a test result (the same test as above), the run counts as a test failure for that commit. A cancelled run with no such stage does nothing: no retry and no revert. The guard looks past it to the newest finished run, and that run decides.

## Test failure on master

Before it picks a culprit, the guard looks at the commits newer than the failed one. If one of them has a push run that succeeded, or has no failed stage and has passed every stage that failed, the failure is already fixed. The guard then reverts nothing and logs `no action: fixed on a newer commit <sha>`. Pending, cancelled, superseded and red runs do not count.

Before it reverts, the guard also looks for a newer commit whose run is still pending and whose merge changed an input of a failing test (the same files `tied_tests` checks). That run may show the fix, so the guard reverts nothing and logs `no action: waiting for <sha>, which changes the failing test's inputs`. It decides again when that run has finished: a pass ends the wait, a new failure leads to the revert, and a cancelled or superseded run counts as finished.

Only one master push run runs at a time (the anti-affinity in `.tekton/push.yaml`), so a run that starts after several merges covers all of them, and the runs of the commits in between end as superseded. The guard treats each superseded commit as a cancelled one in step 1: the culprit is the oldest commit of the red row, and a superseded commit counts only when its merge changed a file that a failing test depends on. So a failed coalesced run still names the merge it reverts.

1. The guard finds the merge that broke master. This is the oldest commit in the row of red commits that ends at the newest one. A green commit ends the row. A commit whose run was cancelled without a failed stage also counts, but only when its merge changed a file that a failing test depends on (step 2). So the guard can revert a cancelled commit that a later red commit hides. A commit that had any green push run with its stages run also ends the row, even when a later superseded or retried run replaced it. The guard decides once for each failed run, and it records the revert even when arming auto-merge fails.
2. It reverts only when a failing test is tied to that merge. A test is tied when the merge changed a file that the test file depends on. These files are the inputs of the test-result cache (`tests/ci/result_cache.py`, see `docs/dev/ci-fast-lane.md`): the import closure of the test file (the files it imports, directly or not, and its `conftest.py` files), the data files that this closure names, and `uv.lock`. The scheduler computes the closure in a temporary checkout of the merge commit and of its first parent, with its own copy of the closure code. The parent covers a merge that deletes a module the test imports. A pass of the test on the parent's run does not tie the test, because a flaky test passes on some parent. A stage that names no test cannot be checked and counts as tied, as before: the guard does not know which test failed, and the revert run shows if the merge was the cause.
   When no test is tied, the guard does not revert. It logs `<run>: test failure not tied to <sha>, no revert` and marks the commit handled. For each failing test, it files one `bug` issue with the title `flaky test: <node id>`. The issue names the commit, the stage, the run and a link to the log. If an issue with that title is open, the guard adds a comment to it and files no new issue. When cancelled commits were in the row, the log line ends with `(cancelled commits: <sha>, ...)`, so the red master and the commits it could hide in are reported.
3. It pushes the branch `revert/auto-<sha>-master` with `git revert` of that commit. It opens a PR to `master` and arms auto-merge (squash). The PR merges when its CI passes, like every other change. The guard never pushes to `master`.
4. It reopens each issue that the merged PR closed (`Fixes #N`) and sets it to `status:todo`. The comment names the failed stage, the failed tests by node ID and a link to the log. A test is named only when the stage report prints its `FAILED` line.

If the revert cannot be made (for example `git revert` stops with a conflict because a later merge builds on the commit), the guard files one `bug` issue (`ci: automatic revert of a red master commit failed`), or comments on the open one. It names the commit, the merged PR, the failing tests and the run, and marks the commit handled, so the next poll does not try again.

The guard handles one revert at a time. It waits until the revert PR merges and master's run on it ends. If that run was superseded, or never started, the oldest newer master commit whose run passed or failed a test decides: it contains the revert. Newer commits with a pending, superseded or infrastructure-failed run are skipped. The wait for a run after the merge ends after `revert_wait_seconds` (default 6 hours). The guard then logs `gave up waiting for a run on revert PR` and handles the next red run as usual. If that run fails a test too, the guard stops. It files one `needs-human` issue with both runs. To start the guard again, create the file `.pm/GUARD_RESUME`. Within one poll the scheduler removes the stop, deletes the file and writes the log line `guard resumed by .pm/GUARD_RESUME`. If the guard is not stopped, it only deletes the file. Do not edit `state.json`: the running scheduler overwrites it.

## Infrastructure failure

The guard retries an infrastructure failure on master once. It posts the comment `/retest branch:master` on master's head commit and logs `retrying <run>: <reason>`. The comment names no run: Pipelines-as-Code reads a `/retest` comment as a pull-request event, so a run name would match only pull-request runs and start nothing. If the failed commit is no longer the head, the guard does not retry: the newer head's own run covers it. The guard remembers each run it retried, because a retest can replace the commit's push check run and hide the first failure. If the second run on the same commit also fails for infrastructure reasons, the guard files one `bug` issue (`ci: infrastructure failure repeated on one commit`), or comments on the open one. It never reverts for an infrastructure failure. Pipelines-as-Code accepts a `/retest` comment only from repository collaborators and from the logins in the `OWNERS` file on the default branch. A GitHub App bot is not a collaborator, so `OWNERS` lists `ghgate[bot]`, the account that posts every automatic `/retest`.

On a PR, the scheduler uses the same signs. It re-runs the PR once (`infra_rerun_max`). After a second infrastructure failure on the same head, it files or updates the same `bug` issue and sends the PR to its worker.

## The log line

Every step writes one `master_guard` line to the scheduler log with master's newest push run and the decision, also when it does nothing: `<run>: <decision>`. The decisions are `infrastructure, retry once`, `test failure, revert <sha>`, `test failure not tied to <sha>, no revert`, `already handled`, `already handled, reverted <sha>`, `infrastructure twice, file the bug issue`, `no action: newer head`, `no action: fixed on a newer commit <sha>`, `no action: waiting for <sha>, which changes the failing test's inputs`, `no action: success`, `no action: pending`, `no action: cancelled`, `no action: waiting for the revert` and `no action: the guard is stopped`.

The scheduler restarts itself when `scheduler.py` or `master_guard.py` changes. `--once` and the dry run run the guard at once, without waiting for its 2-minute interval.

## State and dry run

The guard keeps its state in `.pm/scheduler/state.json` under `master_guard`: the commits it handled, the runs it retried, the open revert and the stop. A restart of the scheduler does not revert a commit twice.

To see what the guard will do without a change on GitHub, start the scheduler with `--master-guard-dry-run`, or set `master_guard.dry_run` to `true` in `.pm/scheduler.json`. The guard then prints each action and writes nothing. Set `master_guard.enabled` to `false` to turn the guard off.

# Slow stages on master

The scheduler also watches how long each CI stage takes on master (`scripts/agents/stage_watch.py`). CI does not fail a stage for time alone. The watcher only reports. It never blocks, reverts, re-runs or labels a PR.

After each newly finished master push run, it reads the `stage: <name>` checks of the last finished push runs (`sim passed in 286s`). Only passed stages count. For each stage it finds:

- the **recent time**: the median of the last 5 passed times;
- the **baseline**: the median of that stage over the push runs that finished in the 7 days before, not counting those 5 (it needs at least 3 runs).

A stage is slow when its recent time is **over 300 s**, or **20% or more over its baseline**. The watcher then files one open issue titled `ci: master stage time is over the limit or growing` (labels `ci-health`, `health`, `status:todo`, `area:build`, the current `phase:N` label, the current milestone). When that issue is already open, it adds a comment instead. The text names each slow stage, its last 5 times, the baseline, and the slowest tests from the stage's pytest `--durations` output in the newest run, when the check shows it.

The watcher also counts the master push runs that wait to start (their check run is `queued`) on each poll. When **more than 2** wait at once, it files one open issue titled `ci: more than 2 master push runs wait to start` (same labels and milestone), or comments on it when it is open. The text names each waiting run (commit, run name, time created) and the running master run. It reports once: while the count stays above 2 it adds no new comment. When the count is back to 2 or fewer, it reports again at the next pile-up. It only reports.

Every step writes one `stage_watch` line to the scheduler log with the decision (`no action: ...` or `slow stage <names> at <sha>: report`). The state is in `.pm/scheduler/state.json` under `stage_watch`. Set `stage_watch.enabled` to `false` in `.pm/scheduler.json` to turn it off. The dry run only logs.

## Peak memory

Every stage prints `::: peak memory of <stage>: N MiB` at its end. The watcher reads that line from the stage check. It compares the median peak of the last 5 runs with the median peak of the baseline runs (the same 7 days and the same 3-run minimum). A stage whose peak is **20% or more over its baseline** goes into the same issue as a slow stage, with its last 5 peaks.

A master push run whose report shows `SidecarOOM` counts as a failure, even when no test failed. The watcher files or comments once on an open issue titled `ci: master push run killed by SidecarOOM` that names the commit and the run.

# Memory budget of the stages

All stages of a push run start at once in one pod, and the dind sidecar that runs them has a 12 GiB limit. That limit stays. Do not raise any memory limit in `.tekton/`.

Instead, each stage runs through `scripts/ci/memory-gate.sh` (called by `scripts/ci/stage-memory.sh`). The gate holds a table of the expected peak of each stage in MiB. A stage starts only when its expected peak and the expected peaks of the stages that run now stay under 80% of the limit (the cgroup's `memory.max`, or 12 GiB when that is higher or unset). The biggest waiting stage goes first. The others wait, so a run takes longer instead of using more memory. A stage that is not in the table starts at once. The stage log shows the plan: `::: memory plan of <stage>: expected ..., budget ..., running ..., waited ... s`. The measured peak of the stage is the `peak memory` line.

**A change that raises a stage's peak must say why in its PR.** When the measured peak of a stage grows, update its value in the table of `memory-gate.sh` in the same PR. The wait of a stage is part of the time of a run, so a new stage or a bigger peak also makes other stages wait.
