# Red master: automatic revert and retry

For: people who change the scheduler or CI. The code is in `scripts/agents/master_guard.py`. The scheduler (`scripts/agents/scheduler.py`) runs it every 2 minutes.

## Kinds of failure

The guard reads the check runs of master's newest commit with a finished push run (`Tekton CI / insurgency-mapgen-push-`). It looks for that commit in the 10 newest commits (`commits`). A master run can take so long that more than 10 commits land before it ends. If all runs in the 10 newest commits are pending or cancelled, the guard reads further back. It stops at the first run that is neither. It reads at most the 100 newest commits (`history_commits`). It sorts a failed run into one of these kinds:

- Test failure: a `stage: <name>` check run failed and its report shows a test result: a `FAILED` or `ERROR` line with a test node ID or, for a collection error such as an `ImportError` in a test file, the test file (`ERROR tests/build/test_x.py - ImportError: ...`), or a pytest summary line with failures (`N failed, M passed in ...s`). Only such stages count, and only they are reverted for. A summary line without a named test counts too, with one exception: a time limit stopped the stage or the run (see "Slow run"). Other stages that failed at the same time do not change this: one import error fails lint, unit and sim stages within seconds, and each is a test failure. A stage that a time limit stopped never counts, even when it names a failing test: the stop can print the test it interrupted as `FAILED`, and a real failure in that stage shows again on a later run. Failing tests in other stages of the same run still count.
- Slow run (a stage that its hang guard stopped ends its log with `NOT RUN <file>: 3 of 12 tests` for each file that it did not finish, `scripts/ci/stage-not-run.sh`, so that nobody reads it as a stage with few failures. A killed stage does too, and the guard counts none of these lines as a failed test): no stage counts as a test failure (a stopped stage never does), and a failed stage shows `stopped after its hang guard` or `stopped after its limit` (the 1,800 s stage hang guard, a stage limit, or the run's own time limit, which also leaves later stages unstarted), or a report of the run shows that line. The guard reverts, bisects and retries nothing: a retry would stop at the same limit. It comments once for each run on the open `ci-health` issue (the lowest number when several are open), naming the run, the commit and each stopped or unstarted stage with its log link and the tests the stage names as failed. It files a `ci-health` issue only when none is open. The run's time limit writes a `stopped after its limit` line into the report of every stage it cuts (also `(not started)` and `(the container did not stop)`), so a stage counts as stopped only when its own report has that line or its own hang-guard line. Only such a stage loses its test result; a stage that finished on its own keeps its test result even when another stage was stopped. A failed stage that was not stopped and shows no test result (lint, for example) makes the run an infrastructure failure, retried once. When a failed stage's check run has only its title (`sim-5 failed in 1248s`, no text), the reason is `stage report missing (no test result in the stage check run)`; the CI report task did not post the stage output. The retry and the bug issue are the same, and the bug issue says the reports were missing. A stage that prints `ci-stages: docker run ended with status 130` to `199`, or any line with `killed or crashed` (for example OOM `137`) makes the run an infrastructure failure instead (retried once). A slow run hides results like an infrastructure failure: an older slow commit can still be the culprit when its merge changed an input of a failing test. Stage limits and splits are the stage watcher's concern, not the guard's.
- Infrastructure failure: the report of the run or of a failed stage shows `SidecarOOM`, `OOMKilled`, `Evicted`, `PipelineRunTimeout`, `ImagePullBackOff`, `ErrImagePull` or a queue timeout (`INFRA: build queued`). A run whose report has the title `pipelinerun start failure` (Pipelines-as-Code could not create the PipelineRun) is an infrastructure failure even though its start and end times are equal. A run that failed before any stage reported is also an infrastructure failure, unless its report shows the run has only started (the text "is running" or "CI has Started", or equal start and end times): Pipelines-as-Code can post a `failure` conclusion for a run that still runs, so the guard counts it as pending and looks again on a later poll. So is a run where every failed stage shows no test result and no time stop: for example stages killed by memory pressure, with no pytest summary line. A deleted `ci` pod is one more sign, described under "A deleted pod" below.
- Superseded: a quick push run whose pod started after a newer commit became `master`'s head runs no stage (`scripts/ci/prepare.sh`, `scripts/ci/run-superseded.sh`). A daily run plays its part whatever is newer. Its stage check runs end as `skipped` (the push check run itself can end as `success`), and the report says `superseded: superseded by <sha12>`. The guard counts a run as superseded when every stage check run says so, whatever the push check run says, and counts it as cancelled, because it proves nothing about its commit. It is never retried, and a later test failure can still be tied to its merge. The stage-time watcher leaves it out.
- Cancelled: the run has the conclusion `cancelled`. A newer push never cancels a running `master` push run (`.tekton/push.yaml` has no `cancel-in-progress`). The infra-mk3 CronJob described under "Cancelling superseded runs" cancels only superseded Pending runs, so a cancelled run is rare: the CronJob, an operator or a timeout cause it. If a stage of the run finished as `failure` before the cancel and its report shows a test result (the same test as above), the run counts as a test failure for that commit. A cancelled run with no such stage does nothing: no retry and no revert. The guard looks past it to the newest finished run, and that run decides.

### A deleted pod

The cluster can stop the pod of a run at any time, for example to make room for a pod with a higher priority. No test failed then, so the run is an infrastructure failure. GitHub does not show the exit code or the log of the pod. The guard and the scheduler use these signs:

- A stage check run has the title `<stage> did not finish: the ci pod was deleted (the run was cancelled or ran out of time)`. Its own conclusion is `cancelled` in each case. The conclusion of the run tells the two causes apart. A run that somebody cancelled, or that a newer push replaced, ends as `cancelled` and is never run again. A run that lost its pod ends as `failure`.
- The run failed and has no stage check run at all. The pod stopped before the first stage reported. A change that breaks the start of a run (for example the CI image) looks the same, so it also gets the one re-run.
- In the `engine-check` run, the task `run-gate` or `clone` failed. No result of the check can make these tasks fail ([`engine-check.md`](engine-check.md), "The CI stage").

If a stage of the same run failed on its own, that failure counts: a failed test on master is a test failure, and a pull request goes to its worker.

The guard and the scheduler act only on the newest commit. On master, a run whose commit is no longer the head is not run again. On a pull request, the scheduler reads only the checks of the head commit.

## Test failure on master

The guard does not judge the simulator stages. Most push runs skip them (see `ci-fast-lane.md`), so a failure there can come from any merge of the hours before. The scheduler files one `bug` issue for it, `master: simulator tests failed in a push run`, with the failed tests (`scripts/agents/master_push_runs.py`).

Before it picks a culprit, the guard looks at the commits newer than the failed one. If one of them has a push run that succeeded, or has no failed stage and has passed every stage that failed, the failure is already fixed. The guard then reverts nothing and logs `no action: fixed on a newer commit <sha>`. Pending, cancelled, superseded and red runs do not count.

Before it reverts, the guard also looks for a newer commit whose run is still pending and whose merge changed an input of a failing test (the same files `tied_tests` checks). That run may show the fix, so the guard reverts nothing and logs `no action: waiting for <sha>, which changes the failing test's inputs`. It decides again when that run has finished: a pass ends the wait, a new failure leads to the revert, and a cancelled or superseded run counts as finished.

Only one master push run runs at a time (the anti-affinity in `.tekton/push.yaml`), so a run that starts after several merges covers all of them, and the runs of the commits in between end as superseded. The guard treats each superseded commit as a cancelled one in step 1: the culprit is the oldest commit of the red row, and a superseded commit counts only when its merge changed a file that a failing test depends on. The failing run's own commit comes first: when its merge changed a file that a failing test depends on, no superseded commit is the culprit. Only when it did not, a superseded commit can be. So a failed coalesced run still names the merge it reverts.

A master run can be selective. A stage then runs only the tests that reach the files changed since its last passing run. It prints `::: fast-lane: selective since <sha>` at its end. A report with no such line is a full run. A green selective run proves only the tests it selected, so for the guard it is not a green commit: it does not end the row of red commits at its own merge (that merge stays a candidate, when it changed an input of a failing test), but it does end the row below it when every failing stage passed in it. It covers every merge since its base, so a merge below it that a failing test depends on was run and passed there, and the guard never blames it. Only the run's own merge and the merges above it can be the culprit. A selective run does not show a failure fixed, and when the newest run is a green selective one, the guard keeps looking down for a red run. A selective commit counts as a culprit only when its merge changed a file a failing test depends on, like a cancelled commit (step 2). The same holds for a green run that left a failing stage out (stage selection can skip a stage with no check run and no selective line): a commit ends the row only when every failing stage finished green in one of its runs. Otherwise the guard treats it like a selective commit, so a later merge is not reverted for a failure that an earlier, untested merge caused.

1. The guard finds the merge that broke master. This is the oldest commit in the row of red commits that ends at the newest one. A green commit ends the row. A commit whose run was cancelled without a failed stage, or died of infrastructure before any test ran, also counts, but only when its merge changed a file that a failing test depends on (step 2). So the guard can revert a cancelled commit that a later red commit hides. A commit that had any green push run with its stages run also ends the row, even when a later superseded or retried run replaced it. The guard decides once for each failed run, and it records the revert even when arming auto-merge fails.
2. It reverts only when a failing test is tied to that merge. A test is tied when the merge changed a file that the test file depends on. These files are the inputs of the test-result cache (`tests/ci/result_cache.py`, see `docs/dev/ci-fast-lane.md`): the import closure of the test file (the files it imports, directly or not, and its `conftest.py` files), the data files that this closure names, and `uv.lock`. The scheduler computes the closure in a temporary checkout of the merge commit and of its first parent, with its own copy of the closure code. The parent covers a merge that deletes a module the test imports. A pass of the test on the parent's run does not tie the test, because a flaky test passes on some parent. A stage that names no test cannot be checked and counts as tied, as before: the guard does not know which test failed, and the revert run shows if the merge was the cause.
   When no test is tied, the guard does not revert. It logs `<run>: test failure not tied to <sha>, no revert` and marks the commit handled. For each failing test, it files one `bug` issue with the title `flaky test: <node id>`. The issue names the commit, the stage, the run and a link to the log. If an issue with that title is open, the guard adds a comment to it and files no new issue. When cancelled commits were in the row, the log line ends with `(cancelled commits: <sha>, ...)`, so the red master and the commits it could hide in are reported. Commits whose run failed for infrastructure reasons are listed the same way: `(infrastructure-failed commits: <sha>, ...)`.
3. It pushes the branch `revert/auto-<sha>-master` with `git revert` of that commit. It opens a PR to `master` and arms auto-merge (squash). The PR merges when its CI passes, like every other change. The guard never pushes to `master`.
4. It reopens each issue that the merged PR closed (`Fixes #N`) and sets it to `status:todo`. The comment names the failed stage, the failed tests by node ID and a link to the log. A test is named only when the stage report prints its `FAILED` line.

If the revert cannot be made (for example `git revert` stops with a conflict because a later merge builds on the commit), the guard files one `bug` issue (`ci: automatic revert of a red master commit failed`), or comments on the open one. It names the commit, the merged PR, the failing tests and the run, and marks the commit handled, so the next poll does not try again.

The guard handles one revert at a time. It waits until the revert PR merges and master's run on it ends. If that run was superseded, or never started, the oldest newer master commit whose run passed or failed a test decides: it contains the revert. Newer commits with a pending, superseded or infrastructure-failed run are skipped. The wait for a run after the merge ends after `revert_wait_seconds` (default 6 hours). The guard then logs `gave up waiting for a run on revert PR` and handles the next red run as usual. If that run fails a test too, the guard stops. It files one `needs-human` issue with both runs. To start the guard again, create the file `.pm/GUARD_RESUME`. Within one poll the scheduler removes the stop, deletes the file and writes the log line `guard resumed by .pm/GUARD_RESUME`. If the guard is not stopped, it only deletes the file. Do not edit `state.json`: the running scheduler overwrites it.

## Infrastructure failure

The guard retries an infrastructure failure on master once. It posts the comment `/retest branch:master` on master's head commit and logs `retrying <run>: <reason>`. The comment names no run: Pipelines-as-Code reads a `/retest` comment as a pull-request event, so a run name would match only pull-request runs and start nothing. If the failed commit is no longer the head, the guard does not retry: the newer head's own run covers it. The guard remembers each run it retried, because a retest can replace the commit's push check run and hide the first failure. If the second run on the same commit also fails for infrastructure reasons, the guard files one `bug` issue (`ci: infrastructure failure repeated on one commit`), or comments on the open one. It never reverts for an infrastructure failure. Pipelines-as-Code accepts a `/retest` comment only from repository collaborators and from the logins in the `OWNERS` file on the default branch. A GitHub App bot is not a collaborator, so `OWNERS` lists `ghgate[bot]`, the account that posts every automatic `/retest`.

On a PR, the scheduler uses the same signs, in the title, the summary and the text of each failed check run. It re-runs the PR once (`infra_rerun_max`). After a second infrastructure failure on the same head, it files or updates the same `bug` issue and sends the PR to its worker.

## The log line

Every step writes one `master_guard` line to the scheduler log with master's newest push run and the decision, also when it does nothing: `<run>: <decision>`. The decisions are `infrastructure, retry once`, `test failure, revert <sha>`, `test failure not tied to <sha>, no revert`, `already handled`, `already handled, reverted <sha>`, `infrastructure twice, file the bug issue`, `no action: newer head`, `no action: fixed on a newer commit <sha>`, `no action: waiting for <sha>, which changes the failing test's inputs`, `no action: success`, `no action: pending`, `no action: cancelled`, `no action: waiting for the revert` and `no action: the guard is stopped`.

The scheduler restarts itself when `scheduler.py` or `master_guard.py` changes. `--once` and the dry run run the guard at once, without waiting for its 2-minute interval.

## State and dry run

The guard keeps its state in `.pm/scheduler/state.json` under `master_guard`: the commits it handled, the runs it retried, the open revert and the stop. A restart of the scheduler does not revert a commit twice.

To see what the guard will do without a change on GitHub, start the scheduler with `--master-guard-dry-run`, or set `master_guard.dry_run` to `true` in `.pm/scheduler.json`. The guard then prints each action and writes nothing. Set `master_guard.enabled` to `false` to turn the guard off.

# Engine checks that fail late

The engine check stage of a pull request waits 7 minutes for its build. If the build still runs then, the stage passes, and it records the build on the build service ([engine-check.md](engine-check.md#a-check-that-ends-after-the-wait)). The scheduler reads these records every 5 minutes (`scripts/agents/late_checks.py`) and judges each build that is finished.

- If the check passed, the scheduler reports nothing.
- If the check failed, the scheduler files one `bug` issue with the title `ci: engine check failed after its gate stopped waiting`. If that issue is open, it adds a comment instead. The text names the build id, the pull request, the commit and each value that failed.
- If the build still runs, the scheduler reads it again later.
- If the scheduler cannot judge a check in 5 tries, it reports the build in the same issue with the last error. A person must then read the build.

The scheduler only reports. It does not revert the merge. A pull request that is still open is reported too.

To judge a build, the scheduler makes a temporary checkout of the commit that was tested. There it runs the gate of that commit (`python -m mapgen.build.engine_gate --read-build BUILD`). So the golden values and the comparison code are the ones of the pull request, not the ones of `master`. This runs code of the pull request on the VM. For this reason, the scheduler does it only for the authors in `pr_authors` of its configuration. It reports a check of another author without a verdict.

The scheduler needs `MAPGEN_BUILD_URL` and `MAPGEN_BUILD_TOKEN` in its environment. Without them it reads nothing and writes that to its log. The state is in `.pm/scheduler/state.json` under `late_checks`: the builds that are done, and the number of failed tries. So a restart does not report a build twice. Each decision is one `late_checks` line in the scheduler log. Set `late_checks.enabled` to `false` in `.pm/scheduler.json` to turn this off. The dry run only logs.

# Slow stages on master

The scheduler also watches how long each CI stage takes on master (`scripts/agents/stage_watch.py`). CI does not fail a stage for time alone. The watcher only reports. It never blocks, reverts, re-runs or labels a PR.

After each newly finished master push run, it reads the `stage: <name>` checks of the last finished push runs (`sim passed in 286s`). Only passed stages count. The seconds a stage waited at the memory gate (`queued` in its `::: stage-table:` line) are taken off. A simulator stage or `perf` whose check does not show that line is left out, because most of its time can be waiting; `make refresh-stage-tables` reads those times from the logs. For each stage it finds:

- the **recent time**: the median of the last 5 passed times;
- the **baseline**: the median of that stage over the push runs that finished in the 7 days before, not counting those 5 (it needs at least 3 runs).

A stage is slow when its recent time is **over 300 s**, or **20% or more over its baseline**. For a simulator stage (`sim...`) the limit is **1500 s**: most of these stages run once a day and hold up to half an hour of tests, and their hang guard stops them at 1800 s. The watcher then files one open issue titled `ci: master stage time is over the limit or growing` (labels `ci-health`, `health`, `status:todo`, `area:build`, the current `phase:N` label, the current milestone). When that issue is already open, it adds a comment instead. A stage whose report shows the selective line is left out of the times and peaks: stages are compared full run with full run. The text names each slow stage, its last 5 times, the baseline, and the slowest tests from the stage's pytest `--durations` output in the newest run, when the check shows it.

The watcher also counts the master push runs that wait to start (their check run is `queued`) on each poll. When **more than 2** wait at once, it files one open issue titled `ci: more than 2 master push runs wait to start` (same labels and milestone), or comments on it when it is open. The text names each waiting run (commit, run name, time created) and the running master run. It reports once: while the count stays above 2 it adds no new comment. When the count is back to 2 or fewer, it reports again at the next pile-up. It only reports.

Every step writes one `stage_watch` line to the scheduler log with the decision (`no action: ...` or `slow stage <names> at <sha>: report`). The state is in `.pm/scheduler/state.json` under `stage_watch`. Set `stage_watch.enabled` to `false` in `.pm/scheduler.json` to turn it off. The dry run only logs.

## Peak memory

Every stage prints `::: peak memory of <stage>: N MiB` at its end. The watcher reads that line from the stage check. It compares the median peak of the last 5 runs with the median peak of the baseline runs (the same 7 days and the same 3-run minimum). A stage whose peak is **20% or more over its baseline** goes into the same issue as a slow stage, with its last 5 peaks.

A master push run whose report shows `SidecarOOM` counts as a failure, even when no test failed. The watcher files or comments once on an open issue titled `ci: master push run killed by SidecarOOM` that names the commit and the run.

# Master's simulator tests on the test runner

The test runner can run all of master's simulator tests. It has more CPUs and memory than a CI pod. The run is off by default. To turn it on, set `master_sim.enabled` to `true` in `.pm/scheduler.json`. The push run keeps its `sim` stages.

- `scripts/agents/master-sim-run.py` runs on the test runner. It runs the simulator test files of one commit, one pytest process per file. It writes the result to `~/.cache/master-sim/results/<commit>.json` there. The rules are at the top of the script.
- `scripts/agents/master-sim.py` runs on the agents' machine. The scheduler starts it about once a minute. When no run goes on, it starts one on master's newest commit. A newer merge never stops a run. It posts the result as the commit status `master-sim`, because the test runner has no GitHub token.

The status has four states:

- `pending`: the run goes on.
- `failure`: at least one file failed twice. The run can still go on.
- `success`: every file passed.
- `error`: the run gave no result.

Only the newest commit gets a run, so many commits have no status. The result of a newer commit covers them.

`.pm/master-sim/results/` has a copy of each result, with every failed test. In a red one, `new` lists the newly failed files and `culprit` the merge that broke them. The scheduler log has a `master_sim` line for each step that did something. To see what the next step will do, run `python3 scripts/agents/master-sim.py --dry-run`.

## Which merge broke a test

A red result can cover several merges. The step then searches the one that broke the newly failed files:

1. It takes the newest older result in which these files passed. A file that already failed in the full result before this one is left out, so an old failure never blames a new merge.
2. It runs up to 3 of the files on a commit half way, and goes on in the half with the change. No other run starts meanwhile.
3. If a commit gives no result after 3 attempts, the search ends without an answer.

To let a second guard use these results, set `master_sim.guard` to `true` (`scripts/agents/master_sim_guard.py`). It reverts the merge that the search found. If that merge changed nothing the test depends on, it files a flaky-test issue instead. Without an answer of the search it reverts nothing. The two guards never have more than one revert open. After a revert that did not help, only this guard stops. While the push run also judges its `sim` stages, leave the switch off: both guards can act on the same failure.

## By hand

To run some files of a commit by hand, make a clean checkout of the commit on the test runner and start this there. It refuses to start beside another run:

```
nix develop -c python3 scripts/agents/master-sim-run.py "$(git rev-parse HEAD)" tests/sim/test_fire.py
```

# Memory budget of the stages

All stages of a push run start at once in one pod, and the dind sidecar that runs them has an 8 GiB limit and a 4 CPU request (it had 12 GiB and 8 CPUs; at that size a master pod waited up to 4 hours for a node). Do not raise any memory limit in `.tekton/`.

Instead, each stage runs through `scripts/ci/memory-gate.sh` (called by `scripts/ci/stage-memory.sh`). The gate holds a table of the expected peak of each stage in MiB. A stage starts only when its expected peak and the expected peaks of the stages that run now stay under 80% of the limit (`MEMORY_POD_LIMIT_MIB`, 8 GiB when unset, or the cgroup's `memory.max` when that is lower; the pull request commands in `ci.yaml` set it to the 4 GiB limit of the pull request pod, so a pull request runs the stages it reaches one after another instead of together). The gate also holds a table of the expected run time of each stage in seconds. The waiting stage with the largest product of expected MiB and expected seconds goes first. A simulation of the gate with the plans and run times of the stages gave a shorter run with this order than with the biggest or the longest stage first. When two stages have the same product, the bigger one goes first. A stage that fits beside the running ones starts without waiting for a stage ahead of it that does not fit. When a stage's measured run time changes much, update its value in the table of run times. The others wait, so a run takes longer instead of using more memory. A waiting stage logs `::: memory gate: <stage> waits N s for memory: ...` every minute, with the stages that run now and the budget. A stage that is not in the table starts at once. On a push run `lint` (ty) and `perf` go through the gate too, so their 0.75 and 3.2 GiB count against the budget; the stages left outside it (`docs`, `trace-package`, `chart`, `scripts`) use under 0.5 GiB each and fit in the 20% the budget leaves. On a pull request `unit`, `lint` and `docs` go through the gate without waiting (`MEMORY_GATE_NOWAIT=1`): they start at once and their plans count against the budget of the split stages, and `perf` does not run. The stage log shows the plan: `::: memory plan of <stage>: expected ..., budget ..., running ..., waited ... s`. The measured peak of the stage is the `peak memory` line.

Every stage also gets a thread budget from `scripts/ci/stage-memory.sh`: `OMP_NUM_THREADS`, `OPENBLAS_NUM_THREADS` and `MKL_NUM_THREADS` are 1, and XLA runs its CPU backend with one thread (`--xla_cpu_multi_thread_eigen=false intra_op_parallelism_threads=1`). All stages of a push run share the cores of the pod, and without the budget each pytest worker starts its own pool of threads. Set `MAPGEN_STAGE_THREADS` to change the number; a value already in the environment wins. At its end each stage prints `::: cpu of <stage>: N s of M s wall`. A CPU time far below the wall time means the stage waited for cores.

**A change that raises a stage's peak must say why in its PR.** When the measured peak of a stage grows, update its value in the table of `memory-gate.sh` in the same PR. The wait of a stage is part of the time of a run, so a new stage or a bigger peak also makes other stages wait.

## Timeouts and the stage table

The `ci` task of a master push run has the same limit as the run: `.tekton/push.yaml` sets `timeout: 4h` for it under `taskRunSpecs`, because the shared Pipeline's default is 1 h and Tekton counts the wait for a node in it. The newest run of a burst of merges waits behind the running run (up to about 90 minutes) and then does its own work (up to about 90 minutes), so the limit covers both. A run in the middle of the queue starts after the one before it, finds a newer head in `run-superseded.sh` and skips every stage in seconds. Stage time limits do not change. `tests/ci/test_push_run_timeout.py` fails if the task limit is lower than the run limit.

Each stage prints one line when it finishes, from `scripts/ci/stage-memory.sh`: `::: stage-table: <name> wall <s> s, cpu <s> s, peak <MiB> MiB, queued <s> s`. The wall time includes `queued`, the seconds the stage waited at the memory gate for the other stages of its pod to finish, so subtract it before you call a stage slow. A run that a timeout stops still shows these lines in the logs of the stages that finished. The shared stage runner sets `STAGE_TABLE_FILE` to `/workspace/source/ci/out/<stage>.table` for each stage (after `ci.yaml`'s env, so this repository cannot change it), and the script appends the line there when the stage ends. The runner stops the stages shortly before the run's time limit, so a run near its limit still reports. Read a run's table in three places: the summary of the check run `stage: <name>`, the log of the `report` task, and the `output` result of the `ci` TaskRun. They survive the pod. If `STAGE_TABLE_FILE` is set, the script also appends each line to that file.

## Cancelling superseded runs

Merges arrive faster than a master run ends, so old runs can pile up in Pending behind the CI pod's anti-affinity (one master run at a time). A CronJob in the cluster (infra-mk3) cancels the Pending runs that a newer master push run supersedes, and keeps the newest. The scheduler does not cancel runs: Pipelines-as-Code refuses `/cancel` on a commit that is not the branch head, so a comment cannot cancel a superseded run. A superseded run whose pod starts skips every stage, so a cancel loses no test result. `.tekton/push.yaml` does not use `cancel-in-progress`, because that would cancel every started run and master would never finish one. The guard counts a cancelled run as finished and judges the next finished run.
