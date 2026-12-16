SHELL = /usr/bin/env bash -o pipefail
.SHELLFLAGS = -euc

# Every Python tool runs from .venv, built by uv from uv.lock (`--locked`
# fails when uv.lock is out of date with pyproject.toml instead of rewriting it).
UV_RUN := uv run --locked

# The stock checkpoint maps, space separated. The workshop ladder maps are a training-only role and stay out of
# the corpus ranges.
STOCK_MAP_NAMES = $(shell $(UV_RUN) python -c 'from mapgen.corpus.roles import STOCK_MAPS; print(*STOCK_MAPS)')

# pytest cuts its `FAILED` summary lines to the terminal width; a wide one keeps every node ID whole
# for the master guard, which reads them.
export COLUMNS ?= 400

# pytest worker processes. 4 suits the agents' VM, where agents share the CPUs;
# CI sets 4 for each of its two test stages.
PYTEST_WORKERS ?= 4

# On the agents' VM (where `systemd-run` exists) the local corpus run goes
# through the memory-capped wrapper; elsewhere it is plain pytest.
CAPPED_PYTEST := $(if $(shell command -v systemd-run 2>/dev/null),./scripts/agents/pytest-capped.sh,$(UV_RUN) pytest)

# The phase whose checklist `make scoreboard` scores (docs/acceptance/phase-$(PHASE).md).
PHASE ?= 1

# The corpus maps `make corpus-check` runs on, space-separated (default: all).
# Workers name the maps their change touches; the full run is a phase-end check.
MAPS ?=

# Shell scripts that shellcheck reads: everything under scripts/ and the
# images' entrypoints.
SHELL_SCRIPTS = $$(git ls-files --cached --others --exclude-standard -- 'scripts/*.sh' 'scripts/**/*.sh' 'scripts/agents/sched-status' 'images/*/bin/*' 'trainer/*.sh')

##@ General

.PHONY: help
help: ## Display this help.
	@awk 'BEGIN {FS = ":.*##"; printf "\nUsage:\n  make \033[36m<target>\033[0m\n"} /^[a-zA-Z_0-9-]+:.*?##/ { printf "  \033[36m%-20s\033[0m %s\n", $$1, $$2 } /^##@/ { printf "\n\033[1m%s\033[0m\n", substr($$0, 5) } ' $(MAKEFILE_LIST)

##@ Development

.PHONY: sync
sync: ## Create or update .venv from uv.lock (every target below does this on demand).
	uv sync --locked

.PHONY: precheck
precheck: ## Checks a worker runs before handing back a PR: sim test groups, model hashes, ruff, changed tests.
	./scripts/agents/precheck.py

.PHONY: model-hashes
model-hashes: ## Rewrite tests/sim/model_source_hashes.json from the current model versions and sources.
	./scripts/agents/run-capped.sh uv run --locked python scripts/agents/model-hashes.py

.PHONY: fmt
fmt: ## Format Python code and sort imports (ruff).
	ruff format
	ruff check --select I --fix

.PHONY: lint
lint: ## Run every linter and check (ruff lint and format, mypy --strict, shellcheck, image references, tracking IDs), then fail if any failed.
	@failed=""; \
	./scripts/ci/timed.sh ruff-check ruff check || failed="$$failed ruff-check"; \
	./scripts/ci/timed.sh ruff-format ruff format --check || failed="$$failed ruff-format"; \
	./scripts/ci/timed.sh mypy $(UV_RUN) mypy || failed="$$failed mypy"; \
	./scripts/ci/timed.sh shellcheck shellcheck $(SHELL_SCRIPTS) || failed="$$failed shellcheck"; \
	./scripts/ci/timed.sh check-images ./scripts/check-images.py || failed="$$failed images"; \
	./scripts/ci/timed.sh check-tracking-ids ./scripts/check-tracking-ids.py || failed="$$failed tracking-ids"; \
	./scripts/ci/timed.sh check-game-files ./scripts/check-game-files.py || failed="$$failed game-files"; \
	if [ -n "$$failed" ]; then echo "lint failed:$$failed" >&2; exit 1; fi

# Seconds one unit test may run; the slowest normal test takes 25 s under load.
TEST_TIMEOUT ?= 900

# The tests that compile the JAX simulator loop. CI runs them in their own stage
# (`sim`) so a cold compile cache cannot use up the `unit` stage's time limit.
SIM_TESTS :=
SIM_TESTS += tests/build/test_puppet_brain.py
SIM_TESTS += tests/generate/test_exploit_shadow.py
SIM_TESTS += tests/generate/test_sim_screen.py
SIM_TESTS += tests/sim
# The slowest of them run in three more stages (`sim-slow`, `sim-slow-2` and `sim-slow-3`), in parallel with `sim`,
# so that a loaded CI machine does not push one stage past its limit.
SIM_SLOW_TESTS = $(SIM_SLOW_1_TESTS) $(SIM_SLOW_2_TESTS) $(SIM_SLOW_3_TESTS)
# `sim-slow` runs the first group of slow files, `sim-slow-2` the second and `sim-slow-3` (below) the third.
# `sim-slow-2` also runs the curriculum command tests, which play their own short runs, so `sim-pipeline`
# (2 workers on push, 12 files) keeps only the shared runs of `test_curriculum_run.py`.
SIM_SLOW_1_TESTS :=
SIM_SLOW_1_TESTS += tests/sim/test_bc_aim_warm_start.py
SIM_SLOW_1_TESTS += tests/sim/test_calibrate.py
SIM_SLOW_1_TESTS += tests/sim/test_level0exam.py
SIM_SLOW_1_TESTS += tests/sim/test_level1exam.py
SIM_SLOW_1_TESTS += tests/sim/test_ppo_guards.py
SIM_SLOW_2_TESTS :=
SIM_SLOW_2_TESTS += tests/sim/test_curriculum_command.py
SIM_SLOW_2_TESTS += tests/sim/test_rehearsed_hand_over.py
SIM_SLOW_2_TESTS += tests/sim/test_level1blast.py
SIM_SLOW_2_TESTS += tests/sim/test_order_fire_scores.py
# Half of the other simulator files run in a fourth stage (`sim-2`), so that each stage ends well before its limit.
SIM_2_TESTS :=
SIM_2_TESTS += tests/sim/test_bench_explosives.py
SIM_2_TESTS += tests/sim/test_checkpoint.py
SIM_2_TESTS += tests/sim/test_checkpoint_lives.py
SIM_2_TESTS += tests/sim/test_fingerprint.py
SIM_2_TESTS += tests/sim/test_fog.py
SIM_2_TESTS += tests/sim/test_fog_sight.py
SIM_2_TESTS += tests/sim/test_jax_cache.py
SIM_2_TESTS += tests/sim/test_jax_layered.py
SIM_2_TESTS += tests/sim/test_jax_scripted.py
SIM_2_TESTS += tests/sim/test_jaxcore.py
SIM_2_TESTS += tests/sim/test_level1network_input.py
SIM_2_TESTS += tests/sim/test_level1pin.py
SIM_2_TESTS += tests/sim/test_level2pin.py
SIM_2_TESTS += tests/sim/test_model_versions.py
SIM_2_TESTS += tests/sim/test_play.py
SIM_2_TESTS += tests/sim/test_pickupexam.py
SIM_2_TESTS += tests/sim/test_sweep_driver.py
SIM_2_TESTS += tests/sim/test_exam_rule_references.py
SIM_2_TESTS += tests/sim/test_tolerance_facts.py
SIM_2_TESTS += tests/sim/test_trainprofile.py
SIM_2_TESTS += tests/sim/test_ladder_sample_size.py
# Two more groups leave `sim` (stages `sim-3` and `sim-4`). Each extra stage adds a pytest pool to the one pod, and a fifth sim stage ran its sidecar out of memory, so the files are spread over these.
SIM_3_TESTS :=
SIM_3_TESTS += tests/generate/test_exploit_shadow.py
SIM_3_TESTS += tests/sim/test_aimexam.py
SIM_3_TESTS += tests/sim/test_jax_event_history.py
SIM_3_TESTS += tests/sim/test_jax_guns.py
SIM_3_TESTS += tests/sim/test_jax_racking.py
SIM_3_TESTS += tests/sim/test_jaxplay.py
SIM_3_TESTS += tests/sim/test_movement_reward_ranking.py
SIM_3_TESTS += tests/sim/test_rehearsal.py
SIM_3_TESTS += tests/sim/test_render.py
SIM_3_TESTS += tests/sim/test_screen.py
SIM_3_TESTS += tests/sim/test_simdevice.py
SIM_3_TESTS += tests/sim/test_stage_resume.py
SIM_3_TESTS += tests/sim/test_step_together.py
SIM_3_TESTS += tests/sim/test_level1games.py
SIM_3_TESTS += tests/sim/test_walks.py
SIM_4_TESTS :=
SIM_4_TESTS += tests/build/test_puppet_brain.py
SIM_4_TESTS += tests/sim/test_batch_policy.py
SIM_4_TESTS += tests/sim/test_batch_reload_throw.py
SIM_4_TESTS += tests/sim/test_curriculum_trainer.py
SIM_4_TESTS += tests/sim/test_exploit.py
SIM_4_TESTS += tests/sim/test_explosive_use.py
SIM_4_TESTS += tests/sim/test_explosives.py
SIM_4_TESTS += tests/sim/test_grenadeexam.py
SIM_4_TESTS += tests/sim/test_jax_ammo_estimate.py
SIM_4_TESTS += tests/sim/test_jax_stock.py
SIM_4_TESTS += tests/sim/test_jaxbatch.py
SIM_4_TESTS += tests/sim/test_kit_reports.py
SIM_4_TESTS += tests/sim/test_level0_knobs.py
SIM_4_TESTS += tests/sim/test_level0env.py
SIM_4_TESTS += tests/sim/test_level0env_target_fire.py
SIM_4_TESTS += tests/sim/test_level0hook.py
SIM_4_TESTS += tests/sim/test_level0io.py
SIM_4_TESTS += tests/sim/test_level1_stages.py
SIM_4_TESTS += tests/sim/test_level1env.py
SIM_4_TESTS += tests/sim/test_level1pinnedlevel0.py
SIM_4_TESTS += tests/sim/test_level1policy.py
SIM_4_TESTS += tests/sim/test_level1run.py
SIM_4_TESTS += tests/sim/test_enemy_hints.py
SIM_4_TESTS += tests/sim/test_level2_contract_orders.py
SIM_4_TESTS += tests/sim/test_level2_sides.py
SIM_4_TESTS += tests/sim/test_level2_sightings.py
SIM_4_TESTS += tests/sim/test_level2_status.py
SIM_4_TESTS += tests/sim/test_level_contract.py
SIM_4_TESTS += tests/sim/test_level2_utility.py
SIM_4_TESTS += tests/sim/test_level2env.py
SIM_4_TESTS += tests/sim/test_level2deaths.py
SIM_4_TESTS += tests/sim/test_level_skills.py
SIM_4_TESTS += tests/sim/test_policy_levels.py
SIM_4_TESTS += tests/sim/test_sanity.py
SIM_4_TESTS += tests/sim/test_stage_lr_schedule.py
# Half of the files that were left in `sim` run in `sim-5`, one worker each, so each part has a smaller peak than `sim` had and the memory gate can start it beside bigger stages. Files not listed here stay in `sim`.
SIM_5_TESTS :=
SIM_5_TESTS += tests/sim/test_aim_range.py
SIM_5_TESTS += tests/sim/test_bullet_hits.py
SIM_5_TESTS += tests/sim/test_level1team.py
SIM_5_TESTS += tests/sim/test_level1team_run.py
SIM_5_TESTS += tests/sim/test_level0_launcher.py
SIM_5_TESTS += tests/sim/test_level0_launcher_switch.py
SIM_5_TESTS += tests/sim/test_level1live.py
SIM_5_TESTS += tests/sim/test_level1intent.py
SIM_5_TESTS += tests/sim/test_level1_play_pool.py
SIM_5_TESTS += tests/sim/test_startup_log.py
SIM_5_TESTS += tests/sim/test_level1pinned_pool.py
SIM_5_TESTS += tests/sim/test_calibrate_memory.py
SIM_5_TESTS += tests/sim/test_calibrate_stages.py
SIM_5_TESTS += tests/sim/test_crouch_areas.py
SIM_5_TESTS += tests/sim/test_elo.py
SIM_5_TESTS += tests/sim/test_exam_compiled_reset.py
SIM_5_TESTS += tests/sim/test_health.py
SIM_5_TESTS += tests/sim/test_heartbeat.py
SIM_5_TESTS += tests/sim/test_hull_clip.py
SIM_5_TESTS += tests/sim/test_hull_packed_field.py
SIM_5_TESTS += tests/sim/test_hullfield.py
SIM_5_TESTS += tests/sim/test_hullfield_layers.py
SIM_5_TESTS += tests/sim/test_level0_ground_height.py
SIM_5_TESTS += tests/sim/test_level0_rays.py
SIM_5_TESTS += tests/sim/test_level0_stage_guns.py
SIM_5_TESTS += tests/sim/test_level1concentration.py
SIM_5_TESTS += tests/sim/test_level1fights.py
SIM_5_TESTS += tests/sim/test_level1observations.py
SIM_5_TESTS += tests/sim/test_movement_class.py
SIM_5_TESTS += tests/sim/test_netlatency.py
SIM_5_TESTS += tests/sim/test_ray_filter.py
SIM_5_TESTS += tests/sim/test_region_map.py
SIM_5_TESTS += tests/sim/test_reload_throw_intents.py
SIM_5_TESTS += tests/sim/test_sight_episodes.py
SIM_5_TESTS += tests/sim/test_stage_guards.py
SIM_5_TESTS += tests/sim/test_target_separation_stock_regions.py
SIM_5_TESTS += tests/sim/test_trace.py
SIM_5_TESTS += tests/sim/test_trace_package.py
SIM_5_TESTS += tests/sim/test_walls.py
# More groups split off `sim`, `sim-3`, `sim-5` and `sim-slow-2` so that each stage runs well under its 1800 s hang guard:
# `sim-6` and `sim-7` from `sim`, `sim-8` from `sim-3`, `sim-9` from `sim-5`, `sim-slow-3` from `sim-slow-2`. Each stage's slowest
# measured time per file, summed (a file with no measured time counted at 25 s), stays under 1200 s.
SIM_6_TESTS :=
SIM_6_TESTS += tests/sim/test_advance_on_fail.py
SIM_6_TESTS += tests/sim/test_aim_warm_start.py
SIM_6_TESTS += tests/sim/test_aimed_zoom.py
SIM_6_TESTS += tests/sim/test_benchmark_floor.py
SIM_6_TESTS += tests/sim/test_breaks.py
SIM_6_TESTS += tests/sim/test_bullet_damage.py
SIM_6_TESTS += tests/sim/test_crouch.py
SIM_6_TESTS += tests/sim/test_pellets.py
SIM_6_TESTS += tests/sim/test_enemyevents.py
SIM_6_TESTS += tests/sim/test_exposure_eye_line.py
SIM_6_TESTS += tests/sim/test_flash.py
SIM_6_TESTS += tests/sim/test_hull_mover_cost.py
SIM_6_TESTS += tests/sim/test_hull_players.py
SIM_6_TESTS += tests/sim/test_inferbench.py
SIM_6_TESTS += tests/sim/test_kits.py
SIM_6_TESTS += tests/sim/test_perfgate.py
SIM_6_TESTS += tests/sim/test_tug_only_weapons.py
SIM_6_TESTS += tests/sim/test_launchers.py
SIM_6_TESTS += tests/sim/test_lean.py
SIM_6_TESTS += tests/sim/test_learned_aim_group.py
SIM_6_TESTS += tests/sim/test_level0_damage_exams.py
SIM_6_TESTS += tests/sim/test_level0_target_health.py
SIM_6_TESTS += tests/sim/test_level1_urgency.py
SIM_6_TESTS += tests/sim/test_level1learned.py
SIM_6_TESTS += tests/sim/test_level1contract.py
SIM_6_TESTS += tests/sim/test_level1utility.py
SIM_6_TESTS += tests/sim/test_level1_ally_kit.py
SIM_6_TESTS += tests/sim/test_level1_ally_plan.py
SIM_6_TESTS += tests/sim/test_level1order.py
SIM_6_TESTS += tests/sim/test_level1setupvalue.py
SIM_6_TESTS += tests/sim/test_micromap_ladders.py
SIM_6_TESTS += tests/sim/test_movement_extra_regions.py
SIM_6_TESTS += tests/sim/test_movement_stop_distance.py
SIM_6_TESTS += tests/sim/test_level0draw.py
SIM_6_TESTS += tests/sim/test_play_loop.py
SIM_6_TESTS += tests/sim/test_positional_routes.py
SIM_6_TESTS += tests/sim/test_program_constants.py
SIM_6_TESTS += tests/sim/test_recent_fire_summary.py
SIM_6_TESTS += tests/sim/test_region_export.py
SIM_6_TESTS += tests/sim/test_reload_timing.py
SIM_6_TESTS += tests/sim/test_measured_reload_conflicts.py
SIM_6_TESTS += tests/sim/test_grenadeconflicts.py
SIM_6_TESTS += tests/sim/test_sight_memory_walls.py
SIM_6_TESTS += tests/sim/test_stage_compare.py
SIM_6_TESTS += tests/sim/test_sweep.py
SIM_6_TESTS += tests/sim/test_sweep_stats.py
SIM_6_TESTS += tests/sim/test_team_critic.py
SIM_6_TESTS += tests/sim/test_turning.py
SIM_6_TESTS += tests/sim/test_weapon_stats.py
SIM_6_TESTS += tests/sim/test_weighted_pick.py
SIM_6_TESTS += tests/sim/test_level1items.py
SIM_7_TESTS :=
SIM_7_TESTS += tests/sim/test_areafeatures.py
SIM_7_TESTS += tests/sim/test_armour.py
SIM_7_TESTS += tests/sim/test_background_replay_writes.py
SIM_7_TESTS += tests/sim/test_batch_view_turn.py
SIM_7_TESTS += tests/sim/test_burst_fire.py
SIM_7_TESTS += tests/sim/test_class_limits.py
SIM_7_TESTS += tests/sim/test_engagement.py
SIM_7_TESTS += tests/sim/test_drawtime.py
SIM_7_TESTS += tests/sim/test_env_state_memory.py
SIM_7_TESTS += tests/sim/test_exam_replays.py
SIM_7_TESTS += tests/sim/test_examcache.py
SIM_7_TESTS += tests/sim/test_exam_rule_references.py
SIM_7_TESTS += tests/sim/test_features.py
SIM_7_TESTS += tests/sim/test_fire.py
SIM_7_TESTS += tests/sim/test_fire_burn.py
SIM_7_TESTS += tests/sim/test_fire_perception.py
SIM_7_TESTS += tests/sim/test_fire_rows.py
SIM_7_TESTS += tests/sim/test_flash_blind.py
SIM_7_TESTS += tests/sim/test_hullfield_device.py
SIM_7_TESTS += tests/sim/test_inferlinks.py
SIM_7_TESTS += tests/sim/test_jaxblocking.py
SIM_7_TESTS += tests/sim/test_league.py
SIM_7_TESTS += tests/sim/test_level0_guns.py
SIM_7_TESTS += tests/sim/test_level0_weapon_draw.py
SIM_7_TESTS += tests/sim/test_level0_unseen_target.py
SIM_7_TESTS += tests/sim/test_level0_urgency.py
SIM_7_TESTS += tests/sim/test_level1_blocking.py
SIM_7_TESTS += tests/sim/test_lighting.py
SIM_7_TESTS += tests/sim/test_live_grenades.py
SIM_7_TESTS += tests/sim/test_round_perception.py
SIM_7_TESTS += tests/sim/test_loadout.py
SIM_7_TESTS += tests/sim/test_low_cover.py
SIM_7_TESTS += tests/sim/test_motor_hit_damage.py
SIM_7_TESTS += tests/sim/test_movement_target_obstacle.py
SIM_7_TESTS += tests/sim/test_observation_sources.py
SIM_7_TESTS += tests/sim/test_position_noise.py
SIM_7_TESTS += tests/sim/test_ray_launch_count.py
SIM_7_TESTS += tests/sim/test_reach.py
SIM_7_TESTS += tests/sim/test_regions.py
SIM_7_TESTS += tests/sim/test_sweep_choice.py
SIM_7_TESTS += tests/sim/test_team_cap.py
SIM_7_TESTS += tests/sim/test_teammates_under_fire.py
SIM_7_TESTS += tests/sim/test_weapon_lowered_input.py
SIM_8_TESTS :=
SIM_8_TESTS += tests/sim/test_climbs.py
SIM_8_TESTS += tests/sim/test_doors.py
SIM_8_TESTS += tests/sim/test_jax_policies.py
SIM_8_TESTS += tests/sim/test_jax_resupply.py
SIM_8_TESTS += tests/sim/test_jax_spread.py
SIM_8_TESTS += tests/sim/test_movementexam.py
SIM_8_TESTS += tests/sim/test_movementexam_orders.py
SIM_8_TESTS += tests/sim/test_movementexam_fall_health.py
SIM_8_TESTS += tests/sim/test_positionalexam.py
SIM_8_TESTS += tests/sim/test_positionalhold.py
SIM_8_TESTS += tests/sim/test_movementexam_slide.py
SIM_9_TESTS :=
SIM_9_TESTS += tests/generate/test_sim_screen.py
SIM_9_TESTS += tests/sim/test_aot.py
SIM_9_TESTS += tests/sim/test_batch_fire_perception.py
SIM_9_TESTS += tests/sim/test_class_choice.py
SIM_9_TESTS += tests/sim/test_drop_link_floor.py
SIM_9_TESTS += tests/sim/test_drops.py
SIM_9_TESTS += tests/sim/test_drops_engine.py
SIM_9_TESTS += tests/sim/test_drops_off_digest.py
SIM_9_TESTS += tests/sim/test_episode_end.py
SIM_9_TESTS += tests/sim/test_export_check.py
SIM_9_TESTS += tests/sim/test_grenade_fuse_timing.py
SIM_9_TESTS += tests/sim/test_hull_stage_walks.py
SIM_9_TESTS += tests/sim/test_hullroutes.py
SIM_9_TESTS += tests/sim/test_ladder_values.py
SIM_9_TESTS += tests/sim/test_level0_branch_outputs.py
SIM_9_TESTS += tests/sim/test_level0_checkpoint.py
SIM_9_TESTS += tests/sim/test_level0_ground_cost.py
SIM_9_TESTS += tests/sim/test_level0_step_loops.py
SIM_9_TESTS += tests/sim/test_level1trainer.py
SIM_9_TESTS += tests/sim/test_level1_time_price.py
SIM_9_TESTS += tests/sim/test_level1progress.py
SIM_9_TESTS += tests/sim/test_loadout_engagement.py
SIM_9_TESTS += tests/sim/test_map.py
SIM_9_TESTS += tests/sim/test_movement.py
SIM_9_TESTS += tests/sim/test_observed_explosives.py
SIM_9_TESTS += tests/sim/test_observed_loadout.py
SIM_9_TESTS += tests/sim/test_policy.py
SIM_9_TESTS += tests/sim/test_range_buckets.py
SIM_9_TESTS += tests/sim/test_ray_sight.py
SIM_9_TESTS += tests/sim/test_settings_ranges.py
SIM_9_TESTS += tests/sim/test_stage_walks.py
SIM_9_TESTS += tests/sim/test_target_styles.py
SIM_9_TESTS += tests/sim/test_trace_parquet.py
SIM_9_TESTS += tests/sim/test_trace_v2.py
SIM_SLOW_3_TESTS :=
SIM_SLOW_3_TESTS += tests/sim/test_calibrate_fit.py
SIM_SLOW_3_TESTS += tests/sim/test_level1_combat.py
SIM_SLOW_3_TESTS += tests/sim/test_movementstage.py
SIM_SLOW_3_TESTS += tests/sim/test_network_shape.py
SIM_SLOW_3_TESTS += tests/sim/test_resim.py
SIM_SLOW_3_TESTS += tests/sim/test_slide.py
SIM_SLOW_3_TESTS += tests/sim/test_warm_up_plateau.py
# The level-2 exam, the trainer tests and a few step-cost tests, split off `sim-pipeline`, `sim-4` and `sim-9`.
SIM_10_TESTS :=
SIM_10_TESTS += tests/sim/test_extrapolating_lead.py
SIM_10_TESTS += tests/sim/test_level0_view_action.py
SIM_10_TESTS += tests/sim/test_level1league.py
SIM_10_TESTS += tests/sim/test_level2exam.py
SIM_10_TESTS += tests/sim/test_trainer.py
SIM_10_TESTS += tests/sim/test_weapon_exams.py
SIM_10_TESTS += tests/sim/test_stage_checkpoint.py
SIM_10_TESTS += tests/sim/test_reload_order_exam.py
SIM_10_TESTS += tests/sim/test_fog.py
SIM_10_TESTS += tests/sim/test_fog_sight.py
# The slow solver property tests run in their own stage (`solve`), in parallel with `unit`.
SOLVE_TESTS := tests/generate/test_solvers.py tests/generate/test_held_territory.py
# The whole-pipeline tests, the heaviest level-2 and curriculum tests (they only need spare workers: the stage runs alone, last) and the calibration smoke test run in a master-only stage (`sim-pipeline`).
# The smoke test runs alone in its process, so its peak memory is the peak of its own run.
SMOKE_TESTS := tests/smoke
SIM_PIPELINE_TESTS :=
SIM_PIPELINE_TESTS += tests/sim/test_calibrate_grouped.py
SIM_PIPELINE_TESTS += tests/sim/test_calibrate_loss_terms.py
SIM_PIPELINE_TESTS += tests/sim/test_calibrate_pipeline.py
SIM_PIPELINE_TESTS += tests/sim/test_calibrate_progress.py
SIM_PIPELINE_TESTS += tests/sim/test_confirm.py
SIM_PIPELINE_TESTS += tests/sim/test_curriculum_run.py
SIM_PIPELINE_TESTS += tests/sim/test_evolve.py
SIM_PIPELINE_TESTS += tests/sim/test_fit_noise.py
SIM_PIPELINE_TESTS += tests/sim/test_jax_buckets.py
SIM_PIPELINE_TESTS += tests/sim/test_level2stage.py
SIM_PIPELINE_TESTS += tests/sim/test_suspect_runs.py
SIM_PIPELINE_TESTS += tests/sim/test_xlaflags.py
# Light tests that sit in a split directory but run in `unit`, so a failure shows on the pull request (the fast lane never runs the `sim` stages).
UNIT_TESTS_IN_SPLIT_DIRS := tests/sim/test_metric_help.py
SPLIT_IGNORE := $(foreach t,$(SIM_TESTS) $(SOLVE_TESTS) $(SMOKE_TESTS),--ignore=$(t))
# Files split off `sim` and `sim-10` run in `sim-11`. Files in no group stay in `sim`;
# tests/ci/test_sim_catch_all.py allows only a fixed list of them.
SIM_11_TESTS :=
SIM_11_TESTS += tests/sim/test_bolt_pump.py
SIM_11_TESTS += tests/sim/test_level0_order_time.py
SIM_11_TESTS += tests/sim/test_hull_fall_corpus.py
SIM_11_TESTS += tests/sim/test_dropfall.py
SIM_11_TESTS += tests/sim/test_hullfall.py
SIM_11_TESTS += tests/sim/test_trainer_falling.py
SIM_11_TESTS += tests/sim/test_ladder_fall_count.py
SIM_11_TESTS += tests/sim/test_ladder_metrics.py
SIM_11_TESTS += tests/sim/test_ladder_heading.py
SIM_11_TESTS += tests/sim/test_ladder_observation.py
SIM_11_TESTS += tests/sim/test_ladderallowance.py
SIM_11_TESTS += tests/sim/test_level0_device_loops.py
SIM_11_TESTS += tests/sim/test_level0_episode_loadout.py
SIM_11_TESTS += tests/sim/test_level0_ladders.py
SIM_11_TESTS += tests/sim/test_level0_order_next_link.py
SIM_11_TESTS += tests/sim/test_level0_memory.py
SIM_11_TESTS += tests/sim/test_level0_parked_target_cost.py
SIM_11_TESTS += tests/sim/test_level0_recoil.py
SIM_11_TESTS += tests/sim/test_level1_time_price.py
SIM_11_TESTS += tests/sim/test_level1progress.py
SIM_11_TESTS += tests/sim/test_level1route.py
SIM_11_TESTS += tests/sim/test_level0_stage_rewards.py
SIM_11_TESTS += tests/sim/test_level0_orders_reward.py
SIM_11_TESTS += tests/sim/test_outcome_only_rewards.py
SIM_11_TESTS += tests/sim/test_removedkeys.py
SIM_11_TESTS += tests/sim/test_level0order.py
SIM_11_TESTS += tests/sim/test_level0orderinput.py
SIM_11_TESTS += tests/sim/test_level0envconflict.py
SIM_11_TESTS += tests/sim/test_level0envpickup.py
SIM_11_TESTS += tests/sim/test_level0orderstages.py
SIM_11_TESTS += tests/sim/test_level1_heads.py
SIM_11_TESTS += tests/sim/test_level1_launcher.py
SIM_11_TESTS += tests/sim/test_level1_heads_training.py
SIM_11_TESTS += tests/sim/test_level1rewards.py
SIM_11_TESTS += tests/sim/test_needless_reload.py
SIM_11_TESTS += tests/sim/test_ring_encoder.py
SIM_11_TESTS += tests/sim/test_shootexam.py
SIM_11_TESTS += tests/sim/test_suppression.py
SIM_11_TESTS += tests/sim/test_trace_report.py
SIM_11_TESTS += tests/sim/test_level1_pickup_head.py
SIM_11_TESTS += tests/sim/test_view_change.py
SIM_FAST_IGNORE := $(foreach t,$(UNIT_TESTS_IN_SPLIT_DIRS) $(SIM_SLOW_TESTS) $(SIM_2_TESTS) $(SIM_3_TESTS) $(SIM_4_TESTS) $(SIM_5_TESTS) $(SIM_6_TESTS) $(SIM_7_TESTS) $(SIM_8_TESTS) $(SIM_9_TESTS) $(SIM_10_TESTS) $(SIM_11_TESTS) $(SIM_PIPELINE_TESTS),--ignore=$(t))
PYTEST_DIST ?= worksteal
PYTEST_ARGS = -n $(PYTEST_WORKERS) --dist $(PYTEST_DIST) --timeout=$(TEST_TIMEOUT) -m "not corpus and not service and not real_run" --durations=40

.PHONY: test-py
test-py: ## Run all the unit, property and JAX simulator tests (pytest, corpus tests excluded). Prints the time of each step and the 10 slowest tests.
	./scripts/ci/timed.sh "uv sync (venv, mapgen build, install)" ./scripts/ci/uv-sync.sh
	./scripts/ci/timed.sh pytest $(UV_RUN) pytest $(PYTEST_ARGS)

.PHONY: test-unit-py
test-unit-py: ## Like test-py, without the JAX simulator tests (the CI `unit` stage). Also leaves out the solver tests (the `solve` stage).
	./scripts/ci/timed.sh "uv sync (venv, mapgen build, install)" ./scripts/ci/uv-sync.sh
	./scripts/ci/timed.sh pytest $(UV_RUN) pytest $(PYTEST_ARGS) $(SPLIT_IGNORE) $(UNIT_TESTS_IN_SPLIT_DIRS)

.PHONY: test-selected-py
test-selected-py: ## Run the given unit test files (TESTS="tests/a tests/b.py"): the pull request fast lane's `unit` stage.
	@[ -n "$(TESTS)" ] || { echo "test-selected-py: set TESTS" >&2; exit 1; }
	./scripts/ci/timed.sh "uv sync (venv, mapgen build, install)" ./scripts/ci/uv-sync.sh
	# Exit 5 is "no tests collected": a selected file whose tests are all corpus tests runs nothing here, which is not a failure.
	./scripts/ci/timed.sh pytest $(UV_RUN) pytest $(PYTEST_ARGS) $(TESTS) || [ $$? -eq 5 ]

.PHONY: test-sim-py
test-sim-py: ## Run the JAX simulator tests except the slowest files (the CI `sim` stage).
	./scripts/ci/timed.sh "uv sync (venv, mapgen build, install)" ./scripts/ci/uv-sync.sh
	./scripts/ci/timed.sh pytest $(UV_RUN) pytest $(PYTEST_ARGS) --dist loadgroup $(SIM_FAST_IGNORE) $(SIM_TESTS)

.PHONY: test-sim-2-py
test-sim-2-py: ## Run the second half of the JAX simulator test files (the CI `sim-2` stage).
	./scripts/ci/timed.sh "uv sync (venv, mapgen build, install)" ./scripts/ci/uv-sync.sh
	./scripts/ci/timed.sh pytest $(UV_RUN) pytest $(PYTEST_ARGS) $(SIM_2_TESTS)

.PHONY: test-sim-3-py
test-sim-3-py: ## Run the third group of JAX simulator test files (the CI `sim-3` stage).
	./scripts/ci/timed.sh "uv sync (venv, mapgen build, install)" ./scripts/ci/uv-sync.sh
	./scripts/ci/timed.sh pytest $(UV_RUN) pytest $(PYTEST_ARGS) --dist loadgroup $(SIM_3_TESTS)

.PHONY: test-sim-4-py
test-sim-4-py: ## Run the fourth group of JAX simulator test files (the CI `sim-4` stage).
	./scripts/ci/timed.sh "uv sync (venv, mapgen build, install)" ./scripts/ci/uv-sync.sh
	./scripts/ci/timed.sh pytest $(UV_RUN) pytest $(PYTEST_ARGS) --dist loadgroup $(SIM_4_TESTS)

.PHONY: test-sim-5-py
test-sim-5-py: ## Run the fifth group of JAX simulator test files (the CI `sim-5` stage).
	./scripts/ci/timed.sh "uv sync (venv, mapgen build, install)" ./scripts/ci/uv-sync.sh
	./scripts/ci/timed.sh pytest $(UV_RUN) pytest $(PYTEST_ARGS) --dist loadgroup $(SIM_5_TESTS)

.PHONY: test-sim-pipeline-py
test-sim-pipeline-py: ## Run the whole-pipeline JAX simulator tests and the calibration smoke test at the same time (the master-only CI `sim-pipeline` stage).
	./scripts/ci/timed.sh "uv sync (venv, mapgen build, install)" ./scripts/ci/uv-sync.sh
	@./scripts/ci/timed.sh pytest $(UV_RUN) pytest $(PYTEST_ARGS) --dist loadgroup $(SIM_PIPELINE_TESTS) & p1=$$!; \
	./scripts/ci/timed.sh smoke $(UV_RUN) pytest -p no:xdist --timeout=900 -m "not corpus and not service and not real_run" $(SMOKE_TESTS) & p2=$$!; \
	status=0; \
	wait $$p1 || status=$$?; \
	wait $$p2 || status=$$?; \
	exit $$status

.PHONY: test-sim-slow-py
test-sim-slow-py: ## Run the first of the slowest JAX simulator test files (the CI `sim-slow` stage).
	./scripts/ci/timed.sh "uv sync (venv, mapgen build, install)" ./scripts/ci/uv-sync.sh
	./scripts/ci/timed.sh pytest $(UV_RUN) pytest $(PYTEST_ARGS) --dist loadgroup $(SIM_SLOW_1_TESTS)

.PHONY: test-sim-slow-2-py
test-sim-slow-2-py: ## Run the second of the slowest JAX simulator test files (the CI `sim-slow-2` stage).
	./scripts/ci/timed.sh "uv sync (venv, mapgen build, install)" ./scripts/ci/uv-sync.sh
	./scripts/ci/timed.sh pytest $(UV_RUN) pytest $(PYTEST_ARGS) --dist loadgroup $(SIM_SLOW_2_TESTS)

.PHONY: test-sim-6-py
test-sim-6-py: ## Run the sixth group of JAX simulator test files (the CI `sim-6` stage).
	./scripts/ci/timed.sh "uv sync (venv, mapgen build, install)" ./scripts/ci/uv-sync.sh
	./scripts/ci/timed.sh pytest $(UV_RUN) pytest $(PYTEST_ARGS) --dist loadgroup $(SIM_6_TESTS)

.PHONY: test-sim-7-py
test-sim-7-py: ## Run the seventh group of JAX simulator test files (the CI `sim-7` stage).
	./scripts/ci/timed.sh "uv sync (venv, mapgen build, install)" ./scripts/ci/uv-sync.sh
	./scripts/ci/timed.sh pytest $(UV_RUN) pytest $(PYTEST_ARGS) --dist loadgroup $(SIM_7_TESTS)

.PHONY: test-sim-8-py
test-sim-8-py: ## Run the eighth group of JAX simulator test files (the CI `sim-8` stage).
	./scripts/ci/timed.sh "uv sync (venv, mapgen build, install)" ./scripts/ci/uv-sync.sh
	./scripts/ci/timed.sh pytest $(UV_RUN) pytest $(PYTEST_ARGS) --dist loadgroup $(SIM_8_TESTS)

.PHONY: test-sim-9-py
test-sim-9-py: ## Run the ninth group of JAX simulator test files (the CI `sim-9` stage).
	./scripts/ci/timed.sh "uv sync (venv, mapgen build, install)" ./scripts/ci/uv-sync.sh
	./scripts/ci/timed.sh pytest $(UV_RUN) pytest $(PYTEST_ARGS) --dist loadgroup $(SIM_9_TESTS)

.PHONY: test-sim-11-py
test-sim-11-py: ## Run the files split off `sim` and `sim-10` (the CI `sim-11` stage).
	./scripts/ci/timed.sh "uv sync (venv, mapgen build, install)" ./scripts/ci/uv-sync.sh
	./scripts/ci/timed.sh pytest $(UV_RUN) pytest $(PYTEST_ARGS) --dist loadgroup $(SIM_11_TESTS)

.PHONY: test-sim-10-py
test-sim-10-py: ## Run the level exams split off the pipeline tests (the CI `sim-10` stage).
	./scripts/ci/timed.sh "uv sync (venv, mapgen build, install)" ./scripts/ci/uv-sync.sh
	./scripts/ci/timed.sh pytest $(UV_RUN) pytest $(PYTEST_ARGS) --dist loadgroup $(SIM_10_TESTS)

.PHONY: test-sim-slow-3-py
test-sim-slow-3-py: ## Run the third of the slowest JAX simulator test files (the CI `sim-slow-3` stage).
	./scripts/ci/timed.sh "uv sync (venv, mapgen build, install)" ./scripts/ci/uv-sync.sh
	./scripts/ci/timed.sh pytest $(UV_RUN) pytest $(PYTEST_ARGS) --dist loadgroup $(SIM_SLOW_3_TESTS)

.PHONY: test-solve-py
test-solve-py: ## Run only the slow solver property tests (the CI `solve` stage).
	./scripts/ci/timed.sh "uv sync (venv, mapgen build, install)" ./scripts/ci/uv-sync.sh
	./scripts/ci/timed.sh pytest $(UV_RUN) pytest $(PYTEST_ARGS) $(SOLVE_TESTS)

.PHONY: perf
perf: ## Time each sim path on a small fixed workload and print the rates (CI `perf` stage: PERF_ARGS="--history DIR/history.json" gates them).
	./scripts/ci/timed.sh "uv sync (venv, mapgen build, install)" ./scripts/ci/uv-sync.sh
	./scripts/ci/timed.sh perf $(UV_RUN) mapgen sim perf $(PERF_ARGS)

.PHONY: test-scripts
test-scripts: ## Run the tests of the agent, CI and check scripts (the three slow ones in parallel). Prints the time of each.
	@./scripts/ci/timed.sh scheduler_test.py ./scripts/agents/scheduler_test.py & p1=$$!; \
	./scripts/ci/timed.sh wait-ci_test.sh ./scripts/agents/wait-ci_test.sh & p2=$$!; \
	./scripts/ci/timed.sh memory-gate_test.py ./scripts/ci/memory-gate_test.py & p3=$$!; \
	status=0; \
	for t in ./scripts/agents/wait-deploy_test.sh ./scripts/agents/pytest-capped_test.sh ./scripts/agents/run-capped_test.sh ./scripts/ci/test-guard_test.py ./scripts/ci/builder-image-tag_test.py ./scripts/ci/image-superseded_test.py ./scripts/ci/run-superseded_test.py ./scripts/ci/harbor-trust_test.py ./scripts/ci/stage-memory_test.py ./scripts/ci/fast-lane_test.py ./scripts/ci/master-lane_test.py ./scripts/acceptance-scoreboard_test.py ./scripts/scoreboard_test.py ./scripts/check-images_test.py ./scripts/check-tracking-ids_test.py ./scripts/check-game-files_test.py; do \
	./scripts/ci/timed.sh "$$(basename $$t)" "$$t" || status=1; done; \
	wait $$p1 || status=1; wait $$p2 || status=1; wait $$p3 || status=1; \
	exit $$status

.PHONY: test
test: test-py test-scripts ## Run the unit and property tests (corpus tests excluded), plus the tests of the agent, CI and check scripts.

.PHONY: corpus-check
corpus-check: ## Run the corpus tests against the official corpus (MAPGEN_CORPUS, default /workspace/corpus; MAPS="a_coop b_coop" for some maps; the default is the 13 stock maps, so name a workshop map with MAPS). Skips with a message when the corpus is missing. Needs MAPGEN_LIVE_TESTS=1 in the environment (agents may set it for this target only).
	@[ "$${MAPGEN_LIVE_TESTS:-}" = 1 ] || { echo "corpus-check: the corpus tests skip unless MAPGEN_LIVE_TESTS=1 is set: run 'MAPGEN_LIVE_TESTS=1 make corpus-check'" >&2; exit 1; }
	MAPGEN_CORPUS_MAPS="$(MAPS)" $(CAPPED_PYTEST) -m corpus --durations=0

.PHONY: dashboard-shots
dashboard-shots: ## Save full-page PNGs of the dashboard at 1920 and 1440 px: make dashboard-shots [RUN=run-folder] [OUT=/tmp/dashboard-shots].
	./scripts/screenshot-dashboard.sh $(RUN) $(OUT)

.PHONY: corpus-ranges
corpus-ranges: ## Rewrite src/mapgen/generate/corpus_ranges.json (the ranges the prompts quote) from the stock maps of the corpus on the VM: runs `mapgen corpus run` into build/corpus-run first. Commit the result.
	$(UV_RUN) mapgen corpus run --out build/corpus-run --maps $(STOCK_MAP_NAMES)
	$(UV_RUN) python -m mapgen.generate.corpus_ranges build/corpus-run/metrics.json

.PHONY: build-check
build-check: ## Run the tests that need the deployed build service (MAPGEN_BUILD_URL, MAPGEN_BUILD_TOKEN) on the VM. They skip with a message when GET /healthz fails. CI never runs them. Needs MAPGEN_LIVE_TESTS=1 in the environment; agents never set it for these tests.
	@[ "$${MAPGEN_LIVE_TESTS:-}" = 1 ] || { echo "build-check: the service tests skip unless MAPGEN_LIVE_TESTS=1 is set. They send real builds to the live service: only the operator sets it" >&2; exit 1; }
	$(UV_RUN) pytest -m service -rs

.PHONY: generate-check
generate-check: ## Run one real `mapgen generate` on the fixed brief in tests/fixtures/real_run/ (real LLM through `claude`, deployed build service) and check the map. VM only; skips with a message without `claude` or the service. CI never runs it. Needs MAPGEN_LIVE_TESTS=1 in the environment; only the operator sets it.
	@[ "$${MAPGEN_LIVE_TESTS:-}" = 1 ] || { echo "generate-check: the real-run tests skip unless MAPGEN_LIVE_TESTS=1 is set. They call the LLM and build on the live service: only the operator sets it" >&2; exit 1; }
	timeout 6h $(UV_RUN) pytest -m real_run -rs

.PHONY: test-guard
test-guard: ## Fail if HEAD deletes, unlists or skips a test named on a `Tests:` line of a checklist since its merge base with BASE (default origin/master; CI passes the PR labels).
	./scripts/ci/test-guard.py --base $(or $(BASE),origin/master)

##@ Acceptance and docs

.PHONY: scoreboard
scoreboard: ## Run every test named on a checklist `Tests:` line (corpus tests too, when the corpus is there and MAPGEN_LIVE_TESTS=1; otherwise their scenarios show `live: not run`) and print the scoreboard for docs/acceptance/phase-$(PHASE).md (written to build/scoreboard/).
	PHASE=$(PHASE) ./scripts/scoreboard.sh

.PHONY: docs-check
docs-check: ## Check the human-facing Markdown: links and anchors (lychee, offline), agent-prose tells, every docs/ page listed in docs/README.md. The plain-English style report is separate and advisory.
	./scripts/docs/check.sh

.PHONY: docs-style-report
docs-style-report: ## Print the advisory plain-English style counts for the human-facing pages changed since origin/master. Never fails.
	./scripts/docs/style_report.sh

##@ Dependencies

.PHONY: update-dependencies
update-dependencies: ## Update the Nix flake inputs and every Python dependency in uv.lock.
	nix flake update
	uv lock --upgrade

.PHONY: clean
clean: ## Remove build output and caches (keeps .venv).
	rm -rf build .mypy_cache .pytest_cache .ruff_cache
