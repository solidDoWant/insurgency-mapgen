# Phase 4 acceptance checklist: playtest model

Approved by the owner on 2026-12-03. Agents never add to it; any change needs the owner. The design is `docs/design/phase-4.md`.

Each automated scenario lists its tests on its `Tests:` line, as pytest node IDs (see `scripts/acceptance-scoreboard.py`). An empty `Tests:` line means the scenario is not passing yet. Scenarios that need the corpus, the build service or an LLM pass only on the agents' VM; CI shows them `not run`.

**(O)** marks scenarios the operator verifies on the cluster or in the game. They have no tests and are left out of the count.

**Simulator map**

1. From a compiled fixture map's `.bsp` and `.nav`, the simulator map lists every nav area with its connections, walking costs and resolved visibility (inherited entries applied, attribute 0 removing an area, visible meaning `attribute & 1`, stored as a packed bit matrix in a side file tied to the `.nav`'s sha256), and every stage's spawn zones, spawn points and objective, resolved to nav areas; the same input gives a byte-identical file.
   Tests: `tests/sim/test_map.py::test_every_stage_resolves_spawns_and_objective_to_nav_areas`, `tests/sim/test_map.py::test_every_nav_area_is_listed_with_connections_costs_and_visibility`, `tests/sim/test_map.py::test_same_input_twice_writes_identical_bytes`, `tests/sim/test_map.py::test_fixture_visibility_is_inherited_then_overridden_entry_by_entry`
2. For every stock corpus map, the simulator map builds without errors, every objective and every enabled spawn zone resolves to nav areas with a directed walk from the spawn areas, and line of sight from BSP rays (the Phase 1 collision mesh) agrees with the nav's area visibility on a fixed, seeded sample of area pairs. A stock stage that fails is a listed exception with its reason.
   Tests: `tests/corpus/test_corpus_sim_map.py::test_every_stock_map_builds_and_its_stages_resolve`, `tests/corpus/test_corpus_sim_map.py::test_ray_matrix_builds_and_the_nav_rarely_sees_what_rays_block`, `tests/sim/test_ray_sight.py::test_a_wall_between_two_areas_blocks_the_rays_and_open_ground_does_not`

**Simulator core**

3. The same map, policies and seed give byte-identical round results; different seeds give different rounds. A round gives the same bytes in a batch of 1 and in a batch of 1,000.
   Tests: `tests/sim/test_core.py::test_same_seed_gives_identical_bytes_and_another_seed_differs`, `tests/sim/test_core.py::test_a_round_gives_the_same_bytes_in_a_batch_of_one_and_of_a_thousand`
4. Movement follows the nav graph at the speeds in `navgraph.py`: an agent's time between two areas matches the path length over its speed within 5%, and no agent ever stands outside a nav area (x and y, with the vertical tolerance).
   Tests: `tests/sim/test_core.py::test_arrival_time_is_path_length_over_speed`, `tests/sim/test_core.py::test_no_agent_is_ever_outside_a_nav_area`, `tests/sim/test_core.py::test_an_agent_on_a_ladder_counts_as_inside_the_area_it_leaves`
5. Checkpoint rules: a capture completes in the capture time for the number of attackers in the zone, a cache stage completes when the cache is destroyed, stages advance and spawns move, counterattacks and waves follow the settings profile (the default matches the round servers), and the round ends on the final objective or the time limit.
   Tests: `tests/sim/test_checkpoint.py::test_capture_time_follows_the_number_of_attackers_up_to_the_cap` `tests/sim/test_checkpoint.py::test_a_cache_stage_completes_when_the_cache_is_destroyed` `tests/sim/test_checkpoint.py::test_stages_advance_and_waves_respawn_at_the_new_spawn` `tests/sim/test_checkpoint.py::test_a_counterattack_waits_for_its_delay_before_the_defenders_can_retake_the_zone` `tests/sim/test_checkpoint.py::test_attacker_waves_stop_when_the_configured_count_is_used` `tests/sim/test_checkpoint.py::test_counterattacks_are_off_in_the_default_profile` `tests/sim/test_checkpoint.py::test_the_round_ends_at_the_time_limit` `tests/sim/test_checkpoint.py::test_a_capture_just_before_the_clock_runs_out_gives_the_next_objective_a_full_clock` `tests/sim/test_checkpoint.py::test_a_counterattack_runs_on_its_own_clock_and_the_next_objective_gets_a_full_one`
6. A batch of 1,000 rounds of 15 game minutes (0.1 game second tick, 6 v 6, `ministry_coop`, rays on) runs in under 60 seconds on the VM.
   Tests: `tests/corpus/test_corpus_sim_speed.py::test_a_thousand_rounds_of_fifteen_minutes_run_in_under_a_minute`

**Policies**

7. The scripted policies run through the shared policy interface in the simulator: on every stock map, over 50 simulated rounds, for stages with at least 2 approaches: attackers use at least 2 approaches, each in at least 15% of rounds; the first objective falls in at least 20% of rounds; and defenders spend at least 60% of their alive time within 800 units of the active objective.
   Tests: `tests/corpus/test_corpus_scripted_policies.py::test_scripted_attackers_spread_over_routes_take_the_first_objective_and_defenders_hold_near_it`, `tests/sim/test_scripted.py::test_attackers_use_both_routes_over_many_seeded_rounds`, `tests/sim/test_scripted.py::test_defenders_walk_to_positions_within_the_hold_radius_of_the_objective`, `tests/sim/test_jax_scripted.py::test_groups_pick_their_routes_at_the_python_rates`, `tests/sim/test_jax_scripted.py::test_engaged_attackers_keep_walking_at_the_python_aggression_rate`, `tests/sim/test_jax_scripted.py::test_defenders_hold_within_the_radius_and_pick_and_rotate_at_the_python_rates`

**Puppet players**

8. A round server with `puppets: N` creates N Security puppet players that move, aim and fire under the brain's commands (decided every 0.1 game seconds), and their positions come back in telemetry like any player's.
   Tests: `tests/build/test_puppet_baseline.py::test_exactly_the_requested_puppets_join_security`, `tests/build/test_puppet_baseline.py::test_the_first_brain_commands_arrive_at_the_first_decision_step`, `tests/build/test_puppet_baseline.py::test_every_puppet_moves_aims_and_fires`, `tests/build/test_puppet_baseline.py::test_puppet_positions_are_in_the_telemetry_like_any_player`
   Tests:
9. The same scripted policy drives a puppet in the engine and an agent in the simulator from the same observations to the same commands (a recorded observation stream replays to identical commands).
   Tests: `tests/build/test_puppet_brain.py::test_a_recorded_stream_replays_to_the_commands_the_brain_sent`, `tests/build/test_puppet_brain.py::test_the_brain_gives_the_commands_the_simulator_policy_gives_for_the_same_observations`, `tests/build/test_puppet_brain.py::test_a_tick_for_twenty_five_puppets_is_answered_well_inside_the_plugin_timeout`
10. **(O)** On a stock map, puppet attackers take the first objective in a real round on the build service.

**Calibration**

11. `mapgen sim calibrate` fits the engagement model and policy parameters to engine telemetry (`differential_evolution`, fixed seed, 9 stock maps fitted and 4 held out by a recorded seed) and writes a report with, per map, the EMD between engine and simulator distributions of occupancy, kill locations, lifetimes and time per objective.
    Tests: `tests/sim/test_calibrate.py::test_calibrating_twice_with_the_same_seed_writes_identical_bytes`, `tests/sim/test_calibrate.py::test_a_distribution_has_zero_distance_to_itself`, `tests/sim/test_calibrate.py::test_the_report_names_the_split_the_fit_and_every_map`, `tests/sim/test_calibrate.py::test_simulating_twice_with_the_same_vector_and_seed_gives_identical_bytes`, `tests/sim/test_calibrate.py::test_the_report_header_names_the_stock_defender_policy_and_the_fit_cost`
12. **Phase gate (ranking):** on the 4 held-out stock maps, the simulator's ranking (200 rounds per map) agrees with the engine's (6 puppet rounds per map) on attackers' objectives per round (mean) and time per objective (Kaplan-Meier median, objectives not taken censored at round end), Kendall τ (tau-b) ≥ 0.6 on each, recorded in the calibration report beside the engine-to-engine τ.
    Tests: `tests/corpus/test_corpus_sim_calibration.py::test_the_simulator_ranks_the_held_out_stock_maps_like_the_engine`
13. **(O)** The operator reviews the calibration report: no metric's EMD on a stock map is worse than the spread between two engine runs of the same map by more than the margin the operator sets in the report.

**Generator**

14. `mapgen generate --sim` scores each revision in the simulator first and sends only maps that pass the simulator's thresholds to the engine (a simulator failure is a blocking finding and uses up a revision); with `--sim-shadow` every revision goes to both; the run records both verdicts and the simulator version and thresholds in `gate/streak.json`.
    Tests: `tests/generate/test_sim_screen.py::test_a_revision_that_fails_the_simulator_is_not_sent_to_the_engine`, `tests/generate/test_sim_screen.py::test_a_revision_that_passes_the_simulator_is_sent_and_both_verdicts_are_recorded`, `tests/generate/test_sim_screen.py::test_in_shadow_mode_a_failing_revision_still_goes_to_the_engine_and_both_verdicts_are_recorded`, `tests/generate/test_sim_screen.py::test_the_gate_records_the_verdicts_the_simulator_version_and_the_thresholds_hash`
15. **(O)** Over 20 generated maps run in shadow mode, the simulator's pass/fail agrees with the engine gate's on at least 16.

**Human traces**

16. The trace format (schema version, random per-session ids with no names or SteamIDs, positions at 16 Hz or better, view direction, events) is documented, and a synthetic or operator-recorded fixture trace loads into the same occupancy, kill-location and lifetime distributions the calibration compares.
    Tests: `tests/sim/test_trace.py::test_fixture_matches_the_distributions_of_the_same_events_as_engine_samples`, `tests/sim/test_trace.py::test_identifying_player_field_is_refused`, `tests/sim/test_trace.py::test_out_of_range_value_is_refused`, `tests/sim/test_trace_v2.py::test_v2_fixture_reads_to_the_round_record_of_its_paths`, `tests/sim/test_trace_v2.py::test_identity_key_is_refused_at_any_depth`, `tests/sim/test_trace_v2.py::test_out_of_range_value_is_refused_with_its_path`

**Hierarchical policies**

The design is Part 9 of `docs/design/phase-4.md`.

17. After the scripted policies are split into level 0 (motor control), level 1 (skills) and level 2 (team commander), the same map, settings and seed give the same simulated rounds as before the split: the scenario 7 and 9 tests still pass, and the calibration gives the same results.
    Tests: `tests/sim/test_policy_levels.py::test_the_split_policies_play_the_rounds_recorded_before_the_split`, `tests/sim/test_policy_levels.py::test_a_bot_that_starts_a_stage_while_engaged_draws_its_route_before_its_reaction_in_both_forms`, `tests/sim/test_policy_levels.py::test_the_attack_commander_gives_every_bot_an_assault_role_and_a_route_to_the_objective`, `tests/sim/test_policy_levels.py::test_the_defend_commander_holds_near_the_objective_and_counterattacks_onto_it`, `tests/sim/test_policy_levels.py::test_the_route_skill_waits_for_its_departure_then_walks_and_stops_when_engaged`, `tests/sim/test_policy_levels.py::test_the_go_to_skill_holds_crouched_under_fire_and_moves_upright`, `tests/sim/test_policy_levels.py::test_motor_control_passes_an_intent_through_as_a_command`, `tests/sim/test_jax_scripted.py::test_with_no_draw_that_matters_the_jax_policies_give_the_python_commands`, `tests/sim/test_jax_scripted.py::test_the_jax_policies_play_their_recorded_rounds_and_repeat_their_bytes`, `tests/sim/test_jax_scripted.py::test_a_round_plays_the_same_in_a_batch_of_one_and_of_a_thousand`, `tests/sim/test_jax_layered.py::test_the_jax_layered_policy_captures_the_first_objective_inside_the_core_loop`, `tests/sim/test_jax_layered.py::test_the_jax_layered_policy_gives_the_same_bytes_run_twice_and_in_any_batch_size`
18. Given the same observations, the level-0 primitives and the level-1 skills give the same commands in the simulator and through the puppet brain (a recorded observation stream replays to identical commands).
    Tests: `tests/sim/test_level_skills.py::test_a_recorded_stream_gives_the_same_intents_in_the_simulator_and_the_puppet_brain`, `tests/sim/test_level_skills.py::test_aim_never_reaches_a_target_before_the_reaction_delay`, `tests/sim/test_level_skills.py::test_a_bot_fires_no_sooner_than_the_reaction_time_whatever_its_parameter`, `tests/sim/test_level_skills.py::test_a_skill_never_asks_for_more_than_the_game_speed`, `tests/sim/test_level_skills.py::test_motor_never_moves_faster_than_the_game_speed`, `tests/sim/test_level_skills.py::test_the_same_seed_gives_the_same_bytes_and_decision_timing_noise_follows_the_seed`, `tests/sim/test_level_skills.py::test_the_layered_policy_captures_the_objective_and_repeats_its_bytes`, `tests/build/test_puppet_brain.py::test_a_brain_with_intents_sends_the_layered_policy_s_intents_in_wire_form`, `tests/build/test_puppet_protocol.py::test_the_brain_s_intent_encoder_and_the_plugin_s_parser_agree`, `tests/build/test_puppet_level0.py::test_any_intent_stream_turns_at_most_the_turn_rate_per_tick`, `tests/sim/test_jax_layered.py::test_aim_never_reaches_a_target_before_the_reaction_delay_on_the_jax_motor`, `tests/sim/test_jax_layered.py::test_a_jax_bot_fires_no_sooner_than_the_reaction_time_whatever_its_parameter`, `tests/sim/test_jax_layered.py::test_a_jax_skill_never_asks_for_more_than_the_game_speed`, `tests/sim/test_jax_layered.py::test_the_jax_motor_never_moves_faster_than_the_game_speed`, `tests/sim/test_jax_layered.py::test_aim_turns_no_faster_than_the_turn_rate_on_the_jax_motor`
19. Adversarial co-evolution of an attacker and a defender population with the same seed gives byte-identical results, and the run keeps a hall of fame of past champions and a MAP-Elites archive by style (route, aggression, group size).
    Tests: `tests/sim/test_evolve.py::test_the_same_seed_gives_byte_identical_archive_and_hall_of_fame`, `tests/sim/test_evolve.py::test_the_hall_of_fame_keeps_each_generations_champion_and_the_archive_one_genome_per_cell`, `tests/sim/test_evolve.py::test_no_genome_reaches_a_human_likeness_limit`
20. On a generated map, the per-map exploit search starts from the archive, finishes within its time budget of 2 to 5 minutes, and reports its four findings (attackers win too easily, defenders always hold, most kills at or near spawn zones, the outcome depends on one sight line or route) in shadow mode, where the findings do not block the map.
    Tests: `tests/sim/test_exploit.py::test_the_search_reports_the_four_findings_in_shadow_mode_with_a_schema_version`, `tests/sim/test_exploit.py::test_the_search_starts_from_the_archives_fittest_genomes`, `tests/sim/test_exploit.py::test_one_route_that_decides_every_round_fires_the_route_finding`, `tests/sim/test_exploit.py::test_the_same_seed_gives_the_same_bytes`, `tests/generate/test_exploit_shadow.py::test_the_findings_are_recorded_and_the_map_still_passes`
21. **(O)** A confirmation run replays a map's top strategies with puppets in the engine, using the same level-1 and level-2 code, and its report compares the engine results with the simulator results for each strategy.

**Explosives, the JAX spike, the curriculum and training**

The design is Part 10 of `docs/design/phase-4.md`.

22. **(O)** Given the core step ported to JAX, when the spike runs today's NumPy simulator and the JAX port at the same settings, the spike report gives rounds per minute on the CPU (8 threads) and on the RTX 4090, the batch size at which the GPU saturates, and a go or no-go by the rule "go if the GPU gives at least 10 times the rounds per minute of today's simulator".
    Tests:
23. Given a fixture map, the simulator builds per-map explosive tables (blast exposure per area from a radius plus line of sight, and throw reachability between areas); a smoke grenade blocks sight between areas behind its mask for its duration and not after it; a launcher destroys a cache from a sight line within its range and not from beyond it; the fixed explosive facts are numbers with their game file and key; and the speed test reports the speed cost of explosives.
    Tests: `tests/sim/test_explosives.py::test_a_blast_reaches_areas_in_the_radius_that_it_sees`, `tests/sim/test_explosives.py::test_a_blast_does_not_reach_areas_beyond_the_radius_even_in_sight`, `tests/sim/test_explosives.py::test_a_wall_keeps_the_blast_from_an_area_inside_the_radius`, `tests/sim/test_explosives.py::test_a_throw_reaches_an_area_in_range_with_a_clear_arc`, `tests/sim/test_explosives.py::test_a_throw_does_not_reach_an_area_beyond_the_throw_range`, `tests/sim/test_explosives.py::test_a_tall_wall_stops_a_throw_and_a_low_wall_stops_only_the_flat_arc`, `tests/sim/test_explosives.py::test_the_tables_are_the_same_bytes_twice`, `tests/sim/test_explosives.py::test_every_fact_names_its_theater_file_and_key`
24. **(O)** For each curriculum stage, the stage's exam runs a checkpoint against the frozen scripted benchmarks on hold-out scenarios and maps that training never used, and the stage passes only when its exam scores improve over the warm-start checkpoint (level 0: hit rate on moving targets within human limits and path-following error; level 1: win rate against the scripted benchmark and Elo against frozen past checkpoints; level 2: objective success against fixed defender benchmarks).
    Tests:
25. **(O)** While a training run is in progress, `trainer dashboard <run dir>` serves a local page that shows the curriculum stage, exam scores, Elo against the benchmarks, learning curves, rounds per minute, worker count, the list of checkpoints and the replays, and each checkpoint has a progress card with its stage, its exam results in plain words and links to its recordings.
    Tests:
26. **(O)** A chosen checkpoint drives the puppets in a real round in the engine, and the run gives an animated top-down replay (MP4 or GIF) of the simulator and the engine telemetry in the same view, and a SourceTV demo that plays in the game client; neither recording is in git.
    Tests:
Scenario 27 was removed by the owner on 2026-12-05: training runs only on the owner's GPU in WSL2, so there is no CPU simulator worker. The number stays reserved.
28. Given a scenario with a feature flag off (explosives of a type, respawns, counterattacks, objectives, smoke, flash, teammates or loadout variety), the simulator run has none of that feature; and a stage's exam runs with the same flags as that stage's training.
    Tests:
29. Given the game's class kits as numbers with their game file and key, sampled loadouts follow the class-kit distribution; each agent's observation holds its loadout (weapon class and stats, optics, secondary, explosives and count, armour); and changing the loadout changes the engagement model's result.
    Tests:
30. Given a training run, the run folder holds `config.yaml`, checkpoints, `metrics.jsonl`, exam results and replays and nothing else is needed to read it; and the dashboard page written from the folder opens as a plain HTML file without a server.
    Tests: `tests/report/test_dashboard.py::test_page_names_checkpoints_and_links_replays`, `tests/report/test_dashboard.py::test_page_needs_no_server_or_network`, `tests/report/test_dashboard.py::test_text_from_the_folder_is_escaped`
31. **(O)** Given a sampled loadout, the puppets in the engine get that kit through `inventory` commands, and the engine round shows the same weapons, optics, explosives and armour as the simulator's loadout.
    Tests:
32. In the simulator, magazines, reloads and limited explosives count down: a weapon fires only while its magazine has rounds, a reload takes its reload time and refills the magazine from the reserve, and a thrown or fired explosive reduces the agent's count. A resupply zone, with its cooldown, refreshes health and ammo and applies pending kit changes.
    Tests:
33. In the simulator, the level-2 class mix respects the class and squad slot limits, the level-1 kit choice stays within the class's supply points, and a kit change applies only at respawn or at a resupply.
    Tests:
34. The game-mechanics inventory (`docs/design/game-mechanics.md`) lists each mechanic with its source and an in, later or out decision, and the `round-server` and `owner-server` profiles follow it.
    Tests: `tests/sim/test_mechanics_inventory.py::test_every_mechanic_row_has_a_source_and_a_decision`, `tests/sim/test_mechanics_inventory.py::test_profiles_follow_the_settings_profile_table`
35. **(O)** The trainer runs on the owner's WSL2 Ubuntu with JAX and CUDA (started with `run.sh` and a configuration file), and gives rounds per minute on the owner's GPU in its first report.
    Tests:
