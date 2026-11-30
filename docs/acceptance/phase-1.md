# Phase 1 acceptance checklist: measure

Owner-approved and frozen. Agents never add to it. The scenarios are SPEC.md's Phase 1 checklist, word for word. Only the owner changes them, in both places at once.

Each automated scenario lists its tests on its `Tests:` line, as pytest node IDs (`` `tests/path/test_file.py::test_name` ``, see `scripts/acceptance-scoreboard.py`). An empty `Tests:` line means the scenario is not passing yet. `make scoreboard` reads these lines, and CI's test guard fails a pull request that deletes, unlists or skips a test named here. Scenarios that run on the corpus pass only on the agents' VM: CI has no game files, so they show `not run` there.

**(O)** marks scenarios the operator verifies in the game or on the cluster. They have no tests and are left out of the count.

**Corpus and models**

1. `mapgen corpus import <game dir> <out>` builds the corpus for all 13 maps with a manifest (same layout as the operator's), and a second run on the same install produces identical output.
   Tests: `tests/corpus/test_corpus_import.py::test_import_writes_each_checkpoint_maps_files_and_a_manifest` `tests/corpus/test_corpus_import.py::test_a_map_without_its_own_nav_gets_the_base_maps_nav_and_the_manifest_says_so` `tests/corpus/test_corpus_import.py::test_a_second_import_of_the_same_install_is_byte_identical` `tests/corpus/test_corpus_import.py::test_import_copies_the_static_prop_models_and_lists_them_in_the_manifest` `tests/corpus/test_corpus_import.py::test_sightlines_on_an_imported_corpus_see_the_props_physics_models`
2. For each corpus map, the map-script reader returns the attacking team, the ordered objective list and the spawn zone per stage exactly as written in the script.
   Tests: `tests/model/test_mapscript.py::test_corpus_scripts_match_their_text`
3. For each corpus map, the BSP reader lists every spawn zone (with its team and enabled state), spawn point, control point, capture zone and cache, with positions and bounds.
   Tests: `tests/model/test_bsp_entities.py::test_corpus_bsps_list_every_checkpoint_entity_with_world_bounds`
4. Script-placed entities (ministry_coop's caches) appear in the map model with the script's positions, marked as script-placed.
   Tests: `tests/model/test_bsp_entities.py::test_ministry_caches_come_from_the_script`
5. The nav reader loads every shipped corpus nav file and every fixture nav. Area count, connection count and ladder count match the file, and the reader round-trips a fixture without loss.
   Tests: `tests/corpus/test_corpus_nav.py::test_corpus_navs_match_their_declared_counts_and_link_existing_areas` `tests/corpus/test_corpus_nav.py::test_corpus_navs_round_trip_byte_for_byte` `tests/model/test_nav.py::test_reading_and_writing_a_nav_gives_back_the_same_bytes` `tests/model/test_nav.py::test_any_written_mesh_reads_back_to_the_same_bytes` `tests/model/test_nav.py::test_an_area_exposes_every_field_of_the_file`
6. For each corpus map, the objective graph gives every stage in order: objective position, capture zone or cache, and attacker and defender spawn zones, each resolved to nav areas.
   Tests: `tests/corpus/test_objectives_corpus.py::test_every_corpus_stage_resolves_its_objective_and_spawn_zones_to_nav_areas` `tests/model/test_objectives.py::test_objectives_analyzer_writes_the_fixture_stages_through_the_framework`
7. **(O)** For three maps the operator picks, the objective order and spawn zones match what happens in a bot round on the server.
   The operator verifies this in the game or on the cluster. It has no automated test.

**Analyzers** (each writes JSON with a schema version, and runs on every corpus map)

8. Routes: walking distance and estimated travel time from the attacker spawn to each objective, per stage.
   Tests: `tests/analyze/test_routes.py::test_fixture_routes_match_hand_measured_lengths` `tests/analyze/test_routes.py::test_route_starts_at_the_nearest_source_and_ends_at_the_nearest_target` `tests/analyze/test_routes.py::test_route_is_by_distance_and_reports_the_time_along_that_path`
9. Routes: the number of distinct approaches to each objective (paths that share no chokepoint), with each approach's path.
   Tests: `tests/analyze/test_approaches.py::test_one_corridor_gives_one_approach_and_the_corridor_as_chokepoint` `tests/analyze/test_approaches.py::test_two_doorways_give_two_approaches_and_no_cut_region` `tests/analyze/test_approaches.py::test_paths_that_share_a_region_are_one_approach` `tests/analyze/test_approaches.py::test_checkpoint_fixture_document_is_stable_and_has_the_second_stage_start_at_the_first_objective`
10. Routes: chokepoints between consecutive objectives, ranked, with their positions.
   Tests: `tests/analyze/test_approaches.py::test_a_share_below_half_is_not_a_chokepoint` `tests/analyze/test_approaches.py::test_only_shortest_walks_count_toward_the_share` `tests/analyze/test_approaches.py::test_one_corridor_gives_one_approach_and_the_corridor_as_chokepoint`
11. Sightlines: distribution of sightline lengths from sampled standing eye positions, ray-cast against the world's collision geometry.
   Tests: `tests/analyze/test_sightlines.py::test_a_wall_blocks_the_pairs_it_stands_between` `tests/analyze/test_sightlines.py::test_checkpoint_fixture_document_has_the_distribution_and_is_deterministic` `tests/analyze/test_sightlines.py::test_eye_samples_inside_solid_are_skipped_and_counted_not_moved` `tests/corpus/test_objectives_corpus.py::test_every_corpus_map_has_sightline_samples_and_a_share_of_skipped_ones` `tests/analyze/test_sightlines.py::test_a_budget_below_the_pair_count_samples_by_seed_and_each_pair_counts_for_more` `tests/geometry/test_collision_fixtures.py::test_fixture_walls_block_and_doorways_do_not` `tests/corpus/test_collision_corpus.py::test_known_walls_block_and_known_doorways_do_not` `tests/corpus/test_collision_corpus.py::test_every_displacement_reads_and_stays_within_its_face_bounds` `tests/geometry/test_phy.py::test_a_solid_prop_with_a_physics_model_blocks_sight` `tests/geometry/test_phy.py::test_props_that_do_not_collide_are_left_out` `tests/geometry/test_phy.py::test_out_of_range_counts_and_offsets_are_rejected` `tests/geometry/test_phy.py::test_a_truncated_file_is_rejected` `tests/analyze/test_prop_collision.py::test_sight_analyzers_see_props_only_with_their_physics_models`
12. Sightlines: long open lanes (sightlines above a threshold that cross an approach) listed with endpoints.
   Tests: `tests/analyze/test_sightlines.py::test_a_lane_needs_the_threshold_length_and_an_approach_crossing` `tests/analyze/test_sightlines.py::test_segments_crossing_a_polyline_seen_from_above`
13. Exposure: for each approach, the share of its length visible from defender positions near the objective, and the share with crouch or full cover within reach.
   Tests: `tests/analyze/test_exposure.py::test_the_open_approach_scores_higher_exposure_than_the_covered_one` `tests/analyze/test_exposure.py::test_a_low_wall_gives_crouch_cover_not_full_cover` `tests/analyze/test_exposure.py::test_a_step_in_view_has_cover_when_a_hidden_spot_is_within_reach` `tests/analyze/test_exposure.py::test_checkpoint_fixture_document_is_deterministic` `tests/corpus/test_objectives_corpus.py::test_every_corpus_approach_has_exposure_and_cover_shares`
14. Spawn safety: shortest line of sight and shortest walk from each active spawn zone to space the enemy can reach, per stage.
   Tests: `tests/analyze/test_spawn_safety.py::test_checkpoint_fixture_reports_both_teams_per_stage_and_is_deterministic`, `tests/analyze/test_spawn_safety.py::test_wall_hides_the_spawn_point_and_open_gap_flags_it`, `tests/analyze/test_spawn_safety.py::test_block_zone_areas_are_not_enemy_reachable_and_cut_the_sightline_origin`, `tests/corpus/test_objectives_corpus.py::test_every_corpus_stage_has_spawn_safety_for_both_teams`
15. Objective profile: capture zone or cache footprint, number of entrances, and the defender positions that see the objective.
   Tests: `tests/corpus/test_objective_profile_corpus.py::test_every_corpus_objective_has_a_footprint_entrances_and_defender_positions` `tests/analyze/test_objective_profile.py::test_objective_profile_runs_on_the_fixture_through_the_framework` `tests/analyze/test_objective_profile.py::test_cache_entrances_count_the_room_within_400_units_of_walking`
16. Limits: each BSP lump and entity limit as percent used, with the largest contributors.
   Tests: `tests/corpus/test_analyzers_corpus.py::test_bsp_limits_report_every_lump_and_a_ten_entry_top_list`
17. Bot-log ingest: a server log the operator supplies becomes kill, death and stuck-event points in map coordinates, with the stage each happened in.
   Tests: `tests/botlog/test_botlog.py::test_committed_logs_parse_and_output_is_deterministic_and_plannable`, `tests/botlog/test_botlog.py::test_stages_file_decides_the_stage_over_position`, `tests/botlog/test_botlog.py::test_without_stages_file_the_nearest_objective_decides`, `tests/botlog/test_botlog.py::test_malformed_and_truncated_lines_are_counted_and_skipped`, `tests/corpus/test_botlog_corpus.py::test_botlog_command_writes_staged_events_for_a_committed_log`

**Corpus ranges and reports**

18. `mapgen corpus metrics` writes the spread (min, quartiles, max) of every metric across the 13 maps.
   Tests: `tests/analyze/test_ranges.py::test_cli_writes_ranges_for_every_corpus_map`, `tests/analyze/test_ranges.py::test_ranges_hold_min_quartiles_median_max_and_holders`
19. Each map has a plan view (top-down PNG) with layers for nav areas, objectives and spawn zones, routes, chokepoints, long lanes, and (when given) bot-log points.
   Tests: `tests/report/test_plan.py::test_one_png_per_stage_with_areas_and_objective_outline`, `tests/report/test_plan.py::test_events_are_added_as_a_layer_and_only_for_their_stage`, `tests/report/test_plan.py::test_plan_is_byte_identical_across_runs`, `tests/report/test_plan.py::test_floors_at_different_heights_get_different_shades`
20. **(O)** For three maps, the plan view's objective and spawn positions line up with the game's own overview of the same map.
   The operator verifies this in the game or on the cluster. It has no automated test.
21. Each map has an HTML report: plan views, every metric, and where the map falls in the corpus range for each.
   Tests: `tests/report/test_html.py::test_report_has_plan_view_every_metric_and_corpus_range`, `tests/report/test_html.py::test_commands_write_the_report_and_the_index`, `tests/report/test_html.py::test_pages_are_byte_identical_across_runs`
22. An index page lists all 13 maps with their headline metrics side by side.
   Tests: `tests/report/test_html.py::test_index_lists_every_map_with_headline_metrics_and_links`
23. **(O)** On ministry_coop, the stuck events from a bot round on the generated nav (Phase 0) and on the shipped nav plot where the operator saw them; the report shows the difference.
   The operator verifies this in the game or on the cluster. It has no automated test.
24. The full corpus run (all analyzers, all 13 maps, reports) finishes in under 30 minutes on the agents' VM.
   Tests: `tests/corpus/test_corpus_run.py::test_corpus_run_writes_every_output_and_is_byte_identical_across_runs`
25. Every analyzer gives byte-identical JSON on two runs.
   Tests: `tests/analyze/test_framework.py::test_analyzer_output_is_byte_identical_across_runs` `tests/analyze/test_framework.py::test_analyzer_with_analyzer_inputs_is_byte_identical_across_runs` `tests/corpus/test_analyzers_corpus.py::test_every_analyzer_gives_byte_identical_json_on_two_runs`
