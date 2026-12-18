Hand-written messages of the puppet protocol (`docs/dev/puppet-protocol.md`), written by this project, not recorded from the game: `requests.jsonl` holds what the plugin POSTs (one request per line), `responses.jsonl` holds brain answers the plugin accepts, and `intent_responses.jsonl` holds brain answers whose commands carry level-0 intents.

`round_log.txt` holds hand-written `mapgen_puppet` lines of a puppet round, in the form the plugin writes them; `tests/build/test_puppet_rack.py` reads its `rack` lines.

`headon_*.txt` are hand-written `mapgen_puppet` lines of the head-on step (`headon_tick`, `stuck` and the step line), one file for each outcome; `tests/build/test_measure_headon.py` reads them.
