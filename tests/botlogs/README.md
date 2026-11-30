# Bot-round logs

Dedicated-server logs (`log on`, `sv_logecho 1`) from bot rounds on the stock 32-bit Linux server, 2026-11-30, game patch 2.4.2.4. About 12–15 minutes of play each, 6 Security bots against 6 Insurgent bots, counterattacks disabled. Only the server's `L …` log lines are kept. Addresses are replaced with `<address>`, and there are no player names or Steam IDs, only bots.

| File | Map | Nav | Notes |
| --- | --- | --- | --- |
| `ministry_coop-shipped-nav.log` | ministry_coop | shipped | 6 kills, 12 stuck events |
| `ministry_coop-generated-nav.log` | ministry_coop | generated (old generator, `nav_generate` at view distance 1500) | 0 kills, 346 stuck events: bots stuck near their spawn (checklist scenario 23) |
| `embassy_coop-1.log` | embassy_coop | shipped | 7 kills |
| `siege_coop-1.log` | siege_coop | shipped | 9 kills |

Each log has a `.stages` file. No round left stage 1, and the stock server logs no captures, so every event is in the first stage (index 0). Stage numbers in `.stages` files are 0-based indexes, like the `stage` field in the JSON and the plan files (`stage-0.png`). Kill lines carry one position (`at (x, y, z)`); there is no separate killer position.
