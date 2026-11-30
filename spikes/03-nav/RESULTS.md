# Experiment 3: nav mesh generation on a dedicated server

**Question:** can a nav mesh be generated on a dedicated server with nobody connected?

**Answer:** yes, if `nav_max_view_distance` is lowered. As generated, though, the mesh plays much worse than the stock one, so it needs fix-up passes before bot playtests are worth anything.

## Recipe

Start the server on the map with its `.nav` moved aside (`maps/<map>.nav` → `.nav.stock`), then:

```
sv_cheats 1
nav_max_view_distance 1500
nav_generate
```

The run takes about a minute on ministry_coop and ends with `Navigation map '...\maps\<map>.nav' saved.` After that the server reloads the map.

## Findings

| Trial | View distance | Result |
| --- | --- | --- |
| ministry_coop (several runs, 30–540 s after start) | 6000 (Insurgency default) | crash (exit 139) in "Finding encounter spots" |
| embassy_coop | 6000 | crash in the same place |
| embassy_coop | 1500 | saved, 2.8 MB (stock 1.8 MB) |
| ministry_coop | 1500 | saved, 3.4 MB (stock 3.0 MB), ~11,700 areas, visibility lists min 9 / avg 182 / max 650 |

- The crash is most likely the 32-bit process running out of address space while building encounter and visibility data. 1500 is the Source SDK default. Insurgency ships with 6000.
- Ruled out: time since startup, the Steam connection (it also crashes with Steam egress blocked), and adding bots first (that fails: "no navmesh exists").

## Quality check: generated vs stock mesh

Same pod, same map (ministry_coop checkpoint), 4 v 4 bots, about 6 minutes each, after a fresh `map` reload:

| Mesh | Stuck events | Kills |
| --- | --- | --- |
| Generated | 246 | 0 |
| Stock | 35 (31 of them one bot) | 2 |

On the generated mesh every stuck event comes from insurgent bots, packed into one area around (2000..2400, -1000..-600). That looks like their spawn: bots can't find a way out, so the two teams never meet. The likely causes are doors, thin walls or drop-downs that `nav_generate` gets wrong and that the stock mesh fixes by hand.

## Consequences for the design

- The pipeline can produce a nav mesh headlessly, so this doesn't need a game client.
- `nav_generate` output is only a first draft. A fix-up stage is required: diff against connectivity built from the spec (every spawn reaches every objective), plus stuck-event feedback from short bot runs. That matches the "nav fixer" analyzer in the design.
- "Stuck" log events (and their positions) are a good automatic mesh-quality signal. A generated map shouldn't go to longer bot playtests until its stuck rate is near the stock baseline (about 6 per minute with 8 bots, mostly from one bot).
- Next: diff the generated and stock `ministry_coop.nav` around the insurgent spawn to see what the hand edits fix. tug2's nav parser (v16) can read both.

## Later: the Windows x64 server under Wine (2026-11-30)

The dedicated server install (app 237410, anonymous) also contains `srcds_x64.exe` and `bin/x64/`. It runs under Ubuntu's Wine 9.0 (the `compile` image works), which removes the 32-bit limits:

- `nav_generate` at Insurgency's default `nav_max_view_distance 6000` finished on contact_coop: visibility lists min 2, avg 339, max 1557. The 32-bit Linux server crashes there.
- It must run in GUI mode on Xvfb. With `-console`, Wine's console input crashes it (`CTextConsoleWin32::GetLine: !GetNumberOfConsoleInputEvents`, then a null write), and a pseudo-terminal doesn't help.
- Without a console, control it over RCON: `-usercon +rcon_password <pw>`, then the Source RCON protocol on TCP 27015. Commands given as `+args` after `+map` did not run.
- SourceMod has a known bug on x64 (alliedmodders/sourcemod#2370), the reason tug2 moved off this setup. That matters for telemetry plugins, not for nav generation.

Also found: when `<map>.nav` is missing, the game loads the base map's nav (contact_coop uses `contact.nav`), and `nav_generate` saves under the base name too.

