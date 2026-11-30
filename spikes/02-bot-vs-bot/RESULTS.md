# Experiment 2: bots on both sides in Checkpoint

Run 2026-11-30 on a stock dedicated server (version 2.4.2.4), `ministry_coop checkpoint`, no humans.

## Result: yes, bot-vs-bot Checkpoint runs unattended

Recipe, from the server console:

```
sv_hibernate_when_empty 0      (on the command line; otherwise an empty server sleeps)
mp_coop_ai_teammates 1         "Use AI Teammate System"
mp_coop_ai_teammate_count 0    "Number of Teammates, 0 to fill lobby"
ins_bot_add                    \ the first bots unstick PREGAME; after that the AI-teammate
ins_bot_add_t2                 / system fills security up to mp_coop_lobbysize (6)
```

`ins_bot_quota` alone does nothing during pregame. After the first bots join, the game goes
PREGAME → STARTGAME → PREROUND. The first round needed `mp_waitingforplayers_cancel 1` +
`mp_restartround 1` to leave PREROUND; after that rounds cycle on their own
(PREROUND → RND_RUNNING → POSTROUND → ...).

Observed over ~20 minutes: 3 rounds, all won by the insurgents; 16 insurgent kills vs 10 security.
Security bots path toward objectives and fight.

## What the stock logs give us

With `log on` + `sv_logecho 1`:

- `killed` lines: killer, victim, teams, weapon, victim position.
- `Round_Win` per team.
- **Stuck bots**, logged by the engine itself: bot, team, position, duration, and the bot's `path_goal`.
  19 of them in the first rounds. This covers most of the stuck-bot request in tug2#113.

Not logged: objective captures, cache destruction, counterattacks. Whether security bots can
actually take objectives (and how far they get) needs a SourceMod plugin listening to
`controlpoint_captured` / `object_destroyed`, the same instrumentation the bot farm needs anyway.

## Open

- Measure captures (SourceMod plugin).
- Tune for a fair fight: lobby size (`mp_coop_lobbysize` is not changeable at runtime; set on the
  command line), `mp_coop_ai_teammate_handicap` (whether AI teammates raise the enemy count), bot
  difficulty. The goal isn't balance; it's bot runs whose numbers predict human play.
