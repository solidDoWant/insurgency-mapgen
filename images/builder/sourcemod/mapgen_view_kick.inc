// The free burst of the measurement mode (mapgen_measure.inc): whether a puppet keeps the view kick of its own
// shots. With mapgen_puppet_measure_burst_free 1, a burst try (mapgen_puppet_measure_burst) aims at its wall only
// until its first round. From then on each command starts from the view the game left the puppet with, as
// OnPlayerRunCmd does for a puppet that aims at nothing, so whatever the game adds to the view stays in it.
//
// The view is read at the start of each command, before the plugin writes it back: it then holds all that the
// command before and the end of its tick did to it. The try goes on for VIEW_KICK_WATCH_SECONDS after its last round,
// to show whether the view comes back. The line formats are the contract with mapgen.build.view_kick
// (docs/dev/puppet-protocol.md, "View kick lines").

// Game seconds the view is watched after the last round of a free burst.
#define VIEW_KICK_WATCH_SECONDS 0.5

ConVar g_measureBurstFree;
// The view the last aimed command sent, the samples the running try logged, and the last tick it logged.
float g_viewKickFrom[3];
int g_viewKickSamples = 0;
int g_viewKickTick = 0;

void ViewKickCreateConVars()
{
    g_measureBurstFree = CreateConVar("mapgen_puppet_measure_burst_free", "0", "1: a burst try of mapgen_puppet_measure_burst does not steer after its first round, and logs the view on every tick until 0.5 seconds after its last round", _, true, 0.0, true, 1.0);
}

// Whether try `t` is a burst that does not steer after its first round.
bool ViewKickTry(int t)
{
    return g_tryBurst[t] && g_measureBurstFree.BoolValue;
}

// The view of a command of a free burst: `angles` (the view toward the wall) until the first round has left the
// gun, then the view the game holds, which it also logs.
void ViewKickView(int client, float angles[3])
{
    int t = g_measureTry;
    if (!ViewKickTry(t))
    {
        return;
    }
    if (g_measureState != MEASURE_ACT || g_measureShots == 0)
    {
        g_viewKickFrom = angles;
        g_viewKickSamples = 0;
        g_viewKickTick = GetGameTickCount();
        return;
    }
    if (g_viewKickSamples == 0)
    {
        // The view of the command that fired the first round, before any kick.
        ViewKickLog(client, 0, g_viewKickTick, g_viewKickFrom);
    }
    GetClientEyeAngles(client, angles);
    g_viewKickTick = GetGameTickCount();
    ViewKickLog(client, g_measureShots, g_viewKickTick, angles);
}

// One sample: its number in the try, the rounds fired before it, the tick, the view, and whether the game counts the
// puppet as a bot (FL_FAKECLIENT, which CBasePlayer::IsBot reads).
void ViewKickLog(int client, int rounds, int tick, const float view[3])
{
    LogToGame("mapgen_puppet view_kick weapon=%s try=%d sample=%d rounds=%d tick=%d view=%.4f,%.4f fake=%d",
        g_tryWeapon[g_measureTry], g_measureTry, g_viewKickSamples, rounds, tick, view[0], view[1],
        (GetEntityFlags(client) & FL_FAKECLIENT) != 0);
    g_viewKickSamples++;
}

// Whether the running try still watches the view after its last round.
bool ViewKickWatching()
{
    return ViewKickTry(g_measureTry) && GetGameTime() - g_rangeLastShot < VIEW_KICK_WATCH_SECONDS;
}

// The last line of a free burst: a try without it was cut short, and the reader leaves it out.
void ViewKickEnd()
{
    if (ViewKickTry(g_measureTry))
    {
        LogToGame("mapgen_puppet view_kick_end weapon=%s try=%d samples=%d rounds=%d", g_tryWeapon[g_measureTry],
            g_measureTry, g_viewKickSamples, g_measureShots);
    }
}
