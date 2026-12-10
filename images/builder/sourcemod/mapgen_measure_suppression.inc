// The suppression tries of the measurement mode (mapgen_measure.inc): the rise of a player's suppression
// level from one bullet that passes it, how the level falls again, and the spread of a shot at a held
// level. The line format is the contract with mapgen.build.measure_suppression
// (docs/dev/puppet-protocol.md, "Measurement lines"). The step is apart from the cache step and uses
// none of its state.
//
// Work in progress: this file holds the level's place in the player and the helpers that read and hold
// it. The step itself (the tries, the target puppet and the lines) is not written yet, and
// mapgen_puppet.sp does not include this file.
//
// - Level: the game keeps the level as a float in the player with no send prop or datamap name. The
//   plugin reads and writes it at SUPPRESSION_LEVEL_OFFSET. Before the first try, SuppressionProbe writes
//   SUPPRESSION_PROBE_LEVEL there with no hold time and makes sure that the value falls within
//   SUPPRESSION_PROBE_SECONDS and stays from 0 to 100, as the game's update does to the level. Another
//   float at that place would not fall by itself, so the step then fails with level_field instead of
//   logging wrong values.
// - Hold time: a bullet adds no hold time, but other sources do. The plugin writes 0 at
//   SUPPRESSION_HOLD_OFFSET before each try, so that a try starts with the level free to fall.
// - Target: suppression counts only for players of the other team (the game tests no teammate), so the
//   target is a living puppet on the Insurgent side, unlike the damage step's teammate target.
// - Bullet path: the plugin reads where each bullet struck the aim wall behind the target from the
//   wall's damage position (mapgen_bullet.inc). The line from the shooter's eye to that point is the
//   bullet's path, so the plugin can take the real miss distance from the target's eye.
//
// server_srv.so, sha256 5d7fa54153211d0e850092d2d430b94f24fad6a2df38d77d7d851fde1f67b483:
// CINSPlayer::GetSuppression 0x2853d0 reads the level at 0x1da8; CINSPlayer::IncrementSuppression
// 0x286b20 writes it at 0x286c24 and adds to the hold time at 0x1db0 (0x286be8 to 0x286bf8);
// CINSPlayer::ResetSuppression 0x2853e0 clears both.

#define SUPPRESSION_LEVEL_OFFSET 0x1da8
#define SUPPRESSION_HOLD_OFFSET 0x1db0
#define SUPPRESSION_MAX_LEVEL 100.0
#define SUPPRESSION_PROBE_LEVEL 50.0
#define SUPPRESSION_PROBE_SECONDS 1.0

// The suppression level of `client`.
float SuppressionLevel(int client)
{
    return GetEntDataFloat(client, SUPPRESSION_LEVEL_OFFSET);
}

// Sets the suppression level of `client` and clears its hold time, so the level falls from there.
void SuppressionSetLevel(int client, float level)
{
    SetEntDataFloat(client, SUPPRESSION_LEVEL_OFFSET, level);
    SetEntDataFloat(client, SUPPRESSION_HOLD_OFFSET, 0.0);
}

// Whether a level that SuppressionProbeStart set at `since` behaves as the game's suppression level at
// `now`: it stays from 0 to 100 and has fallen below the probe level within SUPPRESSION_PROBE_SECONDS.
// `done` is set once the probe can decide.
bool SuppressionProbeOk(int client, float since, float now, bool &done)
{
    float level = SuppressionLevel(client);
    if (level < 0.0 || level > SUPPRESSION_MAX_LEVEL)
    {
        done = true;
        return false;
    }
    if (level < SUPPRESSION_PROBE_LEVEL)
    {
        done = true;
        return true;
    }
    done = now - since > SUPPRESSION_PROBE_SECONDS;
    return false;
}

void SuppressionProbeStart(int client)
{
    SuppressionSetLevel(client, SUPPRESSION_PROBE_LEVEL);
}
