// The magazine sequence of the measurement mode: the rounds of every carried magazine after each reload
// of a fixed pattern, with and without a weapon upgrade. The line format is the contract with
// mapgen.build.measure_sequence (docs/dev/puppet-protocol.md, "Measurement lines").
//
// mapgen_puppet_measure_steps names the step magazine_sequence; the weapon is the first of
// mapgen_puppet_measure_weapons. The step has one try with no upgrade, then one try for each theater
// upgrade name of mapgen_puppet_measure_sequence_upgrades, in that order. Each try stands at measure_reload,
// strips the puppet, gives the weapon and switches to it, as a reload try does. Once the weapon is idle the
// try installs its upgrade on the active weapon with the game's give_upgrade command, which takes a theater
// upgrade name (the ConCommand give_upgrade runs CC_Install_Weapon_Upgrade at 0x6c7970 of server_srv.so,
// sha256 5d7fa54153211d0e850092d2d430b94f24fad6a2df38d77d7d851fde1f67b483, which finds the name in the
// theater's upgrade table and calls CINSWeapon::InstallWeaponUpgrade; its usage text names it
// install_weapon_upgrade, but no command has that name). It runs only with sv_cheats on, and the server runs
// a command a client sends only with FCVAR_GAMEDLL_FOR_REMOTE_CLIENTS, so the try sets both for that one
// command and puts them back, as the damage tries do for give_gear. The upgrade holds when the weapon has
// one more filled entry of m_upgradeSlots than before (an empty entry is 0 or 255, the 8-bit marker tug2's
// gg2_stats2.sp skips); otherwise the try fails with unknown_upgrade, the game's answer to a name it does
// not have or a weapon that does not take it. The engine check refuses an unknown name before the round
// server starts, so the failure line shows only a weapon that refuses the upgrade.
//
// Then the try fills the reserve and the carried magazines (MeasureFillReserve, MeasureAddMagazines with
// the weapon's magazine size, read after the upgrade). The game creates a player's magazine object of an
// ammo type only on its first use, so a weapon given to a puppet whose kit never held that ammo has none:
// the try first gives MEASURE_ADD_MAGAZINES magazines with the game's CINSPlayer::GiveAmmo, which creates
// the object for an ammo type with AMMO_USE_MAGAZINES. When there is still no object, the ammo uses no
// magazines (a revolver's) and both lists of each line are no_magazines. and plays mapgen_puppet_measure_sequence_pattern:
// comma-separated entries, "fire N" or "reload". fire N taps the trigger, a rising edge each time the
// weapon can fire, until the clip dropped N times or the magazine is empty. reload presses reload once the
// weapon is idle and waits until m_bInReload is 0 again with a loaded clip, after it was seen set. Each
// reload writes one magazine_sequence line: the reload's number in the pattern (from 1), the rounds fired
// since the reload before, m_iClip1 at the press and at the end, m_bChamberedRound at the end (-1 when the
// weapon has no such prop), the seconds from the press to the end, and the rounds of each magazine in the
// player's CINSWeaponMagazines list (MeasureReadMagazines, in list order) before the press and at the end.
// A reload that is not seen within MAGAZINE_START_SECONDS fails with no_reload; one that has not ended
// within MEASURE_RELOAD_SECONDS fails with reload_timeout; an object whose list does not read fails with
// unreadable_magazines.

// The most upgrades of one run (the reader's and the engine check's limit) and pattern entries.
#define MAGAZINE_MAX_UPGRADES 7
#define MAGAZINE_MAX_PATTERN 16
#define MAGAZINE_MAX_ROUNDS 200
// A reload press that does not put the weapon in a reload this long after it was refused.
#define MAGAZINE_START_SECONDS 1.0
#define MAGAZINE_UPGRADE_NONE 255

ConVar g_magazineUpgrades;
ConVar g_magazinePattern;
// Whether the weapon of the try has no magazines (MagazineCreate), so its lists are no_magazines.
bool g_magazineNone;
// The upgrade of each try ("none" for the try with none).
char g_tryUpgrade[MEASURE_MAX_TRIES][64];
// The parsed pattern: rounds to fire for a fire entry, 0 for a reload.
int g_magazineEntry[MAGAZINE_MAX_PATTERN];
int g_magazineEntries = 0;
// The running try: the entry it plays, the drops of the clip the entry still waits for, the rounds fired
// since the last reload, the reloads logged, the clip at the press, whether the reload was seen and the
// magazine list read at the press.
int g_magazineAt = 0;
int g_magazineShotsLeft = 0;
int g_magazineFired = 0;
int g_magazineReloads = 0;
int g_magazineClipBefore = 0;
bool g_magazineInReload = false;
char g_magazineBefore[MEASURE_LIST_MAGAZINES * 5 + 1];

void MagazineCreateConVars()
{
    g_magazineUpgrades = CreateConVar("mapgen_puppet_measure_sequence_upgrades", "", "Comma-separated theater upgrade names the magazine_sequence step installs, one per try after a try with none");
    g_magazinePattern = CreateConVar("mapgen_puppet_measure_sequence_pattern", "", "Comma-separated entries the magazine_sequence step plays: \"fire N\" or \"reload\"; empty plans no try");
}

// Parses the pattern ConVar into g_magazineEntry; false (and nothing planned) on an entry it cannot read.
bool MagazineParsePattern()
{
    char text[512];
    char entries[MAGAZINE_MAX_PATTERN + 1][32];
    g_magazinePattern.GetString(text, sizeof(text));
    TrimString(text);
    g_magazineEntries = 0;
    if (text[0] == '\0')
    {
        return false;
    }
    int count = ExplodeString(text, ",", entries, sizeof(entries), sizeof(entries[]));
    if (count > MAGAZINE_MAX_PATTERN)
    {
        LogToGame("mapgen_puppet measure_failed kind=%d reason=pattern_too_long", MEASURE_MAGAZINE_SEQUENCE);
        return false;
    }
    for (int i = 0; i < count; i++)
    {
        TrimString(entries[i]);
        int rounds = 0;
        if (StrContains(entries[i], "fire ") == 0)
        {
            rounds = StringToInt(entries[i][5]);
            if (rounds <= 0 || rounds > MAGAZINE_MAX_ROUNDS)
            {
                LogToGame("mapgen_puppet measure_failed kind=%d reason=bad_pattern", MEASURE_MAGAZINE_SEQUENCE);
                return false;
            }
        }
        else if (!StrEqual(entries[i], "reload"))
        {
            LogToGame("mapgen_puppet measure_failed kind=%d reason=bad_pattern", MEASURE_MAGAZINE_SEQUENCE);
            return false;
        }
        g_magazineEntry[g_magazineEntries++] = rounds;
    }
    return true;
}

// The tries of the magazine_sequence step at `station` with `weapon`: one with no upgrade, then one per
// upgrade name.
void MagazineAddTries(const float station[3], const char[] weapon)
{
    if (weapon[0] == '\0' || !MeasureStepChosen(MEASURE_STEP_MAGAZINE_SEQUENCE) || !MagazineParsePattern())
    {
        return;
    }
    char text[512];
    char names[MAGAZINE_MAX_UPGRADES + 1][64];
    g_magazineUpgrades.GetString(text, sizeof(text));
    int count = text[0] == '\0' ? 0 : ExplodeString(text, ",", names, sizeof(names), sizeof(names[]));
    for (int u = -1; u < count && u < MAGAZINE_MAX_UPGRADES; u++)
    {
        if (u >= 0)
        {
            TrimString(names[u]);
            if (names[u][0] == '\0')
            {
                continue;
            }
        }
        int before = g_measureTries;
        MeasureAdd(MEASURE_MAGAZINE_SEQUENCE, station, 0, 0, weapon);
        if (g_measureTries > before)
        {
            strcopy(g_tryUpgrade[before], sizeof(g_tryUpgrade[]), u < 0 ? "none" : names[u]);
        }
    }
}

// How many entries of `weapon`'s m_upgradeSlots hold an upgrade; -1 when it has no such prop.
int MagazineUpgradeCount(int weapon)
{
    if (!HasEntProp(weapon, Prop_Send, "m_upgradeSlots"))
    {
        return -1;
    }
    int count = 0;
    int slots = GetEntPropArraySize(weapon, Prop_Send, "m_upgradeSlots");
    for (int i = 0; i < slots; i++)
    {
        int id = GetEntProp(weapon, Prop_Send, "m_upgradeSlots", 4, i);
        if (id > 0 && id != MAGAZINE_UPGRADE_NONE)
        {
            count++;
        }
    }
    return count;
}

// Installs upgrade `name` on the puppet's active weapon `weapon`; whether one more upgrade slot is filled.
// Logs the slots filled before and after.
bool MagazineInstall(int client, int weapon, const char[] name)
{
    int before = MagazineUpgradeCount(weapon);
    ConVar cheats = FindConVar("sv_cheats");
    int was = cheats == null ? 0 : cheats.IntValue;
    if (cheats != null)
    {
        cheats.IntValue = 1;
    }
    int flags = GetCommandFlags("give_upgrade");
    if (flags != INVALID_FCVAR_FLAGS)
    {
        SetCommandFlags("give_upgrade", flags | DAMAGE_CLIENT_CAN_RUN);
    }
    FakeClientCommand(client, "give_upgrade %s", name);
    if (flags != INVALID_FCVAR_FLAGS)
    {
        SetCommandFlags("give_upgrade", flags);
    }
    if (cheats != null)
    {
        cheats.IntValue = was;
    }
    int after = MagazineUpgradeCount(weapon);
    LogToGame("mapgen_puppet measure_sequence_upgrade uid=%d weapon=%s upgrade=%s command=%d slots_before=%d slots_after=%d",
        GetClientUserId(client), g_tryWeapon[g_measureTry], name, flags != INVALID_FCVAR_FLAGS, before, after);
    return before >= 0 && after == before + 1;
}

// Whether the puppet has a magazine object of `weapon`'s ammo type. Without one it gives
// MEASURE_ADD_MAGAZINES magazines with the game's CINSPlayer::GiveAmmo, which creates the object only for
// ammo that uses magazines. Without that call it answers true, so an object that is missing then still
// fails the try with unreadable_magazines instead of passing for a weapon with no magazines.
bool MagazineCreate(int client, int weapon)
{
    if (MeasureMagazines(client, weapon) != Address_Null || g_giveAmmo == null)
    {
        return true;
    }
    int type = MeasureAmmoType(client, weapon);
    if (type < 0)
    {
        return true;
    }
    SDKCall(g_giveAmmo, client, MEASURE_ADD_MAGAZINES, type, true);
    bool created = MeasureMagazines(client, weapon) != Address_Null;
    LogToGame("mapgen_puppet measure_sequence_give_ammo uid=%d weapon=%s type=%d magazines=%d",
        GetClientUserId(client), g_tryWeapon[g_measureTry], type, created);
    return created;
}

// m_bChamberedRound of `weapon`: 1 or 0, -1 when the weapon has no such prop.
int MagazineChambered(int weapon)
{
    if (!HasEntProp(weapon, Prop_Send, "m_bChamberedRound"))
    {
        return -1;
    }
    return GetEntProp(weapon, Prop_Send, "m_bChamberedRound") != 0 ? 1 : 0;
}

// One command of a magazine_sequence try. Steps: 0 waits until the weapon is idle, installs the upgrade and
// fills the magazines; 1 starts the next pattern entry; 2 fires; 3 waits to press reload; 4 waits for the
// end of the reload and logs its line.
void MagazineAct(int client, int &buttons, float now, const char[] map, int uid)
{
    int t = g_measureTry;
    int weapon = EntRefToEntIndex(g_measureWeapon);
    if (weapon == INVALID_ENT_REFERENCE)
    {
        MeasureFail(client, "weapon_gone");
        return;
    }
    float elapsed = now - g_measureSince;
    int clip = MeasureClip(weapon);
    if (g_measureStep == 0)
    {
        if (!WeaponReady(weapon) || InReload(weapon))
        {
            if (elapsed >= MEASURE_RELOAD_SECONDS)
            {
                MeasureFail(client, "not_ready");
            }
            return;
        }
        if (!StrEqual(g_tryUpgrade[t], "none") && !MagazineInstall(client, weapon, g_tryUpgrade[t]))
        {
            MeasureFail(client, "unknown_upgrade");
            return;
        }
        g_measureMagazine = MeasureMaxClip(weapon);
        if (g_measureMagazine <= 0)
        {
            MeasureFail(client, "no_max_clip");
            return;
        }
        g_magazineNone = !MagazineCreate(client, weapon);
        MeasureFillReserve(client, weapon);
        MeasureAddMagazines(client, weapon, false);
        g_magazineAt = 0;
        g_magazineFired = 0;
        g_magazineReloads = 0;
        g_measureLastClip = clip;
        g_measureTriggerDown = false;
        g_measureStep = 1;
    }
    if (g_measureStep == 1)
    {
        if (g_magazineAt >= g_magazineEntries)
        {
            MeasureNext(client);
            return;
        }
        g_measureSince = now;
        elapsed = 0.0;
        g_magazineShotsLeft = g_magazineEntry[g_magazineAt];
        g_measureLastClip = clip;
        g_measureStep = g_magazineShotsLeft > 0 ? 2 : 3;
    }
    if (g_measureStep == 2)
    {
        if (clip >= 0 && clip < g_measureLastClip)
        {
            int shots = g_measureLastClip - clip;
            g_magazineShotsLeft -= shots;
            g_magazineFired += shots;
        }
        g_measureLastClip = clip;
        if (g_magazineShotsLeft <= 0 || clip == 0)
        {
            g_magazineAt++;
            g_measureTriggerDown = false;
            g_measureStep = 1;
            return;
        }
        if (elapsed >= MEASURE_DRY_SECONDS)
        {
            MeasureFail(client, "no_shot");
            return;
        }
        // A rising edge of the trigger each time the weapon can fire, so a semi-automatic weapon fires too.
        if (!g_measureTriggerDown && WeaponReady(weapon) && !InReload(weapon))
        {
            buttons |= INS_ATTACK1;
            g_measureTriggerDown = true;
        }
        else
        {
            g_measureTriggerDown = false;
        }
        return;
    }
    if (g_measureStep == 3)
    {
        if (!WeaponReady(weapon) || InReload(weapon))
        {
            if (elapsed >= MEASURE_RELOAD_SECONDS)
            {
                MeasureFail(client, "not_ready");
            }
            return;
        }
        if (g_magazineNone)
        {
            strcopy(g_magazineBefore, sizeof(g_magazineBefore), "no_magazines");
        }
        else if (!MeasureReadMagazines(MeasureMagazines(client, weapon), g_magazineBefore, sizeof(g_magazineBefore)))
        {
            MeasureFail(client, "unreadable_magazines");
            return;
        }
        g_magazineClipBefore = clip;
        g_magazineInReload = false;
        buttons |= INS_RELOAD;
        g_measureSince = now;
        g_measureClipLogAt = now;
        g_measureStep = 4;
        return;
    }
    if (InReload(weapon))
    {
        g_magazineInReload = true;
    }
    if (now >= g_measureClipLogAt)
    {
        MeasureLogClip(client, weapon, elapsed);
        g_measureClipLogAt = now + MEASURE_CLIP_LOG_SECONDS;
    }
    if (!g_magazineInReload && elapsed >= MAGAZINE_START_SECONDS)
    {
        MeasureFail(client, "no_reload");
        return;
    }
    if (g_magazineInReload && !InReload(weapon) && clip > 0)
    {
        char after[MEASURE_LIST_MAGAZINES * 5 + 1];
        if (g_magazineNone)
        {
            strcopy(after, sizeof(after), "no_magazines");
        }
        else if (!MeasureReadMagazines(MeasureMagazines(client, weapon), after, sizeof(after)))
        {
            MeasureFail(client, "unreadable_magazines");
            return;
        }
        g_magazineReloads++;
        LogToGame("mapgen_puppet measure magazine_sequence map=%s uid=%d weapon=%s upgrade=%s reload=%d fired=%d clip_before=%d clip_after=%d chambered=%d seconds=%.3f before=%s after=%s",
            map, uid, g_tryWeapon[t], g_tryUpgrade[t], g_magazineReloads, g_magazineFired, g_magazineClipBefore, clip,
            MagazineChambered(weapon), elapsed, g_magazineBefore, after);
        g_magazineFired = 0;
        g_magazineAt++;
        g_measureStep = 1;
        return;
    }
    if (elapsed >= MEASURE_RELOAD_SECONDS)
    {
        MeasureFail(client, "reload_timeout");
    }
}
