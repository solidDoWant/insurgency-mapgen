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

// The carried magazines of `weapon` that hold a round and load into it, without the one in the gun. The game keeps the
// magazines of a gun that the player gave away, by ammunition type. One of the same type that holds more rounds than this
// gun takes does not load (measured: an MP5 picked up with only Sterling magazines). A gun whose ammunition has no
// magazine list (one that loads round by round) counts its loose rounds. -1 when neither can be read.
int SpareMagazines(int client, int weapon)
{
    char list[MEASURE_LIST_MAGAZINES * 5 + 1];
    if (!MeasureReadMagazines(MeasureMagazines(client, weapon), list, sizeof(list)))
    {
        return MeasureReserve(client, weapon);
    }
    char rounds[MEASURE_LIST_MAGAZINES][5];
    int count = ExplodeString(list, "_", rounds, sizeof(rounds), sizeof(rounds[]));
    int size = MeasureMaxClip(weapon);
    int full = 0;
    for (int i = 0; i < count; i++)
    {
        int holds = StringToInt(rounds[i]);
        full += holds > 0 && (size <= 0 || holds <= size) ? 1 : 0;
    }
    return full;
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

// The reload-press tries of the measurement mode: what another input does to a running magazine reload,
// and what a throw or a reload does to a sprint. They live in this file because the build service takes
// a plugin upload of a fixed number of files. The line formats are the contract with
// mapgen.build.measure_reload_press (docs/dev/puppet-protocol.md, "Measurement lines").
//
// Each try gets its weapon as a reload try does (strip, give, switch). The gun tries fill the reserve and
// the carried magazines, tap fire once so the magazine is not full, and wait until the weapon is idle.
// - reload_fire (each weapon, at measure_reload): presses reload, then RELOAD_PRESS_DELAYS seconds later
//   presses fire and holds it until the first weapon_fire event of the puppet.
// - reload_throw (each weapon, at measure_reload): the puppet also owns the first throwable of
//   mapgen_puppet_measure_grenades, given before the gun. It presses reload, then RELOAD_PRESS_DELAYS
//   seconds later switches to the throwable (the switch every measuring switch makes, again every
//   MEASURE_SWITCH_SECONDS until the throwable is active) and taps fire while the throwable is active,
//   until the game's grenade_thrown event.
// - sprint_throw (each throwable, at measure_slide): sprints (forward and sprint held) for
//   RELOAD_PRESS_SPRINT seconds, then taps fire while still sprinting until grenade_thrown, and sprints
//   RELOAD_PRESS_AFTER seconds more.
// - sprint_reload (each weapon, at measure_slide): sprints for RELOAD_PRESS_SPRINT seconds, then presses
//   reload while still sprinting and sprints until the reload ends.
// - sprint_release_throw (each throwable, at measure_slide): sprints for RELOAD_PRESS_SPRINT seconds, lets
//   go of sprint and walks on, and presses fire once RELEASE_THROW_DELAYS seconds later. It does not press
//   again, so a refused press shows as a try with no throw.
// - underbarrel_reload (each rifle of UNDERBARREL_HOSTS, at measure_slide): installs the underbarrel
//   upgrade on the rifle, which the puppet left one round short, switches to the launcher, fires it, presses
//   reload and taps fire until the launcher fires again. The rifle's own magazine tells whether the reload
//   was the rifle's.
// A try watches for at most RELOAD_PRESS_LIMIT seconds after its press; what did not happen by then is
// logged as -1 (or 0). A reload ends in the first command that sees m_bInReload at 0 with the clip above
// the lowest clip seen since the reload press.

#define RELOAD_PRESS_TRIES 2
// The seconds from the reload press to the second input: early in and well into a magazine reload,
// whose stock times are 2 to 4 game seconds.
float RELOAD_PRESS_DELAYS[] = {0.5, 1.5};
// The seconds of sprint before the press: the slide tries reach full sprint speed within it.
#define RELOAD_PRESS_SPRINT 1.5
// The seconds of sprint after the release of a sprint throw.
#define RELOAD_PRESS_AFTER 0.5
// The most seconds a try watches after its press. A sprint try runs on along the slide lane: at most
// RELOAD_PRESS_SPRINT + RELOAD_PRESS_LIMIT + RELOAD_PRESS_AFTER seconds at the sprint speed (288 units
// per second), about 1730 units, short of the lane's east wall 2784 units from measure_slide.
#define RELOAD_PRESS_LIMIT 4.0
// The seconds a gun try waits for its tap to leave the magazine short of full.
#define RELOAD_PRESS_TAP_SECONDS 3.0

// The tries of each delay of a sprint_release_throw step and the seconds from the sprint release to the press.
#define RELEASE_THROW_TRIES 10
float RELEASE_THROW_DELAYS[] = {0.0, 0.1, 0.2, 0.3, 0.5};
// The tries of an underbarrel_reload step, and the rifles that take it with the theater upgrade of each.
#define UNDERBARREL_TRIES 3
char UNDERBARREL_HOSTS[][] = {"weapon_m4a1", "weapon_m16a4", "weapon_akm", "weapon_enfield"};
char UNDERBARREL_UPGRADES[][] = {"underbarrel_m203_he", "underbarrel_m203_he", "underbarrel_gp25_he", "underbarrel_rifle_grenade"};
// The running underbarrel_reload try: the launcher, the game time of its first shot and the rifle's clip.
int g_underbarrelLauncher = INVALID_ENT_REFERENCE;
float g_underbarrelShotAt = -1.0;
int g_underbarrelRifleClip = -1;

// The first throwable of mapgen_puppet_measure_grenades, read when the tries are added.
char g_reloadPressGrenadeName[64];
// The planned delay of each try, by try.
float g_tryPressDelay[MEASURE_MAX_TRIES];
// The running try: the throwable of a reload_throw try, the game time of the reload press, of the second
// input, of the throwable becoming active, of the grenade_thrown event, of the reload's start and end
// (-1 before each), the lowest clip since the reload press, whether the weapon was reloading at the
// second input, the speed at the press, the lowest speed since and the speed at the release.
int g_reloadPressGrenade = INVALID_ENT_REFERENCE;
float g_reloadPressAt = -1.0;
float g_reloadPressInputAt = -1.0;
float g_reloadPressActiveAt = -1.0;
float g_reloadPressThrownAt = -1.0;
float g_reloadPressStartAt = -1.0;
float g_reloadPressEndAt = -1.0;
int g_reloadPressLow = 0;
bool g_reloadPressInReload = false;
float g_reloadPressSpeed = 0.0;
float g_reloadPressSpeedLow = 0.0;
float g_reloadPressSpeedThrow = -1.0;

// The weapons a reload try of this run saw load round by round. A round-by-round reload stops at the
// next input by design (the reload_interrupt step measures that), so the reload_fire and reload_throw
// steps skip these weapons.
char g_reloadPressRoundWeapons[MEASURE_MAX_WEAPONS][64];
int g_reloadPressRoundCount = 0;
// The clip rises seen since the reload press of the running try, and the clip of the last command.
int g_reloadPressRises = 0;
int g_reloadPressLastClip = -1;

bool ReloadPressKind(int kind)
{
    return kind == MEASURE_RELOAD_PRESS;
}

bool ReloadPressRoundByRound(const char[] weapon)
{
    for (int i = 0; i < g_reloadPressRoundCount; i++)
    {
        if (StrEqual(g_reloadPressRoundWeapons[i], weapon))
        {
            return true;
        }
    }
    return false;
}

// Notes that `weapon` loads round by round: its clip rose more than once in one reload.
void ReloadPressNoteRoundByRound(const char[] weapon)
{
    if (!ReloadPressRoundByRound(weapon) && g_reloadPressRoundCount < MEASURE_MAX_WEAPONS)
    {
        strcopy(g_reloadPressRoundWeapons[g_reloadPressRoundCount], sizeof(g_reloadPressRoundWeapons[]), weapon);
        g_reloadPressRoundCount++;
    }
}

// Whether try `t` throws a live grenade, so the next try at its station waits until the station is clear
// (GrenadeWaitClear).
bool ReloadPressThrows(int t)
{
    return g_tryKind[t] == MEASURE_RELOAD_PRESS
        && (g_tryVariant[t] == RELOAD_PRESS_THROW || g_tryVariant[t] == RELOAD_PRESS_SPRINT_THROW
            || g_tryVariant[t] == RELOAD_PRESS_RELEASE_THROW);
}

// Whether try `t` is given a throwable as its weapon.
bool ReloadPressThrowable(int t)
{
    return g_tryKind[t] == MEASURE_RELOAD_PRESS
        && (g_tryVariant[t] == RELOAD_PRESS_SPRINT_THROW || g_tryVariant[t] == RELOAD_PRESS_RELEASE_THROW);
}

void ReloadPressAdd(const float station[3], int press, float delay, const char[] weapon)
{
    int before = g_measureTries;
    MeasureAdd(MEASURE_RELOAD_PRESS, station, 0, press, weapon);
    if (g_measureTries > before)
    {
        g_tryPressDelay[before] = delay;
    }
}

// The gun tries of one weapon.
void ReloadPressAddTries(const char[] weapon)
{
    char list[512];
    char names[MEASURE_MAX_WEAPONS][64];
    g_measureGrenades.GetString(list, sizeof(list));
    ExplodeString(list, ",", names, MEASURE_MAX_WEAPONS, sizeof(names[]));
    TrimString(names[0]);
    strcopy(g_reloadPressGrenadeName, sizeof(g_reloadPressGrenadeName), names[0]);
    float station[3];
    if (MeasureStation("measure_reload", station))
    {
        for (int press = RELOAD_PRESS_FIRE; press <= RELOAD_PRESS_THROW; press++)
        {
            for (int d = 0; d < sizeof(RELOAD_PRESS_DELAYS); d++)
            {
                for (int i = 0; i < RELOAD_PRESS_TRIES; i++)
                {
                    ReloadPressAdd(station, press, RELOAD_PRESS_DELAYS[d], weapon);
                }
            }
        }
    }
    if (MeasureStation("measure_slide", station))
    {
        for (int i = 0; i < RELOAD_PRESS_TRIES; i++)
        {
            ReloadPressAdd(station, RELOAD_PRESS_SPRINT_RELOAD, 0.0, weapon);
        }
        if (UnderbarrelIndex(weapon) >= 0)
        {
            for (int i = 0; i < UNDERBARREL_TRIES; i++)
            {
                ReloadPressAdd(station, RELOAD_PRESS_UNDERBARREL, 0.0, weapon);
            }
        }
    }
}

// The place of `weapon` in UNDERBARREL_HOSTS, or -1.
int UnderbarrelIndex(const char[] weapon)
{
    for (int i = 0; i < sizeof(UNDERBARREL_HOSTS); i++)
    {
        if (StrEqual(UNDERBARREL_HOSTS[i], weapon))
        {
            return i;
        }
    }
    return -1;
}

// The sprint throw and sprint release throw tries of each throwable of mapgen_puppet_measure_grenades.
void ReloadPressAddThrows()
{
    float station[3];
    if (!MeasureStation("measure_slide", station))
    {
        return;
    }
    char list[512];
    char names[MEASURE_MAX_WEAPONS][64];
    g_measureGrenades.GetString(list, sizeof(list));
    int count = ExplodeString(list, ",", names, MEASURE_MAX_WEAPONS, sizeof(names[]));
    for (int w = 0; w < count; w++)
    {
        TrimString(names[w]);
        if (names[w][0] == '\0')
        {
            continue;
        }
        for (int i = 0; i < RELOAD_PRESS_TRIES; i++)
        {
            ReloadPressAdd(station, RELOAD_PRESS_SPRINT_THROW, 0.0, names[w]);
        }
        for (int d = 0; d < sizeof(RELEASE_THROW_DELAYS); d++)
        {
            for (int i = 0; i < RELEASE_THROW_TRIES; i++)
            {
                ReloadPressAdd(station, RELOAD_PRESS_RELEASE_THROW, RELEASE_THROW_DELAYS[d], names[w]);
            }
        }
    }
}

// Gives a reload_throw try its throwable, after the strip and before the gun; false when there is none.
bool ReloadPressGiveGrenade(int client)
{
    g_reloadPressGrenade = INVALID_ENT_REFERENCE;
    if (g_reloadPressGrenadeName[0] == '\0')
    {
        return false;
    }
    int grenade = GivePlayerItem(client, g_reloadPressGrenadeName);
    MeasureLogStep(client, g_reloadPressGrenadeName, "give_grenade", grenade);
    if (grenade == -1)
    {
        return false;
    }
    if (GetEntPropEnt(grenade, Prop_Send, "m_hOwnerEntity") != client)
    {
        EquipPlayerWeapon(client, grenade);
    }
    if (!GrenadeFillReserve(client, grenade))
    {
        return false;
    }
    g_reloadPressGrenade = EntIndexToEntRef(grenade);
    return true;
}

// The measuring puppet's grenade_thrown event during a reload-press try.
void ReloadPressThrown(int client)
{
    if (client != 0 && client == g_measureClient && g_measureState == MEASURE_ACT
        && ReloadPressKind(g_tryKind[g_measureTry]) && g_reloadPressThrownAt < 0.0)
    {
        g_reloadPressThrownAt = GetGameTime();
    }
}

float ReloadPressSince(float at, float from)
{
    return at < 0.0 ? -1.0 : at - from;
}

// Follows the running reload: its start, the lowest clip, the clip rises and its end.
void ReloadPressWatch(int weapon, float now)
{
    int clip = MeasureClip(weapon);
    bool reloading = InReload(weapon);
    if (reloading && g_reloadPressStartAt < 0.0)
    {
        g_reloadPressStartAt = now;
    }
    if (g_reloadPressLastClip >= 0 && clip > g_reloadPressLastClip)
    {
        g_reloadPressRises++;
    }
    if (clip >= 0)
    {
        g_reloadPressLastClip = clip;
    }
    if (clip >= 0 && clip < g_reloadPressLow)
    {
        g_reloadPressLow = clip;
    }
    if (g_reloadPressEndAt < 0.0 && g_reloadPressStartAt >= 0.0 && !reloading && clip > g_reloadPressLow)
    {
        g_reloadPressEndAt = now;
    }
}

// Holds forward and sprint. The puppet moves from the forward move of the command, not from the forward
// button, and MeasureRunCmd zeroes the move before the act runs.
void ReloadPressSprint(int &buttons, float vel[3])
{
    buttons |= INS_FORWARD | INS_SPRINT;
    vel[0] = MOVE_INPUT;
}

// A sprint_release_throw try from the end of the sprint. Step 2 lets go of sprint, step 3 walks until the
// planned delay and presses fire once, step 4 watches for the throw.
void ReleaseThrowAct(int client, int &buttons, float vel[3], float now, const char[] map, int uid)
{
    int t = g_measureTry;
    buttons |= INS_FORWARD;
    vel[0] = MOVE_INPUT;
    if (g_measureStep == 2)
    {
        g_reloadPressAt = now;
        g_measureStep = 3;
    }
    if (g_measureStep == 3)
    {
        if (now - g_reloadPressAt >= g_tryPressDelay[t])
        {
            g_reloadPressInputAt = now;
            g_reloadPressSpeed = MeasureHorizontalSpeed(client);
            buttons |= INS_ATTACK1;
            g_measureStep = 5;
        }
        return;
    }
    if (g_reloadPressThrownAt >= 0.0 || now - g_reloadPressInputAt >= RELOAD_PRESS_LIMIT)
    {
        LogToGame("mapgen_puppet measure sprint_release_throw map=%s uid=%d weapon=%s planned=%.2f delay=%.3f thrown=%.3f taken=%d speed_press=%.1f",
            map, uid, g_tryWeapon[t], g_tryPressDelay[t], ReloadPressSince(g_reloadPressInputAt, g_reloadPressAt),
            ReloadPressSince(g_reloadPressThrownAt, g_reloadPressInputAt), g_reloadPressThrownAt >= 0.0, g_reloadPressSpeed);
        MeasureNext(client);
    }
}

// The puppet's weapon that is not `rifle`: the launcher that the upgrade attached to it, or -1.
int UnderbarrelFind(int client, int rifle)
{
    int slots = GetEntPropArraySize(client, Prop_Send, "m_hMyWeapons");
    for (int i = 0; i < slots; i++)
    {
        int weapon = GetEntPropEnt(client, Prop_Send, "m_hMyWeapons", i);
        if (weapon > 0 && weapon != rifle && IsValidEntity(weapon))
        {
            return weapon;
        }
    }
    return -1;
}

// An underbarrel_reload try from the rifle left short. Step 2 installs the upgrade and switches, step 5 waits
// for the loaded launcher, step 6 fires it, step 7 reloads it and fires it again.
void UnderbarrelAct(int client, int &buttons, float now, const char[] map, int uid, int rifle)
{
    int t = g_measureTry;
    int index = UnderbarrelIndex(g_tryWeapon[t]);
    float elapsed = now - g_measureSince;
    if (g_measureStep == 2)
    {
        if (!MagazineInstall(client, rifle, UNDERBARREL_UPGRADES[index]))
        {
            MeasureFail(client, "unknown_upgrade");
            return;
        }
        int attached = UnderbarrelFind(client, rifle);
        if (attached == -1)
        {
            MeasureFail(client, "no_launcher");
            return;
        }
        MeasureFillReserve(client, attached);
        g_underbarrelLauncher = EntIndexToEntRef(attached);
        g_underbarrelShotAt = -1.0;
        g_underbarrelRifleClip = MeasureClip(rifle);
        MeasureLogStep(client, g_tryWeapon[t], "switch", MeasureSwitch(client, attached));
        g_measureNextSwitch = now + MEASURE_SWITCH_SECONDS;
        g_measureSince = now;
        g_measureStep = 5;
        return;
    }
    int launcher = EntRefToEntIndex(g_underbarrelLauncher);
    if (launcher == INVALID_ENT_REFERENCE)
    {
        MeasureFail(client, "no_launcher");
        return;
    }
    bool active = GetEntPropEnt(client, Prop_Send, "m_hActiveWeapon") == launcher;
    bool ready = active && WeaponReady(launcher) && !InReload(launcher);
    int clip = MeasureClip(launcher);
    if (g_measureStep == 5)
    {
        if (ready && clip > 0)
        {
            g_measureFireAt = now;
            g_measureTriggerDown = false;
            g_measureSince = now;
            g_measureStep = 6;
        }
        else if (elapsed >= MEASURE_RELOAD_SECONDS)
        {
            MeasureFail(client, "not_ready");
        }
        else if (now >= g_measureNextSwitch)
        {
            g_measureNextSwitch = now + MEASURE_SWITCH_SECONDS;
            if (!active)
            {
                MeasureSwitch(client, launcher);
            }
            else if (ready)
            {
                buttons |= INS_RELOAD;
            }
        }
        return;
    }
    if (g_measureStep == 6)
    {
        if (g_measureFiredAt >= 0.0)
        {
            g_underbarrelShotAt = g_measureFiredAt;
            g_measureFiredAt = -1.0;
            g_measureFireAt = -1.0;
            g_measureTriggerDown = false;
            g_reloadPressAt = -1.0;
            g_measureSince = now;
            g_measureStep = 7;
        }
        else if (elapsed >= MEASURE_RELOAD_SECONDS)
        {
            MeasureFail(client, "no_shot");
        }
        else if (!g_measureTriggerDown && ready)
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
    // A shot of the rifle would pass for the launcher's.
    if (!active)
    {
        MeasureFail(client, "launcher_put_away");
        return;
    }
    if (g_reloadPressStartAt < 0.0)
    {
        if (InReload(launcher) || clip > 0)
        {
            g_reloadPressStartAt = now;
            g_measureFireAt = now;
        }
        else if (elapsed >= MEASURE_RELOAD_SECONDS)
        {
            MeasureFail(client, "no_reload");
            return;
        }
        else if (!g_measureTriggerDown && ready)
        {
            buttons |= INS_RELOAD;
            g_reloadPressAt = now;
            g_measureTriggerDown = true;
            return;
        }
        else
        {
            g_measureTriggerDown = false;
            return;
        }
        g_measureTriggerDown = false;
    }
    if (g_reloadPressEndAt < 0.0 && clip > 0)
    {
        g_reloadPressEndAt = now;
    }
    float from = g_reloadPressAt >= 0.0 ? g_reloadPressAt : g_reloadPressStartAt;
    if (g_measureFiredAt >= 0.0 || now - from >= MEASURE_RELOAD_SECONDS)
    {
        char classname[64];
        GetEntityClassname(launcher, classname, sizeof(classname));
        LogToGame("mapgen_puppet measure underbarrel_reload map=%s uid=%d weapon=%s launcher=%s upgrade=%s press=%.3f start=%.3f loaded=%.3f refire=%.3f rifle_clip=%d rifle_clip_after=%d",
            map, uid, g_tryWeapon[t], classname, UNDERBARREL_UPGRADES[index], ReloadPressSince(g_reloadPressAt, g_underbarrelShotAt),
            ReloadPressSince(g_reloadPressStartAt, g_underbarrelShotAt), ReloadPressSince(g_reloadPressEndAt, from),
            ReloadPressSince(g_measureFiredAt, from), g_underbarrelRifleClip, MeasureClip(rifle));
        MeasureNext(client);
        return;
    }
    if (!g_measureTriggerDown)
    {
        buttons |= INS_ATTACK1;
        g_measureTriggerDown = true;
    }
    else
    {
        g_measureTriggerDown = false;
    }
}

// A reload-press try. Step 0 readies the gun (or the throwable), step 1 sprints when the try sprints,
// step 2 is the press, step 3 watches.
void ReloadPressAct(int client, int &buttons, float vel[3], float now, const char[] map, int uid)
{
    int t = g_measureTry;
    int press = g_tryVariant[t];
    int weapon = EntRefToEntIndex(g_measureWeapon);
    // The game removes a thrown throwable whose reserve is spent; after the throw, the sprint throw tries only
    // read the client's speed or log, so a missing weapon is no failure there.
    bool throwTry = press == RELOAD_PRESS_SPRINT_THROW || press == RELOAD_PRESS_RELEASE_THROW;
    bool thrownAway = throwTry && g_reloadPressThrownAt >= 0.0;
    if (weapon == INVALID_ENT_REFERENCE && !thrownAway)
    {
        MeasureFail(client, "no_weapon");
        return;
    }
    bool gun = !throwTry;
    bool sprints = throwTry || press == RELOAD_PRESS_SPRINT_RELOAD;
    // The fire and throw tries measure a magazine reload; a round-by-round reload is reload_interrupt's.
    bool magazineOnly = press == RELOAD_PRESS_FIRE || press == RELOAD_PRESS_THROW;
    float elapsed = now - g_measureSince;
    if (g_measureStep == 0)
    {
        if (magazineOnly && ReloadPressRoundByRound(g_tryWeapon[t]))
        {
            MeasureSkipStep(client, "round_by_round");
            return;
        }
        g_reloadPressAt = -1.0;
        g_reloadPressInputAt = -1.0;
        g_reloadPressActiveAt = -1.0;
        g_reloadPressThrownAt = -1.0;
        g_reloadPressStartAt = -1.0;
        g_reloadPressEndAt = -1.0;
        g_reloadPressSpeedThrow = -1.0;
        g_reloadPressInReload = false;
        g_reloadPressRises = 0;
        g_reloadPressLastClip = -1;
        g_measureFireAt = -1.0;
        g_measureFiredAt = -1.0;
        g_measureTriggerDown = false;
        if (gun)
        {
            g_measureMagazine = MeasureMaxClip(weapon);
            if (g_measureMagazine <= 0)
            {
                MeasureFail(client, "no_max_clip");
                return;
            }
            MeasureFillReserve(client, weapon);
            MeasureAddMagazines(client, weapon, false);
        }
        g_measureSince = now;
        g_measureStep = gun ? 4 : 1;
        return;
    }
    if (g_measureStep == 4)
    {
        // A full magazine takes no reload: one tap leaves it short.
        int clip = MeasureClip(weapon);
        if (clip >= 0 && clip < g_measureMagazine && WeaponReady(weapon) && !InReload(weapon))
        {
            g_measureSince = now;
            g_measureStep = 1;
        }
        else if (elapsed >= RELOAD_PRESS_TAP_SECONDS)
        {
            MeasureFail(client, "not_short");
        }
        else if (clip >= g_measureMagazine && !g_measureTriggerDown && WeaponReady(weapon))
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
    if (g_measureStep == 1)
    {
        if (sprints && elapsed < RELOAD_PRESS_SPRINT)
        {
            ReloadPressSprint(buttons, vel);
            return;
        }
        g_measureStep = 2;
    }
    if (press == RELOAD_PRESS_RELEASE_THROW)
    {
        ReleaseThrowAct(client, buttons, vel, now, map, uid);
        return;
    }
    if (press == RELOAD_PRESS_UNDERBARREL)
    {
        UnderbarrelAct(client, buttons, now, map, uid, weapon);
        return;
    }
    if (sprints)
    {
        ReloadPressSprint(buttons, vel);
    }
    if (g_measureStep == 2)
    {
        g_reloadPressAt = now;
        g_reloadPressSpeed = MeasureHorizontalSpeed(client);
        g_reloadPressSpeedLow = g_reloadPressSpeed;
        g_reloadPressLow = MeasureClip(weapon);
        g_measureTriggerDown = false;
        if (press == RELOAD_PRESS_SPRINT_THROW)
        {
            g_reloadPressInputAt = now;
            buttons |= INS_ATTACK1;
            g_measureTriggerDown = true;
        }
        else
        {
            buttons |= INS_RELOAD;
        }
        g_measureStep = 3;
        return;
    }
    float watched = now - g_reloadPressAt;
    float speed = MeasureHorizontalSpeed(client);
    if (gun)
    {
        ReloadPressWatch(weapon, now);
        // A magazine reload raises the clip once; a second rise shows a round-by-round reload, found
        // here when no reload step of the run saw this weapon first.
        if (magazineOnly && g_reloadPressRises > 1)
        {
            ReloadPressNoteRoundByRound(g_tryWeapon[t]);
            MeasureSkipStep(client, "round_by_round");
            return;
        }
    }
    if (press == RELOAD_PRESS_FIRE)
    {
        if (g_reloadPressInputAt < 0.0 && watched >= g_tryPressDelay[t])
        {
            g_reloadPressInputAt = now;
            g_reloadPressInReload = InReload(weapon);
            // MeasureWeaponFire notes the first shot from here on.
            g_measureFireAt = now;
        }
        if (g_reloadPressInputAt >= 0.0)
        {
            buttons |= INS_ATTACK1;
        }
        if (g_measureFiredAt >= 0.0 || watched >= g_tryPressDelay[t] + RELOAD_PRESS_LIMIT)
        {
            bool ended = g_reloadPressEndAt >= 0.0 && (g_measureFiredAt < 0.0 || g_reloadPressEndAt <= g_measureFiredAt);
            LogToGame("mapgen_puppet measure reload_fire map=%s uid=%d weapon=%s planned=%.2f delay=%.3f in_reload=%d shot=%.3f ended=%d reload=%.3f clip_after=%d",
                map, uid, g_tryWeapon[t], g_tryPressDelay[t], ReloadPressSince(g_reloadPressInputAt, g_reloadPressAt), g_reloadPressInReload,
                ReloadPressSince(g_measureFiredAt, g_reloadPressInputAt), ended, ReloadPressSince(g_reloadPressEndAt, g_reloadPressAt),
                MeasureClip(weapon));
            MeasureNext(client);
        }
        return;
    }
    if (press == RELOAD_PRESS_THROW)
    {
        int grenade = EntRefToEntIndex(g_reloadPressGrenade);
        if (grenade == INVALID_ENT_REFERENCE && g_reloadPressThrownAt < 0.0)
        {
            MeasureFail(client, "no_grenade");
            return;
        }
        bool active = grenade != INVALID_ENT_REFERENCE && GetEntPropEnt(client, Prop_Send, "m_hActiveWeapon") == grenade;
        if (g_reloadPressInputAt < 0.0 && watched >= g_tryPressDelay[t])
        {
            g_reloadPressInputAt = now;
            g_reloadPressInReload = InReload(weapon);
            g_measureNextSwitch = now;
        }
        if (g_reloadPressInputAt >= 0.0 && g_reloadPressThrownAt < 0.0)
        {
            if (active && g_reloadPressActiveAt < 0.0)
            {
                g_reloadPressActiveAt = now;
            }
            if (!active && g_reloadPressActiveAt < 0.0 && now >= g_measureNextSwitch)
            {
                MeasureLogStep(client, g_reloadPressGrenadeName, "switch", MeasureSwitch(client, grenade));
                g_measureNextSwitch = now + MEASURE_SWITCH_SECONDS;
            }
            // Taps: an overhand throw leaves the hand when fire is let go.
            if (active && !g_measureTriggerDown)
            {
                buttons |= INS_ATTACK1;
                g_measureTriggerDown = true;
            }
            else
            {
                g_measureTriggerDown = false;
            }
        }
        if (g_reloadPressThrownAt >= 0.0 || watched >= g_tryPressDelay[t] + RELOAD_PRESS_LIMIT)
        {
            bool ended = g_reloadPressEndAt >= 0.0 && (g_reloadPressActiveAt < 0.0 || g_reloadPressEndAt <= g_reloadPressActiveAt);
            LogToGame("mapgen_puppet measure reload_throw map=%s uid=%d weapon=%s grenade=%s planned=%.2f delay=%.3f in_reload=%d active=%.3f thrown=%.3f ended=%d clip_after=%d",
                map, uid, g_tryWeapon[t], g_reloadPressGrenadeName, g_tryPressDelay[t], ReloadPressSince(g_reloadPressInputAt, g_reloadPressAt),
                g_reloadPressInReload, ReloadPressSince(g_reloadPressActiveAt, g_reloadPressInputAt),
                ReloadPressSince(g_reloadPressThrownAt, g_reloadPressInputAt), ended, MeasureClip(weapon));
            MeasureNext(client);
        }
        return;
    }
    if (press == RELOAD_PRESS_SPRINT_THROW)
    {
        if (g_reloadPressThrownAt < 0.0)
        {
            if (speed < g_reloadPressSpeedLow)
            {
                g_reloadPressSpeedLow = speed;
            }
            if (!g_measureTriggerDown && WeaponReady(weapon))
            {
                buttons |= INS_ATTACK1;
                g_measureTriggerDown = true;
            }
            else
            {
                g_measureTriggerDown = false;
            }
        }
        else if (g_reloadPressSpeedThrow < 0.0)
        {
            g_reloadPressSpeedThrow = speed;
        }
        bool after = g_reloadPressThrownAt >= 0.0 && now - g_reloadPressThrownAt >= RELOAD_PRESS_AFTER;
        if (after || (g_reloadPressThrownAt < 0.0 && watched >= RELOAD_PRESS_LIMIT))
        {
            LogToGame("mapgen_puppet measure sprint_throw map=%s uid=%d weapon=%s speed_press=%.1f thrown=%.3f speed_low=%.1f speed_throw=%.1f speed_after=%.1f",
                map, uid, g_tryWeapon[t], g_reloadPressSpeed, ReloadPressSince(g_reloadPressThrownAt, g_reloadPressAt),
                g_reloadPressSpeedLow, g_reloadPressSpeedThrow, after ? speed : -1.0);
            MeasureNext(client);
        }
        return;
    }
    // sprint_reload
    if (g_reloadPressEndAt < 0.0 && speed < g_reloadPressSpeedLow)
    {
        g_reloadPressSpeedLow = speed;
    }
    if (g_reloadPressEndAt >= 0.0 || watched >= RELOAD_PRESS_LIMIT)
    {
        LogToGame("mapgen_puppet measure sprint_reload map=%s uid=%d weapon=%s speed_press=%.1f start=%.3f reload=%.3f speed_low=%.1f speed_end=%.1f",
            map, uid, g_tryWeapon[t], g_reloadPressSpeed, ReloadPressSince(g_reloadPressStartAt, g_reloadPressAt),
            ReloadPressSince(g_reloadPressEndAt, g_reloadPressAt), g_reloadPressSpeedLow, speed);
        MeasureNext(client);
    }
}
