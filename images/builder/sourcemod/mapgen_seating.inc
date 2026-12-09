// Seating of mapgen_puppet: how the plugin makes its puppets, puts each on its team and in a squad
// slot, and spawns it. Included by mapgen_puppet.sp where this code stood, so it sees every global
// declared above the include. The team-specific parts (the team SeatPuppets joins, SlotTaken,
// PuppetSpawned) stay together here.

// Writes a setup line to the game log and to the server console. The setup timer starts about a
// second after the map config runs, before the server's `log on`, so a line only in the game log
// would be lost.
void SetupLog(const char[] format, any ...)
{
    char line[512];
    VFormat(line, sizeof(line), format, 2);
    LogToGame("%s", line);
    PrintToServer("%s", line);
}

// The raw squad and slot that the player resource networks for a client (m_iSquad, m_iSquadSlot),
// read as tug2's gg2_stats2.sp reads them; -1 when there is no player resource. They are never proof
// of a slot on their own: a client that never joined a squad reads 0 and 0, the same as squad 0
// slot 0 (four puppets that never joined all read squad=0 slot=0 in a round that stayed in pregame).
void NetpropSquad(int client, int &squad, int &slot)
{
    squad = -1;
    slot = -1;
    int resource = GetPlayerResourceEntity();
    if (resource != -1 && HasEntProp(resource, Prop_Send, "m_iSquad"))
    {
        squad = GetEntProp(resource, Prop_Send, "m_iSquad", _, client);
        slot = GetEntProp(resource, Prop_Send, "m_iSquadSlot", _, client);
    }
}

// The slot a client holds or is taking: the slot a puppet asked for, else the slot the game's
// player_pick_squad last gave it, -1 when neither. The game fires player_pick_squad inside
// CINSPlayer::JoinSquad and a refused join fires nothing (tug2.games.txt, CPlayTeam::AddPlayerToSquad).
void HeldSlot(int client, int &squad, int &slot)
{
    squad = g_chosenSquad[client];
    slot = g_chosenSlot[client];
    if (squad < 0 || slot < 0)
    {
        squad = g_pickedSquad[client];
        slot = g_pickedSlot[client];
    }
}

// True when the game proves that the puppet holds the slot it asked for: its player_pick_squad named
// that slot and the player resource's netprops read the same values back.
bool SlotConfirmed(int client)
{
    if (g_chosenSquad[client] < 0 || g_chosenSlot[client] < 0)
    {
        return false;
    }
    if (g_pickedSquad[client] != g_chosenSquad[client] || g_pickedSlot[client] != g_chosenSlot[client])
    {
        return false;
    }
    int squad;
    int slot;
    NetpropSquad(client, squad, slot);
    return squad == g_chosenSquad[client] && slot == g_chosenSlot[client];
}

// The puppet that measures: the one in the lowest squad slot (squad first, then the slot in it), 0
// while no puppet holds a slot. A run of one puppet measures with that slot's kit, so a run with a
// teammate does too, whichever puppet's command the engine runs first. The kit decides the weapon a
// grenade cancel switches to and the class whose armour a death try's blast hits. A run that asks for
// Insurgent puppets measures with one of them (WantedOn gives it a Security puppet too).
int MeasurePuppet()
{
    int best = 0;
    int bestSquad = -1;
    int bestSlot = -1;
    bool insurgent = WantedOn(INSURGENT_TEAM) > 0;
    for (int i = 0; i < g_puppetCount; i++)
    {
        int client = g_puppets[i];
        if (insurgent && g_puppetTeam[i] != INSURGENT_TEAM)
        {
            continue;
        }
        int squad;
        int slot;
        HeldSlot(client, squad, slot);
        if (squad < 0 || slot < 0)
        {
            continue;
        }
        if (best == 0 || squad < bestSquad || (squad == bestSquad && slot < bestSlot))
        {
            best = client;
            bestSquad = squad;
            bestSlot = slot;
        }
    }
    return best;
}

// True when a puppet on its team is ready for the round: its slot is confirmed, the game spawned it
// (player_spawn) and it is alive. Alive alone is not enough: right after ForceRespawn a puppet the
// game did not spawn can read alive.
bool PuppetSpawned(int client)
{
    return SlotConfirmed(client) && g_spawned[client] && IsPlayerAlive(client);
}

// The puppets asked for: mapgen_puppet_count on Security and mapgen_puppet_insurgent_count on the
// Insurgents, at most MAX_PUPPETS in all.
int PuppetsWanted()
{
    return WantedOn(SECURITY_TEAM) + WantedOn(INSURGENT_TEAM);
}

// The puppets asked for on `team`. Security's come first when the two counts pass MAX_PUPPETS. A
// co-op round stays in pregame while Security has no player, so a measurement run that asks only for
// Insurgent puppets also gets one Security puppet, which only holds the round open.
int WantedOn(int team)
{
    int security = g_count.IntValue;
    if (security == 0 && g_insurgentCount.IntValue > 0 && Measuring())
    {
        security = 1;
    }
    if (team == SECURITY_TEAM)
    {
        return security;
    }
    int insurgents = g_insurgentCount.IntValue;
    if (security + insurgents > MAX_PUPPETS)
    {
        insurgents = MAX_PUPPETS - security;
    }
    return insurgents;
}

// The puppets in g_puppets that play on `team`.
int PuppetsOn(int team)
{
    int count = 0;
    for (int i = 0; i < g_puppetCount; i++)
    {
        if (g_puppetTeam[i] == team)
        {
            count++;
        }
    }
    return count;
}

// The team of the next puppet to make: Security until it has its count, then the Insurgents; 0 when
// every puppet asked for exists.
int NextPuppetTeam()
{
    if (PuppetsOn(SECURITY_TEAM) < WantedOn(SECURITY_TEAM))
    {
        return SECURITY_TEAM;
    }
    if (PuppetsOn(INSURGENT_TEAM) < WantedOn(INSURGENT_TEAM))
    {
        return INSURGENT_TEAM;
    }
    return 0;
}

// The puppets, created up to the count of each team (PuppetsWanted). It only adds the missing ones,
// so the puppets of a round are the same ones after mp_restartround and every later round start.
// False when the server makes no fake client.
bool EnsurePuppets()
{
    int team = NextPuppetTeam();
    while (team != 0)
    {
        char name_[32];
        g_puppetsMade++;
        Format(name_, sizeof(name_), "mapgen_puppet_%d", g_puppetsMade);
        int client = CreateFakeClient(name_);
        if (client == 0)
        {
            if (!g_createFailed)
            {
                SetupLog("mapgen_puppet unsupported reason=puppet_create");
                if (Measuring())
                {
                    SetupLog("mapgen_puppet measure_failed reason=puppet_create");
                }
            }
            g_createFailed = true;
            return false;
        }
        g_puppets[g_puppetCount] = client;
        g_puppetCreated[g_puppetCount] = GetGameTime();
        g_puppetTeam[g_puppetCount] = team;
        g_puppetCount++;
        ResetCommand(client);
        SetupLog("mapgen_puppet created uid=%d", GetClientUserId(client));
        team = NextPuppetTeam();
    }
    return true;
}

// Puts every puppet that is in the game but not on its own team (g_puppetTeam) on that team, and
// spawns every puppet on its team that is not alive (SpawnPuppet). A Security player counts for the
// round only once it is in a squad slot with a kit and alive, so the team alone does not take a
// puppets-only round out of pregame. Callers run this only before a round and at a round start, so a
// puppet killed in a round stays dead. For Security, ChangeClientTeam is the move tug2's
// gg2_spectator.sp and mapgen_director use; when the team is still not Security after it, the
// puppet sends `jointeam`, the command a human client sends. An Insurgent puppet is moved with
// ForceInsurgent. Every attempt on a puppet that is not on its team logs one `seat` line: whether
// the engine has it in game and connected, its team before and after, and what the plugin did, so a
// puppet the plugin skips or the game refuses shows in the log. A puppet that is not in game
// PUPPET_JOIN_SECONDS after it was made never finished connecting: it is kicked, and EnsurePuppets
// makes it again. False while any puppet is not on its team or not alive.
bool SeatPuppets()
{
    bool seated = true;
    float now = GetGameTime();
    int i = 0;
    while (i < g_puppetCount)
    {
        int client = g_puppets[i];
        float age = now - g_puppetCreated[i];
        bool connected = IsClientConnected(client);
        int userId = connected ? GetClientUserId(client) : 0;
        if (!IsClientInGame(client))
        {
            seated = false;
            if (age < PUPPET_JOIN_SECONDS)
            {
                SetupLog("mapgen_puppet seat uid=%d in_game=0 connected=%d from=-1 team=-1 result=not_in_game squad=-1 slot=-1 netprop_squad=-1 netprop_slot=-1 alive=0 age=%.2f",
                    userId, connected, age);
                i++;
                continue;
            }
            SetupLog("mapgen_puppet seat uid=%d in_game=0 connected=%d from=-1 team=-1 result=recreate squad=-1 slot=-1 netprop_squad=-1 netprop_slot=-1 alive=0 age=%.2f",
                userId, connected, age);
            ForgetPuppet(i);
            if (connected)
            {
                KickClient(client, "mapgen_puppet did not enter the game");
            }
            continue;
        }
        int want = g_puppetTeam[i];
        i++;
        int from = GetClientTeam(client);
        if (from == want)
        {
            if (!PuppetSpawned(client))
            {
                seated = false;
                SpawnPuppet(client, age);
            }
            continue;
        }
        seated = false;
        char result[24];
        if (want == SECURITY_TEAM)
        {
            ChangeClientTeam(client, SECURITY_TEAM);
            strcopy(result, sizeof(result), "change_team");
            if (GetClientTeam(client) != SECURITY_TEAM)
            {
                FakeClientCommand(client, "jointeam %d", SECURITY_TEAM);
                strcopy(result, sizeof(result), "jointeam");
            }
        }
        else
        {
            ForceInsurgent(client, result, sizeof(result));
        }
        int team = GetClientTeam(client);
        int netSquad;
        int netSlot;
        NetpropSquad(client, netSquad, netSlot);
        SetupLog("mapgen_puppet seat uid=%d in_game=1 connected=%d from=%d team=%d result=%s squad=%d slot=%d netprop_squad=%d netprop_slot=%d alive=%d age=%.2f",
            userId, connected, from, team, result, g_pickedSquad[client], g_pickedSlot[client], netSquad, netSlot,
            IsPlayerAlive(client), age);
        if (team == want && !PuppetSpawned(client))
        {
            SpawnPuppet(client, age);
        }
    }
    return seated;
}

// Puts an Insurgent puppet on the Insurgents with CINSPlayer::ForceChangeTeam, which skips the join
// rules: in co-op the game keeps every player that is not a bot off the Insurgents, so ChangeClientTeam
// and `jointeam` leave a fake client where it is. Only SeatPuppets calls it, for a puppet whose own
// team is the Insurgents, so no other client is ever moved past the rules. `result` gets
// `force_change_team`, or `no_gamedata` when the gamedata has no such call.
void ForceInsurgent(int client, char[] result, int size)
{
    if (g_forceChangeTeam == null)
    {
        strcopy(result, size, "no_gamedata");
        return;
    }
    SDKCall(g_forceChangeTeam, client, INSURGENT_TEAM);
    strcopy(result, size, "force_change_team");
}

// True when a player on the team of `client`, other than `client`, holds or is taking squad slot
// (squad, slot), so no two puppets ask for the same slot and none asks for the slot of another player
// of its team. Each team has its own squads.
bool SlotTaken(int client, int squad, int slot)
{
    int team = GetClientTeam(client);
    for (int other = 1; other <= MaxClients; other++)
    {
        if (other == client || !IsClientInGame(other) || GetClientTeam(other) != team)
        {
            continue;
        }
        int otherSquad;
        int otherSlot;
        HeldSlot(other, otherSquad, otherSlot);
        if (otherSquad == squad && otherSlot == slot)
        {
            return true;
        }
    }
    return false;
}

// Asks for squad slot `squad`, `slot` with `joinsquad S L` and makes it the puppet's chosen slot, so
// SlotConfirmed reads it back.
void JoinSlot(int client, int squad, int slot)
{
    g_chosenSquad[client] = squad;
    g_chosenSlot[client] = slot;
    FakeClientCommand(client, "joinsquad %d %d", squad, slot);
}

// Asks for the first slot at or after the puppet's next try that no other player of its team holds
// or is taking, with `joinsquad S L`, the command that tug2.games.txt traces to
// CINSPlayer::JoinSquad(int, int). A slot that was not confirmed is not tried again until the search
// wraps. Returns false when every slot searched is taken.
bool JoinFreeSlot(int client)
{
    g_chosenSquad[client] = -1;
    g_chosenSlot[client] = -1;
    int total = SQUAD_SEARCH * SLOT_SEARCH;
    for (int n = 0; n < total; n++)
    {
        int candidate = (g_squadTry[client] + n) % total;
        if (SlotTaken(client, candidate / SLOT_SEARCH, candidate % SLOT_SEARCH))
        {
            continue;
        }
        g_chosenSquad[client] = candidate / SLOT_SEARCH;
        g_chosenSlot[client] = candidate % SLOT_SEARCH;
        g_squadTry[client] = (candidate + 1) % total;
        FakeClientCommand(client, "joinsquad %d %d", g_chosenSquad[client], g_chosenSlot[client]);
        return true;
    }
    return false;
}

// Makes a puppet on its team count as a player of that team, as a human does it: it takes a squad slot,
// confirms its kit and spawns. A fake client gets none of this from the game. The squad step always
// chooses the puppet's own free slot and sends `joinsquad`, then reads the slot back
// (SlotConfirmed); until the read-back matches, the puppet gets no kit and no spawn, and the next
// tick tries again. When the game's pick already names the chosen slot and only the player resource
// lags, the next tick reads again without a new join. The kit step sends `inventory_confirm`, the
// command a human's loadout screen sends; tug2's LoadoutSaver.sp sends its inventory_* commands to a
// client the same way. A puppet the game has not spawned and made alive is spawned with
// ForceRespawn. Every attempt logs one `squad` line with the values read back.
void SpawnPuppet(int client, float age)
{
    char joined[16];
    strcopy(joined, sizeof(joined), "confirmed");
    if (!SlotConfirmed(client))
    {
        bool picked = g_chosenSquad[client] >= 0 && g_pickedSquad[client] == g_chosenSquad[client]
            && g_pickedSlot[client] == g_chosenSlot[client];
        if (picked)
        {
            strcopy(joined, sizeof(joined), "wait_netprop");
        }
        else if (!JoinFreeSlot(client))
        {
            strcopy(joined, sizeof(joined), "no_free_slot");
        }
        else
        {
            strcopy(joined, sizeof(joined), SlotConfirmed(client) ? "joined" : "mismatch");
        }
    }
    char inventory[16];
    strcopy(inventory, sizeof(inventory), "skipped");
    char spawn[16];
    strcopy(spawn, sizeof(spawn), "skipped");
    if (SlotConfirmed(client))
    {
        FakeClientCommand(client, "inventory_confirm");
        strcopy(inventory, sizeof(inventory), "confirm");
        if (g_spawned[client] && IsPlayerAlive(client))
        {
            strcopy(spawn, sizeof(spawn), "alive");
        }
        else if (g_forceRespawn == null)
        {
            strcopy(spawn, sizeof(spawn), "no_gamedata");
        }
        else
        {
            SDKCall(g_forceRespawn, client);
            strcopy(spawn, sizeof(spawn), "force_respawn");
        }
    }
    int netSquad;
    int netSlot;
    NetpropSquad(client, netSquad, netSlot);
    float position[3];
    GetClientAbsOrigin(client, position);
    SetupLog("mapgen_puppet squad uid=%d team=%d chosen_squad=%d chosen_slot=%d result=%s squad=%d slot=%d netprop_squad=%d netprop_slot=%d inventory=%s spawn=%s alive=%d spawned=%d x=%.1f y=%.1f z=%.1f age=%.2f",
        GetClientUserId(client), GetClientTeam(client), g_chosenSquad[client], g_chosenSlot[client], joined,
        g_pickedSquad[client], g_pickedSlot[client], netSquad, netSlot, inventory, spawn, IsPlayerAlive(client),
        g_spawned[client], position[0], position[1], position[2], age);
}

// True once the server runs frames and an Insurgent player is in game. A fake client made earlier,
// about a second after the map config, never finished connecting: it stayed out of the game and off
// every team. The Insurgent bots that ins_bot_add puts in during pregame are the sign that the
// server takes clients. Each second the server is not ready, the timer logs why.
// A measurement run is the exception: most of its runs add no Insurgent bot, and with no client in
// the game the server never runs frames. There the puppet is made at once and its own fake client
// makes the server run frames; a puppet that does not enter the game in PUPPET_JOIN_SECONDS is kicked
// and made again by SeatPuppets. A measurement run that asks for stock bots gets the fixture's nav
// mesh, and the worker sends ins_bot_add_t2 with its start commands, once the server takes commands;
// the bots join while the puppet seats, so the puppet does not wait for them either.
bool ServerReady()
{
    if (Measuring())
    {
        return true;
    }
    bool processing = IsServerProcessing();
    int insurgents = 0;
    for (int client = 1; client <= MaxClients; client++)
    {
        if (IsClientInGame(client) && !IsPuppet(client) && GetClientTeam(client) == INSURGENT_TEAM)
        {
            insurgents++;
        }
    }
    if (processing && insurgents > 0)
    {
        return true;
    }
    SetupLog("mapgen_puppet waiting processing=%d insurgents=%d", processing, insurgents);
    return false;
}
