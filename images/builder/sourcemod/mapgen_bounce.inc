// The grenade_bounce tries of the measurement mode (mapgen_measure.inc): where a thrown grenade goes
// tick by tick, to measure how high it rebounds, how far it rolls and how much speed a wall leaves it.
// The line format is the contract with the analysis of the returned log (docs/dev/puppet-protocol.md,
// "Measurement lines").
//
// The throwables come from mapgen_puppet_measure_bounce (the operator takes them from the round
// server's theater, so none is written here). The tries run through the drop_settle machinery
// (DropAct in mapgen_pickup.inc): the puppet stands still at the station, level view, facing east,
// throws the item overhand, finds the grenade entity and logs its origin on every tick until it stops
// moving, goes off, or the watch ends. The stations are in fixture_measure: measure_bounce_<surface>
// for each floor pad of BOUNCE_SURFACES (each pad a different floor material), and
// measure_bounce_wall, with a wall ahead of it. The last tries of each throwable are thrown on the move: the
// puppet stands at the concrete pad and is held at BOUNCE_MOVE_SPEED to its left (north) as it throws
// east, and the lines name the surface BOUNCE_MOVE_NAME. They show how much of the thrower's speed the
// grenade takes. Each try logs these lines, one per tick:
//
//   mapgen_puppet bounce map=M uid=U item=I surface=S try=N tick=T x=X y=Y z=Z settled=F
//
// The line has no "measure" word, so the reader of the measurement lines (mapgen.build.measure) leaves
// it alone: the figures come from the log, not from a parser that was written before the numbers
// were seen. The step's own "measure step" line counts the tries.

#define BOUNCE_TRIES 2
char BOUNCE_SURFACES[][] = {"concrete", "dirt", "wood", "metal", "wall"};
// The variant of a moving try, one past the surfaces, with its name, its station and the thrower's speed.
// The speed keeps the first touch on the pad, which reaches 80 units to each side of the station.
#define BOUNCE_MOVE_VARIANT 5
#define BOUNCE_MOVE_NAME "moving"
#define BOUNCE_MOVE_STATION "measure_bounce_concrete"
#define BOUNCE_MOVE_SPEED 150

ConVar g_measureBounce;
// The try number of each try within its case (item and surface).
int g_tryBounceTry[MEASURE_MAX_TRIES];

void BounceCreateConVars()
{
    g_measureBounce = CreateConVar("mapgen_puppet_measure_bounce", "", "Comma-separated throwable classnames that the grenade_bounce step throws");
}

bool BounceKind(int kind)
{
    return kind == MEASURE_BOUNCE;
}

// The angle from the view to the direction in which try `t` moves the puppet: left on a moving try.
float BounceMoveTurn(int t)
{
    return BounceKind(g_tryKind[t]) && g_tryVariant[t] == BOUNCE_MOVE_VARIANT ? 90.0 : 0.0;
}

// The BOUNCE_TRIES tries of variant `input` at `station`. A try's height is the speed of the puppet.
void BounceAddCase(const float station[3], int speed, int input, const char[] weapon)
{
    for (int n = 0; n < BOUNCE_TRIES; n++)
    {
        int before = g_measureTries;
        MeasureAdd(MEASURE_BOUNCE, station, speed, input, weapon);
        if (g_measureTries > before)
        {
            g_tryBounceTry[before] = n;
        }
    }
}

// The tries of each throwable of the list: standing still at each station of BOUNCE_SURFACES that the map
// has, then on the move.
void BounceAddTries()
{
    char text[512];
    char names[MEASURE_MAX_WEAPONS][64];
    char name[64];
    float station[3];
    g_measureBounce.GetString(text, sizeof(text));
    int count = ExplodeString(text, ",", names, MEASURE_MAX_WEAPONS, sizeof(names[]));
    for (int w = 0; w < count; w++)
    {
        TrimString(names[w]);
        if (names[w][0] == '\0')
        {
            continue;
        }
        for (int s = 0; s < sizeof(BOUNCE_SURFACES); s++)
        {
            Format(name, sizeof(name), "measure_bounce_%s", BOUNCE_SURFACES[s]);
            if (MeasureStation(name, station))
            {
                BounceAddCase(station, 0, s, names[w]);
            }
        }
        if (MeasureStation(BOUNCE_MOVE_STATION, station))
        {
            BounceAddCase(station, BOUNCE_MOVE_SPEED, BOUNCE_MOVE_VARIANT, names[w]);
        }
    }
}

// One line of the watch: the grenade's origin `tick` ticks after the watch began.
void BounceLog(const char[] map, int uid, int tick, const float origin[3], bool settled)
{
    int t = g_measureTry;
    char surface[16];
    if (g_tryVariant[t] == BOUNCE_MOVE_VARIANT)
    {
        strcopy(surface, sizeof(surface), BOUNCE_MOVE_NAME);
    }
    else
    {
        strcopy(surface, sizeof(surface), BOUNCE_SURFACES[g_tryVariant[t]]);
    }
    LogToGame("mapgen_puppet bounce map=%s uid=%d item=%s surface=%s try=%d tick=%d x=%.2f y=%.2f z=%.2f settled=%d",
        map, uid, g_tryWeapon[t], surface, g_tryBounceTry[t], tick,
        origin[0], origin[1], origin[2], settled);
}
