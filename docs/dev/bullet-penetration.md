# Bullet penetration

This page states how the game server lets a bullet go through a body or a wall, and the numbers that rule uses. The simulator does not play this rule yet: a wall stops every round, and a round hits one target. The rule was read from the dedicated server library by static analysis (`server/insurgency/bin/server_srv.so`, sha256 `5d7fa541…d67b483`, the same file as the engine defaults in `theater_values.json`). All offsets below are in that file. The theater values are in the table of `docs/design/game-mechanics.md`.

## The rule

The function is `TraceBullet` (`0x212210`). It runs for each bullet. It keeps two numbers:

- the **penetration value** `P` (stack slot `-0x3a0`). It starts at 0 and only grows.
- the **trace count** (a counter that starts at 12). The loop ends when it reaches 0, when the round has gone past its range, or when a surface stops the round.

At each hit, in this order:

1. **Armour.** If the target wears armour on the hit group (`CINSPlayer::GetArmorForHitgroup`, `0x296a60`), the armour's `penetration_power_loss` (object offset `0x4c8`) is added to `P` at `0x2129fe`. When the theater sets no loss, the engine uses 0 (`gearDefinition_t::Clear()`, `0x2c735f`). Both theaters leave it unset on every armour item.
2. **Power left.** The ammo `PenetrationPower` curve is read at the distance from the shooter to the hit. The curve is flat before its first point and after its last, and it is linear between points. The power left is that value minus `P`. If the power left is 0 or less, the round stops. For an armoured body the engine then calls `CINSPlayer::HitArmorPlating` (`0x68b470`) (`0x212c2e`, `0x213b71`).
3. **Damage.** The damage of the hit is the ammo `Damage` curve at the distance, times the ammo `PenetrationDamage` curve read at `P` (1 when the ammo has no such curve, `0x212e10`), times the hit group factors. So a round that has gone through a wall hurts less. Both curves are scaled by the weapon's range factor (object offset `0x34`).
4. **Cost of the surface.** `CTheaterPlayerSettings::GetRequiredPenetrationPowerPerInch` (`0x2c8ab0`) gives a cost per unit of distance for the material of the surface that was hit. It is the entry of the player block `damage/BulletPenetrationPower` for that material, or `damage/default_penetration_power` when the material is not listed. A wood surface gets half of its cost (constant 0.5, `0x21456e`). For armour, the cost is at least the armour's `penetration_power_required` (offset `0x4cc`, 0 when unset, `0x212c3c`).
5. **Thickness.** The engine looks for the exit of the surface. The thickness is the distance from the entry point to the exit point (`0x213f10`–`0x213f4f`). The engine steps by 6.0 units, and compares with `damage/max_penetration_distance` (`0x2133aa`).
6. **Use.** The use is cost times thickness (`0x213f53`). If the use is more than the power left, the round stops. If not, the use is added to `P` (`0x213fc0`) and the round goes on from the exit point: the same steps run again for the next hit.

The same steps run for a body and for a world surface. A body is a hit on a player; the damage record is written in step 3 for it. The loss of the armour (step 1) is the only part that only a body has.

Distances are in game units. The engine's name says "per inch", but the code multiplies the cost by the distance in units with no other factor.

## No loss or no penetration

The armour key `penetration_power_loss` is unset in both theaters. That means **no loss when a round goes through armour** (the engine adds 0). It does not mean that rounds cannot penetrate. Every ammo has `PenetrationPower` and `PenetrationDamage` curves, so every round can go through bodies and thin surfaces, within its power.

## Numbers

Cost per unit of distance (TUG 3.9 player block; the stock value is not read yet, see the open part below):

| Material | Cost | Material | Cost |
|---|---|---|---|
| `CHAR_TEX_CARDBOARD`, `CHAR_TEX_SHEETROCK` | 5 | `CHAR_TEX_PLASTER`, `CHAR_TEX_BRICK`, `CHAR_TEX_CONCRETE` | 50 |
| `CHAR_TEX_GLASS` | 2 | `CHAR_TEX_METAL`, `CHAR_TEX_ROCK`, `CHAR_TEX_SAND`, `CHAR_TEX_GRASS` | 60 |
| `CHAR_TEX_VENT`, `CHAR_TEX_RUBBER` | 8 | `CHAR_TEX_WOOD` | 30 (15 after the wood factor) |
| `CHAR_TEX_PLASTIC` | 10 | `CHAR_TEX_FLESH` | 35 |
| `CHAR_TEX_SLOSH` | 12 | `CHAR_TEX_DIRT` | 40 |
| `CHAR_TEX_TILE` | 13 | `CHAR_TEX_FOLIAGE` | 30 |
| `CHAR_TEX_CARPET` | 15 | `CHAR_TEX_COMPUTER` | 20 |
| `CHAR_TEX_ASPHALT` | 18 | default for a material not listed | 10 |

`max_penetration_distance` is 300 in TUG 3.9 and 300 in the engine.

The `PenetrationDamage` curve is the same in every ammo of the TUG theater: 1 at 0, 0.5 at 100 and 0.1 at 200 (`P` is the x value). The `PenetrationPower` curve, by ammo (distance: power; the stock ammo rows are in the table of the mechanics inventory):

| Ammo | Near | Far |
|---|---|---|
| `545x39` | 10: 150 | 8000: 90 |
| `9x19mm_smg`, `45acp`, `9x18mm` | 10: 200 | 8000: 135 |
| `792x57_belt` | 10: 500 | 8000: 200 |
| `556_stanag` and the other 5.56 ammo | 10: 600 | 12000: 175 |
| `762x54svu` | 10: 600 | 12000: 175 |
| `762x38_box` and the other 7.62x39 ammo, `300_blackout` | 10: 750 | 12000: 350 |
| `762x51_mag` and the other 7.62x51 and 7.62x54 ammo | 10: 1100 | 20000: 600 |
| `50_bmg_mag` | 10: 2400 | 40000: 1900 |
| `00buckshot` | 1000: 100 | 8000: 50 |

What these give, for a round at the near distance and an unarmoured, uncovered path:

- A 5.45 round (power 150) goes through at most 10 units of wood (15 per unit) or 3 units of concrete (50 per unit). A wood wall of 4 units has a use of 60, so the round comes out with `P` = 60 and does 0.7 of its damage (the curve falls from 1 at 0 to 0.5 at 100).
- A 7.62x51 round (power 1100) goes through 22 units of concrete.
- The armour loss and the armour requirement are 0, so a plate changes nothing for the power left. The plate only changes the damage through its hit group factors.

## What a wall needs

The rule needs two inputs for a wall: the **material** of the surface (`CHAR_TEX_*`, one letter in the surface properties of the brush texture or prop), and the **thickness** between the entry and the exit point. The collision mesh (`mapgen.geometry.collision`) has neither. The material comes from the texture of the brush face and the surface property of a prop. The thickness can be computed from a second ray cast from the other side. Nothing is built here.

## One case for each rule, for an operator run

Each case shoots one round and reads the health lost (`engine-check.md` describes the harness).

1. **Wall use.** Fire 5.45 at a 4 unit thick wood wall from 10 units. Expect the round to come out with 0.7 of the damage that it does with no wall. A 12 unit wood wall (use 180, more than the 150 left) must stop the round.
2. **Body.** Two unarmoured players in a line, one 7.62x51 round. Expect both to be hit, the second with the `PenetrationDamage` factor read at the use of the first body (thickness times 35). With 5.45 (power 150, body cost 35), expect the second to be missed when the first body is thicker than 4.28 units.
3. **Armour.** A target with heavy armour behind one with none: same result as case 2 plus the hit group factor of the armour, because the loss is 0.

## What is not read

- The `penetration_power_required` key and the other armour offsets are read from `gearDefinition_t::Clear()` and the order of the key names. The key name for offset `0x4cc` is the one that follows `penetration_power_loss` in the string table.
- Two virtual calls on a global object at `0x2132ef` and `0x213f83` (a value of 1 or 3 skips the use test). They look like a game mode check. Which modes they test is not read.
- The stock theater's player block values: the committed theater report of the stock theater is older than these keys. The table shows `not read` for them. An operator run gives the stock values.
- What stops a round when no exit is found within `max_penetration_distance`.
