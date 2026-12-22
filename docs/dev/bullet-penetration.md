# Bullet penetration

This page states how the game server lets a bullet go through a body or a wall, and the numbers that rule uses. The simulator plays the rule for bodies only. Level 1 plays it with `combat` on. A bullet then hits every living player of the other team on its line, nearest first (`mapgen.sim.bullet_pierce`, `mapgen.sim.jaxbullets.BulletHits`). A body costs 35, the TUG 3.9 value. Its thickness is 16 units, which I assumed. The operator run below measures both. Level 0 has one opposing body, so a bullet has nothing behind it. `mapgen.sim.wall_penetration` plays the wall part for a list of surfaces. Level 0 and level 1 do not call it yet. So a wall still stops every bullet. I read the rule from the dedicated server library by static analysis. The file is (`server/insurgency/bin/server_srv.so`, sha256 `5d7fa541…d67b483`), the same file as the engine defaults in `theater_values.json`. All offsets below are in that file. The theater values are in the table of `docs/design/game-mechanics.md`.

The engine confirms the wall part. Two rounds of very different power, fired through walls of two thicknesses, lost exactly what the rule gives (see "One case for each rule"). The walls cost 50 a unit, not the cost of wood: the game gives every brush face the default material, whatever its texture says (see "What a wall needs").

## The rule

The function is `TraceBullet` (`0x212210`). It runs for each bullet. It keeps two numbers:

- the **penetration value** `P` (stack slot `-0x3a0`). It starts at 0 and only grows.
- the **trace count** (a counter that starts at 12). The loop ends at 0. It also ends at the end of the round's range, and at a surface that stops the round.

One rule comes first, for a hit on a player of the shooter's team. If the round already hit something, for example a wall or another player, it stops there. The teammate then loses no health (`0x2129b8` to `0x2129c3`). The server variable `bullet_ff_through_walls` turns this rule off (`0x2142d0`). Its default is 0, which keeps the rule on. The variable `mp_friendlyfire` does not change this. The rule never applies to a player of the other team.

At each hit, the engine then does these steps, in this order:

1. **Armour.** A target can wear armour on the hit group (`CINSPlayer::GetArmorForHitgroup`, `0x296a60`). The engine adds the armour's `penetration_power_loss` (object offset `0x4c8`) to `P` at `0x2129fe`. The theater can leave the loss unset. Then the engine uses 0 (`gearDefinition_t::Clear()`, `0x2c735f`). Both theaters leave it unset on every armour item.
2. **Power left.** The ammo `PenetrationPower` curve is read at the distance from the shooter to the hit. The curve is flat before its first point and after its last, and it is linear between points. The power left is that value minus `P`. A power left of 0 or less stops the round. For an armoured body the engine then calls `CINSPlayer::HitArmorPlating` (`0x68b470`) (`0x212c2e`, `0x213b71`).
3. **Damage.** The damage of the hit is the product of three numbers. The first is the ammo `Damage` curve at the distance. The second is the ammo `PenetrationDamage` curve read at `P` (1 for an ammo without that curve, `0x212e10`). The third is the hit group factor. So a round that has gone through a wall hurts less. Both curves are scaled by the weapon's range factor (object offset `0x34`).
4. **Cost of the surface.** `CTheaterPlayerSettings::GetRequiredPenetrationPowerPerInch` (`0x2c8ab0`) gives a cost per unit of distance for the material of the surface that was hit. It is the entry of the player block `damage/BulletPenetrationPower` for that material. A material not in the table gets `damage/default_penetration_power`. A wood or metal surface gets half of its cost (constant 0.5, `0x21456e`). The entry and the exit must have the same material for this (`0x213ee4`). For armour, the cost is at least the armour's `penetration_power_required` (offset `0x4cc`, `0x212c3c`). An unset key is 0.
5. **Thickness.** The engine looks for the exit of the surface. The thickness is the distance from the entry point to the exit point (`0x213f10` to `0x213f4f`). For a world surface, the engine looks at points 12.0 units apart along the line, up to `damage/max_penetration_distance` (`0x213c80`). At the first point outside a solid, it traces back to find the exit. For a player or a prop, it traces back from a point 6.0 units behind the entry. It doubles this distance until the point is outside (`0x2133aa` to `0x2134f4`). A round that finds no exit within the maximum distance stops (`0x2135d0`).
6. **Use.** The use is cost times thickness (`0x213f53`). A use above the power left stops the round. Otherwise the engine adds the use to `P` (`0x213fc0`). The round goes on from the exit point, and the same steps run for the next hit.

The same steps run for a body and for a world surface. A body is a hit on a player, and step 3 writes its damage record. The loss of the armour (step 1) is the only part that only a body has.

Distances are in game units. The engine's name says "per inch", but the code multiplies the cost by the distance in units with no other factor.

## No loss or no penetration

The armour key `penetration_power_loss` is unset in both theaters. The engine adds 0, so a round loses **nothing** in armour. It does not mean that rounds cannot penetrate. Every ammo has `PenetrationPower` and `PenetrationDamage` curves, so every round can go through bodies and thin surfaces, within its power.

## Numbers

Cost per unit of distance in the TUG 3.9 player block. The stock value is not read yet (see the end of this page):

| Material | Cost | Material | Cost |
|---|---|---|---|
| `CHAR_TEX_CARDBOARD`, `CHAR_TEX_SHEETROCK` | 5 | `CHAR_TEX_PLASTER`, `CHAR_TEX_BRICK`, `CHAR_TEX_CONCRETE` | 50 |
| `CHAR_TEX_GLASS` | 2 | `CHAR_TEX_METAL` (30 after the factor), `CHAR_TEX_ROCK`, `CHAR_TEX_SAND`, `CHAR_TEX_GRASS` | 60 |
| `CHAR_TEX_VENT`, `CHAR_TEX_RUBBER` | 8 | `CHAR_TEX_WOOD` | 30 (15 after the factor) |
| `CHAR_TEX_PLASTIC` | 10 | `CHAR_TEX_FLESH` | 35 |
| `CHAR_TEX_SLOSH` | 12 | `CHAR_TEX_DIRT` | 40 |
| `CHAR_TEX_TILE` | 13 | `CHAR_TEX_FOLIAGE` | 30 |
| `CHAR_TEX_CARPET` | 15 | `CHAR_TEX_COMPUTER` | 20 |
| `CHAR_TEX_ASPHALT` | 18 | default for a material not listed | 10 |

`max_penetration_distance` is 300 in TUG 3.9 and 300 in the engine.

The `PenetrationDamage` curve is the same in every ammo of the TUG theater: 1 at 0, 0.5 at 100 and 0.1 at 200 (`P` is the x value). The `PenetrationPower` curve, by ammo (distance and power as `distance: power`). The stock ammo rows are in the table of the mechanics inventory:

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

- A 5.45 round (power 150) goes through at most 3 units of a brush wall (50 per unit), whatever its texture shows. So it goes through almost no wall of a map.
- A 7.62x51 round (power 1100) goes through 22 units of a brush wall. Its `P` is above 200 after 4 units, so it does 0.1 of its damage behind every wall from 4 to 22 units.
- A prop of real wood costs 15 per unit. A 5.45 round goes through at most 10 units of it. After 4 units it has `P` = 60, and it does 0.7 of its damage, because the curve falls from 1 at 0 to 0.5 at 100.
- The armour loss and the armour requirement are 0, so a plate changes nothing for the power left. The plate only changes the damage through its hit group factors.

## What a wall needs

The rule needs two inputs for a wall. One is the **material** of the surface (`CHAR_TEX_*`). The other is the **thickness** between the entry and the exit point. The levels test walls on the hull field (`mapgen.sim.hullfield`), a grid of 8-unit cells made from the collision mesh. The field can keep a material code for the solid under each floor. The code comes from the face that makes that floor, which is the top of the solid. Code 0 means unknown. The collision mesh (`mapgen.geometry.collision`) holds a code for each triangle. No level puts these codes into a field yet.

**Measured:** in the running game, every brush face and every displacement has the default surface property, whatever the `$surfaceprop` of its material file says. A trace at 447 points of the engine check's fixture map (`build-01MAENP8024WQKP7VA1GTYW3S7`) read index 0 each time: on walls, wood floors, glass, a metal grate, sand and a displacement. Index 0 is `default`. Its game material is `C`, so its cost is that of `CHAR_TEX_CONCRETE`: 50 a unit, not halved (`wall_penetration.BRUSH_MATERIAL`). The measured losses behind the walls below fit this cost and no other. The material file of those walls does say wood, so the file does not decide.

For a brush face or a displacement, the material comes from the `$surfaceprop` of the face's material file. For a static prop, it comes from the surface property of the model. The `gamematerial` of that surface property gives the `CHAR_TEX_*` code (`mapgen.geometry.materials`). A material file without `$surfaceprop` gives the material of the surface property `default` (concrete), as in the game. A file that cannot be read gives "unknown". A brush side with the texture `tools/toolsnodraw` is one that players do not see, for example the top of a wall. It gets the material that covers most of the other sides of its brush. The mesh build reads the game files and stores only the codes. `mapgen sim export-regions --game-dir` turns this on.

`mapgen.sim.hullfield.walls_on_line` gives the walls on a line from a shooter to a target. For each wall it gives the material code, the distance to the entry and the thickness. It gives at most 4 walls. It also gives the distance where the bullet stops: the first wall of unknown material, or the fifth wall. No level calls it yet.

- The cells set the accuracy. A wall thinner than a cell reads as at least 8 units thick.
- The engine can join two walls with a gap of less than 12 units, because it looks at points 12 units apart. The space between them then counts as thickness. If a free cell is between such walls, the field keeps them apart.
- Two materials that touch make one wall. It has the material at its entry. If one part of it is unknown, the whole wall is unknown.

## One case for each rule, for an operator run

Each case shoots one round and reads the health lost (`engine-check.md` describes the test setup).

1. **Wall use.** Done. Fire 5.45 and 7.62x51 at a 4 unit and a 12 unit thick wall. The engine check measures this case with `"damage_walls": true` (see "Damage through a wall" in [`engine-check.md`](engine-check.md)). The eye of its shooter is 26 units from the wall, because a player is 32 units wide.

   **Measured** (`build-01MAECHQ837FYF5MW060MG1X2K`, `bullet_ff_through_walls` at 1, chest, 200 units, 10 bullets for each row, all alike). The health lost for each bullet, and what the rule gives for two materials of the wall:

   | Weapon | Wall | Measured | Rule at 50 a unit (the default material) | Rule at 15 a unit (wood) |
   |---|---|---|---|---|
   | `weapon_ak74` (`545x39`) | none | 244 | 244 | 244 |
   | `weapon_ak74` | 4.06 units | 0 | 0 | 170 |
   | `weapon_ak74` | 12.08 units | 0 | 0 | 0 |
   | `weapon_fal` (`762x51_box_20rnd`) | none | 478 | 478 | 478 |
   | `weapon_fal` | 4.06 units | 48 | 48 | 333 |
   | `weapon_fal` | 12.08 units | 48 | 48 | 84 |

   So the rule is right, and the walls are not of wood for the game. The 0.1 is the end of the `PenetrationDamage` curve: both walls use more than 200. The 5.45 round stops in the 4 unit wall, because the use of 203 is above its power of 150. `tests/sim/test_wall_penetration.py` compares the rule with these six rows.

   An earlier run (`build-01MADWCN45Q5JM7374TY187F35`) left `bullet_ff_through_walls` at its default, 0. Its target was a teammate, who loses nothing behind any wall then. That run says nothing about the use.

2. **Body.** Two unarmoured players in a line, one 7.62x51 round. Both players must be opponents of the shooter, or `bullet_ff_through_walls` must be 1. Expect both to be hit, the second with the `PenetrationDamage` factor read at the use of the first body (thickness times 35). With 5.45 (power 150, body cost 35), a first body thicker than 4.28 units must stop the round before the second.
3. **Armour.** A target with heavy armour behind one with none: same result as case 2 plus the hit group factor of the armour, because the loss is 0.

## What is not read

- The `penetration_power_required` key and the other armour offsets are read from `gearDefinition_t::Clear()` and the order of the key names. The key name for offset `0x4cc` is the one that follows `penetration_power_loss` in the string table.
- Why the game gives every brush face the default material. The trace reads the index of the surface property, not its name. It read no static prop, and it ran on the game server of the engine check, not on the servers that people play on.
- The stock theater's player block values: the committed theater report of the stock theater is older than these keys. The table shows `not read` for them. An operator run gives the stock values.
