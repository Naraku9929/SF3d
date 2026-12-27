# How the 3D view is made

The idea in one line: **the game keeps running as it always did, its memory says what is where, and a set of rules turns each flat
tile picture into something that stands up.** This text follows the data from the console to the screen. File names refer to `live3d/`.

## 1. Run the game and read its memory

`md_core.py` hosts the Genesis Plus GX core through its libretro interface with nothing but `ctypes`. After every frame it hands over the
64 KB of work RAM, the video memory and the picture. The 3D view writes nothing back. The one exception in the app is the key
that skips a battle (`skip.py`): it marks the enemies as fallen, as the game itself does, ends the turn with button presses and leaves the victory to the game.

`sf1state.py` finds things by the labels of SF1DISASM, parsed from `sf1const.asm`, and each rule cites the routine it was taken from. Three
rules kept this honest:

* **Never look at the picture to find out what is going on.** The picture is only used to test the result.
* **Prove positions first.** `prove_positions.py`, `prove_town.py` and `prove_overworld.py` play at random, predict from memory
  alone where each character must be on the console's screen, and compare the pixels. Only when that held was anything made to look nice.
* **Read after the frame**, so that memory and picture belong to the same moment.

Characters are read from the sprite entries, not just from their square. The game moves the sprite first and updates the square later, and in
cutscenes the two drift apart.

## 2. Unpack the maps

A map is a grid of 16-bit words. The low ten bits choose a *block*, a 24 x 24 pixel picture made of 3 x 3 tiles. The upper bits mean:

| Bits | Meaning |
|---|---|
| `0x8000` | nobody can walk here |
| `0x7000` | belongs to roof number n, which lifts when Max is under it |
| `0x0C00` | a door |

A second grid holds the roof picture, the door picture and the event of each square. The map one is on comes from memory. `atlas.py` unpacks
neighbouring maps from the ROM by the game's own routines, run in a separate small 68000 (`unpack.py`, with the Unicorn emulator), and `overland.py` and `joined.py` lay maps side by side:

* the seven overworld maps become one land,
* a town and its castle become one place. The game's table of exits says which squares coincide,
* the quarry of the mountain battle lies at the end of Bustoke's east road (`quarry.py`). The road climbs on past the village's edge to the top of the quarry's north stairs. That place is made up: in the game the overworld lies between them.
* west of Bustoke the drawing shows sky with peaks along the bottom: a view into the distance. In 3D that is a forest far below and a made-up range of mountains behind it (`_range` in `hillside.py`). The edge of the ground there runs slantwise through its squares, so those squares are folded along it.
* a long staircase in a room of its own (`Climb` in `hillside.py`): the room is built level and then leans up along its stairs, walls and all, so that its top meets the room above.
* trees that share a square with rock, a roof or a wall (`BESIDE` in `townview.py`): found by comparing every square of every map with the squares that hold a whole tree. Without this they are painted flat on the slope.
* doorways without a door: the drawing shows the floor inside through them, so a front with a square one can walk on in its first row is an opening (`way` in `townview.py`), never a wall with that floor on it. Doorways the picture hides, in back walls and between wagons, are in `openings.py`; they were found by looking for walkable squares under a roof next to walkable squares outside.

`storeys.py` does the same for rooms. The console kept upper floors and cellars on empty squares of the same map. A staircase stands on the same
square on both floors, so the table of teleports is enough to hang every room above, below or behind the place it is entered from.

## 3. Decide what each square is

`Place.__init__` in `townview.py` gives every square a kind: ground, water, tree, wall, low (furniture), rock, void or fence. It uses

* the *blocked* and *roof* bits,
* the share of each colour number in the block's picture. The palettes are arranged alike, so water is colour 11 or 12 on nearly every map
  and unseen squares are colour 0 or 14,
* the neighbours: a wall top is a grey, blocked square whose lower neighbour is the front of a wall,
* short lists of block numbers per map for what no rule gets right.

The first maps were done with lists, the later ones by general rules with a list of exceptions. Those exceptions are the dictionaries at the
top of `townview.py` (`COUNTERS`, `LIFTS`, `POSTS`, `HILL`, `CAPS` and so on). When something looks wrong, that is the place to look first.

## 4. Stand the picture up

This is the heart of it. The game's artists drew every wall as seen from above and in front: **first its top, and on the squares below that its
front.** So the texture for the front is already there. It is only lying down.

```
 the map, flat                    in 3D, seen from the side

 [ top   ]  row 5                        ____ top (row 5), lifted to wall height
 [ front ]  row 6      becomes           |
 [ front ]  row 7                        |    front (rows 6-7), hung upright
 [ floor ]  row 8                    ____|    floor, everywhere
```

`set_state` finds for every top how many rows of front hang below it. `_walls` then builds, for each top square,

1. the top at wall height, moved forward to stand over the foot of its front,
2. the front, upright, with the rows of the map drawn over it as one picture,
3. the other three sides wherever a neighbour leaves them open. The game never drew these, so `_dress` picks the building's own most usual piece of
   wall and its corner stones.

Then there is

* **Floor** under everything. Where a wall was drawn on it, the most usual floor picture of that room is laid.
  For this the texture has three parts: the map as drawn, the same map with everything standing removed, and a column of spare wall pictures.
* **Roofs** (`_roof`). Squares with the same roof number form one roof. Its height rises with the distance from its edge.
  The painted shadow is replaced with roof tiles because the lighting makes its own.
* **Doors** are drawn one square high, get their full height, and the wall above them gives way.
* **Stairs** (`stairs.py`) are a flat picture on one square. Up becomes steps through the wall to a landing, down a shaft with steps.
* **Furniture** (`_boxes`): the drawing of a table or chest has a top and a front as well, so it becomes a box with both.
  Shelves, counters, crates and chests (`furniture.py`) are first recognised by the colours of their rows, because one piece is often drawn across
  several squares, with its back on the wall behind it and its foot on the floor before it. Each is then built whole, and the wall and floor get plain pictures.
  A chest is always one of the first two blocks of the tileset, so it is known by its block and not by its colours. On uneven ground it
  stands level, at the height of the floor from which one opens it.
* **Round things** (`rounds.py`): tables, barrels, jars and wells are a profile turned about an axis, with the game's picture wrapped round.
* **Trees** are cut out of their square and always face the camera. So are characters, whose pose depends on where one looks from:
  the game has three views of each and the fourth is mirrored.
* **Rock** (`_nodes`): the height grows with the distance from the edge of the rock.
* **Single buildings** the rules cannot do are modelled by hand from their drawing: the circus tent (`bigtop.py`) and the stage and rope fence in it (`circus.py`), the statues and the desk and flowers of the school in Manarina (`statues.py`, `classroom.py`), bell tower
  (`belfry.py`), statue cave (`shrine.py`), the rock round it and the cave with the pool (`grotto.py`), the chamber of water behind the wall that parts (`sanctum.py`), log cabin's surroundings (`outlands.py`), the castles on the overworld (`castle.py`) and the sunken
  channels, waterfall and sea serpents of the castle hall (`pools.py`), the terraces on the roof of the school in Manarina and the round pipe
  through its floors (`terraces.py`), its machine that turns people into chickens (`changer.py`), and the machine with the egg among its consoles (`laboratory.py`). `breach.py` breaks the holes into a wall that
  the game draws as ground on top of it.
* **Levels** (`levels.py`): terraces, cliffs and castles on a rock are drawn flat, with a row of rock below each edge and stairs in between.
  A short table per map says how high each level lies; which squares belong to it is found by walking from one of them as far as one gets without the stairs.
  Everything is built as if the ground were flat and then lifted by the ground below it, while rock hangs like a net from one level to the next.
  `mounds.py` does stepped altars, `fences.py` wooden fences, `burrow.py` the cave under the mountain battle, `engine.py` the engine of the caravans, on the same lines and heights as the wagons, and `camp.py` the tents, which open while Max is in one, and the caravans on their wheels.
* `niche.py` puts the wall behind the priest in three churches, with the holy sign on it. The game draws that sign on a square that looks like a wall top or like water.
* `icerooms.py` builds the six small rooms on the lowest ice platform. The game draws such a room's wall top, its inside and its black front one below the other, so the top is set as far south as it was drawn too high. The walls get a doorway one can look through.
* `icesteps.py` builds the ice platforms themselves. It reads the drawing in thirds of a square: a dark riser with a white edge, a light tread, a side tread with a white line along its outer edge, or hanging ice. Starting at the platforms it counts risers and white lines, which gives every third its height. Tops are level, every drop is an upright side, and where nothing lies below, the ice hangs down and ends in points. A net of slopes, as used for hillsides, made these ledges wavy.
Heights spread from a seed square over everything one can walk on (`levels.py`). A palm that was cut out of its square still blocks the way: otherwise the height of the shore runs into the bed of a drained lake.
* `stakes.py` does the palisade of the harbour town with its gate, and the boards and logs beside it. The gate is only there while the map in memory has it.
* a battlefield can begin in the middle of a map, so the game's square of a unit is counted from that corner. Heights are looked up with the corner added, or people stand in the air.

Every mesh is a plain list of triangles with position, normal and place in the texture. All pictures come from the running game, which is why
fades, flashes and palette changes show in 3D too.

The land between the seven overworld maps is made up. Its edges are not: `overland.py` finds, for every pair of grounds and every side,
the commonest picture the game itself draws there, and lays that along the filled-in squares.

The overworld (`landview.py`) works with heights instead. Forest, hills and mountains rise from the edge of their patch, on a grid of
quarter squares, built in tiles of 32 x 32 squares around the player.

## 5. Beyond the edge of the map

The console never showed what lies past a map's edge or behind its rooms, but a free camera does. The rules, in order: black squares
nobody can reach are filled with the land beside them (`_blanks`), the last row goes on outward without its ragged tufts (`_bare_edge`),
separate rooms are taken off the map, and so are pieces the game only stores there until the story needs them. The circus tent is
one: the game copies it into the town, and only that copy is shown. People the story has no use for are parked on closed squares at the edge of the map
and are left out (`parked` in `townscene.py`). Caves and halls simply end in the dark.

Towns are different: from the street one should see the mountains, woods and sea that lie round their icon on the overworld. `vista.py` reads the
squares of the overworld round that icon, enlarges each nine times and builds them as low, coarse ground from two squares beyond the town's edge. The
town's own edge decides what stands right beside it, the overworld takes over within about nine squares, and the grass takes the town's own green.

### Things built by hand

Some places have a shape no rule finds. Each has a module of its own: `lids.py` (roofs for houses the game shows open), `keep.py` (a castle one only ever
sees from inside, with walls, gate and towers outside), `chasm.py` (a bridge over the sea, built from its drawing column by column) and `figures.py`
(statues and torches drawn across several squares, cut out and stood up as one piece).
`tavern.py` holds a bar (its drinks cabinet and its table), the wardrobes, and headboards of beds.

The game draws some back walls so low that a bookcase under them has no depth left. `Place._step_back` in `townview.py` finds these (a shelf that ends two
squares below the wall's top) and puts the wall a square further back, with floor in front of it. A wall beside an opening only gets thinner.

Where a town has a hill of its own at the edge of its map, `PEAK` in `vista.py` makes the hills outside as high, and both sides share the same corner heights.

### Places the story changes

When a map loads, the game copies parts of it over other parts if certain events have happened: spare drawings lie beside the real place.
Most of these changes are read like any other block. `story.py` holds the ones that change a place as a whole (a caravan that has left, a lake that
has run dry, an altar that has moved): one square of each such map tells which of the two it is, and the map is built anew when that square changes. `COPIES` lists all other squares
the game copies something else to (such as the yard where the circus tent goes up); a map is built anew when those change too.
It also holds changes that run in steps while one watches. The helpers prepare every step as soon as Max comes near (`coming`), otherwise
the view would jump from the first to the last. The passage behind the waterfall in the castle hall is in `pools.py`.

To check a change: copy the same blocks in a test copy of the running game, well away from Max (the app falls back to the original picture
when the squares around him are not the ones on screen), and walk back.

## 6. Water, light and things in the way

* `water.py` is a wave equation on a small grid. The pixels of the map that are water form its shore, and characters stir it.
* One sun with a shadow map, and point lights at hearths and torches (`round_places.py`).
* A character behind something is drawn once more, see-through, on top. Another mode cuts a hole round them instead.

## 7. Fights

A fight close-up is no map but two layers and some sprites. `fightlayers.py` takes them apart in memory again: backdrop, enemy, ally, weapon, spells,
windows. `fightscene.py` stands the backdrop up behind a floor. Where each wall meets the ground was marked by hand (`make_stages.py`), and the floor
is one of the game's own tiles in the colours of the painted ground. The camera is fixed, as the painter meant it.

## 8. Cutscenes

The camera must stand still in a cutscene, so the app has to know that one is running. There is no flag for that in the game's memory, but
there is something just as certain: **the program's stack.** Every cutscene is called from one of eight places in the ROM. While
one runs, the address to return to lies on the 68000's stack (`Core.stack` in `md_core.py`, `CUTSCENES` in `app.py`).

`Scene.stage` then holds the camera. If the game takes its own view elsewhere, it waits until that view has come to rest and cuts there.

## 9. Keep it running at 60 frames a second

Rebuilding a town takes longer than a frame. `workshop.py` runs helper processes that work out what a town looks like with *this* door
open or *that* roof lifted before it happens, and the main program only swaps the parts. Loading between joined maps is run as fast as the PC can behind the 3D view.

## 10. Checking

* Position checks, as above, over tens of thousands of frames.
* `check_app.py` runs the real app without a window and checks that every character stands on their square.
* Doorways: every opening in every wall is listed with what lies behind it. One that leads nowhere is a wall drawn too low, not a door (`SHUT` in `townview.py`).
* Stairs: the game's own table of teleports says which stairs belong together; one must go up and the other down, and each pair is walked both ways in the game.
* For the look there is only looking. Every map was rendered from four sides at a grid of spots, several hundred pictures in all, laid out as contact sheets
  and gone through. Most faults were rules that held on one map and failed on another, so all maps were done again after each change to a shared rule.

## Adding or fixing a map

1. Render it from four sides and note what lies flat that should stand, or stands that should lie flat.
2. Print the block numbers there: `Atlas(rom).town(n).a & 0x3FF`.
3. Is it one of the lists at the top of `townview.py`? Add the block or the area.
4. If the same fault shows on several maps, change the rule in `set_state` instead, and look at all the maps again.
