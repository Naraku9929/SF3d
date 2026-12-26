# SF3d

A live 3D view for *Shining Force* (Mega Drive / Genesis). The app runs your own copy of the game in an emulator core and
switches between the original picture and a 3D view of the same moment with one key. The game stays in charge: positions, facing,
terrain, menus and colours are read from the console's memory on every frame, and the 3D view never writes to it.
One key does, if you want it to: K skips a battle.

It covers every town, castle, cave and ship, both headquarters, the whole overworld as one land, all 30 battles and the fight close-ups.

**This is an unofficial fan mod. It is not made, endorsed or supported by SEGA, and it is not connected to SEGA in any way.**
*Shining Force* and everything in it belong to SEGA. No part of the game is in this repository: no ROM, no graphics, no maps, no text.
You need your own copy.

How the 3D is made from a flat tile map is explained in [METHOD.md](METHOD.md).

## What you need

1. **The game.** The ROM comes from the Steam game *SEGA Mega Drive and Genesis Classics*, which keeps its games as plain files in a folder
   for uncompressed ROMs. You need the US version of Shining Force: 1,572,864 bytes, MD5 `4b4acbe75ff7aaeb534ab78ed95910d1`.
   Please don't ask for it here.
2. **[SF1DISASM](https://github.com/ShiningForceCentral/SF1DISASM)**, the community's disassembly of the game. The scripts look up memory
   addresses by its labels.
3. **The [Genesis Plus GX](https://github.com/ekeeke/Genesis-Plus-GX) libretro core** for 64-bit Windows, `genesis_plus_gx_libretro.dll`, for
   example from the [libretro buildbot](https://buildbot.libretro.com/nightly/windows/x86_64/latest/). It has its own licence, which does not
   allow commercial use, so it is not included.
4. **Windows, Python 3.11 (64-bit)** and a graphics card with OpenGL 3.3.

## Setting it up

```
git clone https://github.com/Naraku9929/SF3d
cd SF3d
git clone https://github.com/ShiningForceCentral/SF1DISASM disasm/SF1DISASM
pip install -r requirements.txt
```

Then:

* copy the ROM into the `SF3d` folder and name it `SHININGF_U.68K`,
* run the disassembly's own `split.bat` with the ROM once, as its README describes (the fight backdrops are read from the files it makes),
* put `genesis_plus_gx_libretro.dll` in `live3d/core/`.

```
SF3d/
  SHININGF_U.68K                              your ROM
  disasm/SF1DISASM/                           the disassembly
  live3d/                                     the scripts
  live3d/core/genesis_plus_gx_libretro.dll    the emulator core
```

`python live3d/check_setup.py` says what is still missing. Double-click `live3d/Play.bat` to play, or `live3d/First battle.bat` to go straight
to the first battle through the game's own test menu.

The first start takes longer, because floors for the fight scenes and the shape of the first battlefield are worked out from your ROM and kept
beside the scripts (`*.npz`). Those files contain parts of the game, so please don't share them. `.gitignore` leaves them out.

## Keys

| Key | Does |
|---|---|
| Tab | original picture / 3D |
| Arrows, Z X C, Enter | D-pad, A B C, Start |
| F, Shift+F, or click a character | drop the camera behind them |
| O | back to the overview |
| Drag, Q E, wheel | turn and zoom the camera |
| V, L | water, lighting on/off |
| H | things in front of a character: faded, bubble, mixed |
| K, twice | win this battle at once |
| F5, F9 | save, load state |
| F11, F1 | full screen, help |

In the game's cutscenes the camera stands still. It only cuts to another place when the game itself moves its view there.

## Skipping a battle

Press K twice during a battle. The app takes the enemies off the field, ends the turn that is going on, and the game then declares its own victory:
its flags, the scene after the battle and new members all come as usual. When the talking is over, walk Max on to the exit.
Nobody earns experience or gold for a skipped battle, and the enemy leader's last words are not shown. Max may end it with more health than he had.
K is the only thing in the app that changes the game's memory (`skip.py`). It does nothing unless you press it.

## Good to know

* The game stores no heights. Wall heights, hills, the backs of buildings, the sea and everything past a map's edge are additions.
* The coast between the overworld's seven maps is invented. The author's version was drawn after a map of Rune; without that
  picture the maps' edges simply run on into open sea.
* The original picture is shown for title and storyteller screens, full-screen menus and the sea voyage in chapter 5.
* Only the US version works. Names, addresses and block numbers in the scripts belong to that one.

## Licence

The scripts and texts in this repository are under the [MIT licence](LICENSE). That covers only what is in this repository. It does not cover the
game, its graphics, maps, music, text, characters or names, the disassembly or the emulator core, which belong to their owners.

Thanks to the people of Shining Force Central for SF1DISASM, to Eke-Eke for Genesis Plus GX, and to the Unicorn, numpy, pygame-ce and Pillow projects.
