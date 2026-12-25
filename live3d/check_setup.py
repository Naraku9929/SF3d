"""Says in plain words what is missing before the app starts. Nothing of the game comes with these scripts."""
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
SIZE = 1572864                                           # the US release


def missing():
    out = []
    rom = ROOT / "SHININGF_U.68K"
    if not rom.exists():
        out.append(f"The game: put your own copy of the US ROM at {rom}")
    elif rom.stat().st_size != SIZE:
        out.append(f"The game: {rom.name} is {rom.stat().st_size} bytes and should be {SIZE}; this is another version of it")
    disasm = ROOT / "disasm" / "SF1DISASM" / "disasm"
    if not (disasm / "sf1const.asm").exists():
        out.append(f"The disassembly: clone https://github.com/ShiningForceCentral/SF1DISASM into {ROOT / 'disasm' / 'SF1DISASM'}")
    elif not (HERE / "stages.npz").exists() and not (disasm / "data/graphics/battles/backgrounds/background00.bin").exists():
        out.append("The fight backdrops: run the disassembly's own split/split.bat with your ROM once (see its README)")
    try:
        import numpy, pygame, PIL, unpack                # unpack is the one that needs unicorn
    except ImportError as e:
        out.append(f"A Python package ({e.name}): pip install -r requirements.txt")
    if not (HERE / "core" / "genesis_plus_gx_libretro.dll").exists():
        out.append(f"The emulator core: put genesis_plus_gx_libretro.dll in {HERE / 'core'}")
    return out


if __name__ != "__main__" or len(sys.argv) < 2:
    lacking = missing()
    if lacking:
        sys.exit("Something is still missing (README.md says where to get it):\n\n  " + "\n  ".join(lacking) + "\n")
if __name__ == "__main__":
    print("Everything is in place.")
