"""Skipping a battle: the one thing in this app that changes the game's memory, and only when asked to.

The enemies are taken off the field the way the game takes off the fallen (combatant entry = -1, bsc17_ in battlesceneengine.asm) and
the turn is ended with ordinary button presses; somebody else's turn is let out first, with Max's health kept up so that it cannot be the
end of him. CheckBattleEnd then finds nobody left, and everything after that is the game's own victory: the event flag, the scene after the
battle, new members, the way on.
"""
from sf1state import L

TURN = 0x824E                    # BattleLoop -> sub_83E6: somebody's turn
WALK = {0x9E3C, 0x9E42}          # sub_9D08: the one whose turn it is can be moved about
DONE = 0x825A                    # BattleLoop, loc_8254: a turn is over, and CheckBattleEnd comes next
MENU = 0xA172                    # sub_9D08 -> sub_BEE0: the menu of attack, magic, item and stay is open
STAY = 3                         # rjt_BattleMenuActions


def on(rd):
    """Is there a battle going on that can still be won?"""
    at = lambda n: int(rd.r[L[n] & 0xFFFF])
    return not at("byte_FFB4D7") and at("CURRENT_REGION") < 0x80 and bool(enemies(rd))


def enemies(rd):
    a = L["COMBATANT_DATA"] & 0xFFFF
    return [a + 16 * i for i in range(32) if 0x80 <= rd.r[a + 16 * i] < 0xFF]


def health(rd):
    """Where Max's hit points are in memory, how many he has and how many he can have."""
    a = (L["FORCE_MEMBERS_DATA"] & 0xFFFF) + 20
    return a, rd._w(a), rd._w(a - 2)


class Skip:
    def __init__(self):
        self.frames = self.wait = 0
        self.cleared = False
        self.tried = 0

    @staticmethod
    def heal(core, at, n):
        core.poke(at, n >> 8)
        core.poke(at + 1, n & 255)

    def stop(self, core, rd):
        """Called off: Max has his own health back."""
        at, hp, most = health(rd)
        self.heal(core, at, min(hp, most))

    def clear(self, core, rd):
        for a in enemies(rd):
            core.poke(a, 0xFF)
        self.cleared = True

    def buttons(self, core, rd):
        """What to press in the coming frame; None when the battle is won, or over some other way."""
        self.frames += 1
        won = rd.b("byte_FFB4D7")
        at, hp, most = health(rd)
        if won or hp == 0:
            if hp > most:
                self.heal(core, at, most)
        elif hp < 200:                                    # the turn that is still going on must not be the end of him
            self.heal(core, at, 200)
        if won and self.cleared:
            # the cursor is still tied to the squares the walker could reach; choosing a target unties it (sub_9D08), a turn that ends with
            # "stay" does not, and some of the scenes after a battle could then never bring the view to their place (sub_8E52)
            core.poke(L["byte_FFB538"], 0)
        if won or hp == 0 or self.frames > 60 * 60 * 5 or not self.cleared and not enemies(rd):
            return None
        s = core.stack()
        calls = {int.from_bytes(s[i : i + 4], "big") for i in range(0, len(s) - 3, 2)}
        who = int(rd.r[(L["COMBATANT_DATA"] & 0xFFFF) + 16 * (rd.b("CURRENTLY_MOVING_COMBATANT") & 31)])
        self.mine = TURN in calls and who < 0x80
        if DONE in calls and TURN not in calls:
            self.clear(core, rd)
        if not self.mine:
            return ()
        if self.wait:                                     # a button is held for four frames, then let go for a while
            self.wait -= 1
            return self.held if self.wait > 12 else ()
        if WALK & calls:
            self.clear(core, rd)
            self.tried += 1
            self.held = ("B",) if self.tried % 4 == 0 else ("C",)      # no menu while standing on a friend's square: go back first
        elif MENU in calls:
            self.held = ("C",) if rd.b("CURRENT_DIAMOND_MENU_SELECTION") == STAY else ("DOWN",)
        else:
            self.held = ("B",)                            # out of whatever else is open
        self.wait = 16
        return self.held
