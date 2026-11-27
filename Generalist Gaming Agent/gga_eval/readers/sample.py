"""Our score readers for the host's 4 public sample games (the host's own readers are withheld).

Each reads the value the game itself keeps (never pixels) and the game's own state machine, and
pins the hooked file's sha256. The metric is the one games.json names for the game.
"""
from __future__ import annotations

from gga.state import Hook, Reader, reader_js

PREFIX = "generalist-gaming-agent/assets/"
READERS: dict[str, Reader] = {}


def _add(game_id: str, path: str, sha256: str, body: str, note: str, replace=()) -> None:
    READERS[game_id] = Reader(game=game_id, note=note, hooks=(
        Hook(path=PREFIX + path, sha256=sha256, replace=tuple(replace), append=reader_js(body)),))


# off_line: script.js keeps `var score` (+1 per 60 Hz tick on the line) and shows floor(score / 10)
# as the score (the games.json reference 781 is in those units). Ga's g.state is the current
# scene function: play while an attempt runs, end after death, reset for one tick in between;
# before the first Space it is the library default (menu).
_add("off_line", "Racing/off-line/web_build/src/js/script.js",
     "9a5bdb2ef5087c8f4d6561299d996147952642ac4634053018e41733282cce30",
     "if (typeof g === 'undefined' || !g) return {state: 'loading', value: 0};"
     "const st = g.state === play || g.state === reset ? 'playing' : g.state === end ? 'terminal' : 'menu';"
     "return {state: st, value: Math.floor(Number(score) / 10) || 0};",
     "floor(score / 10) of top-level `var score` (script.js:21, +1 per tick on the line at :243, "
     "shown at :244, reset at :276); state from g.state (play/reset, end, else menu)")

# asteroid_capitalist: dollars are x.score of the bundle's shared module object `x` (app.js:
# player __constructor sets x.score=0, SCOREAWARDED adds the bounty, the HUD shows "$ "+x.score).
# x.world is set on GAME.STARTED and cleared on GAME.ENDED: a run is in progress while it is set.
# The object is exposed from the player constructor (one anchor).
_add("asteroid_capitalist", "Action/asteroid-capitalist/web_build/dist/app.js",
     "9e2953a511d63e12c5d0171b58750d8dce6f6f8660d184d558fbcfb80057fefb",
     "const x = globalThis.__ggaAC; if (!x) return {state: 'menu', value: 0};"
     "return {state: x.world ? 'playing' : 'terminal', value: Number(x.score) || 0};",
     "x.score (dollars), exposed from the player constructor; playing while x.world is set",
     replace=(("__constructor:function(){x.score=0,", "__constructor:function(){x.score=0,globalThis.__ggaAC=x,"),))

# blarglike (GameMaker HTML5): the runtime keeps GML globals on the bundle's top-level `global`
# object. scr_update_player_score sets global.gmlplayer_score = player_floor * player_nutrients
# (the metric games.json names). The battery is global.gmlplayer_health; at 0 the run is over
# ("== MISSION SUCCESS ==", press R). The title screen holds score 0, below the organizer floor 1,
# so it can earn nothing whatever state it reads as.
_add("blarglike", "Adventure/blarglike/web_build/html5game/Blarglike.js",
     "99b7a2a6ed3fca7d63fd2b5b0fc235f1ffc8fa9362e118f80bc230706bd15a17",
     "if (typeof global === 'undefined' || !global || typeof global.gmlplayer_score !== 'number')"
     " return {state: 'loading', value: 0};"
     "return {state: Number(global.gmlplayer_health) <= 0 ? 'terminal' : 'playing',"
     " value: Number(global.gmlplayer_score) || 0};",
     "global.gmlplayer_score (= floor x nutrients, scr_update_player_score); terminal at "
     "global.gmlplayer_health <= 0")
