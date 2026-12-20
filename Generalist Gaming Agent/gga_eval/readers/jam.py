"""Score readers for the 54 js13k jam games of the community test set
(Kaggle dataset alexchilton/gga-open-jam-games-test-set, tools/extra_games.py, 2026-11-26).

The readers below are adapted from that file (its README: "Our files ... are free to use
and change"). Theo's Escape reads the saved room index. Paths are relative to our asset root (data/), the jam copy of
off_line is registered as jam_off_line, and each hooked file is pinned to the sha256 recorded in PINS
when this module was generated (theirs recomputed the hash from the file at import, which pins nothing).
"""
from __future__ import annotations

from gga.state import Hook, Reader, reader_js

PREFIX = "gga-open-jam-games-test-set/data/extra_games/"
RENAME = {"off_line": "jam_off_line"}
READERS: dict[str, Reader] = {}
PINS = {
    'Action/deserter/src/main.js': '61963eca2ab62f3e49af72112765df480c97f77d5aa22a1eaf8ef5dc83069b22',
    'Action/far_from_ground_control/index.html': '8206a2d1106c922cf226988ae76740c75fe332f94762aaac3ce3a000617b11d1',
    'Action/gauntlet_13c/project/13CGAUNTLET/game.js': '2859dc4932cc54b85771afceffa81c6456db40cc1f9ec18e410c010a6796ce59',
    'Action/pulse/js/scene-game.js': '89ddea418e94faf206afcd7eefb34c16c49c0b854c5176a5b676043f438b2028',
    'Action/ranger_down/browser.js': 'bab23ce2673ece48b43386ff677189837ffd556f61a7c89bad60f92c7b5115b8',
    'Action/star_crasher/scripts/star-crasher.js': 'ff793452d60e23c4d8ae572fa43abde5ab3f15efd04856a7d912bbb9bb5f0343',
    'Adventure/cat_out/build/index.js': '6ed7c076d27a13570b3ba3c417e53c8bf46bf5b96c6e2bc6de5a42a065f3a0bf',
    'Adventure/rogue_reversal/index.html': '17b91b7a9962f91874e982da6c4f37a38e66f32ffb69622d7e4b07e97326927c',
    'Adventure/rogue_reversal/js/game.js': 'a4db43a61c5d20fa844f7f42d7d9385e04f97ffabb52db8a01a1574ae0eeedba',
    'Adventure/tir/index.html': '22ea0327076527aa80932b8ebbcdb391099839797558ff5f964d05ea46ba107f',
    'Arcade/bridge_the_gap/dist/game.min.js': '517e8042dc2da7010cc81f864af8edd3bfc5860d489fb82821a6ce6c03cc43f3',
    'Arcade/dive_and_pick/index.html': '8d6f14ecd053b97fa88060cc87b6fd104c6bab556159b36caccf09ae62f59b40',
    'Arcade/dodge_that_shit/src/game.js': '1ec999568deb226d5641094cfae881001295e797cdacdf846b4c1caa3b9e26d2',
    'Arcade/hyperspace/index.html': '1f9b344a5ca3fcd4f7dc9588d025577dd28f1872cb203b4e9be903223f267fbb',
    'Arcade/nine_lives/index.html': '8ba26e62b2bdc04ab0afaa7dee2bd2bbdc9ea2c83effe28a883ce5d2daf1826d',
    'Arcade/off_line/js/script.js': 'db9fbe30274e13b1c8f010add51b9b6ad13c60ad1a08a23a5d30eea31284d908',
    'Arcade/refuel_factory/src/game.js': '61c160be5cd8d9b8a288b22d68359edf0f0b4a594e396f0159170e0c7f7e0dcd',
    'Arcade/road_frogger/assets/js/points.js': '01115b25d02c0d949827c21d87fa0fdf69c7baa455183b08d856148f1424e6ba',
    'Arcade/stay_off_the_line/index.html': '82657e0e08224f3a4cb1a7df32b8e347b1a3202e10ba0f10e211a6d817217cfa',
    'Clicker/master_13k_suns/index.html': 'c5721b8e7af0acc67d2c7fdb0863dce472f14fb936c5837d8a0882b4c7edb246',
    'Clicker/rainbow_right_there/index.html': 'b6b003fc3f027372e3ff97d0c3acc776d172fe2d3b33bb749fd7df23c091b267',
    'Clicker/rainbow_right_there/src/game.js': 'a349f8235ea71abd477a49bd40cc391c162d6c74dbfbfa5f2f53d1e103696571',
    'Platformer/backspace_figadore/main.js': '82315de8c2186faec00636e5718fb08ebf4cb443ca27661d6e663a4c511689b6',
    'Platformer/bittrip/game.js': 'f340466b8da8b09f2e3ce331af4d60cdd8be5f78786e7e3dd83727efc63ab353',
    'Platformer/boing_kat/js/game.js': '2e12813c4e25aab1752d2ef8c7f0e302c1b52d4a99d9211c52b402e6dfb29868',
    'Platformer/falling_down/js/game_reverse.js': 'd058912652e3b94f093e05deb906d600f2aa8eda310888786ee8cf110bdc1334',
    'Platformer/glitch_blob/js/game.js': '416cbe9d5fe0696425cf9cd8c314fa6592f788aba51c82be86a09629833daa4e',
    'Platformer/goblin_tower/script.min.js': 'ce681cf51470342f41c4eb5986c262600ec3eb8a7343af3fd9f7423239c0bb02',
    'Platformer/super_bunny/index.html': '5f22c5416e092046ddfc94e727d1cc79fd32419997fb89481cc25d5fd79e620e',
    'Platformer/theos_escape/script.js': '2e48d96983f3395715072622682bbe70cebbcf60e6e7c37c20371767e1e1434d',
    'Puzzle/glitched_15/dist/game.min.js': 'e8035bdd10171622187f1128ab1236b2b76d4daf98b14ef4376516fb2dbba03f',
    'Puzzle/lost_parents/main.js': 'da2d6c4e9c90a1326d7791e6a5e060cc05ca5d1ff019b80184844018565139a6',
    'Puzzle/sciara_of_colors/js/game.min.js': '1f712f96c9765e5536f8e3b8ea4b7d4bae5e35f5b69973f5cfc18bed216b5f66',
    'Puzzle/shapeblocks/13kgame.min.js': 'b32eb33884be9c733913344caa54bcd7199a64b7196b081463119070e4e5d3e5',
    'Puzzle/terraform/game.min.js': '07d9fa3e5cca1e254c09a066bf184bca42500625a84b23508308db48ac40d6ae',
    'Racing/lazer_car/game.js': '73ea5187ca4d6326efb146199be85315be07f88aa16d27bf5d57c7b3cb833f46',
    'Racing/lovely_drive/src/main.js': 'ae8cb9a814ec83e05764219b8987b03de01ea4f3e492f9e3a67830cea2bf103d',
    'Racing/rainbow_dash/src/main.js': '5c624c4b657fb24d2c20b6fabe5a4f671ea0070fabb0df321a80070d88e7b408',
    'Racing/roads/player.js': '482b214037c2d7ef508bd6bc9388c54c7c47e4b8c717733c64d3ed7632091f85',
    'Shooter/blast_13kb/scripts/util.js': '1ac2f8ea15c94f6723363cfaaa53a819cbf0e5452f5b1ffeea3243b9bb090bde',
    'Shooter/junojs/index.html': '8f349ba63b5122d0cfc3bf4cbaad5c4663c114207be70d57c7193cd0337f027f',
    'Shooter/radius_raid/js/enemy.js': '2bf3ea6b5fae1e0b30675837553871c5218fca1a0a1dbc7fd3524e02a017c022',
    'Shooter/reverse_ground_battle/game.js': 'ce8930b66d5f0935a4f299bccd8687cb706646b1167f3bffc0f63c345079fa03',
    'Shooter/sopwith_back/scripts.js': '0acc83433f1d62dc838695fb4e0c77fe49dbf2662aaab5f2c8462f2bea671547',
    'Shooter/space_invaders_reimagined/js13.js': '3b8c29a542aa966a6576aa21e241ad9b36490625b9b7bce4c397d5700750e439',
    'Shooter/starship_toggle/script.js': '403d1ef9054215ee9270166625edfbf0cac34dea6f262e0a0c16cd184cc6042d',
    'Shooter/super_section/js/Hud.js': '8b67c858883b0016a7db3e7cfd1474708c06d85569954fa313a6bd0565a4dbe4',
    'Shooter/unicorns_trial/script.js': '61d016b011fb3155bf43e2903cd599c2493b3bce01c0d63b0ba87845d062ba8c',
    'Sports/backout/bundle.js': '2ec7d1b1453515f834da959e152397be53f4d773dfe2143f084ea615de805b72',
    'Sports/fat_kids_trampoline/bundle.js': '1c039ab6ee8cc29c641f1fdbbde59f3ae97510c7ee2d1e48f4114778c375a824',
    'Sports/gravity_golf/main.js': '719bdb0e5cab88d054ef3e743d3b9ec944499f1502848cb267f0c7ae6fe27e34',
    'Strategy/captain_katamov/game.js': '0743dc5189dbb87fe2a4c150d2cef0f6eabcca834c90448e8b44c05bbf22b31e',
    'Strategy/domination/docs/domination.32fceb40.js': 'c89bb4d0830e22a1ce55cdd45f8ee7e4a78569365cc96cc4ee7b69047d40dcda',
    'Strategy/petty_kingdoms/index.html': '126ddf6a30239ad8e3a5631dabc488af28ab7231f28a3d85acd1b14c64b225fc',
    'Strategy/protect_the_base/index.js': '1e2f049c7a35f12d2c31955a452d943d6de602fbb5c655a7d0b25787bd6cf75f',
    'Strategy/unicorn_castle_defense/game.js': 'bd2b57bf605fb86cb8907ca1d4e00bb9b29af30a2ff477b4f3a7d7f14c1df38b',
}


def _reader(game_id, path, body, note, replace=(), html=False, more=()):
    js = reader_js(body)
    gid = RENAME.get(game_id, game_id)
    READERS[gid] = Reader(
        game=gid,
        hooks=(Hook(path=PREFIX + path, sha256=PINS[path], replace=tuple(replace),
                    append=f"<script>{js}</script>" if html else js),
               *(Hook(path=PREFIX + p, sha256=PINS[p], replace=tuple(r)) for p, r in more)),
        note=note)


_PLAY = "state: 'playing'"
# ---- a score the game itself keeps or shows -------------------------------------------------------------
_reader("bridge_the_gap", "Arcade/bridge_the_gap/dist/game.min.js",
        "const e = document.getElementsByClassName('game-score')[0];"
        f"return e ? {{{_PLAY}, value: parseInt(e.innerHTML, 10) || 0}} : {{state: 'loading', value: 0}};",
        "the .game-score text, dist/game.min.js:1 (Bridge.moveGame +1, awardBonus +2)")
_reader("goblin_tower", "Platformer/goblin_tower/script.min.js",
        f"return {{{_PLAY}, value: Number(score) || 0}};",
        "top-level `let score` of script.min.js:1 (height, shown as SCORE)")
_reader("gravity_golf", "Sports/gravity_golf/main.js",
        f"return {{{_PLAY}, value: Math.max(0, Number(game.planetCount) - 2) || 0}};",
        "DEFINED from state: levels solved = game.planetCount - 2 (main.js:4 start 2, main.js:92 +1 per win); the game scores strokes, which are no progress measure")
_reader("falling_down", "Platformer/falling_down/js/game_reverse.js",
        "return typeof globalThis.__ourPts === 'function' "
        f"? {{{_PLAY}, value: Number(globalThis.__ourPts()) || 0}} : {{state: 'loading', value: 0}};",
        "`points` in game_reverse.js:19 (IIFE; a getter is injected before it), drawn as POINTS at :327",
        replace=(("var canvasWidth = 640,", "globalThis.__ourPts = () => points; var canvasWidth = 640,"),))
_reader("roads", "Racing/roads/player.js",
        f"return {{{_PLAY}, value: Math.floor(Number(distance)) || 0}};",
        "top-level `var distance` of player.js:21 (metres, +4*T*speed per tick at :75, drawn at :102)")
_reader("lovely_drive", "Racing/lovely_drive/src/main.js",
        f"return {{{_PLAY}, value: Math.floor(Number(score)) || 0}};",
        "`score` of src/main.js:16 = distance in world units (+velocity per frame at :111)")
_reader("glitch_blob", "Platformer/glitch_blob/js/game.js",
        f"return {{{_PLAY}, value: Number(points) || 0}};",
        "top-level `points` of js/game.js:16 (the game's own currency, starts at 130, shown at :67)")
_reader("theos_escape", "Platformer/theos_escape/script.js",
        "const saved = JSON.parse(localStorage.getItem('theos') || '{}');"
        f"return {{{_PLAY}, value: Number(saved.index) || 0}};",
        "Room reached, saved by Game.prototype.next after each transition. "
        "The controller is local to onload and window.game refers to a canvas.")
_reader("domination", "Strategy/domination/docs/domination.32fceb40.js",
        "const e = document.getElementById('s1');"
        f"return e ? {{{_PLAY}, value: parseInt(e.textContent, 10) || 0}} : {{state: 'loading', value: 0}};",
        "P1's share of the board in percent, the #s1 span (src/player.js:27-28: ceil(coords/total*100)); entry is the built docs/ copy")
_reader("terraform", "Puzzle/terraform/game.min.js",
        "return typeof globalThis.__ourHab === 'function' "
        f"? {{{_PLAY}, value: Number(globalThis.__ourHab()) || 0}} : {{state: 'loading', value: 0}};",
        "`habitability` percent (js/game.js:120, :506; minified name `ab` in game.min.js:1), exposed by a getter",
        replace=(("!function(a,b){function c(a){for(var b=0,c=0,e=0;Eb*Fb>b;b++)",
                  "!function(a,b){globalThis.__ourHab=()=>ab;function c(a){for(var b=0,c=0,e=0;Eb*Fb>b;b++)"),))
_reader("cat_out", "Adventure/cat_out/build/index.js",
        "const g = globalThis.__ourGame;"
        f"return g ? {{{_PLAY}, value: Math.round(Number(g.score)) || 0}} : {{state: 'loading', value: 0}};",
        "Game.score (src/Game.js:32, +0.1 per frame at :149, drawn as SCORE), via the instance exposed in run()",
        replace=(("run(){requestAnimationFrame(t=>this.update(t))}",
                  "run(){globalThis.__ourGame=this;requestAnimationFrame(t=>this.update(t))}"),))
_reader("space_invaders_reimagined", "Shooter/space_invaders_reimagined/js13.js",
        "const w = globalThis.__ourWave;"
        f"return {{{_PLAY}, value: Number(w) || 0}};",
        "DEFINED from state: alien wave reached (`currentWave` in aliens.js:13, minified `Z` in js13.js:1, set in startAlienWave); the game shows no score; entry is prepared_index.html",
        replace=(("var a=20*e;Z++;", "var a=20*e;Z++;globalThis.__ourWave=Z;"),))
# ---- no score in the game: defined from state -----------------------------------------------------------
_reader("glitched_15", "Puzzle/glitched_15/dist/game.min.js",
        "const g = globalThis.__ourG; if (!g || !g.tiles) return {state: 'loading', value: 0};"
        "let n = 0; for (let t = 1; t <= 15; t++) { const c = g.tiles[t];"
        " if (c && c.col === (t - 1) % 4 && c.row === Math.floor((t - 1) / 4)) n++; }"
        f"return {{{_PLAY}, value: n}};",
        "DEFINED from state: tiles 1-15 on their solved square, from the Game instance (src/game.js `tiles`, minified `T` in game.min.js:1); the game scores solve time",
        replace=(("E=new Props,T=new Game,", "E=new Props,T=globalThis.__ourG=new Game,"),))
_reader("dodge_that_shit", "Arcade/dodge_that_shit/src/game.js",
        "const t0 = globalThis.__ourT0; if (t0 === undefined) return {state: 'loading', value: 0};"
        "const end = globalThis.__ourDead === undefined ? performance.now() : globalThis.__ourDead;"
        f"return {{{_PLAY}, value: Math.floor((end - t0) / 100) / 10}};",
        "DEFINED from state: seconds alive from loop.start() (game.js:154) to the hit at loop.stop() (:135); the game has no score",
        replace=(("loop.start();", "loop.start(); globalThis.__ourT0 = performance.now();"),
                 ("loop.stop();", "loop.stop(); globalThis.__ourDead = performance.now();")))
_reader("star_crasher", "Action/star_crasher/scripts/star-crasher.js",
        "const v = id => parseInt((document.getElementById(id) || {}).innerHTML, 10) || 0;"
        f"return {{{_PLAY}, value: v('energy') + v('fuel-gauge') + v('parts-gauge')}};",
        "DEFINED from state: energy + fuel + parts gauges on the dashboard (star-crasher.js:274-278 updateShip writes them as text; all start at 0); the game has no score")
_reader("ranger_down", "Action/ranger_down/browser.js",
        "try { return {state: 'playing', value: globalThis.__ourSt()}; }"
        " catch (e) { return {state: 'loading', value: 0}; }",
        "DEFINED from state: keys + chips + disks the ranger holds (browser.js:92-94, read as in drawUi :2521-2526; the whole file is inside `const s = () => {...}`, so a getter is injected after `let api = Game();` at :2700); the game has no score",
        replace=(("let api = Game();",
                  "let api = Game(); globalThis.__ourSt = () => { const s = api[API_STATE]();"
                  " return (s[ST_PLAYER_KEYS] | 0) + (s[ST_PLAYER_CHIPS] | 0) + (s[ST_PLAYER_DISKS] | 0); };"),))
_reader("petty_kingdoms", "Strategy/petty_kingdoms/index.html",
        "const n = document.querySelectorAll('#map path.region[data-player=\"1\"]').length;"
        f"return {{{_PLAY}, value: n}};",
        "DEFINED from state: regions owned by player 1, the data-player attribute of each #map .region path (index.html:1, packed source); the game has no score",
        html=True)


# ---- second batch, 2026-11-24: a score the game keeps -----------------------------------------------------
_reader("gauntlet_13c", "Action/gauntlet_13c/project/13CGAUNTLET/game.js",
        f"return {{{_PLAY}, value: Number(score) || 0}};",
        "top-level `let score` of project/13CGAUNTLET/game.js:29 (= player.points at :135, +5/+10/+1300 in game.js:253, gameObjects.js:300,:530; drawn as SCORE at :338)")
_reader("nine_lives", "Arcade/nine_lives/index.html",
        f"return {{{_PLAY}, value: Number(score) || 0}};",
        "top-level `let ... score=0` of the inline script, index.html:51 (+1 per cheese at the cheese hit, reset in start() :61; drawn as Score)",
        html=True)
_reader("blast_13kb", "Shooter/blast_13kb/scripts/util.js",
        f"return {{{_PLAY}, value: Number(score) || 0}};",
        "top-level `var score` of scripts/util.js:32 (++score per asteroid hit in bullet_sys.js:90, shown in #score by game.js:39, reset at game.js:69)")
_reader("rainbow_right_there", "Clicker/rainbow_right_there/src/game.js",
        f"return {{{_PLAY}, value: Number(globalThis.__ourGold) || 0}};",
        "DEFINED from the game's own counter: gold collected in total, each pickup's `1 + state.sparkle + meta.value` (src/game.js:791 `state.money += ...`); state.money itself drops when upgrades are bought. index.html:7,62 load /src/ from the server root (Vite), made relative",
        replace=(("state.money += 1 + state.sparkle + meta.value;",
                  "state.money += 1 + state.sparkle + meta.value; globalThis.__ourGold = (globalThis.__ourGold || 0) + 1 + state.sparkle + meta.value;"),),
        more=(("Clicker/rainbow_right_there/index.html", (('href="/src/style.css"', 'href="src/style.css"'),
                                                     ('src="/src/game.js"', 'src="src/game.js"'))),))
_reader("lazer_car", "Racing/lazer_car/game.js",
        "const st = typeof game === 'undefined' ? null : game.currentState;"
        "if (!st || st.points === undefined) return {state: 'menu', value: 0};"
        f"return {{{_PLAY}, value: Number(st.points) || 0}};",
        "Gameplay.points of the current state (src/game.js:529, +1 every 100 ms while moving at :551, stops at setGameover :619; `var game = new Game()` :1025, currentState :995)")
_reader("rainbow_dash", "Racing/rainbow_dash/src/main.js",
        "return typeof globalThis.__ourScore === 'function' "
        f"? {{{_PLAY}, value: Number(globalThis.__ourScore()) || 0}} : {{state: 'loading', value: 0}};",
        "`score` inside initGame() of src/main.js:46 (+100/+300 x combo per unicorn caught at :193, drawn as the score); a getter is injected after its declaration",
        replace=(("let score = 0, combo = 0, maxCombo = 0, lives = 3;",
                  "let score = 0, combo = 0, maxCombo = 0, lives = 3; globalThis.__ourScore = () => score;"),))
_reader("super_section", "Shooter/super_section/js/Hud.js",
        f"return {{{_PLAY}, value: Math.floor(Number(globalThis.__ourEarned) || 0)}};",
        "DEFINED from the game's own counter: points earned in total, each `score += pointRate` of Hud.updateScore (js/Hud.js:12; pointRate +1.5 per arc passed, js/Arc.js:24-27); `score` itself drops when upgrades are bought (js/GameState.js:89,:130)",
        replace=(("score += pointRate;", "score += pointRate; globalThis.__ourEarned = (globalThis.__ourEarned || 0) + pointRate;"),))
_reader("unicorns_trial", "Shooter/unicorns_trial/script.js",
        f"return {{{_PLAY}, value: Number(score) || 0}};",
        "top-level `let score` of script.js:11 (+10 per hit at :501, reset at :422)")
_reader("hyperspace", "Arcade/hyperspace/index.html",
        f"return {{{_PLAY}, value: Number(score) || 0}};",
        "top-level `var score` of the inline script, index.html:463 (+1 per enemy passed at :721, drawn at :962, reset at :844/:936)",
        html=True)
_reader("dive_and_pick", "Arcade/dive_and_pick/index.html",
        f"return {{{_PLAY}, value: Number(score) || 0}};",
        "top-level `var score` of the inline script, index.html:581 (+reward at :692, reset at :924)",
        html=True)
_reader("far_from_ground_control", "Action/far_from_ground_control/index.html",
        f"return {{{_PLAY}, value: Math.floor(Number(score)) || 0}};",
        "top-level `let score` of the inline script, index.html:238 (+0.2 x distance per frame at :364, reset at :598/:613)",
        html=True)
_reader("deserter", "Action/deserter/src/main.js",
        f"return {{{_PLAY}, value: Math.floor(Number(score)) || 0}};",
        "top-level `let score` of src/main.js:9 (+15 per bomb shot at :330, +0.1 per frame alive at :582)")
_reader("sciara_of_colors", "Puzzle/sciara_of_colors/js/game.min.js",
        f"return {{{_PLAY}, value: Number(game.score) || 0}};",
        "game.score of the top-level `var game={}` (js/game.js:71 source, game.min.js:1 loaded; +10 per right square at js/game.js:327, drawn at :215)")
_reader("backspace_figadore", "Platformer/backspace_figadore/main.js",
        f"return {{{_PLAY}, value: Number(gs.score) || 0}};",
        "gs.score of the top-level `var gs={` in main.js:4 (score:0 at :37, +1 at :583, drawn as SCORE at :346, reset at :1131)")
_reader("tir", "Adventure/tir/index.html",
        f"return {{{_PLAY}, value: Number(score) || 0}};",
        "top-level `let score` of the inline script, index.html:338 (+value per new discovery at :540, +300 at :639; shown in the scan text at :544)",
        html=True)
_reader("unicorn_castle_defense", "Strategy/unicorn_castle_defense/game.js",
        f"return {{{_PLAY}, value: Number(globalThis.__ourEarned) || 0}};",
        "DEFINED from the game's own counter: reward money earned from defeated enemies, each `state.money+=enemy.reward` (game.js:432); state.money itself drops when towers are built",
        replace=(("state.money+=enemy.reward;", "state.money+=enemy.reward;globalThis.__ourEarned=(globalThis.__ourEarned||0)+enemy.reward;"),))
_reader("protect_the_base", "Strategy/protect_the_base/index.js",
        "const e = document.getElementById('goldAmount');"
        f"return e ? {{{_PLAY}, value: parseInt(e.textContent, 10) || 0}} : {{state: 'loading', value: 0}};",
        "the #goldAmount text (index.html:13), +1 per creep last-hit at index.js:96; gold is never spent")
_reader("master_13k_suns", "Clicker/master_13k_suns/index.html",
        "const e = document.getElementById('empire-science');"
        f"return e ? {{{_PLAY}, value: parseFloat(e.textContent.replace(/,/g, '')) || 0}} : {{state: 'loading', value: 0}};",
        "the #empire-science text (index.html:258 `Science: <span> / 13000`), written by drawStats (src/game.js:202) from empire.data.science, which only grows (+rate per tick, src/Empire.js:515); entry is the built dist/ copy",
        html=True)
_reader("backout", "Sports/backout/bundle.js",
        "const g = globalThis.__ourBO; if (!g || !g.data || !g.data.game) return {state: 'loading', value: 0};"
        f"return {{{_PLAY}, value: Math.max(Number(g.data.game.score) || 0, Number(g.data.highscore) || 0)}};",
        "data.game.score of the game instance (dist/bundle.js:1 minified: state from x() `game:{score:0,...}`, drawn as score; reset() keeps the best in data.highscore), exposed where rt() creates it (`let i=new T(r)`)",
        replace=(("let i=new T(r);", "let i=new T(r);globalThis.__ourBO=i;"),))
_reader("boing_kat", "Platformer/boing_kat/js/game.js",
        "const t = game && game.scoreText ? String(game.scoreText.text) : '';"
        f"return /Score: \\d/.test(t) ? {{{_PLAY}, value: parseInt(t.replace(/\\D+/g, ''), 10) || 0}} : {{state: 'menu', value: 0}};",
        "the on-screen score text of the module's `const game` (js/game.js:30): `Score: ${game.player.score + floor(level.sx/10)}` at :274 (player.score += points, js/player.js:84; level.sx = distance)")
_reader("shapeblocks", "Puzzle/shapeblocks/13kgame.min.js",
        "const e = document.getElementById('score');"
        f"return e ? {{{_PLAY}, value: parseInt(e.textContent, 10) || 0}} : {{state: 'loading', value: 0}};",
        "the #score text (index.html), written from gameStats.score (+settings.scorePoints per matched shape, src/main.js:176-178; built 13kgame.min.js:3)")
_reader("lost_parents", "Puzzle/lost_parents/main.js",
        "return typeof globalThis.__ourPts === 'function' "
        f"? {{{_PLAY}, value: Number(globalThis.__ourPts()) || 0}} : {{state: 'menu', value: 0}};",
        "`points` of the round (main.js:384, +1 per parent found at :387, shown as 'You found N lost parents' at :369); a getter is injected after its declaration",
        replace=(("var points = 0, special = 0, wrong = 0, skip = 0, end, start, interval;",
                  "var points = 0, special = 0, wrong = 0, skip = 0, end, start, interval; globalThis.__ourPts = () => points;"),))
_reader("captain_katamov", "Strategy/captain_katamov/game.js",
        "const e = document.getElementById('scb'); const m = e ? /Score: (\\d+)/.exec(e.textContent) : null;"
        f"return m ? {{{_PLAY}, value: parseInt(m[1], 10) || 0}} : {{state: 'menu', value: 0}};",
        "the `Score: N` of the #scb status bar, ScoreBoard.render (src/scoreBoard/scoreBoard.js:34-40; score += points at :28; minified game.js:1)")
_reader("bittrip", "Platformer/bittrip/game.js",
        f"return {{{_PLAY}, value: Number(GAME.SCORE) || 0}};",
        "GAME.SCORE of the top-level `var GAME` in src/game.js:16-18 (+1 per 25 ms tick while playing at :59, reset at :77, drawn as Score at :190)")
_reader("rogue_reversal", "Adventure/rogue_reversal/js/game.js",
        f"return {{{_PLAY}, value: Number(Score.total()) || 0}};",
        "Score.total() of the top-level `var Score` module (js/game.js:62-96; increment per forward/backward step at :1132/:1146, rendered into #score)",
        more=(("Adventure/rogue_reversal/index.html", (('href="css/game.min.css"', 'href="css/game.css"'),)),))
_reader("fat_kids_trampoline", "Sports/fat_kids_trampoline/bundle.js",
        "const g = globalThis.__ourFK; if (!g || !g.score) return {state: 'loading', value: 0};"
        f"return {{{_PLAY}, value: Math.max(Number(g.score[1]) || 0, Number(g.score[2]) || 0)}};",
        "the better of the two players' points, scene.score[1..2] (public/bundle.js:1 minified: `this.score=[0,0,0]`, +1 for the last hitter of a kid that falls off, -5 for a player who falls; drawn as `P1 N pts`), exposed from the scene constructor",
        replace=(("this.score=[0,0,0],", "this.score=[0,0,0],globalThis.__ourFK=this,"),))
_reader("refuel_factory", "Arcade/refuel_factory/src/game.js",
        f"return {{{_PLAY}, value: Number(score) || 0}};",
        "top-level `let score` of src/game.js:12 (+1/+2 per orb delivered at :220, :241, :260)")
_reader("off_line", "Arcade/off_line/js/script.js",
        f"return {{{_PLAY}, value: Number(score) || 0}};",
        "top-level `var score` of src/js/script.js:21 (+1 per tick on the line at :211, reset at :244)")
_reader("reverse_ground_battle", "Shooter/reverse_ground_battle/game.js",
        f"return {{{_PLAY}, value: Number(score) || 0}};",
        "top-level `var score` of source/game.js:39 (+killingScore per enemy at :363, reset at :204)")
_reader("super_bunny", "Platformer/super_bunny/index.html",
        f"return {{{_PLAY}, value: Number(score) || 0}};",
        "top-level `var score` of the inline script, index.html:413 (+bonus per enemy zapped at :929 and power-up eaten at :939)",
        html=True)
_reader("starship_toggle", "Shooter/starship_toggle/script.js",
        "const g = globalThis.__ourST; if (!g) return {state: 'loading', value: 0};"
        f"return {{{_PLAY}, value: Number(g.score) || 0}};",
        "Game.score (script.js:52 reset, +1 per update while playing at :128, +100 per kill at :1013, drawn at :163), the instance created at :1301 exposed",
        replace=(("const game = new Game(", "const game = globalThis.__ourST = new Game("),))
_reader("stay_off_the_line", "Arcade/stay_off_the_line/index.html",
        f"return {{{_PLAY}, value: Number(score) || 0}};",
        "top-level `var score` of the inline script, index.html:110 (+1+2x per tick off the line at :309, shown in #scoreDisp at :310)",
        html=True)
_reader("pulse", "Action/pulse/js/scene-game.js",
        f"return {{{_PLAY}, value: Number(game.score) || 0}};",
        "game.score of the top-level `var game = new Scene()` in src/js/scene-game.js:1 (reset at :42, +killScore per boid at :116)")
_reader("road_frogger", "Arcade/road_frogger/assets/js/points.js",
        f"return {{{_PLAY}, value: Number(window.points.points) || 0}};",
        "window.points.points (assets/js/points.js:1, += point at :7, reset at player.js:153), shown by UserInterface.updateScore (UI.js:89-93, draw.js:140)")
_reader("radius_raid", "Shooter/radius_raid/js/enemy.js",
        f"return {{{_PLAY}, value: Number($.score) || 0}};",
        "$.score of the global `var $ = {}` (index.html inline; reset in js/game.js:175, += enemy value per kill at js/enemy.js:113, drawn padded at game.js:533)")
_reader("sopwith_back", "Shooter/sopwith_back/scripts.js",
        "const p = typeof _pp === 'undefined' ? null : _pp; if (!p) return {state: 'menu', value: 0};"
        f"return {{{_PLAY}, value: Number(p.score) || 0}};",
        "_pp.score, the player plane of release_html/scripts.js:1 (minified; `_pp=addSo(\"plane\",\"player\",...)`, `_pp.score+=this.scv` per target hit)")
_reader("junojs", "Shooter/junojs/index.html",
        "if (typeof _player === 'undefined') return {state: 'loading', value: 0};"
        f"return {{{_PLAY}, value: Number(_player.score) || 0}};",
        "_player.score of the top-level `var _player=new Player()` in the inline script, index.html:12 (+100 per opponent hit, shown as 'You earned N points')",
        html=True)
