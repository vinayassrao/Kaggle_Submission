r"""Play one game with an agent through the published harness, and record everything.

    E:\envs\kaggle\Scripts\python.exe gga_eval\episode.py --game off_line --agent gga_eval\agents\idle.py --minutes 1 --out gga_eval\runs\test

The loop is gga.game.main's (the harness's own turn logic, gga.runner._turn), with an AgentSession
that can be shared across games (run_suite.py keeps one Agent for a whole run, as the evaluation
does). Output in <out>/<game>/:
  episode.json  status, steps, raw_best (the reader's best value over the run), harness stats
  steps.jsonl   one record per decision: time, action, latency, agent meta, and the reader's
                state/value/best every 5th step (1 s of game time)
  frames/       with --frames-every S: images every S game seconds. For S below the decision
            interval, include the intermediate JPEGs supplied by the harness.
"""
from __future__ import annotations

import argparse
import json
import os
import sys
import time
import zlib
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import compat  # noqa: E402

compat.setup()
import registry  # noqa: E402

READ_EVERY = 5          # steps between reader polls (the harness runner polls every fifth step too)


def _seed_env(game_id: str, salt: str | None) -> None:
    """Seed the page as the evaluation's gateway does (GGA_SEED = crc32("salt:game")); no salt: the
    harness's public default seed."""
    if salt:
        os.environ["GGA_SEED"] = str(zlib.crc32(f"{salt}:{game_id}".encode()) & 0xFFFFFFFF)
    else:
        os.environ.pop("GGA_SEED", None)


def run_episode(game_id: str, session, minutes: float | None, out: Path, salt: str | None = None,
                frames_every: float | None = None) -> dict:
    from gga import lockstep as ls
    from gga.agent_worker import DECISION_LIMIT_S, AgentError, AgentTimeout
    from gga.game import Game
    from gga.protocol import EpisodeEnded
    from gga.runner import _notice, _turn

    out.mkdir(parents=True, exist_ok=True)
    _seed_env(game_id, salt)
    meta = {"game": game_id, "agent": session.name, "minutes": minutes, "salt": salt, "steps": 0,
            "status": "ok", "started": time.strftime("%Y-%m-%dT%H:%M:%S")}
    t_wall = time.monotonic()
    try:
        agent = session.ready()                 # loaded before the game's clock starts
    except (AgentError, AgentTimeout) as exc:
        meta.update(status="agent_load_error", error=str(exc))
        (out / "episode.json").write_text(json.dumps(meta, indent=1))
        return meta
    game = Game(game_id)
    report: dict = {}
    errors = 0
    end = ls.frames(minutes * 60) if minutes else ls.frames(game.spec.minutes * 60)
    next_frame_s = 0.0
    dense = frames_every and 0 < frames_every < ls.CADENCE / ls.FPS
    if frames_every:
        (out / "frames").mkdir(exist_ok=True)
    try:
        game.initialize({"minutes": minutes} if minutes else {})
        tools = game.tools()
        with (out / "steps.jsonl").open("w") as log:
            while not game.is_terminal():
                try:
                    obs = game.get_observation()
                except EpisodeEnded:
                    break
                observed = time.monotonic()
                if obs.info.get("remaining_s") == 0.0:
                    break
                if obs.frame is not None and obs.frame + ls.CADENCE > end:
                    continue
                if frames_every and not dense and obs.elapsed_s >= next_frame_s:
                    (out / "frames" / f"{obs.frame:06d}.jpg").write_bytes(obs.image)
                    next_frame_s = obs.elapsed_s + frames_every
                action, cause, seen, agent = _turn(session, agent, obs, tools, observed + DECISION_LIMIT_S, report)
                if action is None:
                    meta["status"] = "agent_dead"
                    break
                replied = time.monotonic()
                result = game.handle_tool(action.tool, action.params, _notice(cause, action), seen)
                if dense:
                    # Log after dispatch so JPEG writes are outside action latency.
                    # Use the supplied frame timestamps and never invent missed images.
                    for stamp, jpeg in (obs.history or []) + (obs.frames or [(obs.elapsed_s, obs.image)]):
                        if stamp + 1e-8 >= next_frame_s:
                            number = round(stamp * ls.FPS)
                            (out / "frames" / f"{number:06d}.jpg").write_bytes(jpeg)
                            next_frame_s = stamp + frames_every
                meta["steps"] += 1
                ok = bool(result.get("ok"))
                if not ok and result.get("error") != "episode is stopped":
                    errors += 1
                rec = {"step": meta["steps"], "t": obs.elapsed_s, "frame": obs.frame,
                       "tool": action.tool, "params": action.params, "ok": ok,
                       "error": None if ok else result.get("error"),
                       "agent_s": round(replied - observed, 4), "wall_latency_s": result.get("wall_latency_s"),
                       "effect_frame": result.get("frame"), "cause": cause,
                       "meta": action.meta}
                if meta["steps"] % READ_EVERY == 1:
                    try:
                        game.get_score()
                        r = game.reading or {}
                        rec.update(state=r.get("state"), value=r.get("value"), best=game.best_value)
                    except Exception as exc:          # never let a reader problem stop the episode
                        rec.update(state="read_error", read_error=str(exc)[:200])
                log.write(json.dumps(rec, default=repr) + "\n")
    except Exception as exc:
        meta["status"] = f"error: {type(exc).__name__}: {exc}"[:300]
    finally:
        try:
            game.stop()
        except Exception as exc:
            meta["stop_error"] = str(exc)[:200]
    if report.get("status"):
        meta["status"] = report.pop("status")
    meta.update(report)
    if game.driver_error:
        meta["status"], meta["driver_error"] = "error", game.driver_error
    reading = game.reading or {}
    meta.update(raw_best=game.best_value, reading={k: reading.get(k) for k in ("state", "value", "best_value", "reason")},
                has_reader=game.reader is not None, action_errors=errors, wall_s=round(time.monotonic() - t_wall, 1),
                render_stats=game.render_stats, cadence_stats=game.cadence_stats, picture_stats=game.picture_stats,
                observer_failures=game.observer_failures, reader_lost=game.reader_lost)
    (out / "episode.json").write_text(json.dumps(meta, indent=1, default=repr))
    return meta


def main() -> None:
    from gga.agent_worker import AgentSession
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--game", required=True)
    ap.add_argument("--agent", required=True)
    ap.add_argument("--minutes", type=float, default=None)
    ap.add_argument("--out", required=True)
    ap.add_argument("--salt", default=None)
    ap.add_argument("--frames-every", type=float, default=None)
    a = ap.parse_args()
    games = registry.install()
    if a.game not in games:
        sys.exit(f"unknown game {a.game}; known: {', '.join(sorted(games))}")
    out = Path(a.out).resolve()
    out.mkdir(parents=True, exist_ok=True)
    session = AgentSession(str(Path(a.agent).resolve()), str(out / "agent.log"))
    os.chdir(compat.GGA_ROOT)
    try:
        meta = run_episode(a.game, session, a.minutes, out / a.game, a.salt, a.frames_every)
    finally:
        session.close()
    keep = ("game", "status", "steps", "raw_best", "action_errors", "wall_s")
    print(json.dumps({k: meta.get(k) for k in keep} | {"speed": (meta.get("render_stats") or {}).get("speed")}))


if __name__ == "__main__":
    main()
