"""Offline multi-signal visual survival and live-UI non-freeze audit for Cavebots.

Strictly separate from any live agent and never writes numeric competition scores.
Checks five objective visual/episode signals per saved run:
  1. hud_active: cyan Energy / Iron / Stone labels visible on the bottom bar.
  2. defeat_or_modal_seen: centered dark Defeat!/Victory! modal header + OK button.
  3. core_visibly_alive_end: Core sprite/brackets present in western cavern at end.
  4. ui_not_frozen: distinct resource-bar states and playfield motion across 3 thirds.
  5. episode_health: status, game_s, episode_wall_s, total wall_s, speed, errors, cap.
"""
import csv
import hashlib
import json
from pathlib import Path

import cv2
import numpy as np

ROOT = Path(r"E:\Kaggle\Generalist Gaming Agent")
RUNS = ROOT / "gga_eval" / "runs"


def hud_active(im4: np.ndarray) -> bool:
    if im4 is None or im4.shape[:2] != (225, 400):
        return False
    return all(
        cv2.countNonZero(cv2.inRange(im4[206:222, x:x + 43], (120, 100, 0), (255, 255, 195))) > 18
        for x in (5, 140, 273)
    )


def summary_modal_visible(im4: np.ndarray) -> bool:
    """Detects the black-backdrop Defeat!/Victory! modal with centered cyan OK box."""
    if im4 is None or im4.shape[:2] != (225, 400):
        return False
    # Corners are pure black on Defeat!/Victory!/Credits modals, while gameplay has walls/grass
    tl_dark = float(im4[10:40, 10:60].mean()) < 3.0
    tr_dark = float(im4[10:40, 340:390].mean()) < 3.0
    bl_dark = float(im4[185:220, 10:60].mean()) < 3.0
    br_dark = float(im4[185:220, 340:390].mean()) < 3.0
    if not (tl_dark and tr_dark and bl_dark and br_dark):
        return False
    # Centered cyan header ("Defeat!" / "Victory!") and lower "OK" button
    header_cyan = cv2.countNonZero(cv2.inRange(im4[55:80, 140:260], (140, 120, 0), (255, 255, 195)))
    ok_cyan = cv2.countNonZero(cv2.inRange(im4[148:172, 165:235], (140, 120, 0), (255, 255, 195)))
    return header_cyan > 40 and ok_cyan >= 10


def core_box_cyan_and_white(im_full: np.ndarray) -> dict:
    """Measures the retreated Core unit and cyan selection brackets in the western cavern."""
    if im_full is None or im_full.shape[:2] != (900, 1600):
        return {"core_present": False, "bright_px": 0, "turret_px": 0}
    # Core retreated area around x in [390, 520], y in [420, 530]; built turret around [470, 550], [490, 570]
    core_roi = im_full[420:530, 390:520]
    # Bright blue-white Core armor + yellow eyes / cyan brackets
    bright_px = int(cv2.countNonZero(cv2.inRange(core_roi, (170, 160, 130), (255, 255, 255))))
    # Also check across the full cave floor in case the camera or Core shifted slightly
    cave_roi = im_full[160:760, 120:960]
    cave_bright = int(cv2.countNonZero(cv2.inRange(cave_roi, (190, 185, 155), (255, 255, 255))))
    turret_roi = im_full[490:575, 470:555]
    turret_px = int(cv2.countNonZero(cv2.inRange(turret_roi, (140, 140, 120), (255, 255, 255))))
    return {
        "core_present": bright_px >= 120,
        "core_bright_px": bright_px,
        "cave_bright_px": cave_bright,
        "turret_bright_px": turret_px,
    }


def audit_run(run_dir: Path, seed: str) -> dict:
    ep_dir = run_dir / seed / "cavebots"
    ep_path = ep_dir / "episode.json"
    ep = json.loads(ep_path.read_bytes())
    rs = ep["render_stats"]
    ps = ep.get("picture_stats", {})
    ratio = float(rs["game_s"]) / float(rs["episode_wall_s"])
    total_ratio = float(rs["game_s"]) / float(ep["wall_s"])

    frames = sorted((ep_dir / "frames").glob("*.jpg"))
    t_first_hud = None
    t_last_hud = None
    max_gap_s = 0.0
    prev_active_t = None
    modal_frames = []
    hud_hashes_by_third = [set(), set(), set()]
    motion_events_by_third = [0, 0, 0]
    prev_pf = None
    hud_true_count = 0

    for fp in frames:
        t = int(fp.stem) / 20.0
        im4 = cv2.imread(str(fp), cv2.IMREAD_REDUCED_COLOR_4)
        active = hud_active(im4)
        if active:
            hud_true_count += 1
            if t_first_hud is None:
                t_first_hud = t
            if prev_active_t is not None:
                gap = t - prev_active_t
                if gap > max_gap_s:
                    max_gap_s = gap
            prev_active_t = t
            t_last_hud = t
            # Hash downsampled bottom HUD bar (Energy/Iron/Stone digits) to prove live updates
            third = min(2, int(t // 200.0))
            bar = im4[206:222, 5:330]
            hud_hashes_by_third[third].add(hashlib.blake2b(bar.tobytes(), digest_size=8).digest())
            pf = im4[25:195, 20:380]
            if prev_pf is not None and prev_pf.shape == pf.shape:
                if float(cv2.absdiff(pf, prev_pf).mean()) > 0.25:
                    motion_events_by_third[third] += 1
            prev_pf = pf
        else:
            if t_first_hud is not None and summary_modal_visible(im4):
                modal_frames.append({"frame": fp.name, "t_s": round(t, 2)})

    # Check Core sprite on the final sampled frame (full resolution)
    last_full = cv2.imread(str(frames[-1]), cv2.IMREAD_COLOR) if frames else None
    core_end = core_box_cyan_and_white(last_full)
    # Also check an earlier post-retreat reference frame (~t=400s) for continuity
    mid_frames = [f for f in frames if 395.0 <= int(f.stem) / 20.0 <= 405.0]
    core_mid = core_box_cyan_and_white(cv2.imread(str(mid_frames[0]), cv2.IMREAD_COLOR)) if mid_frames else {}

    # Count non-skip actions from steps.jsonl
    steps_p = ep_dir / "steps.jsonl"
    non_skips = 0
    if steps_p.is_file():
        for line in steps_p.read_bytes().splitlines():
            if line.strip():
                rec = json.loads(line)
                if rec.get("tool") != "skip":
                    non_skips += 1

    hud_span_s = round(t_last_hud - t_first_hud, 2) if (t_first_hud is not None and t_last_hud is not None) else 0.0
    final_t = round(int(frames[-1].stem) / 20.0, 2) if frames else 0.0
    return {
        "run": run_dir.name,
        "seed": seed,
        "agent": Path(ep["agent"]).name,
        "status": ep.get("status"),
        "has_reader": ep.get("has_reader"),
        "raw_best": ep.get("raw_best"),
        "game_s": rs["game_s"],
        "episode_wall_s": rs["episode_wall_s"],
        "total_wall_s": ep["wall_s"],
        "speed_unrounded": round(ratio, 6),
        "total_wall_ratio_unrounded": round(total_ratio, 6),
        "speed_gate_pass": ratio >= 0.95,
        "action_errors": ep.get("action_errors"),
        "wall_capped_s": rs.get("wall_capped_s"),
        "pictures_drawn": ps.get("drawn"),
        "pictures_slow": ps.get("slow"),
        "pictures_late": ps.get("late"),
        "frames_audited": len(frames),
        "hud_active_frames": hud_true_count,
        "t_first_hud_s": t_first_hud,
        "t_last_hud_s": t_last_hud,
        "final_frame_name": frames[-1].name if frames else "",
        "final_frame_t_s": final_t,
        "hud_span_s": hud_span_s,
        "max_hud_gap_s": round(max_gap_s, 2),
        "modal_count": len(modal_frames),
        "first_modal": modal_frames[0] if modal_frames else None,
        "distinct_hud_states_thirds": [len(s) for s in hud_hashes_by_third],
        "playfield_motion_thirds": motion_events_by_third,
        "core_mid_400s": core_mid,
        "core_end": core_end,
        "non_skip_actions": non_skips,
        "visually_alive_to_end": (
            t_last_hud is not None
            and t_last_hud >= 599.0
            and len(modal_frames) == 0
            and hud_hashes_by_third[2] != set()
            and len(hud_hashes_by_third[2]) >= 5
            and motion_events_by_third[2] >= 5
            and bool(core_end.get("core_present"))
        ),
    }


def main():
    targets = [
        (RUNS / "v34_control_10m", "a"),
        (RUNS / "v34_control_10m", "b"),
        (RUNS / "v34c_defend_10m", "a"),
        (RUNS / "v34c_defend_10m", "b"),
    ]
    for name in ("v34c_confirm_10m_a", "v34c_confirm_10m_b"):
        p = RUNS / name
        if p.is_dir():
            seed = name[-1]
            if (p / seed / "cavebots" / "episode.json").is_file():
                targets.append((p, seed))

    results = [audit_run(d, s) for d, s in targets]
    out_json = RUNS / "v43_cavebots_audit" / "cavebots_visual_audit.json"
    out_json.parent.mkdir(parents=True, exist_ok=True)
    out_json.write_text(json.dumps(results, indent=2), encoding="utf-8")

    out_csv = ROOT / "cavebots_visual_audit.csv"
    fields = [
        "run", "seed", "agent", "status", "has_reader", "raw_best",
        "game_s", "episode_wall_s", "total_wall_s", "speed_unrounded",
        "speed_gate_pass", "action_errors", "wall_capped_s", "pictures_drawn",
        "frames_audited", "t_first_hud_s", "t_last_hud_s", "hud_span_s",
        "max_hud_gap_s", "modal_count", "first_modal_t_s",
        "hud_states_0_200", "hud_states_200_400", "hud_states_400_600",
        "motion_0_200", "motion_200_400", "motion_400_600",
        "core_present_end", "core_bright_px_end", "turret_bright_px_end",
        "non_skip_actions", "visually_alive_to_end",
    ]
    with out_csv.open("w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=fields)
        w.writeheader()
        for r in results:
            w.writerow({
                "run": r["run"],
                "seed": r["seed"],
                "agent": r["agent"],
                "status": r["status"],
                "has_reader": r["has_reader"],
                "raw_best": r["raw_best"],
                "game_s": r["game_s"],
                "episode_wall_s": r["episode_wall_s"],
                "total_wall_s": r["total_wall_s"],
                "speed_unrounded": r["speed_unrounded"],
                "speed_gate_pass": r["speed_gate_pass"],
                "action_errors": r["action_errors"],
                "wall_capped_s": r["wall_capped_s"],
                "pictures_drawn": r["pictures_drawn"],
                "frames_audited": r["frames_audited"],
                "t_first_hud_s": r["t_first_hud_s"],
                "t_last_hud_s": r["t_last_hud_s"],
                "hud_span_s": r["hud_span_s"],
                "max_hud_gap_s": r["max_hud_gap_s"],
                "modal_count": r["modal_count"],
                "first_modal_t_s": r["first_modal"]["t_s"] if r["first_modal"] else "",
                "hud_states_0_200": r["distinct_hud_states_thirds"][0],
                "hud_states_200_400": r["distinct_hud_states_thirds"][1],
                "hud_states_400_600": r["distinct_hud_states_thirds"][2],
                "motion_0_200": r["playfield_motion_thirds"][0],
                "motion_200_400": r["playfield_motion_thirds"][1],
                "motion_400_600": r["playfield_motion_thirds"][2],
                "core_present_end": r["core_end"].get("core_present"),
                "core_bright_px_end": r["core_end"].get("core_bright_px"),
                "turret_bright_px_end": r["core_end"].get("turret_bright_px"),
                "non_skip_actions": r["non_skip_actions"],
                "visually_alive_to_end": r["visually_alive_to_end"],
            })
    print(json.dumps(results, indent=2))


if __name__ == "__main__":
    main()
