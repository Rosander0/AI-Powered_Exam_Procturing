"""
DRISHTI — Exam Behaviour Monitoring  (v3)

v3 = v2 scoring  +  seat-anchor ID stabilisation (fixes the "4 students but
IDs go up to 34" problem).  Nothing to hand-edit: just run it.

Needs these two files in the SAME folder:
    id_stabilizer.py
    exam_tracker.yaml

Run:
    python engine_v3.py --video D:/exam/test_3.mp4 --debug
"""

import argparse
import csv
import statistics
from collections import defaultdict, deque
from ultralytics import YOLO
from id_stabilizer import IDStabilizer

# ---------------------------------------------------------------------------
# CONFIG
# ---------------------------------------------------------------------------
VIDEO   = "D:/exam/test_3.mp4"
MODEL   = "yolo11m-pose.pt"
TRACKER = "exam_tracker.yaml"
IMGSZ   = 640
CONF    = 0.15
FPS     = 30

DECAY_PER_FRAME = 0.05     # 1.5 pts/sec drain
ALERT_THRESHOLD = 100
KP_CONF_MIN     = 0.5
ALERT_COOLDOWN  = 8.0      # seconds between logged malpractice events

TURN_LO, TURN_HI = 0.25, 0.75

# ID stabiliser
PROMOTE_FRAMES = 10        # frames before a new seat counts as a real student
MAX_STUDENTS   = None      # None = auto-discover (you don't need to know it)
MATCH_RADIUS   = 0.6

# ---- RULE TABLE: name -> (points, cooldown_seconds) -----------------------
RULES = {
    "head_turn":        (10, 3.0),
    "repeated_turns":   (25, 5.0),
    "hidden_hands":     (15, 10.0),
    "hands_neighbour":  (30, 5.0),
    "turning_back":     (50, 5.0),
}

HEAD_TURN_HOLD    = 1.0
HEAD_TURN_FRAC    = 0.7
HIDDEN_HANDS_HOLD = 5.0
TURN_BACK_HOLD    = 0.7
NEIGHBOUR_HOLD    = 0.5
REPEAT_WINDOW     = 30.0
REPEAT_COUNT      = 3

TURN_BACK_SPAN_RATIO = 0.55
NEIGHBOUR_REACH      = 0.9

NOSE, L_EAR, R_EAR = 0, 3, 4
L_SHO, R_SHO       = 5, 6
L_WRIST, R_WRIST   = 9, 10

DEBUG = False
DEBUG_EVERY = 1.0
CSV_PATH = None

# ---------------------------------------------------------------------------
class Student:
    def __init__(self):
        self.score = 0.0
        self.peak_score = 0.0
        self.events = []
        self.points_by_rule = defaultdict(float)
        self.fire_counts = defaultdict(int)

        self.last_fire = defaultdict(lambda: -10**9)
        self.last_alert_frame = -10**9

        self.head_history  = deque(maxlen=int(FPS * HEAD_TURN_HOLD))
        self.turn_events   = deque(maxlen=50)
        self.hidden_frames = 0
        self.back_frames   = 0
        self.neigh_frames  = 0
        self.span_history  = deque(maxlen=FPS * 60)

        self.frames_seen = 0
        self.frames_suspicious = 0
        self.first_seen_t = None
        self.last_seen_t  = None

        self.ratios = []
        self.none_causes = defaultdict(int)
        self.turned_frames = 0
        self.last_ratio = None
        self.kp_conf_sum = defaultdict(float)

students = defaultdict(Student)


def can_fire(s, rule, frame_no):
    _, cd = RULES[rule]
    return frame_no - s.last_fire[rule] >= cd * FPS


def award(s, rule, frame_no, detail=""):
    pts, _ = RULES[rule]
    s.score += pts
    s.last_fire[rule] = frame_no
    s.points_by_rule[rule] += pts
    s.fire_counts[rule] += 1
    return (pts, detail or rule)

# ---------------------------------------------------------------------------
# FEATURES
# ---------------------------------------------------------------------------
def seen(conf, idx):
    return conf[idx] >= KP_CONF_MIN

def head_turn_ratio(xy, conf):
    if not (seen(conf, NOSE) and seen(conf, L_EAR) and seen(conf, R_EAR)):
        return None
    left, right = sorted([xy[L_EAR][0], xy[R_EAR][0]])
    if right - left < 1:
        return None
    return (xy[NOSE][0] - left) / (right - left)

def shoulder_span(xy, conf):
    if not (seen(conf, L_SHO) and seen(conf, R_SHO)):
        return None
    return abs(xy[L_SHO][0] - xy[R_SHO][0])

def torso_centre(xy, conf):
    if not (seen(conf, L_SHO) and seen(conf, R_SHO)):
        return None
    return ((xy[L_SHO][0] + xy[R_SHO][0]) / 2.0,
            (xy[L_SHO][1] + xy[R_SHO][1]) / 2.0)

def hands_hidden(conf):
    return not seen(conf, L_WRIST) and not seen(conf, R_WRIST)

def ratio_none_cause(xy, conf):
    missing = [n for n, i in (("nose", NOSE), ("L_ear", L_EAR), ("R_ear", R_EAR))
               if not seen(conf, i)]
    if missing:
        return "low-conf:" + "+".join(missing)
    left, right = sorted([xy[L_EAR][0], xy[R_EAR][0]])
    return "ear-span<1px" if right - left < 1 else "ok"

# ---------------------------------------------------------------------------
# RULES
# ---------------------------------------------------------------------------
def rule_head_turn(s, frame_no, ratio):
    if ratio is None:
        return None
    turned = ratio < TURN_LO or ratio > TURN_HI
    s.head_history.append(turned)
    if turned:
        s.turned_frames += 1

    need = int(FPS * HEAD_TURN_HOLD)
    if len(s.head_history) < need or sum(s.head_history) <= need * HEAD_TURN_FRAC:
        return None

    window = [f for f in s.turn_events if frame_no - f < FPS * REPEAT_WINDOW]
    if len(window) + 1 >= REPEAT_COUNT and can_fire(s, "repeated_turns", frame_no):
        s.turn_events.append(frame_no)
        return award(s, "repeated_turns", frame_no,
                     f"repeated head-turns ({len(window) + 1} in {int(REPEAT_WINDOW)}s)")

    if can_fire(s, "head_turn", frame_no):
        s.turn_events.append(frame_no)
        return award(s, "head_turn", frame_no, "sustained head-turn (~1s)")
    return None


def rule_hidden_hands(s, frame_no, conf):
    s.hidden_frames = s.hidden_frames + 1 if hands_hidden(conf) else 0
    if s.hidden_frames >= FPS * HIDDEN_HANDS_HOLD and can_fire(s, "hidden_hands", frame_no):
        return award(s, "hidden_hands", frame_no,
                     f"hands hidden below desk >{HIDDEN_HANDS_HOLD:.0f}s")
    return None


def rule_turning_back(s, frame_no, xy, conf):
    span = shoulder_span(xy, conf)
    if span is not None:
        s.span_history.append(span)

    rotated = False
    if span is not None and len(s.span_history) > FPS * 3:
        baseline = max(s.span_history)
        if baseline > 1 and span < baseline * TURN_BACK_SPAN_RATIO:
            rotated = True

    face_away = not seen(conf, NOSE)
    s.back_frames = s.back_frames + 1 if (rotated and face_away) else 0

    if s.back_frames >= FPS * TURN_BACK_HOLD and can_fire(s, "turning_back", frame_no):
        return award(s, "turning_back", frame_no, "turned back / away from desk")
    return None


def rule_hands_near_neighbour(frame_no, people):
    hits = []
    flagged_now = set()

    for sid_a, xy_a, conf_a, _ in people:
        span_a = shoulder_span(xy_a, conf_a)
        centre_a = torso_centre(xy_a, conf_a)
        if span_a is None or centre_a is None or span_a < 1:
            continue
        for w in (L_WRIST, R_WRIST):
            if not seen(conf_a, w):
                continue
            wx, wy = xy_a[w][0], xy_a[w][1]
            reach = ((wx - centre_a[0]) ** 2 + (wy - centre_a[1]) ** 2) ** 0.5
            if reach < span_a * NEIGHBOUR_REACH:
                continue
            for sid_b, _, _, box_b in people:
                if sid_b == sid_a:
                    continue
                x1, y1, x2, y2 = box_b
                if x1 <= wx <= x2 and y1 <= wy <= y2:
                    flagged_now.add(sid_a)
                    break

    for sid_a, _, _, _ in people:
        s = students[sid_a]
        s.neigh_frames = s.neigh_frames + 1 if sid_a in flagged_now else 0
        if s.neigh_frames >= FPS * NEIGHBOUR_HOLD and can_fire(s, "hands_neighbour", frame_no):
            hits.append((sid_a, award(s, "hands_neighbour", frame_no,
                                      "hand reaching into neighbour's space")))
    return hits

# ---------------------------------------------------------------------------
# MAIN LOOP
# ---------------------------------------------------------------------------
def run():
    model = YOLO(MODEL)
    stream = model.track(source=VIDEO, imgsz=IMGSZ, conf=CONF,
                         stream=True, tracker=TRACKER, verbose=False)

    stab = IDStabilizer(match_radius_frac=MATCH_RADIUS,
                        promote_frames=PROMOTE_FRAMES,
                        max_students=MAX_STUDENTS)

    timeline = []
    last_frame = 0

    for frame_no, frame in enumerate(stream):
        last_frame = frame_no
        if frame.boxes is None or frame.keypoints is None:
            continue
        if frame.keypoints.conf is None:
            continue

        boxes = frame.boxes.xyxy.tolist()
        xys   = frame.keypoints.xy.tolist()
        cfs   = frame.keypoints.conf.tolist()
        if not boxes:
            continue
        t = frame_no / FPS

        # ---- SEAT-ANCHORED STABLE IDS (replaces the tracker's own ids) ----
        stable = stab.update(frame_no, boxes)
        people = [(sid, xy, cf, bx)
                  for sid, xy, cf, bx in zip(stable, xys, cfs, boxes)
                  if sid is not None]
        if not people:
            continue

        reasons_this_frame = defaultdict(list)

        for sid, xy, conf, _ in people:
            s = students[sid]
            s.frames_seen += 1
            if s.first_seen_t is None:
                s.first_seen_t = t
            s.last_seen_t = t

            ratio = head_turn_ratio(xy, conf)
            s.last_ratio = ratio
            if ratio is None:
                s.none_causes[ratio_none_cause(xy, conf)] += 1
            else:
                s.ratios.append(ratio)
            for idx in (NOSE, L_EAR, R_EAR, L_SHO, R_SHO, L_WRIST, R_WRIST):
                s.kp_conf_sum[idx] += conf[idx]

            for hit in (rule_head_turn(s, frame_no, ratio),
                        rule_hidden_hands(s, frame_no, conf),
                        rule_turning_back(s, frame_no, xy, conf)):
                if hit:
                    reasons_this_frame[sid].append(hit[1])

        for sid, hit in rule_hands_near_neighbour(frame_no, people):
            reasons_this_frame[sid].append(hit[1])

        for sid, _, _, _ in people:
            s = students[sid]
            s.score = max(0.0, s.score - DECAY_PER_FRAME)
            s.peak_score = max(s.peak_score, s.score)

            if s.score >= ALERT_THRESHOLD:
                s.frames_suspicious += 1
                if frame_no - s.last_alert_frame >= ALERT_COOLDOWN * FPS:
                    s.last_alert_frame = frame_no
                    why = ", ".join(reasons_this_frame[sid]) or "accumulated behaviour"
                    s.events.append((t, why, s.score))
                    print(f"[{t:6.1f}s]  MALPRACTICE  Student {sid:>3}  "
                          f"score={s.score:6.1f}  ->  {why}")

            if CSV_PATH:
                timeline.append((round(t, 2), sid, round(s.score, 1)))

        if DEBUG and frame_no % max(1, int(FPS * DEBUG_EVERY)) == 0:
            debug_dump(t, frame_no, [p[0] for p in people])

    if DEBUG:
        debug_summary()
    print_report(last_frame, stab)

    if CSV_PATH:
        with open(CSV_PATH, "w", newline="", encoding="utf-8") as f:
            w = csv.writer(f)
            w.writerow(["time_s", "student_id", "score"])
            w.writerows(timeline)
        print(f"Score timeline saved to {CSV_PATH}")

# ---------------------------------------------------------------------------
def debug_dump(t, frame_no, ids):
    print(f"--- t={t:6.1f}s  tracked={len(ids)} ---")
    for sid in sorted(set(ids)):
        s = students[sid]
        r = s.last_ratio
        if r is None:
            cause = max(s.none_causes, key=s.none_causes.get) if s.none_causes else "?"
            ratio_txt = f"ratio= n/a ({cause})"
        else:
            flag = "TURNED" if (r < TURN_LO or r > TURN_HI) else "center"
            ratio_txt = f"ratio={r:5.2f} [{flag}]"
        window = [f for f in s.turn_events if frame_no - f < FPS * REPEAT_WINDOW]
        print(f"  S{sid:<3} {ratio_txt:<30} "
              f"turns_30s={len(window)}  hidden={s.hidden_frames:3d}f  "
              f"back={s.back_frames:3d}f  neigh={s.neigh_frames:3d}f  "
              f"score={s.score:6.1f}/{ALERT_THRESHOLD}  peak={s.peak_score:6.1f}")


def debug_summary():
    print("\n" + "=" * 72)
    print("  DEBUG SUMMARY")
    print("=" * 72)
    print(f"  decay={DECAY_PER_FRAME}/frame ({DECAY_PER_FRAME * FPS:.1f} pts/sec)   "
          f"threshold={ALERT_THRESHOLD}")
    for sid, s in sorted(students.items()):
        n_ok = len(s.ratios)
        pct = 100.0 * n_ok / s.frames_seen if s.frames_seen else 0.0
        print(f"\n  Student {sid}  ({s.frames_seen} frames)")
        print(f"    ratio usable        : {n_ok} ({pct:.1f}%)")
        if s.none_causes:
            print("    ratio unusable      : " + ", ".join(
                f"{k}={v}" for k, v in sorted(s.none_causes.items(), key=lambda kv: -kv[1])))
        if n_ok:
            rs = sorted(s.ratios)
            print(f"    ratio min/med/max   : {rs[0]:.2f} / "
                  f"{statistics.median(rs):.2f} / {rs[-1]:.2f}")
        if s.frames_seen:
            print("    mean kp conf        : " + ", ".join(
                f"{n}={s.kp_conf_sum[i] / s.frames_seen:.2f}"
                for n, i in (("nose", NOSE), ("L_ear", L_EAR), ("R_ear", R_EAR),
                             ("L_sho", L_SHO), ("R_sho", R_SHO),
                             ("L_wri", L_WRIST), ("R_wri", R_WRIST))))
        print("    rules fired         : " + (", ".join(
            f"{k} x{v}" for k, v in s.fire_counts.items()) or "NONE"))
    print("=" * 72)

# ---------------------------------------------------------------------------
def print_report(last_frame, stab):
    L = ["=" * 72,
         "  EXAM BEHAVIOUR REPORT",
         f"  Video length     : {last_frame / FPS:.1f}s   ({last_frame} frames)",
         f"  Students found   : {len(students)}   [{stab.summary()}]",
         f"  Alert threshold  : {ALERT_THRESHOLD}    "
         f"Decay: {DECAY_PER_FRAME * FPS:.1f} pts/sec",
         "=" * 72]

    for sid, s in sorted(students.items(), key=lambda kv: -kv[1].peak_score):
        L.append("")
        L.append(f"Student {sid}   (seen {s.first_seen_t:.1f}s - {s.last_seen_t:.1f}s)")
        L.append(f"   peak suspicion score : {s.peak_score:.1f}")
        L.append(f"   flagged time         : {s.frames_suspicious / FPS:.1f}s")
        L.append(f"   malpractice events   : {len(s.events)}")
        if s.points_by_rule:
            L.append("   points earned by rule:")
            for rule, pts in sorted(s.points_by_rule.items(), key=lambda kv: -kv[1]):
                L.append(f"        {rule:<18} {pts:6.0f} pts  ({s.fire_counts[rule]}x)")
        for (t, why, sc) in s.events:
            L.append(f"        - {t:6.1f}s   score {sc:6.1f}   {why}")
        if not s.events:
            L.append("        (no malpractice detected)")

    L += ["", "=" * 72]
    report = "\n".join(L)
    print("\n" + report)
    with open("report.txt", "w", encoding="utf-8") as f:
        f.write(report)
    print("\nSaved to report.txt")

# ---------------------------------------------------------------------------
def main():
    global DEBUG, DEBUG_EVERY, VIDEO, KP_CONF_MIN, ALERT_THRESHOLD
    global DECAY_PER_FRAME, CSV_PATH, MODEL, IMGSZ, TRACKER
    global MAX_STUDENTS, PROMOTE_FRAMES, MATCH_RADIUS

    p = argparse.ArgumentParser(description="DRISHTI exam behaviour monitor v3")
    p.add_argument("--video", default=VIDEO)
    p.add_argument("--model", default=MODEL)
    p.add_argument("--tracker", default=TRACKER)
    p.add_argument("--imgsz", type=int, default=IMGSZ)
    p.add_argument("--debug", action="store_true")
    p.add_argument("--debug-every", type=float, default=1.0, metavar="SEC")
    p.add_argument("--kp-conf-min", type=float, default=KP_CONF_MIN)
    p.add_argument("--threshold", type=float, default=ALERT_THRESHOLD)
    p.add_argument("--decay", type=float, default=DECAY_PER_FRAME)
    p.add_argument("--csv", default=None, metavar="PATH")
    p.add_argument("--max-students", type=int, default=None,
                   help="optional cap; leave unset to auto-discover")
    p.add_argument("--promote-frames", type=int, default=PROMOTE_FRAMES,
                   help="frames a new seat must persist before it counts")
    p.add_argument("--match-radius", type=float, default=MATCH_RADIUS,
                   help="seat match radius as a fraction of box width")
    a = p.parse_args()

    VIDEO, MODEL, IMGSZ, TRACKER = a.video, a.model, a.imgsz, a.tracker
    DEBUG, DEBUG_EVERY = a.debug, a.debug_every
    KP_CONF_MIN, ALERT_THRESHOLD = a.kp_conf_min, a.threshold
    DECAY_PER_FRAME, CSV_PATH = a.decay, a.csv
    MAX_STUDENTS, PROMOTE_FRAMES = a.max_students, a.promote_frames
    MATCH_RADIUS = a.match_radius
    run()

if __name__ == "__main__":
    main()
