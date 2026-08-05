"""
DRISHTI — Exam Behaviour Monitoring  (v2)

What changed from v1:
  * RULES NOW FIRE ONCE PER EVENT, not once per frame  <-- the big fix.
    Each rule has its own cooldown, so points arrive in discrete chunks
    and the score genuinely accumulates instead of pinning instantly.
  * Decay slowed from 0.5/frame (15 pts/sec) to 0.05/frame (1.5 pts/sec).
  * Alert threshold raised to 100 — needs MULTIPLE behaviours, not one.
  * New rules: turning back (+50), hands near neighbour (+30).
  * turn_events now counts REAL events (was counting every frame).
  * Hidden-hands can re-fire while hands stay hidden (was once, ever).
  * Report shows a per-rule points breakdown per student.
  * Optional --csv exports the score timeline for graphs/dashboard.

Run:  python engine_v2.py --debug
"""

import argparse
import csv
import statistics
from collections import defaultdict, deque
from ultralytics import YOLO

# ---------------------------------------------------------------------------
# CONFIG
# ---------------------------------------------------------------------------
VIDEO = "D:/exam/test_3.mp4"
MODEL = "yolo11m-pose.pt"
IMGSZ = 640
CONF  = 0.15
FPS   = 30

DECAY_PER_FRAME = 0.05     # 1.5 pts/sec drain  (was 0.5 = 15 pts/sec)
ALERT_THRESHOLD = 100      # needs multiple behaviours to trip
KP_CONF_MIN     = 0.5
ALERT_COOLDOWN  = 8.0      # seconds between logged malpractice events

TURN_LO, TURN_HI = 0.25, 0.75

# ---- RULE TABLE: name -> (points, cooldown_seconds) -----------------------
# cooldown = how long before this rule may award points again for a student
RULES = {
    "head_turn":        (10, 3.0),
    "repeated_turns":   (25, 5.0),
    "hidden_hands":     (15, 10.0),
    "hands_neighbour":  (30, 5.0),
    "turning_back":     (50, 5.0),
}

# sustained-behaviour requirements (in seconds)
HEAD_TURN_HOLD    = 1.0    # head must be turned this long
HEAD_TURN_FRAC    = 0.7    # ...for this fraction of the window
HIDDEN_HANDS_HOLD = 5.0    # both wrists unseen this long
TURN_BACK_HOLD    = 0.7    # torso rotated + face away this long
NEIGHBOUR_HOLD    = 0.5    # wrist in neighbour's space this long
REPEAT_WINDOW     = 30.0   # window for "repeated" head turns
REPEAT_COUNT      = 3      # events needed inside that window

TURN_BACK_SPAN_RATIO = 0.55   # shoulders narrower than this x baseline = rotated
NEIGHBOUR_REACH      = 0.9    # wrist must be this x shoulder-width from own torso

# COCO-17 keypoints
NOSE, L_EAR, R_EAR = 0, 3, 4
L_SHO, R_SHO       = 5, 6
L_WRIST, R_WRIST   = 9, 10

DEBUG = False
DEBUG_EVERY = 1.0
CSV_PATH = None

# ---------------------------------------------------------------------------
# PER-STUDENT STATE
# ---------------------------------------------------------------------------
class Student:
    def __init__(self):
        self.score = 0.0
        self.peak_score = 0.0
        self.events = []                       # (t, reason, score)
        self.points_by_rule = defaultdict(float)
        self.fire_counts = defaultdict(int)

        self.last_fire = defaultdict(lambda: -10**9)   # rule -> frame_no
        self.last_alert_frame = -10**9

        self.head_history   = deque(maxlen=int(FPS * HEAD_TURN_HOLD))
        self.turn_events    = deque(maxlen=50)         # REAL events only
        self.hidden_frames  = 0
        self.back_frames    = 0
        self.neigh_frames   = 0
        self.span_history   = deque(maxlen=FPS * 60)   # shoulder spans, for baseline

        self.frames_seen = 0
        self.frames_suspicious = 0

        # diagnostics
        self.ratios = []
        self.none_causes = defaultdict(int)
        self.turned_frames = 0
        self.last_ratio = None
        self.kp_conf_sum = defaultdict(float)

students = defaultdict(Student)


def can_fire(s, rule, frame_no):
    """Per-event gating: has this rule's cooldown elapsed for this student?"""
    _, cd = RULES[rule]
    return frame_no - s.last_fire[rule] >= cd * FPS


def award(s, rule, frame_no, detail=""):
    """Give points for one EVENT and stamp the cooldown."""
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
    """0.5 = facing own desk. Near 0 or 1 = head turned sideways."""
    if not (seen(conf, NOSE) and seen(conf, L_EAR) and seen(conf, R_EAR)):
        return None
    left, right = sorted([xy[L_EAR][0], xy[R_EAR][0]])
    span = right - left
    if span < 1:
        return None
    return (xy[NOSE][0] - left) / span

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
# RULES  (single-student)
# ---------------------------------------------------------------------------
def rule_head_turn(s, frame_no, ratio):
    """Sustained sideways head turn -> +10.  3 real events in 30s -> +25."""
    if ratio is None:
        return None
    turned = ratio < TURN_LO or ratio > TURN_HI
    s.head_history.append(turned)
    if turned:
        s.turned_frames += 1

    need = int(FPS * HEAD_TURN_HOLD)
    if len(s.head_history) < need:
        return None
    if sum(s.head_history) <= need * HEAD_TURN_FRAC:
        return None

    # escalate first: 3+ REAL events inside the window
    window = [f for f in s.turn_events if frame_no - f < FPS * REPEAT_WINDOW]
    if len(window) + 1 >= REPEAT_COUNT and can_fire(s, "repeated_turns", frame_no):
        s.turn_events.append(frame_no)
        return award(s, "repeated_turns", frame_no,
                     f"repeated head-turns ({len(window) + 1} in {int(REPEAT_WINDOW)}s)")

    if can_fire(s, "head_turn", frame_no):
        s.turn_events.append(frame_no)
        return award(s, "head_turn", frame_no,
                     f"sustained head-turn (~{HEAD_TURN_HOLD:.0f}s)")
    return None


def rule_hidden_hands(s, frame_no, conf):
    """Both wrists unseen for 5s -> +15, re-fires every cooldown while hidden."""
    s.hidden_frames = s.hidden_frames + 1 if hands_hidden(conf) else 0
    if s.hidden_frames >= FPS * HIDDEN_HANDS_HOLD and can_fire(s, "hidden_hands", frame_no):
        return award(s, "hidden_hands", frame_no,
                     f"hands hidden below desk >{HIDDEN_HANDS_HOLD:.0f}s")
    return None


def rule_turning_back(s, frame_no, xy, conf):
    """
    Turning back = face no longer visible to camera WHILE shoulders foreshorten.
    Baseline shoulder span is that student's own widest recent posture, so this
    works at any distance from the camera.  -> +50
    """
    span = shoulder_span(xy, conf)
    if span is not None:
        s.span_history.append(span)

    rotated = False
    if span is not None and len(s.span_history) > FPS * 3:
        baseline = max(s.span_history)
        if baseline > 1 and span < baseline * TURN_BACK_SPAN_RATIO:
            rotated = True

    face_away = not seen(conf, NOSE)          # nose gone = looking away from camera
    s.back_frames = s.back_frames + 1 if (rotated and face_away) else 0

    if s.back_frames >= FPS * TURN_BACK_HOLD and can_fire(s, "turning_back", frame_no):
        return award(s, "turning_back", frame_no, "turned back / away from desk")
    return None

# ---------------------------------------------------------------------------
# RULE  (pairwise — needs every student in the frame)
# ---------------------------------------------------------------------------
def rule_hands_near_neighbour(frame_no, people):
    """
    A wrist that reaches into another student's body box, while extended away
    from its owner's own torso, is a hand-off / peeking gesture.  -> +30
    people: list of (sid, xy, conf, bbox)
    """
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

            # is the arm actually extended away from its owner?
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
                         stream=True, tracker="bytetrack.yaml", verbose=False)

    timeline = []          # (t, sid, score) for optional CSV
    last_frame = 0

    for frame_no, frame in enumerate(stream):
        last_frame = frame_no
        if frame.boxes is None or frame.boxes.id is None or frame.keypoints is None:
            continue

        ids   = frame.boxes.id.int().tolist()
        boxes = frame.boxes.xyxy.tolist()
        xys   = frame.keypoints.xy.tolist()
        cfs   = frame.keypoints.conf
        if cfs is None:
            continue
        cfs = cfs.tolist()
        t = frame_no / FPS

        people = list(zip(ids, xys, cfs, boxes))
        reasons_this_frame = defaultdict(list)

        # ---- single-student rules ----
        for sid, xy, conf, _ in people:
            s = students[sid]
            s.frames_seen += 1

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

        # ---- pairwise rule ----
        for sid, hit in rule_hands_near_neighbour(frame_no, people):
            reasons_this_frame[sid].append(hit[1])

        # ---- decay, peak, alerts ----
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
            debug_dump(t, frame_no, ids)

    if DEBUG:
        debug_summary()
    print_report(last_frame)
    if CSV_PATH:
        with open(CSV_PATH, "w", newline="", encoding="utf-8") as f:
            w = csv.writer(f)
            w.writerow(["time_s", "student_id", "score"])
            w.writerows(timeline)
        print(f"Score timeline saved to {CSV_PATH}")

# ---------------------------------------------------------------------------
# DEBUG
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
            print(f"    frames outside band : {s.turned_frames} "
                  f"({100.0 * s.turned_frames / n_ok:.1f}%)")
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
# REPORT
# ---------------------------------------------------------------------------
def print_report(last_frame):
    L = ["=" * 72,
         "  EXAM BEHAVIOUR REPORT",
         f"  Video length: {last_frame / FPS:.1f}s   ({last_frame} frames)",
         f"  Alert threshold: {ALERT_THRESHOLD}    "
         f"Decay: {DECAY_PER_FRAME * FPS:.1f} pts/sec",
         "=" * 72]

    for sid, s in sorted(students.items(), key=lambda kv: -kv[1].peak_score):
        L.append("")
        L.append(f"Student {sid}")
        L.append(f"   peak suspicion score : {s.peak_score:.1f}")
        L.append(f"   flagged time         : {s.frames_suspicious / FPS:.1f}s")
        L.append(f"   malpractice events   : {len(s.events)}")
        if s.points_by_rule:
            L.append("   points earned by rule:")
            for rule, pts in sorted(s.points_by_rule.items(), key=lambda kv: -kv[1]):
                L.append(f"        {rule:<18} {pts:6.0f} pts  "
                         f"({s.fire_counts[rule]}x)")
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
    global DECAY_PER_FRAME, CSV_PATH, MODEL, IMGSZ

    p = argparse.ArgumentParser(description="DRISHTI exam behaviour monitor v2")
    p.add_argument("--video", default=VIDEO)
    p.add_argument("--model", default=MODEL)
    p.add_argument("--imgsz", type=int, default=IMGSZ)
    p.add_argument("--debug", action="store_true")
    p.add_argument("--debug-every", type=float, default=1.0, metavar="SEC")
    p.add_argument("--kp-conf-min", type=float, default=KP_CONF_MIN)
    p.add_argument("--threshold", type=float, default=ALERT_THRESHOLD)
    p.add_argument("--decay", type=float, default=DECAY_PER_FRAME)
    p.add_argument("--csv", default=None, metavar="PATH",
                   help="export per-student score timeline to CSV")
    a = p.parse_args()

    VIDEO, MODEL, IMGSZ = a.video, a.model, a.imgsz
    DEBUG, DEBUG_EVERY = a.debug, a.debug_every
    KP_CONF_MIN, ALERT_THRESHOLD = a.kp_conf_min, a.threshold
    DECAY_PER_FRAME, CSV_PATH = a.decay, a.csv
    run()

if __name__ == "__main__":
    main()
