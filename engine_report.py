"""
DRISHTI — Exam Behaviour Monitoring  (Phase 1 + reporting)

Adds on top of the base engine:
  - per-student running score, PEAK score, and total suspicious time
  - a timestamped log of every malpractice event (what + when + which student)
  - a clean END-OF-VIDEO report printed and saved to report.txt

Run:  python engine_report.py
"""

import argparse
import statistics
from collections import defaultdict, deque
from ultralytics import YOLO

# ---------------------------------------------------------------------------
# CONFIG  (tune these against YOUR video)
# ---------------------------------------------------------------------------
VIDEO      = "D:/exam/test_3.mp4"
MODEL      = "yolo11m-pose.pt"
IMGSZ      = 640
CONF       = 0.15
FPS        = 30

DECAY_PER_FRAME = 0.5      # subtracted EVERY frame from EVERY student (cool-down)
ALERT_THRESHOLD = 50       # score at which behaviour is logged as malpractice
KP_CONF_MIN     = 0.5

NOSE, L_EAR, R_EAR = 0, 3, 4
L_WRIST, R_WRIST   = 9, 10

# Head-turn is measured via EAR-CONFIDENCE ASYMMETRY, not nose position:
# this footage is shot from behind/above, so the nose is almost never visible
# (~3% of frames) but both ears usually are. asym = |Lc-Rc| / (Lc+Rc):
#   ~0.0  -> both ears equally visible (head square to camera)
#   ->1.0 -> one ear occluded (head rotated into profile = a turn)
TURN_ASYM = 0.40                # asym above this counts as "turned"

# set by CLI flags in main()
DEBUG          = False
DEBUG_EVERY    = 1.0            # seconds between debug dumps

# ---------------------------------------------------------------------------
# PER-STUDENT STATE
# ---------------------------------------------------------------------------
class Student:
    def __init__(self):
        self.score = 0.0
        self.peak_score = 0.0                # highest score ever reached
        self.head_history = deque(maxlen=FPS * 30)
        self.hidden_hands_frames = 0
        self.turn_events = deque(maxlen=50)
        self.last_alert_frame = -9999
        self.events = []                     # list of (timestamp, reason, score)
        self.frames_seen = 0
        self.frames_suspicious = 0           # frames where score was above threshold

        # --- debug / diagnostics only (never affects scoring) ---
        self.ratios = []                     # every non-None ratio observed
        self.ratio_none_frames = 0           # frames the ratio was unusable
        self.none_causes = defaultdict(int)  # which keypoint(s) killed the ratio
        self.turned_frames = 0               # frames flagged "turned"
        self.rule_fires = defaultdict(int)   # reason -> times the rule fired
        self.last_ratio = None
        self.kp_conf_sum = defaultdict(float)  # keypoint idx -> summed confidence

students = defaultdict(Student)

# ---------------------------------------------------------------------------
# FEATURES
# ---------------------------------------------------------------------------
def seen(conf, idx):
    return conf[idx] >= KP_CONF_MIN

def head_turn_ratio(xy, conf):
    """Ear-asymmetry head-turn signal (nose-independent).

    Returns |Lc - Rc| / (Lc + Rc): ~0 when both ears are equally visible,
    rising toward 1 as one ear occludes (head turned to a profile).
    Returns None when neither ear is confident enough to judge.
    """
    lc, rc = conf[L_EAR], conf[R_EAR]
    if max(lc, rc) < KP_CONF_MIN:
        return None
    return abs(lc - rc) / (lc + rc)

def hands_hidden(conf):
    return not seen(conf, L_WRIST) and not seen(conf, R_WRIST)

def ratio_none_cause(xy, conf):
    """Why did head_turn_ratio() bail? Diagnostics only."""
    if max(conf[L_EAR], conf[R_EAR]) < KP_CONF_MIN:
        return "both-ears-low"
    return "ok"

# ---------------------------------------------------------------------------
# RULES
# ---------------------------------------------------------------------------
def rule_sustained_head_turn(s, frame_no, ratio):
    if ratio is None:
        return None
    turned = ratio > TURN_ASYM
    s.head_history.append(turned)
    if turned:
        s.turned_frames += 1
    recent = list(s.head_history)[-FPS:]
    if len(recent) == FPS and sum(recent) > FPS * 0.7:
        s.turn_events.append(frame_no)
        window = [f for f in s.turn_events if frame_no - f < FPS * 30]
        if len(window) >= 3:
            return (25, f"repeated head-turns ({len(window)}x in 30s)")
        return (8, "sustained head-turn (~1s)")
    return None

def rule_hidden_hands(s, frame_no, conf):
    if hands_hidden(conf):
        s.hidden_hands_frames += 1
    else:
        s.hidden_hands_frames = 0
    if s.hidden_hands_frames == FPS * 5:
        return (10, "hands hidden below desk >5s")
    return None

RULES_KEYPOINT = [rule_sustained_head_turn]
RULES_CONF     = [rule_hidden_hands]

# ---------------------------------------------------------------------------
# MAIN LOOP
# ---------------------------------------------------------------------------
def run():
    model = YOLO(MODEL)
    stream = model.track(source=VIDEO, imgsz=IMGSZ, conf=CONF,
                         stream=True, tracker="bytetrack.yaml", verbose=False)

    last_frame = 0
    for frame_no, frame in enumerate(stream):
        last_frame = frame_no
        if frame.boxes.id is None:
            continue
        ids = frame.boxes.id.int().tolist()
        xys = frame.keypoints.xy.tolist()
        cfs = frame.keypoints.conf.tolist()
        t = frame_no / FPS

        for sid, xy, conf in zip(ids, xys, cfs):
            s = students[sid]
            s.frames_seen += 1
            reasons = []

            ratio = head_turn_ratio(xy, conf)
            s.last_ratio = ratio
            if ratio is None:
                s.ratio_none_frames += 1
                s.none_causes[ratio_none_cause(xy, conf)] += 1
            else:
                s.ratios.append(ratio)
            for idx in (NOSE, L_EAR, R_EAR, L_WRIST, R_WRIST):
                s.kp_conf_sum[idx] += conf[idx]

            for rule in RULES_KEYPOINT:
                hit = rule(s, frame_no, ratio)
                if hit:
                    s.score += hit[0]; reasons.append(hit[1])
                    s.rule_fires[hit[1].split(" (")[0]] += 1
            for rule in RULES_CONF:
                hit = rule(s, frame_no, conf)
                if hit:
                    s.score += hit[0]; reasons.append(hit[1])
                    s.rule_fires[hit[1].split(" (")[0]] += 1

            # DECAY: happens every frame, for every student, always
            s.score = max(0.0, s.score - DECAY_PER_FRAME)

            # track peak
            s.peak_score = max(s.peak_score, s.score)

            # count suspicious time + log malpractice events (with cooldown)
            if s.score >= ALERT_THRESHOLD:
                s.frames_suspicious += 1
                if frame_no - s.last_alert_frame > FPS * 5:
                    s.last_alert_frame = frame_no
                    why = ", ".join(reasons) if reasons else "accumulated behaviour"
                    s.events.append((t, why, s.score))
                    print(f"[{t:6.1f}s]  MALPRACTICE  Student {sid:>3}  "
                          f"score={s.score:5.1f}  ->  {why}")

        if DEBUG and frame_no % max(1, int(FPS * DEBUG_EVERY)) == 0:
            debug_dump(t, frame_no, ids)

    if DEBUG:
        debug_summary(last_frame)
    print_report(last_frame)

# ---------------------------------------------------------------------------
# DEBUG OUTPUT
# ---------------------------------------------------------------------------
def debug_dump(t, frame_no, ids):
    """One line per student currently tracked, every DEBUG_EVERY seconds."""
    print(f"--- t={t:6.1f}s  tracked={len(ids)} ---")
    for sid in sorted(set(ids)):
        s = students[sid]
        r = s.last_ratio
        if r is None:
            cause = max(s.none_causes, key=s.none_causes.get) if s.none_causes else "?"
            ratio_txt = f"asym=  n/a ({cause})"
        else:
            flag = "TURNED" if r > TURN_ASYM else "square "
            ratio_txt = f"asym={r:5.2f} [{flag}]"

        recent = list(s.head_history)[-FPS:]
        turned_pct = 100.0 * sum(recent) / len(recent) if recent else 0.0
        window = [f for f in s.turn_events if frame_no - f < FPS * 30]

        print(f"  S{sid:<3} {ratio_txt:<34} "
              f"turned_last_1s={turned_pct:5.1f}% (need>70%)  "
              f"turn_events_30s={len(window)} (need>=3)  "
              f"hidden_hands={s.hidden_hands_frames:4d}f (need={FPS*5})  "
              f"score={s.score:6.1f}/{ALERT_THRESHOLD}  peak={s.peak_score:6.1f}")

def debug_summary(last_frame):
    """End-of-run diagnostics: was the data ever good enough to trigger a rule?"""
    print("\n" + "=" * 70)
    print("  DEBUG SUMMARY")
    print("=" * 70)
    print(f"  KP_CONF_MIN={KP_CONF_MIN}  CONF={CONF}  TURN_ASYM>{TURN_ASYM}")
    print(f"  DECAY_PER_FRAME={DECAY_PER_FRAME} -> {DECAY_PER_FRAME * FPS:.1f} pts/sec "
          f"of decay vs ALERT_THRESHOLD={ALERT_THRESHOLD}")

    for sid, s in sorted(students.items()):
        n_ok = len(s.ratios)
        pct_ok = 100.0 * n_ok / s.frames_seen if s.frames_seen else 0.0
        print(f"\n  Student {sid}  ({s.frames_seen} frames seen)")
        print(f"    head-turn ratio usable : {n_ok} frames ({pct_ok:.1f}%)")

        if s.none_causes:
            causes = ", ".join(f"{k}={v}" for k, v in
                               sorted(s.none_causes.items(), key=lambda kv: -kv[1]))
            print(f"    ratio unusable because : {causes}")

        if n_ok:
            rs = sorted(s.ratios)
            print(f"    asym min/med/max       : "
                  f"{rs[0]:.2f} / {statistics.median(rs):.2f} / {rs[-1]:.2f}")
            print(f"    frames turned          : {s.turned_frames} "
                  f"(asym>{TURN_ASYM}, {100.0 * s.turned_frames / n_ok:.1f}% of usable)")

        if s.frames_seen:
            confs = ", ".join(
                f"{n}={s.kp_conf_sum[i] / s.frames_seen:.2f}"
                for n, i in (("nose", NOSE), ("L_ear", L_EAR), ("R_ear", R_EAR),
                             ("L_wrist", L_WRIST), ("R_wrist", R_WRIST)))
            print(f"    mean keypoint conf     : {confs}")

        if s.rule_fires:
            fires = ", ".join(f"{k} x{v}" for k, v in s.rule_fires.items())
            print(f"    rules fired            : {fires}")
        else:
            print(f"    rules fired            : NONE — no rule ever triggered")
        print(f"    peak score reached     : {s.peak_score:.1f} "
              f"(threshold {ALERT_THRESHOLD})")
    print("=" * 70)

# ---------------------------------------------------------------------------
# REPORT
# ---------------------------------------------------------------------------
def print_report(last_frame):
    lines = []
    lines.append("=" * 70)
    lines.append("  EXAM BEHAVIOUR REPORT")
    lines.append(f"  Video length: {last_frame / FPS:.1f}s   ({last_frame} frames)")
    lines.append("=" * 70)

    # sort students by how suspicious they were (peak score)
    ranked = sorted(students.items(), key=lambda kv: -kv[1].peak_score)

    for sid, s in ranked:
        susp_time = s.frames_suspicious / FPS
        lines.append("")
        lines.append(f"Student {sid}")
        lines.append(f"   peak suspicion score : {s.peak_score:.1f}")
        lines.append(f"   flagged time         : {susp_time:.1f}s")
        lines.append(f"   malpractice events   : {len(s.events)}")
        for (t, why, sc) in s.events:
            lines.append(f"        - {t:6.1f}s   score {sc:5.1f}   {why}")
        if not s.events:
            lines.append("        (no malpractice detected)")

    lines.append("")
    lines.append("=" * 70)

    report = "\n".join(lines)
    print("\n" + report)
    with open("report.txt", "w", encoding="utf-8") as f:
        f.write(report)
    print("\nSaved to report.txt")

def main():
    global DEBUG, DEBUG_EVERY, VIDEO, KP_CONF_MIN, ALERT_THRESHOLD, DECAY_PER_FRAME
    global TURN_ASYM

    p = argparse.ArgumentParser(description="DRISHTI exam behaviour monitor")
    p.add_argument("--debug", action="store_true",
                   help="print live per-student ratio/score diagnostics")
    p.add_argument("--debug-every", type=float, default=1.0, metavar="SEC",
                   help="seconds between debug dumps (default: 1.0)")
    p.add_argument("--video", default=VIDEO, help=f"video path (default: {VIDEO})")
    p.add_argument("--kp-conf-min", type=float, default=KP_CONF_MIN,
                   help=f"keypoint confidence floor (default: {KP_CONF_MIN})")
    p.add_argument("--turn-asym", type=float, default=TURN_ASYM,
                   help=f"ear-asymmetry above which head counts as turned "
                        f"(default: {TURN_ASYM})")
    p.add_argument("--threshold", type=float, default=ALERT_THRESHOLD,
                   help=f"alert threshold (default: {ALERT_THRESHOLD})")
    p.add_argument("--decay", type=float, default=DECAY_PER_FRAME,
                   help=f"score decay per frame (default: {DECAY_PER_FRAME})")
    a = p.parse_args()

    DEBUG           = a.debug
    DEBUG_EVERY     = a.debug_every
    VIDEO           = a.video
    KP_CONF_MIN     = a.kp_conf_min
    TURN_ASYM       = a.turn_asym
    ALERT_THRESHOLD = a.threshold
    DECAY_PER_FRAME = a.decay
    run()

if __name__ == "__main__":
    main()
