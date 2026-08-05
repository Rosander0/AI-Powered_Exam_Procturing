"""
DRISHTI — Exam Behaviour Monitoring
Core engine: per-student state + suspicion score (rise & decay) + explainable alerts.

This is the SPINE. Two reliable rules are wired in (head-turn, hidden-hands).
Add more rules in the RULES section — each rule just returns (points, reason) or None.

Run:  python engine.py
"""

from collections import defaultdict, deque
from ultralytics import YOLO

# ---------------------------------------------------------------------------
# CONFIG  (tune these against YOUR video)
# ---------------------------------------------------------------------------
VIDEO      = "D:/exam/test.mp4"
MODEL      = "yolo11m-pose.pt"     # your tested choice
IMGSZ      = 640                  # your tested choice
CONF       = 0.15
FPS        = 30                    # rough; used to turn frames into seconds

DECAY_PER_FRAME = 0.5             # how fast a calm student cools down
ALERT_THRESHOLD = 50             # score at which we raise an alert
KP_CONF_MIN     = 0.5            # a keypoint is "seen" only above this confidence

# COCO-17 keypoint indices
NOSE, L_EAR, R_EAR = 0, 3, 4
L_WRIST, R_WRIST   = 9, 10

# ---------------------------------------------------------------------------
# PER-STUDENT STATE  (the missing piece — memory across frames)
# ---------------------------------------------------------------------------
class Student:
    def __init__(self):
        self.score = 0.0
        self.head_history = deque(maxlen=FPS * 30)   # last 30s of head states
        self.hidden_hands_frames = 0                 # consecutive frames hands unseen
        self.turn_events = deque(maxlen=20)          # frame numbers of recent turns
        self.last_alert_frame = -9999

students = defaultdict(Student)

# ---------------------------------------------------------------------------
# FEATURES  (turn raw keypoints into trustworthy numbers)
# ---------------------------------------------------------------------------
def seen(conf, idx):
    return conf[idx] >= KP_CONF_MIN

def head_turn_ratio(xy, conf):
    """0.5 = facing own desk; near 0 or 1 = turned sideways. None if unreadable."""
    if not (seen(conf, NOSE) and seen(conf, L_EAR) and seen(conf, R_EAR)):
        return None
    nose_x = xy[NOSE][0]
    left, right = sorted([xy[L_EAR][0], xy[R_EAR][0]])
    span = right - left
    if span < 1:
        return None
    return (nose_x - left) / span

def hands_hidden(conf):
    return not seen(conf, L_WRIST) and not seen(conf, R_WRIST)

# ---------------------------------------------------------------------------
# RULES  (each returns (points, reason) if triggered, else None)
# Add new rules here — easy ones first, hard ones later.
# ---------------------------------------------------------------------------
def rule_sustained_head_turn(s, frame_no, ratio):
    if ratio is None:
        return None
    turned = ratio < 0.25 or ratio > 0.75
    s.head_history.append(turned)
    # count how many of the last ~1s of frames were turned
    recent = list(s.head_history)[-FPS:]
    if len(recent) == FPS and sum(recent) > FPS * 0.7:
        s.turn_events.append(frame_no)
        # repeated turns in a 30s window escalate harder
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
    if s.hidden_hands_frames == FPS * 5:   # exactly at 5s, fire once
        return (10, "hands hidden below desk >5s")
    return None

# ---- add rule_phone_near_hand, rule_hand_toward_neighbour, etc. later ----

RULES_KEYPOINT = [rule_sustained_head_turn]     # need ratio
RULES_CONF     = [rule_hidden_hands]            # need conf

# ---------------------------------------------------------------------------
# MAIN LOOP
# ---------------------------------------------------------------------------
def run():
    model = YOLO(MODEL)
    stream = model.track(source=VIDEO, imgsz=IMGSZ, conf=CONF,
                         stream=True, tracker="bytetrack.yaml")

    for frame_no, frame in enumerate(stream):
        if frame.boxes.id is None:
            continue
        ids  = frame.boxes.id.int().tolist()
        xys  = frame.keypoints.xy.tolist()
        cfs  = frame.keypoints.conf.tolist()

        for sid, xy, conf in zip(ids, xys, cfs):
            s = students[sid]
            reasons = []

            ratio = head_turn_ratio(xy, conf)
            for rule in RULES_KEYPOINT:
                hit = rule(s, frame_no, ratio)
                if hit:
                    s.score += hit[0]; reasons.append(hit[1])
            for rule in RULES_CONF:
                hit = rule(s, frame_no, conf)
                if hit:
                    s.score += hit[0]; reasons.append(hit[1])

            # decay + clamp
            s.score = max(0.0, s.score - DECAY_PER_FRAME)

            # alert (with a cooldown so it doesn't spam every frame)
            if s.score >= ALERT_THRESHOLD and frame_no - s.last_alert_frame > FPS * 5:
                s.last_alert_frame = frame_no
                why = ", ".join(reasons) if reasons else "accumulated behaviour"
                t = frame_no / FPS
                print(f"[{t:6.1f}s] ALERT  Student {sid:>3}  "
                      f"score={s.score:5.1f}  ->  {why}")

if __name__ == "__main__":
    run()
