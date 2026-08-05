"""
Seat-anchor ID stabiliser for DRISHTI.

Problem: ByteTrack/BoT-SORT keep inventing new IDs when a detection flickers,
so 4 students become IDs 1..34.

Insight: exam students are SEATED and STATIC. Identity should be anchored to a
SEAT POSITION, not to a motion tracker. If a body appears where Student 2 has
been sitting all along, it IS Student 2.

This module maps whatever raw id the tracker produces onto a stable seat id.
It also suppresses phantom detections: a new seat is only confirmed after it
has been seen consistently for `promote_frames` frames.

Usage in engine_v2.py:

    from id_stabilizer import IDStabilizer
    stab = IDStabilizer(promote_frames=10, max_students=None)

    ...inside the frame loop, after you have raw_ids / boxes...
    stable = stab.update(frame_no, boxes)            # list, same length as boxes
    people = [(sid, xy, cf, bx)
              for sid, xy, cf, bx in zip(stable, xys, cfs, boxes)
              if sid is not None]
"""

class Seat:
    __slots__ = ("sid", "cx", "cy", "w", "hits", "last_seen", "confirmed")

    def __init__(self, sid, cx, cy, w, frame_no):
        self.sid = sid
        self.cx, self.cy, self.w = cx, cy, w
        self.hits = 1
        self.last_seen = frame_no
        self.confirmed = False


class IDStabilizer:
    def __init__(self,
                 match_radius_frac=0.6,   # match radius = this x box width
                 promote_frames=10,       # frames before a new seat is trusted
                 ema=0.05,                # how fast a seat position drifts
                 max_students=None):      # optional hard cap (e.g. 4)
        self.seats = []
        self.next_sid = 1
        self.match_radius_frac = match_radius_frac
        self.promote_frames = promote_frames
        self.ema = ema
        self.max_students = max_students

    # ------------------------------------------------------------------
    def update(self, frame_no, boxes):
        """boxes: list of [x1,y1,x2,y2]. Returns list of stable ids (or None)."""
        dets = []
        for i, (x1, y1, x2, y2) in enumerate(boxes):
            dets.append((i, (x1 + x2) / 2.0, (y1 + y2) / 2.0, max(1.0, x2 - x1)))

        # --- build all plausible (detection, seat) pairs, nearest first ---
        pairs = []
        for i, cx, cy, w in dets:
            radius = w * self.match_radius_frac
            for seat in self.seats:
                d = ((cx - seat.cx) ** 2 + (cy - seat.cy) ** 2) ** 0.5
                if d <= radius:
                    pairs.append((d, i, seat))
        pairs.sort(key=lambda p: p[0])

        out = [None] * len(boxes)
        used_dets, used_seats = set(), set()

        # --- greedy nearest-seat assignment ---
        for d, i, seat in pairs:
            if i in used_dets or id(seat) in used_seats:
                continue
            used_dets.add(i)
            used_seats.add(id(seat))

            _, cx, cy, w = dets[i]
            seat.cx += (cx - seat.cx) * self.ema      # slow drift, stays anchored
            seat.cy += (cy - seat.cy) * self.ema
            seat.w = w
            seat.hits += 1
            seat.last_seen = frame_no
            if not seat.confirmed and seat.hits >= self.promote_frames:
                seat.confirmed = True
            out[i] = seat.sid if seat.confirmed else None

        # --- unmatched detections become provisional new seats ---
        confirmed_count = sum(1 for s in self.seats if s.confirmed)
        for i, cx, cy, w in dets:
            if i in used_dets:
                continue
            if self.max_students and confirmed_count >= self.max_students:
                continue                      # cap reached: ignore extras
            self.seats.append(Seat(self.next_sid, cx, cy, w, frame_no))
            self.next_sid += 1
            # stays None this frame - must earn confirmation first

        return out

    # ------------------------------------------------------------------
    def summary(self):
        conf = [s for s in self.seats if s.confirmed]
        return (f"{len(conf)} confirmed students "
                f"({len(self.seats) - len(conf)} provisional//discarded)")
