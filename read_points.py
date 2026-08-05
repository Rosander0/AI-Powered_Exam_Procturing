from ultralytics import YOLO

model = YOLO("yolo11n-pose.pt")

results = model.track(
    source="D:/exam/test_2.mp4",
    stream=True,                 # lets us read data frame by frame
    tracker="bytetrack.yaml"
)

for frame in results:
    if frame.boxes.id is None:
        continue
    ids = frame.boxes.id.tolist()
    keypoints = frame.keypoints.xy.tolist()   # coordinates for every person

    for student_id, kp in zip(ids, keypoints):
        nose      = kp[0]    # [x, y]
        left_ear  = kp[3]
        right_ear = kp[4]
        print(f"Student {int(student_id)}: nose={nose}, L_ear={left_ear}, R_ear={right_ear}")
    print("---- next frame ----")