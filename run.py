from ultralytics import YOLO
model = YOLO("yolo11m-pose.pt")
model.track(source="D:/exam/test_2.mp4", imgsz=1280, conf=0.15,
            show=True, save=True, tracker="bytetrack.yaml")