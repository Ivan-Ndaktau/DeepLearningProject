from ultralytics import YOLO

MODEL_PATH = "best1.pt"
IMAGE_FOLDER = "test2"

model = YOLO(MODEL_PATH)

model.predict(
    source=IMAGE_FOLDER,
    conf=0.5,
    imgsz=640,
    save=True
)