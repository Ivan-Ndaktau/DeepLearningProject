from ultralytics import YOLO


# Load model
model = YOLO("yolo11n.pt")

model.train(
    # Dataset
    data="/content/drive/MyDrive/dataset/garbage7/data.yaml",
    epochs=100,
    patience=30,
# 2. OPTIMIZER (Fix override issue)
    optimizer='AdamW',
    lr0=0.0002,  # YOLO-friendly LR for AdamW
    lrf=0.01,
    weight_decay=0.01,
    degrees=5,
    scale=0.5,
    fliplr=0.3,
    mosaic=0.7,  # penting untuk object kecil
    mixup=0.05,
    copy_paste = 0.1,

# 3. MIXED PRECISION (Enable!)
    amp=True,  # ← Change from False to True!

    # ========== BATCH & WORKERS ==========
    batch=36,  # Balance antara 8 dan 12
    imgsz=640,
    workers=18,

    box=7.5,
    cls = 0.4,
    dfl = 1.2,

# ========== OUTPUT ==========
    project=r"hasil garbage",
    name='12',
    save=True,
    plots=True,
    verbose=True,
)