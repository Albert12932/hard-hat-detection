from contextlib import asynccontextmanager
from io import BytesIO
import json
from threading import Lock

from fastapi import FastAPI, File, HTTPException, UploadFile
from fastapi.responses import Response
from PIL import Image, ImageOps, UnidentifiedImageError

from .config import RUNS


@asynccontextmanager
async def load_model(app):
    from ultralytics import YOLO

    metadata = json.loads((RUNS / "latest.json").read_text())
    app.state.model = YOLO(str(RUNS / metadata["weights"]))
    app.state.metadata = metadata
    app.state.predict_lock = Lock()
    yield


app = FastAPI(title="Hard Hat Detection", lifespan=load_model)


@app.get("/health")
def health():
    return {"status": "ready", "run_id": app.state.metadata["run_id"]}


def predict_image(file: UploadFile):
    data = file.file.read(10 * 1024 * 1024 + 1)
    if len(data) > 10 * 1024 * 1024:
        raise HTTPException(413, "Максимальный размер файла — 10 МБ.")
    try:
        with Image.open(BytesIO(data)) as original:
            image = ImageOps.exif_transpose(original).convert("RGB")
    except (UnidentifiedImageError, OSError, ValueError, Image.DecompressionBombError) as error:
        raise HTTPException(400, "Не удалось прочитать изображение.") from error

    with app.state.predict_lock:
        result = app.state.model.predict(image, imgsz=app.state.metadata["imgsz"],
                                         conf=0.25, device="cpu", verbose=False)[0]
    return result


@app.post("/predict")
def predict(file: UploadFile = File(...)):
    result = predict_image(file)
    boxes = result.boxes.data.tolist()
    return {"detections": [
        {"box": [x1, y1, x2, y2], "confidence": confidence, "class": result.names[int(cls)]}
        for x1, y1, x2, y2, confidence, cls in boxes
    ]}


@app.post("/preview", responses={200: {"content": {"image/png": {}}}}, response_class=Response)
def preview(file: UploadFile = File(...)):
    image = predict_image(file).plot(pil=True)
    buffer = BytesIO()
    image.save(buffer, format="PNG")
    return Response(buffer.getvalue(), media_type="image/png")
