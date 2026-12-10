import json
from io import BytesIO
from pathlib import Path

import numpy as np
import tensorflow as tf
import uvicorn
from fastapi import FastAPI, HTTPException, Request
from fastapi.responses import FileResponse
from PIL import Image, ImageOps
from tensorflow import keras


root = Path(__file__).resolve().parent
model_path = root / "model.keras"
classes_path = root / "classes.json"
labels = {"keyboard": "Клавиатура", "mouse": "Компьютерная мышь"}

if not model_path.is_file() or not classes_path.is_file():
    raise SystemExit("Сначала запустите train_devices.py.")

model = keras.models.load_model(model_path, compile=False)
class_names = json.loads(classes_path.read_text(encoding="utf-8"))
_, height, width, _ = model.input_shape
app = FastAPI(title="Мышь или клавиатура")


@app.get("/")
def home():
    return FileResponse(root / "templates" / "index.html", media_type="text/html")


@app.post("/predict")
async def predict(request: Request):
    photo = await request.body()
    try:
        with Image.open(BytesIO(photo), formats=("JPEG", "PNG")) as source:
            image = ImageOps.exif_transpose(source).convert("RGB")
    except (OSError, ValueError, Image.DecompressionBombError) as error:
        raise HTTPException(400, "Выберите читаемый JPG или PNG.") from error

    # Используем тот же размер и RGB, что при обучении.
    resized = tf.image.resize(np.asarray(image), (height, width))
    batch = tf.expand_dims(resized, axis=0)
    scores = model(batch, training=False).numpy()[0]
    index = int(scores.argmax())
    class_name = class_names[index]
    return {
        "class": class_name,
        "label": labels[class_name],
        "confidence": float(scores[index]),
    }


if __name__ == "__main__":
    uvicorn.run(app, host="127.0.0.1", port=8000)
