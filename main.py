from fastapi import FastAPI, File, UploadFile
from fastapi.responses import HTMLResponse, JSONResponse, FileResponse
from ultralytics import YOLO
import cv2
import numpy as np
import os
import base64
from collections import Counter

app = FastAPI(title="Интеллектуальная система анализа сцен")
model = YOLO("yolov8n-seg.pt")

@app.get("/")
async def read_index():
    base_dir = os.path.dirname(os.path.abspath(__file__))
    file_path = os.path.join(base_dir, "index.html")
    
    if os.path.exists(file_path):
        with open(file_path, "r", encoding="utf-8") as f:
            return HTMLResponse(content=f.read())
    return HTMLResponse(content=f"<h1>Ошибка: файл index.html не найден</h1>")

# --- НОВЫЕ МАРШРУТЫ ДЛЯ ЛОГОТИПОВ ---
@app.get("/logo-black.png")
async def get_logo_black():
    return FileResponse("logo-black.png")

@app.get("/logo-white.png")
async def get_logo_white():
    return FileResponse("logo-white.png")
# ------------------------------------

@app.post("/analyze")
async def analyze_image(file: UploadFile = File(...)):
    contents = await file.read()
    nparr = np.frombuffer(contents, np.uint8)
    img = cv2.imdecode(nparr, cv2.IMREAD_COLOR)

    results = model(img)
    result = results[0]

    class_indices = result.boxes.cls.cpu().numpy().astype(int)
    class_names = result.names 
    
    detected_objects = [class_names[i] for i in class_indices]
    counts = dict(Counter(detected_objects))

    annotated_img = result.plot()

    _, buffer = cv2.imencode('.jpg', annotated_img)
    img_base64 = base64.b64encode(buffer).decode('utf-8')

    return JSONResponse(content={
        "image": img_base64,
        "counts": counts
    })