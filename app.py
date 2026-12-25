import time
import cv2
import numpy as np
import torch
from fastapi import FastAPI, UploadFile, File, Form
from fastapi.staticfiles import StaticFiles
from fastapi.responses import FileResponse
from model import FaceNet

app = FastAPI()

# 1. Load model, threshold, and face detector once at startup
ckpt = torch.load("models/facenet_best.pt", map_location="cpu", weights_only=True)
model = FaceNet(emb_dim=ckpt["embedding_size"])
model.load_state_dict(ckpt["weights"])
model.eval()

THRESHOLD = ckpt.get("threshold", 0.5664)
detector = cv2.CascadeClassifier(cv2.data.haarcascades + "haarcascade_frontalface_default.xml")
gallery = {}  # Stores {person_name: [list_of_embeddings]}

def read_image(raw_bytes):
    arr = np.frombuffer(raw_bytes, np.uint8)
    return cv2.imdecode(arr, cv2.IMREAD_COLOR)

def get_faces(img):
    gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    boxes = detector.detectMultiScale(gray, 1.1, 5, minSize=(40, 40))
    results = []

    for (x, y, w, h) in boxes:
        crop = cv2.resize(img[y:y+h, x:x+w], (47, 62))
        rgb = cv2.cvtColor(crop, cv2.COLOR_BGR2RGB) / 255.0
        tensor = torch.tensor(rgb, dtype=torch.float32).permute(2, 0, 1).unsqueeze(0)

        with torch.no_grad():
            emb = model(tensor)[0]

        name, best_dist = "Unknown", 999.0
        for person, embs in gallery.items():
            avg_emb = torch.stack(embs).mean(dim=0)
            dist = ((emb - avg_emb) ** 2).sum().item()
            if dist < best_dist:
                best_dist, name = dist, person

        if best_dist >= THRESHOLD:
            name = "Unknown"

        results.append({
            "box": [int(x), int(y), int(w), int(h)],
            "name": name,
            "distance": round(best_dist, 4) if best_dist < 900 else None,
            "emb": emb
        })
    return results

# 2. Enrol a person & check gallery
@app.post("/enroll")
async def enroll(name: str = Form(...), file: UploadFile = File(...)):
    img = read_image(await file.read())
    if img is None:
        return {"error": "Invalid image"}

    faces = get_faces(img)
    if not faces:
        return {"error": "No face found"}

    gallery.setdefault(name.strip(), []).append(faces[0]["emb"])
    return {"message": f"Enrolled {name}", "gallery": list(gallery.keys())}

@app.get("/gallery")
def view_gallery():
    return {"gallery": {name: len(embs) for name, embs in gallery.items()}}

# 3. Predict on image or live webcam frame
@app.post("/predict-image")
async def predict_image(file: UploadFile = File(...)):
    start = time.time()
    img = read_image(await file.read())
    if img is None:
        return {"error": "Invalid image"}

    faces = get_faces(img)
    for f in faces:
        f.pop("emb")

    ms = round((time.time() - start) * 1000, 1)
    return {"faces": faces, "latency_ms": ms, "fps": round(1000 / max(ms, 1), 1)}

@app.post("/predict-frame")
async def predict_frame(file: UploadFile = File(...)):
    return await predict_image(file)

# 4. Predict on video with configurable frame skipping
@app.post("/predict-video")
async def predict_video(file: UploadFile = File(...), skip: int = Form(3)):
    with open("temp_video.mp4", "wb") as f:
        f.write(await file.read())

    cap = cv2.VideoCapture("temp_video.mp4")
    start = time.time()
    frame_no, last_faces, timeline = 0, [], []

    while True:
        ok, frame = cap.read()
        if not ok:
            break
        if frame_no % max(1, skip) == 0:
            last_faces = get_faces(frame)
            for f in last_faces:
                f.pop("emb")
        timeline.append({"frame": frame_no, "faces": last_faces})
        frame_idx_next = frame_no + 1
        frame_no = frame_idx_next

    cap.release()
    sec = max(time.time() - start, 0.001)
    return {"total_frames": frame_no, "skip": skip, "fps": round(frame_no / sec, 1), "timeline": timeline}

@app.delete("/gallery")
def delete_person(name: str):
    if gallery.pop(name, None) is None:
        return {"error": "Person not found"}
    return {"message": f"Deleted {name}"}

# 5. Serve the frontend
app.mount("/static", StaticFiles(directory="static"), name="static")

@app.get("/")
def home():
    return FileResponse("static/index.html")
