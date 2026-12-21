import csv
import os
import threading
import time
from pathlib import Path

import cv2
import joblib
import numpy as np
from flask import Flask, jsonify, render_template, request

BASE_DIR = Path(__file__).resolve().parent
MODEL_DIR = BASE_DIR / "model"
FACE_MODEL_DIR = BASE_DIR / "models_face"
BUNDLE_PATH = MODEL_DIR / "face_pipeline.joblib"
CSV_PATH = BASE_DIR / "dataset_sface.csv"

DEFAULT_MIN_SCORE = 0.75
MAX_DETECT_DIM = 1280
MAX_UPLOAD_BYTES = 10 * 1024 * 1024
UNKNOWN_LABEL = "Tidak dikenali"


def load_pipeline():
    if not BUNDLE_PATH.exists():
        raise FileNotFoundError(f"Model pipeline tidak ditemukan: {BUNDLE_PATH}")
    bundle = joblib.load(BUNDLE_PATH)

    yunet_path = FACE_MODEL_DIR / bundle["detector"]
    sface_path = FACE_MODEL_DIR / bundle["recognizer"]
    if not yunet_path.exists():
        raise FileNotFoundError(f"Model YuNet tidak ditemukan: {yunet_path}")
    if not sface_path.exists():
        raise FileNotFoundError(f"Model SFace tidak ditemukan: {sface_path}")

    detector = cv2.FaceDetectorYN.create(str(yunet_path), "", (320, 320), 0.5, 0.3, 5000)
    recognizer = cv2.FaceRecognizerSF.create(str(sface_path), "")
    return bundle, detector, recognizer


def load_dataset_summary(bundle):
    counts = {}
    own_sims = []
    other_sims = []
    if not CSV_PATH.exists():
        return {"class_counts": counts, "total_samples": None, "own_min_sim": None, "other_max_sim": None}

    centroids = bundle["centroids"]
    with open(CSV_PATH, encoding="utf-8") as f:
        for row in csv.DictReader(f):
            person = row["person"]
            counts[person] = counts.get(person, 0) + 1
            lbl = int(row["label"])
            emb = np.array([float(row[f"f{i}"]) for i in range(centroids.shape[1])], dtype=np.float32)
            sims = emb @ centroids.T
            own_sims.append(float(sims[lbl]))
            other_sims.append(float(max(sims[i] for i in range(len(sims)) if i != lbl)))

    return {
        "class_counts": counts,
        "total_samples": sum(counts.values()),
        "own_min_sim": round(min(own_sims), 3) if own_sims else None,
        "other_max_sim": round(max(other_sims), 3) if other_sims else None,
    }


def clamp_float(raw, fallback, low, high):
    try:
        value = float(raw)
    except (TypeError, ValueError):
        return fallback
    return max(low, min(high, value))


app = Flask(__name__)
app.config["MAX_CONTENT_LENGTH"] = MAX_UPLOAD_BYTES

BUNDLE, DETECTOR, RECOGNIZER = load_pipeline()
DATASET_SUMMARY = load_dataset_summary(BUNDLE)
CLASSES = [BUNDLE["id2name"][i] for i in sorted(BUNDLE["id2name"])]
# YuNet mutates input size on each call, so keep inference serialized.
INFER_LOCK = threading.Lock()


@app.after_request
def disable_api_cache(response):
    if request.path.startswith("/api/"):
        response.headers["Cache-Control"] = "no-store"
    return response


@app.errorhandler(413)
def handle_file_too_large(_err):
    return jsonify({"error": "Ukuran gambar melebihi batas 10 MB."}), 413


@app.get("/")
def index():
    return render_template("index.html")


@app.get("/api/info")
def api_info():
    return jsonify(
        {
            "classes": CLASSES,
            "class_counts": DATASET_SUMMARY["class_counts"],
            "total_samples": DATASET_SUMMARY["total_samples"],
            "default_threshold": round(float(BUNDLE["sim_threshold"]), 2),
            "default_min_score": DEFAULT_MIN_SCORE,
            "own_min_sim": DATASET_SUMMARY["own_min_sim"],
            "other_max_sim": DATASET_SUMMARY["other_max_sim"],
            "detector": BUNDLE["detector"],
            "recognizer": BUNDLE["recognizer"],
            "unknown_label": UNKNOWN_LABEL,
        }
    )


@app.post("/api/detect")
def api_detect():
    upload = request.files.get("image")
    if upload is None:
        return jsonify({"error": "File gambar tidak ditemukan pada request."}), 400

    raw = upload.read()
    if not raw:
        return jsonify({"error": "File gambar kosong."}), 400

    img = cv2.imdecode(np.frombuffer(raw, dtype=np.uint8), cv2.IMREAD_COLOR)
    if img is None:
        return jsonify({"error": "Gambar tidak bisa dibaca. Gunakan format JPG, PNG, atau WebP."}), 400

    threshold = clamp_float(request.form.get("threshold"), float(BUNDLE["sim_threshold"]), 0.1, 0.95)
    min_score = clamp_float(request.form.get("min_score"), DEFAULT_MIN_SCORE, 0.3, 0.99)

    orig_h, orig_w = img.shape[:2]
    work = img
    scale = 1.0
    if max(orig_h, orig_w) > MAX_DETECT_DIM:
        scale = MAX_DETECT_DIM / max(orig_h, orig_w)
        work = cv2.resize(img, None, fx=scale, fy=scale, interpolation=cv2.INTER_AREA)

    work_h, work_w = work.shape[:2]
    t0 = time.perf_counter()

    with INFER_LOCK:
        DETECTOR.setInputSize((work_w, work_h))
        _, raw_faces = DETECTOR.detect(work)
        faces_out = []
        if raw_faces is not None and len(raw_faces) > 0:
            filtered = [fc for fc in raw_faces if float(fc[-1]) >= min_score]
            filtered.sort(key=lambda fc: float(fc[0]))
            for fc in filtered:
                crop = RECOGNIZER.alignCrop(work, fc)
                feat = RECOGNIZER.feature(np.ascontiguousarray(crop)).ravel().astype(np.float32)
                emb = feat / (np.linalg.norm(feat) + 1e-9)

                proba = BUNDLE["model"].predict_proba(emb[None])[0]
                k = int(proba.argmax())
                nearest = BUNDLE["id2name"][k]
                prob = float(proba[k])

                sims = emb @ BUNDLE["centroids"].T
                sim = float(sims[k])
                other_max = float(max(sims[i] for i in range(len(sims)) if i != k))
                recognized = sim >= threshold

                bx, by, bw, bh = [float(v) / scale for v in fc[:4]]
                x1 = max(0.0, bx)
                y1 = max(0.0, by)
                x2 = min(float(orig_w), bx + bw)
                y2 = min(float(orig_h), by + bh)
                cw = max(0.0, x2 - x1)
                ch = max(0.0, y2 - y1)
                if cw <= 0 or ch <= 0:
                    continue

                faces_out.append(
                    {
                        "label": nearest if recognized else UNKNOWN_LABEL,
                        "nearest": nearest,
                        "recognized": recognized,
                        "prob": round(prob, 4),
                        "sim": round(sim, 4),
                        "other_sim": round(other_max, 4),
                        "det_score": round(float(fc[-1]), 4),
                        "box": {
                            "x": round(x1 / orig_w, 5),
                            "y": round(y1 / orig_h, 5),
                            "w": round(cw / orig_w, 5),
                            "h": round(ch / orig_h, 5),
                        },
                    }
                )

    elapsed_ms = round((time.perf_counter() - t0) * 1000, 1)
    return jsonify(
        {
            "faces": faces_out,
            "face_count": len(faces_out),
            "threshold": round(threshold, 2),
            "min_score": round(min_score, 2),
            "inference_ms": elapsed_ms,
            "image_width": orig_w,
            "image_height": orig_h,
        }
    )


if __name__ == "__main__":
    port = int(os.environ.get("PORT", "5000"))
    app.run(host="127.0.0.1", port=port, debug=False, threaded=True)
