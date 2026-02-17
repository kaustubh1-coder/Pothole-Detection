import os
from flask import Flask, render_template, request, redirect, url_for
from werkzeug.utils import secure_filename

import cv2
import torch
import json
from ultralytics import YOLO
import joblib

# import your inference helper (app.py in same folder)
import app  # this is your big pipeline file

# --------- config ---------
UPLOAD_FOLDER = "static/uploads"
OUTPUT_FOLDER = "static/outputs"
ALLOWED_EXT = {".jpg", ".jpeg", ".png"}

os.makedirs(UPLOAD_FOLDER, exist_ok=True)
os.makedirs(OUTPUT_FOLDER, exist_ok=True)

app_flask = Flask(__name__)
app_flask.config["UPLOAD_FOLDER"] = UPLOAD_FOLDER

# --------- load models once (YOLO + MiDaS + severity) ---------
# Use already trained weights and models from your pipeline run
WORKDIR = r"C:\Users\HP\OneDrive\Desktop\Jupyter\ML Project 2\pothole_workdir"

YOLO_WEIGHTS = os.path.join(
    r"C:\Users\HP\OneDrive\Desktop\Jupyter\ML Project 2",
    "runs", "detect", "yolo_train_fast", "weights", "best.pt"
)

yolo_model, _ = app.safe_yolo_load(
    YOLO_WEIGHTS, fallback_yaml="yolov8n.yaml", task="detect"
)

# load MiDaS + severity model + scaler from workdir
midas, transform, dev_m = app.load_midas_small(device=None)

sev_model = app.SeverityMLP()
sev_model.load_state_dict(
    torch.load(os.path.join(WORKDIR, "severity_mlp.pt"))
)
sev_model.eval()

scaler = joblib.load(os.path.join(WORKDIR, "severity_scaler.pkl"))
dev_s = "cpu"

# --------- helpers ---------
def allowed_file(filename):
    ext = os.path.splitext(filename)[1].lower()
    return ext in ALLOWED_EXT

# --------- routes ---------
@app_flask.route("/", methods=["GET", "POST"])
def index():
    if request.method == "POST":
        if "image" not in request.files:
            return "No file part", 400
        file = request.files["image"]
        if file.filename == "":
            return "No selected file", 400
        if not allowed_file(file.filename):
            return "Invalid file type", 400

        filename = secure_filename(file.filename)
        upload_path = os.path.join(UPLOAD_FOLDER, filename)
        file.save(upload_path)

        # run inference using your helper on this single image folder
        single_in_dir = os.path.join(UPLOAD_FOLDER, "tmp_input")
        os.makedirs(single_in_dir, exist_ok=True)

        img = cv2.imread(upload_path)
        cv2.imwrite(os.path.join(single_in_dir, filename), img)

        out_folder = OUTPUT_FOLDER
        os.makedirs(out_folder, exist_ok=True)

        app.run_inference_and_annotate(
            yolo=yolo_model,
            midas=midas, transform=transform, device_midas=dev_m,
            sev_model=sev_model, scaler=scaler, device_sev=dev_s,
            src_images_folder=single_in_dir,
            out_folder=out_folder,
            conf=0.25,
            imgsz=640
        )

        base = os.path.splitext(filename)[0]
        vis_name = base + "_vis.jpg"
        report_name = base + "_report.json"
        vis_path = os.path.join(out_folder, vis_name)
        report_path = os.path.join(out_folder, report_name)

        detections = []
        if os.path.exists(report_path):
            with open(report_path) as f:
                detections = json.load(f)

        return render_template(
            "result.html",
            image_url=url_for("static", filename=f"outputs/{vis_name}"),
            detections=detections,
        )

    return render_template("index.html")
if __name__ == "__main__":
    app_flask.run(host="127.0.0.1", port=5000, debug=True)
