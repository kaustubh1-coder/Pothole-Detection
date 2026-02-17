# app.py
# Full pothole detection + severity pipeline for local VS Code / Jupyter

import os, sys, inspect, zipfile, shutil, json, io, math, time
from pathlib import Path
from datetime import datetime
import xml.etree.ElementTree as ET

import torch
import torch.nn as nn
import numpy as np
import pandas as pd
import cv2
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import classification_report
from ultralytics import YOLO
import joblib

print("🔥 Starting app.py ...")

# ============================================================
# 0) BLOCK WANDB COMPLETELY (so Ultralytics doesn't use it)
# ============================================================
os.environ["WANDB_DISABLED"] = "true"
os.environ["WANDB_SILENT"] = "true"
os.environ["WANDB_MODE"] = "disabled"

class _BlockWandB:
    def find_spec(self, fullname, *args):
        if fullname == "wandb":
            return None
        return None

sys.meta_path.insert(0, _BlockWandB())
if "wandb" in sys.modules:
    del sys.modules["wandb"]

print("✅ WandB fully disabled and blocked.")

# ============================================================
# 1) SAFE GLOBALS REGISTRATION FOR ULTRALYTICS + TORCH
# ============================================================
def register_ultralytics_safe_globals():
    print("⚙️ Registering Ultralytics classes/functions for torch safe globals…")
    safe_items = []

    mod_names = [
        "ultralytics.nn.tasks",
        "ultralytics.nn.modules",
        "ultralytics.nn.modules.conv",
        "ultralytics.nn.modules.block",
        "ultralytics.nn.modules.head",
    ]

    for name in mod_names:
        try:
            module = __import__(name, fromlist=["*"])
        except Exception:
            continue

        for attr_name, attr_value in module.__dict__.items():
            if inspect.isclass(attr_value) or inspect.isfunction(attr_value):
                mod = getattr(attr_value, "__module__", None)
                if isinstance(mod, str) and mod.startswith("ultralytics"):
                    safe_items.append(attr_value)

    final = []
    seen = set()
    for obj in safe_items:
        key = (getattr(obj, "__module__", None), getattr(obj, "__qualname__", None))
        if key not in seen:
            seen.add(key)
            final.append(obj)

    torch.serialization.add_safe_globals(final)
    print(f"✅ Registered {len(final)} safe globals for ultralytics.")

register_ultralytics_safe_globals()
print("✅ Safe-global registration complete.\n")

# ============================================================
# 2.5) TORCH.LOAD WEIGHTS_ONLY FIX FOR PYTORCH 2.6+
# ============================================================
def patch_torch_load():
    """
    Monkey-patch torch.load to default to weights_only=False
    for backward compatibility with older saved models.
    """
    original_load = torch.load

    def patched_load(f, *args, **kwargs):
        # If weights_only not explicitly set, default to False
        if 'weights_only' not in kwargs:
            kwargs['weights_only'] = False
        return original_load(f, *args, **kwargs)

    torch.load = patched_load
    print("✅ torch.load patched for backward compatibility (weights_only=False by default)")

patch_torch_load()

# ============================================================
# 2) UTILITIES & DATASET PREP
# ============================================================

def ensure_dir(p: str):
    if not os.path.exists(p):
        os.makedirs(p, exist_ok=True)

def list_images(folder: str):
    p = Path(folder)
    if not p.exists():
        return []
    exts = {".jpg", ".jpeg", ".png", ".bmp"}
    return sorted([str(x) for x in p.iterdir() if x.suffix.lower() in exts])

def unzip_archive(zip_path: str, out_dir: str):
    if not os.path.exists(zip_path):
        raise FileNotFoundError(f"ZIP not found: {zip_path}")
    if os.path.exists(out_dir):
        shutil.rmtree(out_dir)
    ensure_dir(out_dir)
    with zipfile.ZipFile(zip_path, "r") as z:
        z.extractall(out_dir)
    print(f"[INFO] Extracted ZIP -> {out_dir}")

def convert_voc_to_yolo(extracted_dir: str):
    """
    Expected structure inside extracted_dir:
      images/       (all .jpg/.png)
      annotations/  (.xml in Pascal VOC format)
    """
    img_dir = os.path.join(extracted_dir, "images")
    ann_dir = os.path.join(extracted_dir, "annotations")
    out_dir = os.path.join(extracted_dir, "labels_converted")
    ensure_dir(out_dir)

    images = list_images(img_dir)
    if len(images) == 0:
        print("[WARN] No images found in", img_dir)

    for img_path in images:
        name = Path(img_path).stem
        xml_file = os.path.join(ann_dir, name + ".xml")
        out_txt = os.path.join(out_dir, name + ".txt")

        if not os.path.exists(xml_file):
            # create empty label file
            open(out_txt, "w").close()
            continue

        try:
            tree = ET.parse(xml_file).getroot()
            size = tree.find("size")
            W = int(size.find("width").text)
            H = int(size.find("height").text)
            lines = []
            for obj in tree.findall("object"):
                cls_name = obj.find("name").text.strip().lower()
                if cls_name != "pothole":
                    continue
                b = obj.find("bndbox")
                xmin = float(b.find("xmin").text); ymin = float(b.find("ymin").text)
                xmax = float(b.find("xmax").text); ymax = float(b.find("ymax").text)
                xc = ((xmin + xmax) / 2.0) / W
                yc = ((ymin + ymax) / 2.0) / H
                w = (xmax - xmin) / W
                h = (ymax - ymin) / H
                lines.append(f"0 {xc:.6f} {yc:.6f} {w:.6f} {h:.6f}")
            with open(out_txt, "w") as f:
                f.write("\n".join(lines))
        except Exception as e:
            print("[ERR] parsing xml", xml_file, e)
            open(out_txt, "w").close()

    print("[INFO] VOC -> YOLO conversion complete:", out_dir)
    return out_dir

def prepare_dataset_for_yolo(extracted_dir: str, workdir: str,
                             test_size=0.15, val_ratio=0.15, seed=42):
    imgs_dir = os.path.join(extracted_dir, "images")
    labels_dir = os.path.join(extracted_dir, "labels_converted")
    DATA = os.path.join(workdir, "dataset")

    if os.path.exists(DATA):
        shutil.rmtree(DATA)

    for split in ["train", "val", "test"]:
        ensure_dir(os.path.join(DATA, "images", split))
        ensure_dir(os.path.join(DATA, "labels", split))

    img_list = list_images(imgs_dir)
    if len(img_list) == 0:
        raise RuntimeError("No images to prepare. Check extracted/images.")

    trainv, test = train_test_split(img_list, test_size=test_size, random_state=seed)
    train, val = train_test_split(trainv, test_size=val_ratio, random_state=seed)

    def copy_split(list_paths, split_name):
        for p in list_paths:
            fname = Path(p).name
            dst_img = os.path.join(DATA, "images", split_name, fname)
            shutil.copy(p, dst_img)
            lbl_src = os.path.join(labels_dir, Path(p).stem + ".txt")
            lbl_dst = os.path.join(DATA, "labels", split_name, Path(p).stem + ".txt")
            if os.path.exists(lbl_src):
                shutil.copy(lbl_src, lbl_dst)
            else:
                open(lbl_dst, "w").close()

    copy_split(train, "train")
    copy_split(val, "val")
    copy_split(test, "test")

    yaml_path = os.path.join(workdir, "data.yaml")
    with open(yaml_path, "w") as f:
        f.write(f"train: {DATA}/images/train\n")
        f.write(f"val:   {DATA}/images/val\n")
        f.write(f"test:  {DATA}/images/test\n\n")
        f.write("nc: 1\n")
        f.write("names: ['pothole']\n")

    print("[INFO] Dataset prepared at:", DATA)
    print("[INFO] data.yaml:", yaml_path)
    return DATA, yaml_path

def sanity_check_dataset(DATA: str):
    im_train = list_images(os.path.join(DATA, "images", "train"))
    im_val   = list_images(os.path.join(DATA, "images", "val"))
    im_test  = list_images(os.path.join(DATA, "images", "test"))
    print("[SANITY] train/val/test counts:", len(im_train), len(im_val), len(im_test))
    for a in im_train[:3]:
        print(" -", Path(a).name)

# ============================================================
# 3) YOLO TRAIN, MiDaS, FEATURE EXTRACTION, SEVERITY MODEL
# ============================================================

def train_yolo_fast(data_yaml, workdir, epochs=5, imgsz=320, batch=4, pretrained=False):
    """
    Trains YOLOv8n from config (no pretrained .pt needed).
    """
    print(f"[YOLO] Train -> epochs={epochs} imgsz={imgsz} batch={batch} pretrained={pretrained}")
    model = YOLO("yolov8n.yaml")  # small model
    model.train(
        data=data_yaml,
        epochs=epochs,
        imgsz=imgsz,
        batch=batch,
        val=True,
        project=None,
        name="yolo_train_fast",
        exist_ok=True,
        pretrained=pretrained,
        mosaic=0,
        mixup=0,
        auto_augment=None,
        save=True,
        cache=False,
    )
    runs_dir = "runs/detect/yolo_train_fast"
    best = os.path.join(runs_dir, "weights", "best.pt")
    last = os.path.join(runs_dir, "weights", "last.pt")
    chosen = best if os.path.exists(best) else (last if os.path.exists(last) else None)
    print("[YOLO] Done. chosen weights:", chosen)
    return chosen

def eval_yolo_weights(weights, data_yaml, imgsz=320):
    try:
        model = YOLO(weights)
        res = model.val(data=data_yaml, imgsz=imgsz)
        print("[YOLO EVAL] result object:", res)
        try:
            print("[YOLO EVAL] mAP50:", res.box.map50, "mAP:", res.box.map)
        except Exception:
            pass
        return res
    except Exception as e:
        print("[YOLO EVAL] failed:", e)
        return None

# ---------- MiDaS (depth) ----------
def load_midas_small(device=None):
    """
    Loads MiDaS_small via torch.hub and returns (model, transform_fn, device)
    NOTE: First run will download weights from internet.
    """
    device = device or ("cuda" if torch.cuda.is_available() else "cpu")
    print("[MiDaS] Loading MiDaS_small on", device)
    midas = torch.hub.load("intel-isl/MiDaS", "MiDaS_small")
    transforms = torch.hub.load("intel-isl/MiDaS", "transforms")
    transform = transforms.small_transform
    midas.to(device).eval()
    return midas, transform, device

def generate_depth_maps(img_folder, out_folder, midas, transform, device):
    ensure_dir(out_folder)
    imgs = list_images(img_folder)
    for p in imgs:
        img = cv2.imread(p)
        if img is None:
            print("[MiDaS] skip:", p)
            continue
        rgb = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
        in_t = transform(rgb).to(device)
        with torch.no_grad():
            pred = midas(in_t)
            pred = torch.nn.functional.interpolate(
                pred.unsqueeze(1),
                size=rgb.shape[:2],
                mode="bicubic",
                align_corners=False
            ).squeeze().cpu().numpy()
        np.save(os.path.join(out_folder, Path(p).stem + ".npy"), pred)
    print("[MiDaS] Depth maps saved to:", out_folder)

# ---------- FEATURE EXTRACTION (for severity) ----------
def extract_severity_features_from_depth(dataset_dir, depth_dir, split="train"):
    """
    For each label box in dataset_dir/labels/<split>, compute median depth and normalized area.
    Returns pandas DataFrame.
    """
    rows = []
    imgs_path = os.path.join(dataset_dir, "images", split)
    lbls_path = os.path.join(dataset_dir, "labels", split)
    for img_p in list_images(imgs_path):
        base = Path(img_p).stem
        depth_file = os.path.join(depth_dir, base + ".npy")
        if not os.path.exists(depth_file):
            continue
        D = np.load(depth_file)
        H, W = D.shape
        lbl_file = os.path.join(lbls_path, base + ".txt")
        if not os.path.exists(lbl_file):
            continue
        with open(lbl_file) as f:
            for ln in f:
                parts = ln.strip().split()
                if len(parts) < 5:
                    continue
                cls, xc, yc, w, h = map(float, parts)
                x1 = int((xc - w/2) * W); x2 = int((xc + w/2) * W)
                y1 = int((yc - h/2) * H); y2 = int((yc + h/2) * H)
                x1 = max(0, x1); y1 = max(0, y1); x2 = min(W-1, x2); y2 = min(H-1, y2)
                if x2 <= x1 or y2 <= y1:
                    depth_val = float(np.median(D))
                    area = 0.0
                else:
                    crop = D[y1:y2, x1:x2]
                    depth_val = float(np.median(crop)) if crop.size else float(np.median(D))
                    area = ((x2 - x1) * (y2 - y1)) / (W * H + 1e-9)
                rows.append([depth_val, area])
    df = pd.DataFrame(rows, columns=["depth", "area"])
    if df.empty:
        raise RuntimeError("No severity features extracted — check labels and depth files.")
    df["depth_norm"] = df["depth"].rank(pct=True)
    df["label"] = df["depth_norm"].apply(lambda x: 0 if x < 0.33 else (1 if x < 0.66 else 2))
    print("[FEATURES] Extracted rows:", len(df))
    return df

# ---------- SEVERITY MLP ----------
class SeverityMLP(nn.Module):
    def __init__(self, in_features=2, hidden=[64, 32], out=3):
        super().__init__()
        layers = []
        prev = in_features
        for h in hidden:
            layers += [nn.Linear(prev, h), nn.ReLU()]
            prev = h
        layers.append(nn.Linear(prev, out))
        self.net = nn.Sequential(*layers)

    def forward(self, x):
        return self.net(x)

def train_severity_model(df, workdir, epochs=12, lr=1e-3):
    X = df[["depth_norm", "area"]].values.astype(np.float32)
    y = df["label"].values.astype(int)
    scaler = StandardScaler()
    Xs = scaler.fit_transform(X)
    Xtr, Xv, ytr, yv = train_test_split(Xs, y, test_size=0.2, random_state=42)
    device = "cuda" if torch.cuda.is_available() else "cpu"
    model = SeverityMLP().to(device)
    opt = torch.optim.Adam(model.parameters(), lr=lr)
    loss_f = nn.CrossEntropyLoss()
    Xt = torch.tensor(Xtr).to(device)
    yt = torch.tensor(ytr).to(device)
    Xv_t = torch.tensor(Xv).to(device)
    yv_t = torch.tensor(yv).to(device)

    for ep in range(1, epochs + 1):
        model.train()
        out = model(Xt)
        loss = loss_f(out, yt)
        opt.zero_grad()
        loss.backward()
        opt.step()
        if ep % 4 == 0 or ep == epochs:
            model.eval()
            preds = model(Xv_t).argmax(1).cpu().numpy()
            print(f"[SEV] Epoch {ep}/{epochs} loss={loss.item():.4f}")
            print(classification_report(yv, preds, zero_division=0))

    sev_path = os.path.join(workdir, "severity_mlp.pt")
    scaler_path = os.path.join(workdir, "severity_scaler.pkl")
    torch.save(model.state_dict(), sev_path)
    joblib.dump(scaler, scaler_path)
    print("[SEV] Saved model:", sev_path)
    print("[SEV] Saved scaler:", scaler_path)
    return model, scaler, device

def run_training_and_severity(zip_path, workdir, yolo_epochs=5, midas_device=None):
    start = time.time()
    extracted = os.path.join(workdir, "extracted")
    unzip_archive(zip_path, extracted)
    convert_voc_to_yolo(extracted)
    DATA, data_yaml = prepare_dataset_for_yolo(extracted, workdir)
    sanity_check_dataset(DATA)

    # YOLO train
    weights = train_yolo_fast(data_yaml, workdir, epochs=yolo_epochs, imgsz=320, batch=4, pretrained=False)

    # YOLO eval (best-effort)
    try:
        eval_yolo_weights(weights, data_yaml, imgsz=320)
    except Exception as e:
        print("[WARN] yolo eval error:", e)

    # MiDaS depth
    midas, transform, dev = load_midas_small(device=midas_device)
    depth_dir = os.path.join(workdir, "depths")
    ensure_dir(depth_dir)
    for split in ["train", "val", "test"]:
        img_folder = os.path.join(DATA, "images", split)
        generate_depth_maps(img_folder, depth_dir, midas, transform, dev)

    # Features + severity model
    df = extract_severity_features_from_depth(DATA, depth_dir, split="train")
    df.to_csv(os.path.join(workdir, "severity_features.csv"), index=False)
    sev_model, scaler, dev_s = train_severity_model(df, workdir, epochs=12, lr=1e-3)

    elapsed = (time.time() - start) / 3600.0
    print(f"[DONE] Training & severity complete. elapsed hours: {elapsed:.3f}")
    return {
        "yolo_weights": weights,
        "midas": (midas, transform, dev),
        "depth_dir": depth_dir,
        "severity_model": (sev_model, scaler, dev_s),
        "data_yaml": data_yaml,
        "dataset": DATA
    }

# ============================================================
# 4) FINAL INFERENCE, PACKAGING & RUN HELPERS
# ============================================================

def safe_yolo_load(weights_path=None, fallback_yaml="yolov8n.yaml", task="detect"):
    try:
        if weights_path and os.path.exists(weights_path):
            print("[SAFE LOAD] Trying YOLO(weights) ->", weights_path)
            y = YOLO(weights_path, task=task)
            print("[SAFE LOAD] Loaded YOLO from weights.")
            return y, True
        else:
            raise FileNotFoundError("weights_path missing or not found")
    except Exception as e:
        print("[SAFE LOAD] Could not load weights:", e)
        print("[SAFE LOAD] Falling back to building model from YAML:", fallback_yaml)
        y = YOLO(fallback_yaml)
        print("[SAFE LOAD] Built model from YAML (no pretrained weights).")
        return y, False

def run_inference_and_annotate(yolo, midas, transform, device_midas, sev_model, scaler, device_sev,
                               src_images_folder, out_folder, conf=0.25, imgsz=640, max_boxes=200):
    ensure_dir(out_folder)
    saved_reports = []
    image_files = list_images(src_images_folder)
    if not image_files:
        print("[INFER] No images found in", src_images_folder)
        return saved_reports

    print(f"[INFER] Running inference on {len(image_files)} images (conf={conf})")
    for img_path in image_files:
        img = cv2.imread(img_path)
        if img is None:
            print("[INFER] skipping (couldn't read):", img_path)
            continue
        H, W = img.shape[:2]

        # YOLO detection: lower conf to get boxes, keep strong NMS
        try:
            res = yolo(
                img,
                conf=0.20,
                iou=0.45,
                imgsz=int(imgsz),
                verbose=False,
                max_det=min(50, max_boxes),
            )[0]
        except Exception as e:
            print("[INFER] YOLO inference failed, trying predict:", e)
            try:
                res = yolo.predict(
                    source=img,
                    conf=0.20,
                    iou=0.45,
                    imgsz=int(imgsz),
                    max_det=min(50, max_boxes),
                )[0]
            except Exception as e2:
                print("[INFER] YOLO predict also failed:", e2)
                res = None

        # Extra NMS pass to merge highly overlapping boxes
        if res is not None and getattr(res, "boxes", None) is not None and len(res.boxes):
            import torchvision
            b = res.boxes.xyxy.detach().cpu()
            c = res.boxes.conf.detach().cpu()
            keep = torchvision.ops.nms(b, c, iou_threshold=0.40)
            res.boxes = res.boxes[keep]

        # MiDaS depth
        depth_map = None
        if midas is not None:
            try:
                rgb = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
                inp = transform(rgb).to(device_midas)
                with torch.no_grad():
                    pred = midas(inp)
                    pred = torch.nn.functional.interpolate(
                        pred.unsqueeze(1),
                        size=rgb.shape[:2],
                        mode="bicubic",
                        align_corners=False
                    ).squeeze().cpu().numpy()
                depth_map = pred
            except Exception as e:
                print("[INFER] MiDaS failed:", e)
                depth_map = None

        vis = img.copy()
        detections = []

        if res is None or len(res.boxes) == 0:
            print("[INFER] No detections for", Path(img_path).name)
        else:
            for i, (box, conf_score) in enumerate(zip(res.boxes.xyxy, res.boxes.conf)):
                if i >= max_boxes:
                    break
                x1, y1, x2, y2 = map(int, box.tolist())
                x1 = max(0, x1)
                y1 = max(0, y1)
                x2 = min(W - 1, x2)
                y2 = min(H - 1, y2)

                # depth + area
                if depth_map is not None and (y2 > y1 and x2 > x1):
                    crop = depth_map[y1:y2, x1:x2]
                    depth_val = float(np.median(crop)) if crop.size else float(np.median(depth_map))
                elif depth_map is not None:
                    depth_val = float(np.median(depth_map))
                else:
                    depth_val = None

                area = ((x2 - x1) * (y2 - y1)) / (W * H + 1e-9) if (x2 > x1 and y2 > y1) else 0.0

                # severity score
                severity_score = 0.6 * depth_val + 0.4 * area if depth_val is not None else 0.0

                # severity label
                severity_label = "low"
                if depth_val is not None:
                    if depth_val > 600 or area > 0.03:
                        severity_label = "high"
                    elif depth_val > 350 or area > 0.01:
                        severity_label = "medium"
                    else:
                        severity_label = "low"

                color = (0, 255, 0)
                if severity_label == "medium":
                    color = (0, 255, 255)
                if severity_label == "high":
                    color = (0, 0, 255)

                # draw box
                cv2.rectangle(vis, (x1, y1), (x2, y2), color, 2)

                # draw label with background (ranked by severity_score)
                label = f"{severity_label} {float(conf_score):.2f}"
                (tw, th), _ = cv2.getTextSize(label, cv2.FONT_HERSHEY_SIMPLEX, 0.6, 2)
                y_text = max(0, y1 - th - 4)
                cv2.rectangle(vis, (x1, y_text), (x1 + tw + 4, y_text + th + 4),
                              (0, 0, 0), thickness=-1)
                cv2.putText(vis, label, (x1 + 2, y_text + th + 1),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 255, 255), 2)

                detections.append({
                    "bbox": [x1, y1, x2, y2],
                    "conf": float(conf_score),
                    "depth": None if depth_val is None else float(depth_val),
                    "area": float(area),
                    "severity": severity_label,
                    "severity_score": float(severity_score)
                })

            # Sort detections by severity_score (descending)
            detections.sort(key=lambda x: x["severity_score"], reverse=True)

        base = Path(img_path).stem
        vis_path = os.path.join(out_folder, base + "_vis.jpg")
        report_path = os.path.join(out_folder, base + "_report.json")
        cv2.imwrite(vis_path, vis)
        with open(report_path, "w") as f:
            json.dump(detections, f, indent=2)
        saved_reports.append(report_path)
        print("[INFER] saved:", Path(img_path).name)

    print("[INFER] Completed. results:", out_folder)
    return saved_reports


def package_results(out_folder, zip_path=None):
    if zip_path is None:
        ts = datetime.utcnow().strftime("%Y%m%dT%H%M%SZ")
        zip_path = os.path.join(os.getcwd(), f"pothole_results_{ts}.zip")
    with zipfile.ZipFile(zip_path, "w", compression=zipfile.ZIP_DEFLATED) as z:
        for root, _, files in os.walk(out_folder):
            for file in files:
                full = os.path.join(root, file)
                arc = os.path.relpath(full, out_folder)
                z.write(full, arc)
    print("[PACKAGE] Results zipped to:", zip_path)
    return zip_path

def safe_cleanup_runs(pattern="runs/detect"):
    p = Path(pattern)
    if p.exists():
        try:
            shutil.rmtree(p)
            print("[CLEANUP] Removed", p)
        except Exception as e:
            print("[CLEANUP] error removing", p, e)

def final_inference_packaging(workdir, dataset_dir, yolo_weights_path, midas_tuple, sev_tuple,
                              imgsz=640, conf=0.25, outfolder_name="final_results"):
    yolo, loaded = safe_yolo_load(yolo_weights_path, fallback_yaml="yolov8n.yaml", task="detect")
    midas, transform, dev_m = (None, None, None) if midas_tuple is None else midas_tuple
    sev_model, scaler, dev_s = (None, None, None) if sev_tuple is None else sev_tuple

    out = os.path.join(workdir, outfolder_name)
    ensure_dir(out)

    src_test = os.path.join(dataset_dir, "images", "test")
    saved = run_inference_and_annotate(
        yolo=yolo,
        midas=midas, transform=transform, device_midas=dev_m,
        sev_model=sev_model, scaler=scaler, device_sev=dev_s,
        src_images_folder=src_test,
        out_folder=out,
        conf=conf,
        imgsz=int(imgsz)
    )

    zipf = package_results(out, zip_path=os.path.join(workdir, "pothole_results.zip"))
    return {"out_folder": out, "reports": saved, "zip": zipf}

def run_final_stage_example(workdir, dataset_dir, yolo_weights, midas_tuple, sev_tuple):
    print("[FINAL] Running inference + packaging (example)")
    res = final_inference_packaging(
        workdir=workdir,
        dataset_dir=dataset_dir,
        yolo_weights_path=yolo_weights,
        midas_tuple=midas_tuple,
        sev_tuple=sev_tuple,
        imgsz=320,
        conf=0.25,
        outfolder_name="final_results"
    )
    print("[FINAL] Done. ZIP:", res["zip"])
    return res

# ============================================================
# 5) MAIN ENTRYPOINT
# ============================================================

def _auto_find_zip(default_name="archive.zip"):
    """
    If default_name exists, use it.
    Otherwise, try to find a single .zip in the current directory.
    """
    if os.path.exists(default_name):
        return os.path.abspath(default_name)

    zips = [f for f in os.listdir(".") if f.lower().endswith(".zip")]
    if len(zips) == 1:
        print(f"[AUTO] Using dataset ZIP found: {zips[0]}")
        return os.path.abspath(zips[0])
    elif len(zips) > 1:
        print("[AUTO] Multiple zip files found. Using first one:", zips[0])
        return os.path.abspath(zips[0])
    else:
        raise FileNotFoundError(
            "No dataset zip found. Place your dataset zip in this folder "
            "or change DATASET_ZIP in main()."
        )

def main():
    WORKDIR = "./pothole_workdir"
    WORKDIR = os.path.abspath(WORKDIR)
    ensure_dir(WORKDIR)

    # Exact dataset zip path
    DATASET_ZIP = r"c:\Users\HP\OneDrive\Desktop\Jupyter\ML Project 2\pothole_dataset.zip"

    if not os.path.exists(DATASET_ZIP):
        raise FileNotFoundError(f"Dataset ZIP not found at: {DATASET_ZIP}")

    print("📦 DATASET_ZIP:", DATASET_ZIP)
    print("📁 WORKDIR:", WORKDIR)

    out = run_training_and_severity(
        zip_path=DATASET_ZIP,
        workdir=WORKDIR,
        yolo_epochs=100,
        midas_device=None
    )

    run_final_stage_example(
        workdir=WORKDIR,
        dataset_dir=out["dataset"],
        yolo_weights=out["yolo_weights"],
        midas_tuple=out["midas"],
        sev_tuple=out["severity_model"],
    )


if __name__ == "__main__":
    main()
