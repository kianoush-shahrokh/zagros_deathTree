import os
import math
import shutil
import cv2
import numpy as np
import onnxruntime as ort
import piexif
import simplekml
from PIL import Image
from fastapi import FastAPI, UploadFile, File
from fastapi.responses import FileResponse
from fastapi.staticfiles import StaticFiles
from fastapi.middleware.cors import CORSMiddleware

app = FastAPI()

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_methods=["*"],
    allow_headers=["*"],
)

os.makedirs("static/results", exist_ok=True)
os.makedirs("uploads", exist_ok=True)
app.mount("/static", StaticFiles(directory="static"), name="static")

# بارگذاری مدل سبک ONNX
session = ort.InferenceSession("model.onnx", providers=["CPUExecutionProvider"])
input_name = session.get_inputs()[0].name

# تنظیمات ضدخطای خاک و سنگ
CONF_THRESH = 0.45       # حذف تشخیص‌های ضعیف روی خاک و سنگ
HIGH_CONF_THRESH = 0.62  # مرز کادر قرمز (قطعی) و نارنجی (کانون/مشکوک)
IOU_THRESH = 0.40        # حذف هم‌پوشانی تکراری
MIN_BOX_PX = 28          # حداقل اندازه واقعی کادر به پیکسل

SENSOR_WIDTH = 13.2
FOCAL_LENGTH = 8.8
ALTITUDE = 100.0


def get_gps(image_path):
    try:
        img = Image.open(image_path)
        if "exif" not in img.info:
            return None
        exif_dict = piexif.load(img.info["exif"])
        gps = exif_dict.get("GPS", {})

        def to_deg(val):
            return (val[0][0] / val[0][1]) + (val[1][0] / val[1][1]) / 60.0 + (val[2][0] / val[2][1]) / 3600.0

        if piexif.GPSIFD.GPSLatitude in gps and piexif.GPSIFD.GPSLongitude in gps:
            lat = to_deg(gps[piexif.GPSIFD.GPSLatitude])
            if gps.get(piexif.GPSIFD.GPSLatitudeRef) == b'S':
                lat = -lat
            lon = to_deg(gps[piexif.GPSIFD.GPSLongitude])
            if gps.get(piexif.GPSIFD.GPSLongitudeRef) == b'W':
                lon = -lon
            return lat, lon
    except Exception:
        return None
    return None


def pixel_to_gps(c_lat, c_lon, w, h, px, py, alt):
    gsd = (SENSOR_WIDTH * alt) / (FOCAL_LENGTH * w)
    dx = (px - w / 2.0) * gsd
    dy = (h / 2.0 - py) * gsd
    return c_lat + (dy / 111320.0), c_lon + (dx / (111320.0 * math.cos(math.radians(c_lat))))


def make_circle(lat, lon, radius_m=5.0):
    coords = []
    for i in range(25):
        ang = math.radians(i * 15)
        p_lat = lat + (radius_m * math.sin(ang) / 111320.0)
        p_lon = lon + (radius_m * math.cos(ang) / (111320.0 * math.cos(math.radians(lat))))
        coords.append((p_lon, p_lat))
    return coords


def letterbox(image, target_size=640):
    """تغییر سایز استاندارد YOLOv8 بدون کش‌آمدن و خراب شدن شکل درخت‌ها"""
    h, w = image.shape[:2]
    scale = min(target_size / w, target_size / h)
    nw, nh = int(round(w * scale)), int(round(h * scale))
    resized = cv2.resize(image, (nw, nh), interpolation=cv2.INTER_LINEAR)

    canvas = np.full((target_size, target_size, 3), 114, dtype=np.uint8)
    pad_x = (target_size - nw) // 2
    pad_y = (target_size - nh) // 2
    canvas[pad_y:pad_y + nh, pad_x:pad_x + nw] = resized
    return canvas, scale, pad_x, pad_y


def run_inference_on_crop(crop, offset_x, offset_y, orig_w, orig_h, conf_thresh):
    """اجرای مدل روی یک تکه تصویر و فیلتر اولیه‌ی کادرهای خیلی کوچک"""
    canvas, scale, pad_x, pad_y = letterbox(crop, 640)
    blob = cv2.cvtColor(canvas, cv2.COLOR_BGR2RGB).astype(np.float32) / 255.0
    blob = np.transpose(blob, (2, 0, 1))[np.newaxis, ...]

    outputs = session.run(None, {input_name: blob})[0][0]
    preds = outputs.T

    scores = np.max(preds[:, 4:], axis=1)
    mask = scores >= conf_thresh
    preds = preds[mask]
    scores = scores[mask]

    boxes_out, scores_out = [], []
    if len(preds) == 0:
        return boxes_out, scores_out

    cx, cy, w, h = preds[:, 0], preds[:, 1], preds[:, 2], preds[:, 3]
    x1 = (cx - w / 2.0 - pad_x) / scale + offset_x
    y1 = (cy - h / 2.0 - pad_y) / scale + offset_y
    x2 = (cx + w / 2.0 - pad_x) / scale + offset_x
    y2 = (cy + h / 2.0 - pad_y) / scale + offset_y

    img_area = float(orig_w * orig_h)

    for i in range(len(scores)):
        ix1 = int(max(0, min(orig_w - 1, x1[i])))
        iy1 = int(max(0, min(orig_h - 1, y1[i])))
        ix2 = int(max(0, min(orig_w, x2[i])))
        iy2 = int(max(0, min(orig_h, y2[i])))
        bw, bh = ix2 - ix1, iy2 - iy1
        score_val = float(scores[i])

        if bw < MIN_BOX_PX or bh < MIN_BOX_PX:
            continue

        # حذف کادرهای بسیار بزرگ و کم‌اطمینان که روی خاک و دامنه خالی می‌افتند
        if (bw * bh) / img_area > 0.18 and score_val < 0.65:
            continue

        boxes_out.append([ix1, iy1, bw, bh])
        scores_out.append(score_val)

    return boxes_out, scores_out


def filter_nested_boxes(boxes, scores, indices, ios_thresh=0.55):
    """حذف کادرهای تودرتو و تکراری"""
    flat_idx = np.array(indices).flatten()
    order = flat_idx[np.argsort([scores[i] for i in flat_idx])[::-1]]
    keep = []

    for idx in order:
        x1, y1, w1, h1 = boxes[idx]
        area1 = w1 * h1
        duplicate = False

        for k in keep:
            x2, y2, w2, h2 = boxes[k]
            area2 = w2 * h2
            ix1, iy1 = max(x1, x2), max(y1, y2)
            ix2, iy2 = min(x1 + w1, x2 + w2), min(y1 + h1, y2 + h2)
            inter = max(0, ix2 - ix1) * max(0, iy2 - iy1)
            min_area = min(area1, area2)

            if min_area > 0 and (inter / min_area) > ios_thresh:
                duplicate = True
                break

        if not duplicate:
            keep.append(idx)
    return keep


def detect_onnx(image_path, conf_thresh=CONF_THRESH):
    img = cv2.imread(image_path)
    if img is None:
        return [], 0, 0

    orig_h, orig_w = img.shape[:2]
    all_boxes, all_scores = [], []

    # 1. اسکن کل تصویر
    b, s = run_inference_on_crop(img, 0, 0, orig_w, orig_h, conf_thresh)
    all_boxes.extend(b)
    all_scores.extend(s)

    # 2. اسکن تکه‌ای 2x2 با همپوشانی
    if orig_w >= 800 or orig_h >= 800:
        tile_w = int(orig_w * 0.62)
        tile_h = int(orig_h * 0.62)
        x_starts = [0, max(0, orig_w - tile_w)]
        y_starts = [0, max(0, orig_h - tile_h)]

        for ys in y_starts:
            for xs in x_starts:
                crop = img[ys:ys + tile_h, xs:xs + tile_w]
                tb, ts = run_inference_on_crop(crop, xs, ys, orig_w, orig_h, conf_thresh)
                all_boxes.extend(tb)
                all_scores.extend(ts)

    # 3. حذف کادرهای تکراری و تودرتو
    detections = []
    if all_boxes:
        indices = cv2.dnn.NMSBoxes(all_boxes, all_scores, conf_thresh, IOU_THRESH)
        if len(indices) > 0:
            thickness = max(2, int(round(orig_w / 600)))
            font_scale = max(0.55, orig_w / 2200.0)
            font_thick = max(1, thickness - 1)

            for i in filter_nested_boxes(all_boxes, all_scores, indices):
                x, y, w, h = all_boxes[i]
                score = all_scores[i]
                color = (0, 165, 255) if score < HIGH_CONF_THRESH else (0, 0, 255)

                cv2.rectangle(img, (x, y), (x + w, y + h), color, thickness)

                label = f"{int(score * 100)}%"
                (tw, th), _ = cv2.getTextSize(label, cv2.FONT_HERSHEY_SIMPLEX, font_scale, font_thick)
                label_y = max(y - 6, th + 6)
                cv2.rectangle(img, (x, label_y - th - 6), (x + tw + 8, label_y + 2), color, -1)
                cv2.putText(img, label, (x + 4, label_y - 2), cv2.FONT_HERSHEY_SIMPLEX, font_scale, (255, 255, 255), font_thick)

                detections.append((x + w / 2.0, y + h / 2.0, score))

    out_path = os.path.join("static/results", os.path.basename(image_path))
    cv2.imwrite(out_path, img)
    return detections, orig_w, orig_h


@app.get("/")
def read_index():
    return FileResponse("index.html")


@app.post("/analyze")
async def analyze_images(files: list[UploadFile] = File(...)):
    kml = simplekml.Kml()
    sick_count = 0
    cluster_count = 0
    processed_images = []

    for file in files:
        upload_path = os.path.join("uploads", file.filename)
        with open(upload_path, "wb") as buffer:
            shutil.copyfileobj(file.file, buffer)

        gps = get_gps(upload_path)
        c_lat, c_lon = gps if gps else (35.3113, 46.9960)

        detections, w, h = detect_onnx(upload_path, conf_thresh=CONF_THRESH)
        processed_images.append(f"/static/results/{file.filename}")

        for cx, cy, conf in detections:
            t_lat, t_lon = pixel_to_gps(c_lat, c_lon, w, h, cx, cy, ALTITUDE)
            if conf < HIGH_CONF_THRESH:
                cluster_count += 1
                pol = kml.newpolygon(name=f"محدوده ۵ متری #{cluster_count}")
                pol.outerboundaryis = make_circle(t_lat, t_lon, 5.0)
                pol.style.polystyle.color = simplekml.Color.changealphaint(100, simplekml.Color.orange)
            else:
                sick_count += 1
                pnt = kml.newpoint(name=f"درخت بیمار #{sick_count}", coords=[(t_lon, t_lat)])
                pnt.style.iconstyle.color = simplekml.Color.red

    kml.save("static/map.kml")
    return {
        "sick_trees": sick_count,
        "dense_clusters": cluster_count,
        "images": processed_images,
        "kml_url": "/static/map.kml"
    }