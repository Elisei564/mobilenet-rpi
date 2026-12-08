"""Классификация изображений с камеры Raspberry Pi нейросетью MobileNet V1 (TFLite)."""
import os, sys, time, argparse
import cv2
import numpy as np

try:
    from tflite_runtime.interpreter import Interpreter
except ImportError:
    from ai_edge_litert.interpreter import Interpreter

BASE = os.path.dirname(os.path.abspath(__file__))
MODEL = os.path.join(BASE, "models", "mobilenet_v1_1.0_224_quant.tflite")
LABELS = os.path.join(BASE, "models", "labels.txt")

p = argparse.ArgumentParser()
p.add_argument("--image", help="путь к картинке (иначе камера)")
p.add_argument("--camera", type=int, default=0)
p.add_argument("--headless", action="store_true", help="без окна, вывод в консоль")
a = p.parse_args()

labels = [l.strip() for l in open(LABELS, encoding="utf-8")]
interp = Interpreter(model_path=MODEL, num_threads=4)
interp.allocate_tensors()
inp = interp.get_input_details()[0]
out = interp.get_output_details()[0]
H, W = int(inp["shape"][1]), int(inp["shape"][2])


def classify(frame):
    x = cv2.cvtColor(cv2.resize(frame, (W, H)), cv2.COLOR_BGR2RGB)
    interp.set_tensor(inp["index"], np.expand_dims(x, 0).astype(inp["dtype"]))
    interp.invoke()
    probs = interp.get_tensor(out["index"])[0].astype(np.float32)
    if out["dtype"] == np.uint8:
        probs /= 255.0
    top = probs.argsort()[-3:][::-1]
    return [(labels[i] if i < len(labels) else str(i), float(probs[i])) for i in top]


if a.image:
    img = cv2.imread(a.image)
    if img is None:
        sys.exit("Не удалось открыть " + a.image)
    for name, pr in classify(img):
        print(f"{name}: {pr*100:.1f}%")
    sys.exit(0)

cam = cv2.VideoCapture(a.camera)
if not cam.isOpened():
    sys.exit("Камера не открылась")
t0, n = time.time(), 0
while True:
    ok, frame = cam.read()
    if not ok:
        print("Нет кадра с камеры")
        break
    res = classify(frame)
    n += 1
    fps = n / (time.time() - t0)
    if a.headless:
        print(f"{fps:.1f} FPS | " + ", ".join(f"{k} {v*100:.0f}%" for k, v in res))
    else:
        for i, (k, v) in enumerate(res):
            cv2.putText(frame, f"{k} {v*100:.0f}%", (10, 30 + 30 * i),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 255, 0), 2)
        cv2.putText(frame, f"{fps:.1f} FPS", (10, frame.shape[0] - 10),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 255), 2)
        cv2.imshow("MobileNet", frame)
        if cv2.waitKey(1) == 27:
            break
cam.release()
cv2.destroyAllWindows()
