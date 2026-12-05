from ultralytics import YOLO
import sys
from pathlib import Path

model = YOLO("yolo26n.pt")
path = Path(sys.argv[1]).expanduser().resolve()

results = model(path)

def print_result(name, conf, xyxy):
        x1, y1, x2, y2 = [round(v, 2) for v in xyxy]
        w = round(x2 - x1, 2)
        h = round(y2 - y1, 2)

        print("Object: " + name)
        print(f"Confidence: {conf:.2f}") 
        print("Bounding box: " + "{tl}, {bl}, {tr}, {br}"
                .format(tl=(x1, y1), bl=(x1, y2), tr=(x2, y1), br=(x2, y2)))
        print("Width: " + str(w))
        print("Height: " + str(h))

for result in results:
        for box in result.boxes:
                name = result.names[int(box.cls[0])]
                conf = box.conf[0].item()
                xyxy = box.xyxy[0].tolist()

                print_result(name, conf, xyxy)

