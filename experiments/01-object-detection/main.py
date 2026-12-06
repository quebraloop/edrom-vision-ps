from ultralytics import YOLO
import sys
from pathlib import Path
import cv2

model = YOLO("yolo26n.pt")
path = Path(sys.argv[1]).expanduser().resolve()

results = None

if len(sys.argv) > 2:
        confidence = float(sys.argv[2])
        results = model.predict(path, conf=confidence)
else:
        results = model.predict(path)

def print_result(name, conf, xyxy):
        xmin, ymin, xmax, ymax = [round(v, 2) for v in xyxy]
        w = round(xmax - xmin, 2)
        h = round(ymax - ymin, 2)

        print("Object: " + name)
        print(f"Confidence: {conf:.2f}") 
        print("Bounding box: " + "{tl}, {bl}, {tr}, {br}"
                .format(tl=(xmin, ymin), bl=(xmin, ymax), tr=(xmax, ymin), br=(xmax, ymax)))
        print("Width: " + str(w))
        print("Height: " + str(h))

ident = 0

def save_image(file_name, extension, image):
        file = file_name + extension

        cv2.imwrite(file, image)

for result in results:
        count = 0
        orig_img = result.orig_img

        for box in result.boxes:
                name = result.names[int(box.cls[0])]
                conf = box.conf[0].item()
                xyxy = box.xyxy[0].tolist()

                xmin, ymin, xmax, ymax = [round(v) for v in xyxy]

                print_result(name, conf, xyxy)

                file_name = name + f"-{ident}-{count}"
                extension = ".jpeg"

                save_image(file_name, extension, orig_img[ymin:ymax, xmin:xmax])

                count += 1

        ident += 1

