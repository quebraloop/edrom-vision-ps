from ultralytics import YOLO
import cv2 as cv
import numpy as np
import time
import torch

model = YOLO("yolo26n-seg")

def init_camera(id):
    return cv.VideoCapture(id)

def destroy_camera(cam):
    cam.release()
    cv.destroyAllWindows()

def isolate(mask_data):
    return torch.any(mask_data, dim=0).cpu().numpy()

def loop(cam):
    start = time.perf_counter()

    while True:
        ret, frame = cam.read()

        if not ret:
            print("Something went wrong reading the camera")
            return

        # Make sure that each mask has the same dimensions from the original image
        results = model.predict(frame, retina_masks=True)

        result = results[0]
        masks = result.masks

        combined = None

        if masks is None:
            combined = np.zeros(result.orig_shape, dtype=np.uint8)
        else:
            combined = isolate(masks.data)

#       # Blank
#       or_acc = np.zeros(result.orig_shape, dtype=np.uint8)
#
#       if masks is not None:
#           for m in masks.data:
#               # b_mask is np.uint8
#               b_mask = m.cpu().numpy()
#
#               or_acc |= b_mask

        final_frame = result.orig_img * combined[..., np.newaxis]

        end = time.perf_counter()

        fps = 1 / (end - start)

        start = end

        cv.putText(
            final_frame,
            f"{fps:.2f}",
            (40, 40),
            cv.FONT_HERSHEY_SIMPLEX,
            1,
            (0, 255, 255),
            2
            )

        cv.imshow('Camera', final_frame)

        if cv.waitKey(1) == ord('q'):
            return

def main():
    cam = init_camera(0)
    loop(cam)
    destroy_camera(cam)

main()
