"""Display per-frame predictions in a local window."""
import argparse

import cv2
import torch
from PIL import Image, ImageTk
import tkinter as tk
from facenet_pytorch import MTCNN

from config import IMAGE_SIZE, WEIGHTS
from inference_api import (_draw_faces, get_transforms, load_model_for_api,
                           predict_faces_in_frame, verdict, video_capture)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--video", required=True)
    parser.add_argument("--weights", default=WEIGHTS)
    args = parser.parse_args()
    device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
    model = load_model_for_api(args.weights, device)
    detector = MTCNN(image_size=IMAGE_SIZE, keep_all=True, device=device)
    transform = get_transforms()
    scores = []
    window = tk.Tk()
    window.title("DeepFake Sentinel (q to stop)")
    screen = tk.Label(window)
    screen.pack()
    limit = (int(window.winfo_screenwidth() * .85), int(window.winfo_screenheight() * .8))
    stopped = tk.BooleanVar(value=False)
    window.protocol("WM_DELETE_WINDOW", lambda: stopped.set(True))
    window.bind("q", lambda _: stopped.set(True))
    with video_capture(args.video) as cap:
        if not cap.isOpened():
            raise SystemExit("Cannot open this video.")
        while True:
            ok, frame = cap.read()
            if not ok:
                break
            faces = predict_faces_in_frame(cv2.cvtColor(frame, cv2.COLOR_BGR2RGB),
                                           detector, model, transform, device)
            scores.extend(f["fake_probability"] for f in faces)
            annotated = _draw_faces(frame, faces)
            image = Image.fromarray(cv2.cvtColor(annotated, cv2.COLOR_BGR2RGB))
            image.thumbnail(limit)
            screen.image = ImageTk.PhotoImage(image)
            screen.configure(image=screen.image)
            window.update()
            if stopped.get():
                break
    window.destroy()
    print(verdict(scores))


if __name__ == "__main__":
    main()
