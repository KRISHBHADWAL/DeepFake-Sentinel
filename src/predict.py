import cv2
import torch
import numpy as np
from PIL import Image
from facenet_pytorch import MTCNN
import albumentations as A
from albumentations.pytorch import ToTensorV2
from model import DeepfakeClassifier
import argparse
import warnings

warnings.filterwarnings('ignore')

def load_model(weights_path, device):
    print(f"Loading Deepfake model from: {weights_path}")
    model = DeepfakeClassifier(model_name='efficientnet_b4', pretrained=False, num_classes=1)
    model.load_state_dict(torch.load(weights_path, map_location=device))
    model.to(device)
    model.eval()
    return model

def predict_video_live(video_path, model, device):
    print(f"Opening video window for: {video_path}")
    print("Press 'q' inside the video window to stop early.")
    
    # We set keep_all=True here just in case, but usually we just want 1 face.
    mtcnn = MTCNN(image_size=224, margin=20, keep_all=False, post_process=False, device=device)
    
    transform = A.Compose([
        A.Resize(224, 224),
        A.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]),
        ToTensorV2(),
    ])
    
    v_cap = cv2.VideoCapture(video_path)
    if not v_cap.isOpened():
        print(f"Error opening video: {video_path}")
        return
        
    predictions = []
    
    # Optional: Get video dimensions to resize window if it's too huge
    width = int(v_cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    height = int(v_cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    
    while v_cap.isOpened():
        success, raw_frame = v_cap.read()
        if not success:
            break
            
        frame_rgb = cv2.cvtColor(raw_frame, cv2.COLOR_BGR2RGB)
        pil_frame = Image.fromarray(frame_rgb)
        
        # Detect face & generate bounding box natively
        boxes, probs = mtcnn.detect(pil_frame)
        
        if boxes is not None and len(boxes) > 0:
            # Take the most confident detected face
            box = boxes[0]
            x1, y1, x2, y2 = [int(b) for b in box]
            
            # Ensure coordinates are within frame bounds safely
            x1, y1 = max(0, x1), max(0, y1)
            x2, y2 = min(frame_rgb.shape[1], x2), min(frame_rgb.shape[0], y2)
            
            if x2 - x1 > 10 and y2 - y1 > 10:  # Ensure valid cropped face size
                # Crop the face directly from the NumPy array for stability and speed
                face_np = frame_rgb[y1:y2, x1:x2]
                
                augmented = transform(image=face_np)
                face_tensor = augmented['image'].unsqueeze(0).to(device)
                
                with torch.no_grad():
                    logits = model(face_tensor)
                    prob = torch.sigmoid(logits).item()
                    predictions.append(prob)
                    
                # Draw results on the frame
                confidence = prob * 100 if prob > 0.5 else (1 - prob) * 100
                label = "FAKE" if prob > 0.5 else "REAL"
                color = (0, 0, 255) if label == "FAKE" else (0, 255, 0) # Red for FAKE, Green for REAL
                
                cv2.rectangle(raw_frame, (x1, y1), (x2, y2), color, 3)
                
                # Put text drop shadow for better visibility
                text = f"{label} ({confidence:.1f}%)"
                cv2.putText(raw_frame, text, (x1, y1 - 10), cv2.FONT_HERSHEY_SIMPLEX, 0.9, (0, 0, 0), 4) # shadow
                cv2.putText(raw_frame, text, (x1, y1 - 10), cv2.FONT_HERSHEY_SIMPLEX, 0.9, color, 2)
            
        # Resize frame slightly if 1080p so it fits on screen nicely
        display_frame = cv2.resize(raw_frame, (int(width * 0.75), int(height * 0.75))) if height >= 1080 else raw_frame
        
        cv2.imshow("Deepfake Live Scanner", display_frame)
        
        # Press 'q' to quit
        if cv2.waitKey(1) & 0xFF == ord('q'):
            break
            
    v_cap.release()
    cv2.destroyAllWindows()
    
    if len(predictions) > 0:
        avg_pred = np.mean(predictions)
        final_label = "FAKE" if avg_pred > 0.5 else "REAL"
        final_conf = avg_pred * 100 if avg_pred > 0.5 else (1 - avg_pred) * 100
        print("\n" + "="*50)
        print(f"-> FINAL VIDEO VERDICT: {final_label} ({final_conf:.2f}% frames average confidence)")
        print("="*50 + "\n")
    else:
        print("\nNo faces detected in the video.\n")

if __name__ == '__main__':
    parser = argparse.ArgumentParser(description="Deepfake Video Live Inference Output")
    parser.add_argument('--video', type=str, required=True, help="Path to the .mp4 video")
    parser.add_argument('--weights', type=str, default='../models/best_deepfake_model.pth', help="Path to best PyTorch model weights")
    
    args = parser.parse_args()
    
    device = torch.device('cuda:0' if torch.cuda.is_available() else 'cpu')
    model = load_model(args.weights, device)
    
    predict_video_live(args.video, model, device)
