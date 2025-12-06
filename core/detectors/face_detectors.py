import cv2
import mediapipe as mp
import numpy as np

class FaceDetector:
    def __init__(self, min_confidence=0.5, model_selection=1):
        self.detector = mp.solutions.face_detection.FaceDetection(
            model_selection=model_selection,
            min_detection_confidence=min_confidence
        )
    
    def detect(self, frame):
        rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        results = self.detector.process(rgb)

        boxes = []
        scores = []

        if results.detections:
            h, w = frame.shape[:2]
            for det in results.detections:
                bb = det.location_data.relative_bounding_box
                x1 = int(bb.xmin * w)
                y1 = int(bb.ymin * h)
                x2 = int((bb.xmin + bb.width) * w)
                y2 = int((bb.ymin + bb.height) * h)

                boxes.append([x1, y1, x2, y2])
                scores.append(det.score[0])

        return boxes, scores
