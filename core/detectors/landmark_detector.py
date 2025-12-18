import cv2
import mediapipe as mp
import numpy as np

class LandmarkDetector:
    def __init__(self, max_faces=1, min_conf=0.5):
        self.face_mesh = mp.solutions.face_mesh.FaceMesh(
            static_image_mode=False,
            max_num_faces=max_faces,
            refine_landmarks=True,
            min_detection_confidence=min_conf
        )
    
    def detect(self, frame):
        rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        res = self.face_mesh.process(rgb)
        if not res.multi_face_landmarks:
            return None

        h, w = frame.shape[:2]
        lm = res.multi_face_landmarks[0].landmark

        pts = np.array([
            [p.x * w, p.y * h, p.z * w] for p in lm
        ], dtype=np.float32)


        return pts
