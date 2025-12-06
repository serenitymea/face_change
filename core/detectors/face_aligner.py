import cv2
import numpy as np

class FaceAligner:
    def __init__(self, output_size=(256, 256)):
        self.output_size = output_size
        s = output_size[0]
        self.target_landmarks = np.array([
            [0.35, 0.40],
            [0.65, 0.40],
            [0.50, 0.65],
            [0.35, 0.80],
            [0.65, 0.80]
        ], dtype=np.float32) * s

    def align(self, frame, landmarks):
        if landmarks is None or len(landmarks) == 0:
            return None, None
        try:
            pts = np.array([
                landmarks[33][:2],
                landmarks[263][:2],
                landmarks[1][:2],
                landmarks[61][:2],
                landmarks[291][:2]
            ], dtype=np.float32)

            M, _ = cv2.estimateAffinePartial2D(
                pts, 
                self.target_landmarks,
                method=cv2.LMEDS
            )
            if M is None:
                return self._simple_align(frame, landmarks)

            aligned = cv2.warpAffine(
                frame, M, self.output_size,
                flags=cv2.INTER_LINEAR,
                borderMode=cv2.BORDER_REPLICATE
            )
            return aligned, M

        except:
            return self._simple_align(frame, landmarks)

    def _simple_align(self, frame, landmarks):
        try:
            left_eye = landmarks[33][:2]
            right_eye = landmarks[263][:2]
            eye_center = (
                (left_eye[0] + right_eye[0]) * 0.5,
                (left_eye[1] + right_eye[1]) * 0.5
            )

            dy = right_eye[1] - left_eye[1]
            dx = right_eye[0] - left_eye[0]
            angle = np.degrees(np.arctan2(dy, dx))

            dist = np.linalg.norm(right_eye - left_eye)
            desired_dist = self.output_size[0] * 0.35
            scale = desired_dist / (dist + 1e-6)

            M = cv2.getRotationMatrix2D(eye_center, angle, scale)

            M[0, 2] += self.output_size[0] * 0.5 - eye_center[0]
            M[1, 2] += self.output_size[1] * 0.40 - eye_center[1]

            aligned = cv2.warpAffine(
                frame, M, self.output_size,
                flags=cv2.INTER_LINEAR,
                borderMode=cv2.BORDER_REPLICATE
            )
            return aligned, M

        except:
            return None, None
