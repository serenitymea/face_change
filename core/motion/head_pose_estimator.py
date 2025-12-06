import numpy as np

class HeadPoseEstimator:
    def estimate(self, landmarks):
        if landmarks is None or len(landmarks) < 264:
            return 0.0, 0.0, 0.0

        nose = landmarks[1]
        left_eye = landmarks[33]
        right_eye = landmarks[263]

        eye_center_x = (left_eye[0] + right_eye[0]) / 2
        eye_center_y = (left_eye[1] + right_eye[1]) / 2

        yaw = (nose[0] - eye_center_x) / 100.0
        pitch = (nose[1] - eye_center_y) / 100.0

        dy = right_eye[1] - left_eye[1]
        dx = right_eye[0] - left_eye[0]
        roll = np.arctan2(dy, dx)

        return float(yaw), float(pitch), float(roll)
