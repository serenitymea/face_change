import numpy as np

class ExpressionEstimator:
    def estimate(self, landmarks):
        if landmarks is None or len(landmarks) < 301:
            return np.zeros(64, dtype=float)

        mouth_top = landmarks[13][1]
        mouth_bottom = landmarks[14][1]
        mouth_open = mouth_bottom - mouth_top

        left_brow = landmarks[70][1]
        right_brow = landmarks[300][1]
        brow_height = (left_brow + right_brow) / 2

        expression = [mouth_open, brow_height]
        expression.extend([0.0] * 62)

        return np.array(expression, dtype=float)
