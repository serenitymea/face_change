import cv2
import numpy as np
import torch
from collections import deque

from core.detectors.face_detectors import FaceDetector
from core.detectors.landmark_detector import LandmarkDetector
from core.detectors.face_aligner import FaceAligner
from core.motion.head_pose_estimator import HeadPoseEstimator
from core.motion.expresion_estimator import ExpressionEstimator
from core.compositing.face_blend import ImprovedFaceBlender
from core.compositing.color_corrector import ImprovedColorCorrector
from core.models.encoder import Encoder
from core.models.identity_decoder import Decoder


class ImprovedDeepfakePipeline:
    def __init__(self, device='cpu'):
        self.device = device
        self.face_detector = FaceDetector()
        self.landmark_detector = LandmarkDetector()
        self.face_aligner = FaceAligner()
        self.head_pose_estimator = HeadPoseEstimator()
        self.expression_estimator = ExpressionEstimator()
        self.face_blender = ImprovedFaceBlender()
        self.color_corrector = ImprovedColorCorrector()
        self.encoder = None
        self.decoder = None
        self.target_face_embedding = None
        self.target_face_original = None
        self.use_temporal_smoothing = True
        self.mask_center_buffer = deque(maxlen=10)
        self.mask_scale_buffer = deque(maxlen=8)
        self.prev_landmarks = None
        self.prev_result = None

    def load_models(self, encoder_path=None, decoder_path=None):
        self.encoder = Encoder().to(self.device)
        self.decoder = Decoder().to(self.device)
        if encoder_path:
            self.encoder.load_state_dict(torch.load(encoder_path, map_location=self.device))
        if decoder_path:
            self.decoder.load_state_dict(torch.load(decoder_path, map_location=self.device))
        self.encoder.eval()
        self.decoder.eval()

    def load_target_face(self, target_image_path):
        img = cv2.imread(target_image_path)
        if img is None:
            return
        boxes, _ = self.face_detector.detect(img)
        if not boxes:
            return
        landmarks = self.landmark_detector.detect(img)
        if landmarks is None:
            return
        aligned, _ = self.face_aligner.align(img, landmarks)
        if aligned is None:
            return
        self.target_face_embedding = self.enhance_face_quality(aligned)
        self.target_face_original = img

    def enhance_face_quality(self, face):
        d = cv2.fastNlMeansDenoisingColored(face, None, 10, 10, 7, 21)
        kernel = np.array([[-1, -1, -1], [-1, 9, -1], [-1, -1, -1]], np.float32) / 9
        sharp = cv2.filter2D(d, -1, kernel)
        lab = cv2.cvtColor(sharp, cv2.COLOR_BGR2LAB)
        L, A, B = cv2.split(lab)
        L = cv2.createCLAHE(2.0, (8, 8)).apply(L)
        return cv2.cvtColor(cv2.merge([L, A, B]), cv2.COLOR_LAB2BGR)

    def smooth_landmarks(self, cur, alpha=0.7):
        if self.prev_landmarks is None:
            self.prev_landmarks = cur
            return cur
        sm = alpha * cur + (1 - alpha) * self.prev_landmarks
        self.prev_landmarks = sm
        return sm

    def get_stable_mask_params(self, landmarks):
        left_eye = landmarks[33][:2]
        right_eye = landmarks[263][:2]
        center = np.array([(left_eye[0] + right_eye[0]) / 2,
                           (left_eye[1] + right_eye[1]) / 2])
        scale = np.linalg.norm(right_eye - left_eye)
        self.mask_center_buffer.append(center)
        self.mask_scale_buffer.append(scale)
        center_sm = np.mean(self.mask_center_buffer, axis=0)
        scale_sm = np.mean(self.mask_scale_buffer)
        return center_sm, scale_sm

    def create_face_mask(self, landmarks, size=256):
        mask = np.zeros((size, size), np.float32)
        center, scale = self.get_stable_mask_params(landmarks)

        idx = [
            10,338,297,332,284,251,389,356,454,323,361,288,
            397,365,379,378,400,377,152,148,176,149,150,136,
            172,58,132,93,234,127,162,21,54,103,67,109
        ]

        xs = np.array([landmarks[i][0] for i in idx])
        ys = np.array([landmarks[i][1] for i in idx])

        xs_c = xs - center[0]
        ys_c = ys - center[1]

        current_scale = max(xs.max() - xs.min(), ys.max() - ys.min())
        scale_factor = scale / (current_scale + 1e-6) * 3.5

        pts = []
        for x_c, y_c in zip(xs_c, ys_c):
            nx = int(size / 2 + x_c * scale_factor)
            ny = int(size / 2 + y_c * scale_factor)
            pts.append([np.clip(nx, 0, size - 1),
                        np.clip(ny, 0, size - 1)])

        pts = np.array(pts, np.int32)
        cv2.fillPoly(mask, [pts], 1.0)
        mask = cv2.GaussianBlur(mask, (71, 71), 0)
        mask = cv2.GaussianBlur(mask, (51, 51), 0)
        return np.clip(mask, 0, 1)

    def adaptive_face_generation(self, aligned, target_face, landmarks):
        return target_face.copy()

    def process_frame(self, frame):
        boxes, _ = self.face_detector.detect(frame)
        if not boxes:
            return frame

        landmarks = self.landmark_detector.detect(frame)
        if landmarks is None:
            return frame

        if self.use_temporal_smoothing:
            landmarks = self.smooth_landmarks(landmarks)

        aligned, M = self.face_aligner.align(frame, landmarks)
        if aligned is None:
            return frame

        if self.target_face_embedding is not None:
            gen = self.adaptive_face_generation(aligned, self.target_face_embedding, landmarks)
        else:
            if self.encoder is None or self.decoder is None:
                return frame
            with torch.no_grad():
                t = torch.from_numpy(aligned).permute(2, 0, 1).unsqueeze(0).float() / 255.
                latent = self.encoder(t.to(self.device))
                out = self.decoder(latent)
                gen = out.squeeze(0).permute(1, 2, 0).cpu().numpy()
                gen = ((gen + 1) * 127.5).astype(np.uint8)

        if gen.shape[:2] != (256, 256):
            gen = cv2.resize(gen, (256, 256))

        mask = self.create_face_mask(landmarks, 256)

        gen = self.color_corrector.match_skin_tone(aligned, gen, mask=mask)
        gen = self.color_corrector.local_lab_transfer(aligned, gen, mask=mask, preserve_luminance=True)

        result = self.face_blender.blend(
            frame, gen, None, M,
            landmarks=landmarks,
            use_seamless=True,
            use_multiband=True
        )

        result = self.add_film_grain(result, landmarks)

        if self.use_temporal_smoothing and self.prev_result is not None:
            result = cv2.addWeighted(result, 0.8, self.prev_result, 0.2, 0)

        self.prev_result = result.copy()
        return result

    def add_film_grain(self, frame, landmarks, strength=0.015):
        h, w = frame.shape[:2]
        mask = np.zeros((h, w), np.float32)

        idx = [
            10,338,297,332,284,251,389,356,454,323,361,288,
            397,365,379,378,400,377,152,148,176,149,150,136,
            172,58,132,93,234,127,162,21,54,103,67,109
        ]

        pts = [[int(landmarks[i][0]), int(landmarks[i][1])] for i in idx]
        pts = np.array(pts, np.int32)
        cv2.fillPoly(mask, [pts], 1.0)

        mask = cv2.GaussianBlur(mask, (31, 31), 10)
        noise = np.random.normal(0, strength * 255, frame.shape).astype(np.float32)
        blend = frame.astype(np.float32) + noise * mask[..., None]

        return np.clip(blend, 0, 255).astype(np.uint8)

    def process_video(self, input_path, output_path, target_face_path=None):
        if target_face_path:
            self.load_target_face(target_face_path)

        cap = cv2.VideoCapture(input_path)
        if not cap.isOpened():
            return

        fps = cap.get(cv2.CAP_PROP_FPS)
        w = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
        h = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
        total = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))

        out = cv2.VideoWriter(output_path, cv2.VideoWriter_fourcc(*"mp4v"), fps, (w, h))

        self.mask_center_buffer.clear()
        self.mask_scale_buffer.clear()
        self.prev_landmarks = None
        self.prev_result = None

        count = 0
        while True:
            ret, frame = cap.read()
            if not ret:
                break
            result = self.process_frame(frame)
            out.write(result)
            count += 1

        cap.release()
        out.release()
