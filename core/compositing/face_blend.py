import cv2
import numpy as np

class ImprovedFaceBlender:
    def __init__(self):
        self.face_oval_indices = [
            10, 338, 297, 332, 284, 251, 389, 356, 454, 323, 361, 288,
            397, 365, 379, 378, 400, 377, 152, 148, 176, 149, 150, 136,
            172, 58, 132, 93, 234, 127, 162, 21, 54, 103, 67, 109
        ]

    def create_adaptive_mask(self, landmarks, frame_shape, feather_amount=80):
        h, w = frame_shape[:2]
        if landmarks is None or len(landmarks) == 0:
            return np.zeros((h, w), dtype=np.float32)

        pts = []
        for idx in self.face_oval_indices:
            if idx < len(landmarks):
                x = int(np.clip(landmarks[idx][0], 0, w - 1))
                y = int(np.clip(landmarks[idx][1], 0, h - 1))
                pts.append([x, y])
        if len(pts) < 3:
            return np.zeros((h, w), dtype=np.float32)

        pts = np.array(pts, dtype=np.int32)
        base = np.zeros((h, w), dtype=np.uint8)
        cv2.fillPoly(base, [pts], 255)

        kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (31, 31))
        dil = cv2.dilate(base, kernel, iterations=2)
        dist = cv2.distanceTransform(dil, cv2.DIST_L2, 5)
        dist = dist / (feather_amount + 1e-6)
        mask = 1.0 / (1.0 + np.exp(-dist + 1.0))
        mask = cv2.GaussianBlur(mask, (99, 99), 40)
        return np.clip(mask, 0.0, 1.0).astype(np.float32)

    def match_histogram(self, source, template, mask=None):
        matched = np.empty_like(source, dtype=np.uint8)
        for ch in range(3):
            s = source[:, :, ch]
            t = template[:, :, ch]
            if mask is not None:
                mask_bool = mask > 0.1
                s_vals = s[mask_bool].ravel()
                t_vals = t[mask_bool].ravel()
                if s_vals.size == 0 or t_vals.size == 0:
                    matched[:, :, ch] = s
                    continue
            else:
                s_vals = s.ravel()
                t_vals = t.ravel()

            src_hist, _ = np.histogram(s_vals, bins=256, range=(0, 256))
            tmpl_hist, _ = np.histogram(t_vals, bins=256, range=(0, 256))
            src_cdf = src_hist.cumsum().astype(np.float64)
            tmpl_cdf = tmpl_hist.cumsum().astype(np.float64)
            if src_cdf[-1] == 0 or tmpl_cdf[-1] == 0:
                matched[:, :, ch] = s
                continue
            src_cdf /= src_cdf[-1]
            tmpl_cdf /= tmpl_cdf[-1]
            lookup = np.interp(src_cdf, tmpl_cdf, np.arange(256)).astype(np.uint8)
            matched[:, :, ch] = cv2.LUT(s.astype(np.uint8), lookup)
        return matched

    def seamless_clone(self, source, target, mask, center=None):
        mask_u8 = (np.clip(mask, 0.0, 1.0) * 255).astype(np.uint8)
        if np.count_nonzero(mask_u8 > 10) < 100:
            return None
        moments = cv2.moments(mask_u8)
        h_img, w_img = target.shape[:2]
        if center is None:
            if moments.get('m00', 0) != 0:
                cx = int(moments['m10'] / moments['m00'])
                cy = int(moments['m01'] / moments['m00'])
                center = (np.clip(cx, 0, w_img - 1), np.clip(cy, 0, h_img - 1))
            else:
                center = (w_img // 2, h_img // 2)
        try:
            return cv2.seamlessClone(source, target, mask_u8, center, cv2.NORMAL_CLONE)
        except Exception:
            return None

    def _build_gaussian_pyramid(self, img, levels):
        pyr = [img.astype(np.float32)]
        for _ in range(levels - 1):
            pyr.append(cv2.pyrDown(pyr[-1]))
        return pyr

    def _build_laplacian_pyramid(self, img, levels):
        g = self._build_gaussian_pyramid(img, levels)
        lp = []
        for i in range(levels - 1):
            up = cv2.pyrUp(g[i + 1], dstsize=(g[i].shape[1], g[i].shape[0]))
            lp.append((g[i] - up).astype(np.float32))
        lp.append(g[-1].astype(np.float32))
        return lp

    def _reconstruct_from_laplacian_pyramid(self, pyr):
        img = pyr[-1].astype(np.float32)
        for i in range(len(pyr) - 2, -1, -1):
            up = cv2.pyrUp(img, dstsize=(pyr[i].shape[1], pyr[i].shape[0]))
            img = up + pyr[i].astype(np.float32)
        return np.clip(img, 0, 255).astype(np.uint8)

    def multi_band_blending(self, source, target, mask, num_bands=5):
        if source.shape != target.shape:
            return None
        src_pyr = self._build_laplacian_pyramid(source, num_bands)
        tgt_pyr = self._build_laplacian_pyramid(target, num_bands)
        mask_gauss = self._build_gaussian_pyramid(mask.astype(np.float32), num_bands)
        blended = []
        for s_l, t_l, m_l in zip(src_pyr, tgt_pyr, mask_gauss):
            if m_l.ndim == 2:
                m_3 = np.stack([m_l] * 3, axis=2)
            else:
                m_3 = m_l
            if m_3.shape[:2] != s_l.shape[:2]:
                m_3 = cv2.resize(m_3, (s_l.shape[1], s_l.shape[0]))
            blended.append(s_l * m_3 + t_l * (1.0 - m_3))
        return self._reconstruct_from_laplacian_pyramid(blended)

    def adaptive_detail_enhancement(self, image, mask, strength=0.25):
        img = image.astype(np.float32)
        blurred = cv2.GaussianBlur(img, (0, 0), 3)
        sharpened = cv2.addWeighted(img, 1.0 + strength, blurred, -strength, 0)
        if mask.ndim == 2:
            m3 = np.stack([mask] * 3, axis=2)
        else:
            m3 = mask
        res = sharpened * m3 + img * (1.0 - m3)
        return np.clip(res, 0, 255).astype(np.uint8)

    def blend(self, original_frame, generated_face, mask, inverse_M, landmarks=None,
              use_seamless=True, use_multiband=True):
        h, w = original_frame.shape[:2]
        if landmarks is not None:
            mask = self.create_adaptive_mask(landmarks, (h, w))
        inverse_transform = cv2.invertAffineTransform(inverse_M)
        warped_face = cv2.warpAffine(generated_face, inverse_transform, (w, h),
                                     flags=cv2.INTER_CUBIC, borderMode=cv2.BORDER_REPLICATE)
        if mask.shape[:2] == (256, 256):
            if mask.dtype == np.uint8:
                m = mask.astype(np.float32) / 255.0
            else:
                m = mask.astype(np.float32)
            if m.ndim == 3:
                m = m[:, :, 0]
            warped_mask = cv2.warpAffine(m, inverse_transform, (w, h), flags=cv2.INTER_LINEAR)
            warped_mask = cv2.GaussianBlur(warped_mask, (51, 51), 20)
        else:
            warped_mask = mask.astype(np.float32) if mask.dtype != np.float32 else mask
            if warped_mask.ndim == 3:
                warped_mask = warped_mask[:, :, 0]
        warped_mask = np.clip(warped_mask, 0.0, 1.0)

        warped_face = self.match_histogram(warped_face, original_frame, warped_mask)

        result = None
        if use_seamless and np.count_nonzero(warped_mask > 0.1) > 1000:
            center = (w // 2, h // 2)
            result = self.seamless_clone(warped_face, original_frame, warped_mask, center)

        if result is None and use_multiband:
            result = self.multi_band_blending(warped_face.astype(np.float32), original_frame.astype(np.float32),
                                             warped_mask.astype(np.float32), num_bands=4)

        if result is None:
            wm3 = np.stack([warped_mask] * 3, axis=2)
            res = warped_face.astype(np.float32) * wm3 + original_frame.astype(np.float32) * (1.0 - wm3)
            result = np.clip(res, 0, 255).astype(np.uint8)

        result = self.adaptive_detail_enhancement(result, warped_mask, strength=0.2)

        mask_u8 = (warped_mask * 255).astype(np.uint8)
        if np.count_nonzero(mask_u8 > 10) > 0:
            kernel = np.ones((3, 3), np.uint8)
            transition_zone = cv2.dilate(mask_u8, kernel, iterations=3) - cv2.erode(mask_u8, kernel, iterations=3)
            if np.count_nonzero(transition_zone) > 0:
                try:
                    smoothed = cv2.bilateralFilter(result, 7, 75, 75)
                    tmask = (transition_zone / 255.0).astype(np.float32)
                    t3 = np.stack([tmask] * 3, axis=2)
                    blended = smoothed.astype(np.float32) * t3 + result.astype(np.float32) * (1.0 - t3)
                    result = np.clip(blended, 0, 255).astype(np.uint8)
                except Exception:
                    pass

        return result
