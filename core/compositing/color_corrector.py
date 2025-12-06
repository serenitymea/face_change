import cv2
import numpy as np

class ImprovedColorCorrector:
    def __init__(self, gaussian_ksize=41, gaussian_sigma=0, min_std=5.0, eps=1e-6):
        self.gaussian_ksize = gaussian_ksize
        self.gaussian_sigma = gaussian_sigma
        self.min_std = float(min_std)
        self.eps = float(eps)

    def _smooth_mask(self, mask):
        if mask is None:
            return None
        m = mask.astype(np.float32)
        if m.max() > 1.0:
            m = m / 255.0
        m = cv2.GaussianBlur(m, (self.gaussian_ksize, self.gaussian_ksize), self.gaussian_sigma)
        return np.clip(m, 0.0, 1.0)

    def _local_mean_std(self, channel):
        ch = channel.astype(np.float32)
        mean = cv2.GaussianBlur(ch, (self.gaussian_ksize, self.gaussian_ksize), self.gaussian_sigma)
        mean_sq = cv2.GaussianBlur(ch * ch, (self.gaussian_ksize, self.gaussian_ksize), self.gaussian_sigma)
        var = mean_sq - mean * mean
        var = np.maximum(var, 0.0)
        std = np.sqrt(var)
        std = np.maximum(std, self.min_std)
        return mean, std

    def local_lab_transfer(self, source, target, mask=None, preserve_luminance=True):
        if source.shape != target.shape:
            raise ValueError("source and target must have same shape")

        m = self._smooth_mask(mask) if mask is not None else None

        src_lab = cv2.cvtColor(source, cv2.COLOR_BGR2LAB).astype(np.float32)
        tgt_lab = cv2.cvtColor(target, cv2.COLOR_BGR2LAB).astype(np.float32)

        out_lab = tgt_lab.copy()

        # L channel in OpenCV is 0..255 (but perceptually 0..100 mapped), A/B are 0..255 with 128 offset.
        # For a/b we subtract 128 to center statistics around 0.
        channels = []
        for c in range(3):
            ch_s = src_lab[:, :, c].astype(np.float32)
            ch_t = tgt_lab[:, :, c].astype(np.float32)

            if c in (1, 2):
                ch_s = ch_s - 128.0
                ch_t = ch_t - 128.0

            mean_s, std_s = self._local_mean_std(ch_s)
            mean_t, std_t = self._local_mean_std(ch_t)

            # spatial transform per-pixel
            transformed = (ch_t - mean_t) * (std_s / (std_t + self.eps)) + mean_s

            if c in (1, 2):
                transformed = transformed + 128.0

            # blend only inside mask (smoothed)
            if m is not None:
                mask3 = m if transformed.ndim == 2 else m
                out_lab[:, :, c] = tgt_lab[:, :, c] * (1.0 - mask3) + transformed * mask3
            else:
                out_lab[:, :, c] = transformed

        out_lab = np.clip(out_lab, 0, 255).astype(np.uint8)
        out_bgr = cv2.cvtColor(out_lab, cv2.COLOR_LAB2BGR)

        # optional gentle luminance preservation: match global L mean if requested
        if preserve_luminance and mask is not None:
            m1 = (m > 0.1)
            if np.any(m1):
                orig_L_src = cv2.cvtColor(source, cv2.COLOR_BGR2LAB)[:, :, 0].astype(np.float32)
                out_L = cv2.cvtColor(out_bgr, cv2.COLOR_BGR2LAB)[:, :, 0].astype(np.float32)
                src_mean = orig_L_src[m1].mean()
                out_mean = out_L[m1].mean()
                delta = src_mean - out_mean
                # apply small correction to L channel only inside mask
                out_lab2 = cv2.cvtColor(out_bgr, cv2.COLOR_BGR2LAB).astype(np.float32)
                out_lab2[:, :, 0] = np.clip(out_lab2[:, :, 0] + delta * (m), 0, 255)
                out_bgr = cv2.cvtColor(out_lab2.astype(np.uint8), cv2.COLOR_LAB2BGR)

        return out_bgr

    def reinhard_global(self, source, target, mask=None):
        s_lab = cv2.cvtColor(source, cv2.COLOR_BGR2LAB).astype(np.float32)
        t_lab = cv2.cvtColor(target, cv2.COLOR_BGR2LAB).astype(np.float32)
        out = t_lab.copy()

        m = self._smooth_mask(mask) if mask is not None else None

        for c in range(3):
            s_ch = s_lab[:, :, c]
            t_ch = t_lab[:, :, c]
            if c in (1, 2):
                s_ch = s_ch - 128.0
                t_ch = t_ch - 128.0

            if m is not None:
                mask_bool = (m > 0.1)
                if not np.any(mask_bool):
                    continue
                s_mean = s_ch[mask_bool].mean()
                s_std = s_ch[mask_bool].std() + self.eps
                t_mean = t_ch[mask_bool].mean()
                t_std = t_ch[mask_bool].std() + self.eps
            else:
                s_mean = s_ch.mean()
                s_std = s_ch.std() + self.eps
                t_mean = t_ch.mean()
                t_std = t_ch.std() + self.eps

            transformed = (t_ch - t_mean) * (s_std / t_std) + s_mean

            if c in (1, 2):
                transformed = transformed + 128.0

            if m is not None:
                out[:, :, c] = t_lab[:, :, c] * (1.0 - m) + transformed * m
            else:
                out[:, :, c] = transformed

        out = np.clip(out, 0, 255).astype(np.uint8)
        return cv2.cvtColor(out, cv2.COLOR_LAB2BGR)

    def match_skin_tone(self, source, target, mask=None):
        s_ycc = cv2.cvtColor(source, cv2.COLOR_BGR2YCrCb).astype(np.float32)
        t_ycc = cv2.cvtColor(target, cv2.COLOR_BGR2YCrCb).astype(np.float32)
        out = t_ycc.copy()

        m = self._smooth_mask(mask) if mask is not None else None

        for c in (1, 2):
            s_ch = s_ycc[:, :, c]
            t_ch = t_ycc[:, :, c]

            mean_s, std_s = self._local_mean_std(s_ch)
            mean_t, std_t = self._local_mean_std(t_ch)

            transformed = (t_ch - mean_t) * (std_s / (std_t + self.eps)) + mean_s

            if m is not None:
                out[:, :, c] = t_ycc[:, :, c] * (1.0 - m) + transformed * m
            else:
                out[:, :, c] = transformed

        if m is not None:
            mask_bool = (m > 0.1)
            if np.any(mask_bool):
                sY_mean = s_ycc[:, :, 0][mask_bool].mean()
                tY_mean = t_ycc[:, :, 0][mask_bool].mean()
                delta = (sY_mean - tY_mean) * 0.5
                out[:, :, 0] = np.clip(t_ycc[:, :, 0] + delta * m, 0, 255)
        else:
            sY_mean = s_ycc[:, :, 0].mean()
            tY_mean = t_ycc[:, :, 0].mean()
            delta = (sY_mean - tY_mean) * 0.5
            out[:, :, 0] = np.clip(t_ycc[:, :, 0] + delta, 0, 255)

        out = np.clip(out, 0, 255).astype(np.uint8)
        return cv2.cvtColor(out, cv2.COLOR_YCrCb2BGR)

