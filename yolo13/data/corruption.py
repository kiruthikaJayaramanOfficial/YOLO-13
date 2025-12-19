import cv2
import numpy as np
import torch

class NoiseInjector:
    """Injects physics-based noise to test LNN robustness."""
    
    @staticmethod
    def add_gaussian_noise(img, severity=1):
        """Adds sensor noise."""
        noise = np.random.normal(0, 0.1 * severity, img.shape)
        noisy = np.clip(img + noise, 0, 1)
        return float32(noisy)

    @staticmethod
    def add_motion_blur(img, severity=1):
        """Simulates camera shake/drone movement."""
        ksize = 2 * severity + 1
        kernel = np.zeros((ksize, ksize))
        kernel[int((ksize-1)/2), :] = np.ones(ksize)
        kernel /= ksize
        return cv2.filter2D(img, -1, kernel)

    @staticmethod
    def add_fog(img, severity=1):
        """Simulates atmospheric scattering."""
        # Simple linear blend with white
        alpha = 0.1 * severity
        white = np.ones_like(img)
        return cv2.addWeighted(img, 1-alpha, white, alpha, 0)

    @staticmethod
    def add_low_light(img, severity=1):
        """Simulates night flying."""
        factor = 1.0 - (0.15 * severity)
        return np.clip(img * factor, 0, 1)

def apply_noise(img_tensor, noise_type='clean'):
    """
    Input: Torch Tensor [C, H, W]
    Output: Torch Tensor [C, H, W] with noise
    """
    if noise_type == 'clean': return img_tensor
    
    # Convert to numpy [H, W, C]
    img_np = img_tensor.permute(1, 2, 0).cpu().numpy()
    
    if noise_type == 'gaussian': img_np = NoiseInjector.add_gaussian_noise(img_np, 3)
    elif noise_type == 'blur': img_np = NoiseInjector.add_motion_blur(img_np, 3)
    elif noise_type == 'fog': img_np = NoiseInjector.add_fog(img_np, 3)
    elif noise_type == 'dark': img_np = NoiseInjector.add_low_light(img_np, 3)
    
    # Back to tensor
    return torch.from_numpy(img_np).permute(2, 0, 1).float()
