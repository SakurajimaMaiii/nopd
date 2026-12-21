import random

import numpy as np
from PIL import Image

from kdflow.utils.multimodal_utils import load_rgb_image


class NOPDImageTransform:
    NOISE_STANDARD_DEVIATIONS = (0.08, 0.12, 0.18, 0.26, 0.38)
    DOWNSAMPLE_FACTORS = (2, 4)
    GAMMA_RANGE = (0.5, 2.0)

    def __init__(self, seed=None):
        self.python_rng = random.Random(seed)
        self.numpy_rng = np.random.default_rng(seed)

    def __call__(self, images):
        if not images:
            return []

        image_list = images if isinstance(images, list) else [images]
        transform = self.python_rng.choice(("noise", "gamma", "downsample"))

        if transform == "noise":
            sigma = self.python_rng.choice(self.NOISE_STANDARD_DEVIATIONS)
            return [
                self._add_gaussian_noise(load_rgb_image(image), sigma)
                for image in image_list
            ]

        if transform == "gamma":
            gamma = self.python_rng.uniform(*self.GAMMA_RANGE)
            return [
                self._apply_gamma(load_rgb_image(image), gamma)
                for image in image_list
            ]

        factor = self.python_rng.choice(self.DOWNSAMPLE_FACTORS)
        return [
            self._downsample(load_rgb_image(image), factor)
            for image in image_list
        ]

    def _add_gaussian_noise(self, image, sigma):
        pixels = np.asarray(image, dtype=np.float32) / 255.0
        noise = self.numpy_rng.normal(0.0, sigma, size=pixels.shape).astype(np.float32)
        corrupted = np.clip(pixels + noise, 0.0, 1.0)
        return Image.fromarray(np.rint(corrupted * 255.0).astype(np.uint8))

    @staticmethod
    def _apply_gamma(image, gamma):
        pixels = np.asarray(image, dtype=np.float32) / 255.0
        corrupted = np.power(pixels, gamma)
        return Image.fromarray(np.rint(corrupted * 255.0).astype(np.uint8))

    @staticmethod
    def _downsample(image, factor):
        width, height = image.size
        size = (max(1, width // factor), max(1, height // factor))
        return image.resize(size, Image.Resampling.BILINEAR)
