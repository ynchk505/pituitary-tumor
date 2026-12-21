import numpy as np
from numpy.typing import NDArray
from PIL import Image
import torch
from torch import Tensor
from torch.utils.data import Dataset
import albumentations
from albumentations.pytorch import ToTensorV2
import matplotlib.pyplot as plt


class CustomMRISegmentation(Dataset):
    def __init__(self, pairs, transform=None, colormap=None):
        self.pairs = pairs
        self.transform = transform
        self.colormap = colormap

    def __len__(self):
        return len(self.pairs)

    def __getitem__(self, index: int) -> tuple[Tensor, Tensor]:
        img_path, mask_path = self.pairs[index]

        img = Image.open(img_path).convert("L")
        target = Image.open(mask_path).convert("L")

        img = np.array(img, dtype=np.uint8)
        target = np.array(target, dtype=np.uint8)
        target = (target > 127).astype(np.uint8)  
        img = img[..., None]  # [H, W, 1]

        assert self.transform is not None
        augmented = self.transform(image=img, mask=target)

        return augmented["image"].float(), augmented["mask"].long()

    def convert_label_to_color(self, mask):
        if isinstance(mask, torch.Tensor):
            mask = mask.cpu().numpy()

        if self.colormap is None:
            color_mask = np.stack([mask * 255] * 3, axis=-1).astype(np.uint8)
            return color_mask

        color_mask = np.full((*mask.shape[:2], 3), 0, dtype=np.uint8)
        for label_idx, color in enumerate(self.colormap):
            color_mask[mask == label_idx] = color
        return color_mask

    def visualize(self, index: int, mean=None, std=None):

        image, target = self[index]

        if mean is not None and std is not None:
            image_orig = image * std[:, None, None] + mean[:, None, None]
        else:
            image_orig = image

        fig, ax = plt.subplots(1, 3, figsize=(12, 4))
        ax[0].imshow(image_orig.squeeze().numpy(), cmap="gray")
        ax[0].set_title("Denormalized image")
        ax[1].imshow(image.squeeze().numpy(), cmap="gray")
        ax[1].set_title("Normalized image")
        ax[2].imshow(self.convert_label_to_color(target))
        ax[2].set_title("Mask (color)")
        for a in ax:
            a.axis("off")
        plt.tight_layout()
        plt.show()