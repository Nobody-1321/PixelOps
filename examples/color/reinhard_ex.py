from pathlib import Path

from pixelops.color.reinhard import (
    reinhard_color_transfer,
    reinhard_color_transfer_controlled,
    reinhard_shading_correction,
)

from pixelops.io import imread
from pixelops.visualization import show_image
import cv2 as cv
import matplotlib.pyplot as plt


#src_path = "./data/img/janet_irisNO.jpeg"
#tgt_path = "./data/img/picnicNO.jpg"

#src_path = "./data/img/monalisarNO.png"



src_path = "./data/img/Ailandscaper.webp"
tgt_path = "./data/img/ai-image-space.jpg"

src_bgr = imread(src_path)
tgt_bgr = imread(tgt_path)

transferred = reinhard_color_transfer(
    src_bgr,
    tgt_bgr
)

controlled = reinhard_color_transfer_controlled(
    src_bgr,
    tgt_bgr,
    alpha_L=0.5,
    alpha_ab=1.0,
    clip_ratio=2.0,
)

# Shading correction compares images pixel by pixel, so the target must
# have the same spatial dimensions as the source image.
tgt_for_shading = cv.resize(
    tgt_bgr,
    (src_bgr.shape[1], src_bgr.shape[0]),
    interpolation=cv.INTER_AREA,
)

result = reinhard_shading_correction(
    src_bgr,
    transferred,
    tgt_for_shading,
    shading_shift=0.1,
    max_scale=1.0,
)

fig, ax = plt.subplots(2, 3, figsize=(16, 10))
show_image(ax[0, 0], src_bgr, title="Source Image")
show_image(ax[0, 1], tgt_bgr, title="Target Image")
show_image(ax[1, 0], transferred, title="Reinhard Color Transfer")

show_image(
    ax[0, 2],
    controlled,
    title="Controlled Reinhard Color Transfer",
)

show_image(ax[1, 1], result, title="Shading Correction (shift=0.1)")
ax[1, 2].axis("off")
fig.tight_layout()
plt.show()