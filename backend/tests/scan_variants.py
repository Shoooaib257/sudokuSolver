"""Altered copies of the labelled sample, standing in for real-world photos."""
import cv2
import numpy as np

WHITE = (255, 255, 255)


def pad(img, size, value=WHITE):
    return cv2.copyMakeBorder(img, size, size, size, size, cv2.BORDER_CONSTANT, value=value)


def resize(img, side):
    return cv2.resize(img, (side, side), interpolation=cv2.INTER_CUBIC)


def rotate(img, degrees):
    img = pad(img, 160)  # enough room that no corner of the grid is clipped
    height, width = img.shape[:2]
    matrix = cv2.getRotationMatrix2D((width / 2, height / 2), degrees, 1)
    return cv2.warpAffine(img, matrix, (width, height), borderValue=WHITE)


def perspective(img):
    img = pad(img, 80)
    height, width = img.shape[:2]
    source = np.float32([[80, 80], [width - 80, 80], [width - 80, height - 80], [80, height - 80]])
    target = source + np.float32([[40, 20], [-30, 0], [10, -10], [-15, 10]])
    matrix = cv2.getPerspectiveTransform(source, target)
    return cv2.warpPerspective(img, matrix, (width, height), borderValue=WHITE)


def page_frame(img):
    img = pad(img, 60)
    cv2.rectangle(img, (10, 10), (img.shape[1] - 11, img.shape[0] - 11), (0, 0, 0), 4)
    return img


def grey_desk(img):
    return pad(pad(img, 30), 80, (110, 110, 110))


def uneven_light(img):
    light = np.linspace(0.35, 1.0, img.shape[1])[None, :, None]
    return (img * light).astype(np.uint8)


VARIANTS = {
    "original": lambda img: img,
    "white_margin": lambda img: pad(img, 40),
    "side_450": lambda img: resize(img, 450),
    "side_900": lambda img: resize(img, 900),
    "side_1800": lambda img: resize(img, 1800),
    "side_2700": lambda img: resize(img, 2700),
    "rotated_5": lambda img: rotate(resize(img, 900), 5),
    "rotated_15": lambda img: rotate(resize(img, 900), 15),
    "rotated_minus_15": lambda img: rotate(resize(img, 900), -15),
    "perspective": lambda img: perspective(resize(img, 900)),
    "page_frame": lambda img: page_frame(resize(img, 900)),
    "grey_desk": lambda img: grey_desk(resize(img, 900)),
    "grey_desk_large": lambda img: grey_desk(resize(img, 2400)),
    "uneven_light": lambda img: uneven_light(resize(img, 900)),
}
