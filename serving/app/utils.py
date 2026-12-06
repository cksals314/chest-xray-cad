import base64
import io

from PIL import Image, UnidentifiedImageError


class InvalidImageError(ValueError):
    pass


def decode_image(data: bytes) -> Image.Image:
    try:
        img = Image.open(io.BytesIO(data))
        img.verify()
        img = Image.open(io.BytesIO(data))  # verify 후 재오픈
        if img.format not in ("PNG", "JPEG"):
            raise InvalidImageError(f"지원하지 않는 포맷: {img.format}. PNG/JPEG만 가능합니다.")
        return img.convert("RGB")
    except (UnidentifiedImageError, OSError) as e:
        raise InvalidImageError("이미지를 읽을 수 없습니다. 올바른 PNG/JPEG 파일인지 확인하세요.") from e


def to_base64_png(img: Image.Image) -> str:
    buf = io.BytesIO()
    img.save(buf, format="PNG")
    return "data:image/png;base64," + base64.b64encode(buf.getvalue()).decode()


def overlay_heatmap(image: Image.Image, cam, alpha: float = 0.45) -> Image.Image:
    """cam(2D, 0~1)을 224x224로 키워 원본(224x224 grayscale->RGB) 위에 오버레이."""
    import numpy as np

    base = image.convert("L").resize((224, 224)).convert("RGB")
    cam = np.asarray(cam, dtype=np.float32)
    cam_img = Image.fromarray((np.clip(cam, 0, 1) * 255).astype("uint8")).resize((224, 224), Image.BILINEAR)
    c = np.asarray(cam_img, dtype=np.float32) / 255.0
    r = np.clip(c * 2, 0, 1)
    g = np.clip(c * 2 - 0.5, 0, 1)
    b = np.clip(1 - c * 2, 0, 1) * 0.5
    color = np.stack([r, g, b], -1) * 255
    out = (1 - alpha) * np.asarray(base, dtype=np.float32) + alpha * color
    return Image.fromarray(out.astype("uint8"))
