import numpy as np


def create_sample_image(height=100, width=100):
    """إنشاء صورة ملونة افتراضية (RGB) بشكل (H, W, 3) ونوع uint8."""
    np.random.seed(42)  # لتثبيت الأرقام العشوائية عند كل تشغيل
    return np.random.randint(0, 256, size=(height, width, 3), dtype=np.uint8)


def adjust_brightness(image, value):
    """تعديل السطوع (قيمة موجبة للزيادة وسالبة للخفض) بأمان دون فيضان."""
    adjusted = image.astype(np.int16) + value
    return np.clip(adjusted, 0, 255).astype(np.uint8)


def flip_horizontal(image):
    """قلب الصورة أفقياً (عكس الأعمدة)."""
    return image[:, ::-1, :]


def flip_vertical(image):
    """قلب الصورة عمودياً (عكس الصفوف)."""
    return image[::-1, :, :]


def rotate_90(image):
    """تدوير الصورة 90 درجة عكس عقارب الساعة."""
    return np.rot90(image)


def crop_image(image, y1, y2, x1, x2):
    """قصّ جزء من الصورة مع الحفاظ على القنوات اللونية الثلاث."""
    return image[y1:y2, x1:x2, :]


def to_grayscale(image):
    """تحويل الصورة الملونة (H, W, 3) إلى رمادية (H, W) بالمتوسط الموزون."""
    weights = np.array([0.299, 0.587, 0.114])
    return np.sum(image * weights, axis=-1).astype(np.uint8)


if __name__ == "__main__":
    # 1. إنشاء الصورة الملونة
    img = create_sample_image(100, 150)
    print("شكل الصورة الأصلية:", img.shape, "| النوع:", img.dtype)

    # 2. تعديل السطوع
    brighter = adjust_brightness(img, 40)
    darker = adjust_brightness(img, -40)
    print("أول بكسل (أصلي -> أسطع -> أغمق):", img[0, 0], "->", brighter[0, 0], "->", darker[0, 0])

    # 3. القلب والتدوير
    h_flipped = flip_horizontal(img)
    v_flipped = flip_vertical(img)
    rotated = rotate_90(img)
    print("الشكل بعد التدوير 90 درجة:", rotated.shape)

    # 4. القصّ (Cropping)
    cropped = crop_image(img, 20, 70, 30, 110)
    print("الشكل بعد القصّ:", cropped.shape)

    # 5. التحويل للتدرج الرمادي
    gray = to_grayscale(img)
    print("الشكل بعد التحويل للرمادي:", gray.shape, "| النوع:", gray.dtype)
