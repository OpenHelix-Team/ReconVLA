from PIL import Image


def compose_views(static, gripper):
    size = 334
    top = size * 14 // 27
    image = Image.new("RGB", (size, size))
    image.paste(static.resize((size, top), Image.LANCZOS), (0, 0))
    image.paste(gripper.resize((size, size - top), Image.LANCZOS), (0, top))
    return image
