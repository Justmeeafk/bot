from keras.models import load_model
from PIL import Image, ImageOps
import numpy as np

def predecir(modelo_path, imagen_path, label_path):

    np.set_printoptions(suppress=True)

    model = load_model(modelo_path, compile=False)

    class_names = open(label_path, "r").readlines()

    data = np.ndarray(shape=(1, 224, 224, 3), dtype=np.float32)

    image = Image.open(imagen_path).convert("RGB")

    size = (224, 224)
    image = ImageOps.fit(image, size, Image.Resampling.LANCZOS)

    image_array = np.asarray(image)

    normalized_image_array = (
        image_array.astype(np.float32) / 127.5
    ) - 1

    data[0] = normalized_image_array

    prediction = model.predict(data)

    return prediction
