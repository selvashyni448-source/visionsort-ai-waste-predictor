import tensorflow as tf
from tensorflow.keras.preprocessing import image
import numpy as np

# Load model
model = tf.keras.models.load_model(
    'model/waste_classifier.h5'
)

# Classes
classes = [
    'cardboard',
    'glass',
    'metal',
    'paper',
    'plastic',
    'trash'
]

# Recycling tips
tips = {
    "plastic": "Can be recycled into bottles and containers.",
    "glass": "Glass is 100% recyclable.",
    "paper": "Paper can be reused and recycled.",
    "metal": "Metals are valuable recyclable materials.",
    "cardboard": "Cardboard should be flattened before recycling.",
    "trash": "Non-recyclable waste. Dispose safely."
}

# Prediction function
def predict_waste(img_path):

    img = image.load_img(
        img_path,
        target_size=(224, 224)
    )

    img_array = image.img_to_array(img)

    img_array = np.expand_dims(
        img_array,
        axis=0
    )

    img_array = img_array / 255.0

    prediction = model.predict(img_array)

    predicted_class = classes[
        np.argmax(prediction)
    ]

    confidence = round(
        100 * np.max(prediction),
        2
    )

    tip = tips[predicted_class]

    return predicted_class, confidence, tip