from tensorflow.keras.models import load_model
import numpy as np
import cv2

IMG_SIZE = 224

# ------------------------------
# Load model
# ------------------------------
model = load_model("best_model.h5")

# ------------------------------
# Skin detection (YCrCb)
# ------------------------------
def is_skin_image(path, threshold=0.4):
    img = cv2.imread(path)
    if img is None:
        return False

    ycrcb = cv2.cvtColor(img, cv2.COLOR_BGR2YCrCb)
    mask = cv2.inRange(ycrcb, (0, 135, 85), (255, 180, 135))

    skin_pixels = np.sum(mask > 0)
    total_pixels = img.shape[0] * img.shape[1]
    skin_ratio = skin_pixels / total_pixels

    return skin_ratio > threshold

# ------------------------------
# Prediction function
# ------------------------------
def predict_image(path):
    if not is_skin_image(path):
        print("❌ This does NOT appear to be a skin image.")
        return

    img = cv2.imread(path)
    img = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
    img = cv2.resize(img, (IMG_SIZE, IMG_SIZE))
    img = img / 255.0
    img = np.expand_dims(img, axis=0)

    prob = model.predict(img)[0][0]

    if 0.4 < prob < 0.6:
        print("⚠️ Low confidence prediction, might not be a skin image!")
        print(f"Probability: {prob:.4f}")
        return

    if prob > 0.5:
        print(f"🟥 Prediction: Diseased")
        print(f"Confidence: {prob:.4f}")
    else:
        print(f"🟩 Prediction: Healthy")
        print(f"Confidence: {(1 - prob):.4f}")

# ------------------------------
# Run test
# ------------------------------
test_image_path = "test.jpeg"   # change to your image path
predict_image(test_image_path)
