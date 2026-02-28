import cv2
import numpy as np
import tensorflow as tf

# === CONFIGURATION ===
MODEL_PATH = 'models/asl_model.keras'

# Map numeric class index to ASL letter
# Dataset has 24 classes (0-25, skipping J=9 and Z=25)
LABEL_MAP = {
    0: 'A', 1: 'B', 2: 'C', 3: 'D', 4: 'E', 5: 'F',
    6: 'G', 7: 'H', 8: 'I', 9: 'K', 10: 'L', 11: 'M',
    12: 'N', 13: 'O', 14: 'P', 15: 'Q', 16: 'R', 17: 'S',
    18: 'T', 19: 'U', 20: 'V', 21: 'W', 22: 'X', 23: 'Y'
}

# ROI coordinates - the green box where you place your hand
ROI_X1, ROI_Y1 = 100, 100
ROI_X2, ROI_Y2 = 400, 400

# Confidence threshold: only show prediction if above this %
CONFIDENCE_THRESHOLD = 0.60


def preprocess_roi(roi):
    """Converts a raw ROI frame into the format the model expects."""
    # 1. Convert to Grayscale
    gray = cv2.cvtColor(roi, cv2.COLOR_BGR2GRAY)
    
    # 2. Gaussian Blur (reduces noise, same as preprocessing/Week 6)
    blurred = cv2.GaussianBlur(gray, (5, 5), 0)
    
    # 3. Resize to 28x28
    resized = cv2.resize(blurred, (28, 28))
    
    # 4. Normalize (0-255 -> 0.0-1.0)
    normalized = resized.astype('float32') / 255.0
    
    # 5. Reshape to (1, 28, 28, 1) for model input
    return normalized.reshape(1, 28, 28, 1), normalized


def draw_ui(frame, letter, confidence, roi_coords):
    """Draws the prediction overlay and ROI box on the frame."""
    x1, y1, x2, y2 = roi_coords

    # Draw ROI rectangle (green)
    cv2.rectangle(frame, (x1, y1), (x2, y2), (0, 255, 0), 2)

    # Background panel for text (bottom-left)
    panel_y = y2 + 10
    cv2.rectangle(frame, (x1, panel_y), (x1 + 300, panel_y + 80), (0, 0, 0), -1)

    if confidence >= CONFIDENCE_THRESHOLD:
        # Show predicted letter in large font
        cv2.putText(frame, f"Letter: {letter}", (x1 + 10, panel_y + 40),
                    cv2.FONT_HERSHEY_SIMPLEX, 1.2, (0, 255, 0), 3, cv2.LINE_AA)
        # Show confidence percentage
        cv2.putText(frame, f"Confidence: {confidence * 100:.1f}%", (x1 + 10, panel_y + 70),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.6, (200, 200, 200), 1, cv2.LINE_AA)
    else:
        # Show uncertain state
        cv2.putText(frame, "Uncertain...", (x1 + 10, panel_y + 40),
                    cv2.FONT_HERSHEY_SIMPLEX, 1.0, (0, 165, 255), 2, cv2.LINE_AA)

    # Instruction text at top
    cv2.putText(frame, "Place hand in box | Press 'q' to quit",
                (10, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 1, cv2.LINE_AA)

    return frame


def main():
    # 1. Load the trained model
    print(f"Loading model from '{MODEL_PATH}'...")
    model = tf.keras.models.load_model(MODEL_PATH)
    print("Model loaded successfully!")

    # 2. Start webcam
    cap = cv2.VideoCapture(0)
    if not cap.isOpened():
        print("Error: Could not open webcam.")
        return

    print("\n--- ASL Real-Time Recognition ---")
    print("Place your hand in the GREEN BOX.")
    print("Press 'q' to quit.\n")

    while True:
        ret, frame = cap.read()
        if not ret:
            print("Error: Failed to capture frame.")
            break

        # Mirror effect
        frame = cv2.flip(frame, 1)

        # 3. Extract ROI
        roi = frame[ROI_Y1:ROI_Y2, ROI_X1:ROI_X2]

        # 4. Preprocess for model
        model_input, thresh = preprocess_roi(roi)

        # 5. Predict (use model() directly — much faster than model.predict() for single frames)
        input_tensor = tf.constant(model_input, dtype=tf.float32)
        predictions = model(input_tensor, training=False).numpy()
        class_idx = np.argmax(predictions[0])
        confidence = float(predictions[0][class_idx])
        letter = LABEL_MAP.get(class_idx, '?')

        # 6. Draw UI overlays
        frame = draw_ui(frame, letter, confidence, (ROI_X1, ROI_Y1, ROI_X2, ROI_Y2))

        # 7. Show windows
        cv2.imshow("ASL Recognition", frame)
        cv2.imshow("Processed Hand (Model View)", thresh)

        # Quit on 'q'
        if cv2.waitKey(1) & 0xFF == ord('q'):
            break

    cap.release()
    cv2.destroyAllWindows()
    print("Application closed.")


if __name__ == "__main__":
    main()
