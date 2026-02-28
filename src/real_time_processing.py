import cv2
import numpy as np

def main():
    # 1. Initialize Webcam
    # Try index 0, then 1 or 2 if 0 fails
    cap = cv2.VideoCapture(0)
    
    if not cap.isOpened():
        print("Error: Could not open webcam.")
        return

    # ROI Coordinates (Top-Left and Bottom-Right)
    # Allows user to place hand in a specific box
    x1, y1 = 100, 100
    x2, y2 = 400, 400

    print("--- Hand Gesture Recognition: Preview Mode ---")
    print("Instructions:")
    print("1. Place your hand inside the green box.")
    print("2. 'Main Feed' shows the raw webcam video.")
    print("3. 'Grayscale' shows the processed hand (what the computer sees).")
    print("4. 'Final Input' is the resized 28x28 image for the model.")
    print("Press 'q' to quit.")

    while True:
        # 2. Capture Frame
        ret, frame = cap.read()
        if not ret:
            print("Error: Failed to capture frame.")
            break

        # Flip frame for mirror effect (more natural)
        frame = cv2.flip(frame, 1)

        # 3. Draw ROI on original frame
        # (Green rectangle with thickness 2)
        cv2.rectangle(frame, (x1, y1), (x2, y2), (0, 255, 0), 2)

        # 4. Extract ROI
        roi = frame[y1:y2, x1:x2]

        # 5. Image Processing Pipeline
        # Step A: Convert to Grayscale
        gray_roi = cv2.cvtColor(roi, cv2.COLOR_BGR2GRAY)

        # Step B: Gaussian Blur (Reduces noise)
        blurred_roi = cv2.GaussianBlur(gray_roi, (7, 7), 0)

        # Step C: Normalization (Matches training data)
        # Instead of thresholding, we use the grayscale intensity
        processed_roi = blurred_roi / 255.0

        # 6. Resize for Model (Simulating Week 7 Integration)
        # Our model expects 28x28 input
        final_input = cv2.resize(processed_roi, (28, 28))

        # 7. Display Windows
        cv2.imshow("Main Feed", frame)
        cv2.imshow("Grayscale (Model View)", processed_roi)
        
        # Display the 28x28 pixel input (upscaled for visibility)
        cv2.imshow("Final Input (28x28)", cv2.resize(final_input, (200, 200)))

        # Exit on 'q' key
        if cv2.waitKey(1) & 0xFF == ord('q'):
            break

    # Cleanup
    cap.release()
    cv2.destroyAllWindows()

if __name__ == "__main__":
    main()
