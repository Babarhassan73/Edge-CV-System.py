import cv2
from ultralytics import YOLO

def main():
    # 1. Load a pre-trained YOLOv8 Nano model (lightweight, perfect for real-time inference)
    print("Loading YOLOv8 model...")
    model = YOLO("yolov8n.pt")

    # 2. Initialize the live camera feed (0 is standard for a built-in laptop webcam) [cite: 19]
    print("Initializing webcam feed...")
    cap = cv2.VideoCapture(0)

    if not cap.isOpened():
        print("Error: Could not open webcam feed.")
        return

    print("System active! Press 'q' on your keyboard to close the stream.")

    while True:
        # Capture frame-by-frame
        ret, frame = cap.read()
        if not ret:
            print("Failed to grab frame.")
            break

        # 3. Run object detection and classification on the current frame [cite: 20]
        # stream=True utilizes a generator, making it highly memory efficient
        results = model(frame, stream=True)

        # 4. Extract and display results [cite: 21]
        for r in results:
            # YOLO's built-in plot() automatically draws bounding boxes, labels, and confidence scores [cite: 21]
            annotated_frame = r.plot()

        # Display the resulting live frame window [cite: 21]
        cv2.imshow("Real-Time Object Detection (Edge Assessment)", annotated_frame)

        # Break the loop immediately if 'q' key is pressed
        if cv2.waitKey(1) & 0xFF == ord('q'):
            break

    # Clean up and release hardware resources
    cap.release()
    cv2.destroyAllWindows()

if __name__ == "__main__":
    main()