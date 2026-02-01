import cv2

def capture_images(num_images=15):
    """
    Captures a specified number of images from the webcam.
    """
    cap = cv2.VideoCapture(0)

    if not cap.isOpened():
        print("Error: Unable to access the camera.")
        return []

    print(f"Capturing {num_images} images. Please hold still...")

    images = []
    count = 0

    while count < num_images:
        ret, frame = cap.read()
        if not ret:
            print("Failed to grab frame.")
            break

        images.append(frame)
        count += 1

        # Show the live camera feed
        cv2.imshow("Capturing Images...", frame)

        # Exit on 'q' key (in case you want to interrupt)
        if cv2.waitKey(1) & 0xFF == ord('q'):
            break

    cap.release()
    cv2.destroyAllWindows()

    print(f"Captured {len(images)} images.")
    return images
