import cv2
import numpy as np
import datetime

# Load Haar cascade for face detection
face_cascade = cv2.CascadeClassifier(cv2.data.haarcascades + 'haarcascade_frontalface_default.xml')

# Health Analysis Functions
def detect_dark_circles(face_region):
    """Detect dark circles based on brightness contrast."""
    height, width = face_region.shape[:2]
    under_eye_region = face_region[int(height * 0.6):int(height * 0.8), int(width * 0.3):int(width * 0.7)]
    avg_brightness_face = np.mean(face_region)
    avg_brightness_under_eye = np.mean(under_eye_region)
    return avg_brightness_under_eye < (avg_brightness_face * 0.7)

def detect_pale_skin(face_region):
    """Detect pale skin using overall brightness."""
    avg_brightness = np.mean(face_region)
    return avg_brightness > 200  # Adjust the threshold for your environment

def detect_redness(frame, face_coords):
    """Detect redness in color images."""
    x, y, w, h = face_coords
    face_region = frame[y:y + h, x:x + w]
    red_channel = face_region[:, :, 2]
    avg_redness = np.mean(red_channel)
    return avg_redness > 150  # Adjust as needed for redness detection

def detect_wrinkles(face_region):
    """Detect wrinkles using edge detection."""
    edges = cv2.Canny(face_region, 100, 200)
    edge_density = np.sum(edges) / (face_region.shape[0] * face_region.shape[1])
    return edge_density > 0.01

def detect_oily_skin(frame, face_coords):
    """Detect oily skin based on shininess."""
    x, y, w, h = face_coords
    face_region = frame[y:y + h, x:x + w]
    brightness = np.mean(face_region)
    return brightness > 180  # Adjust threshold as needed

def analyze_health(frame):
    """Analyze health based on the face detected."""
    gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
    faces = face_cascade.detectMultiScale(gray, scaleFactor=1.1, minNeighbors=5)

    results = []
    for (x, y, w, h) in faces:
        face_region_gray = gray[y:y + h, x:x + w]
        health_conditions = []

        # Detect Dark Circles
        if detect_dark_circles(face_region_gray):
            health_conditions.append("Dark Circles: Get more sleep and stay hydrated.")

        # Detect Pale Skin
        if detect_pale_skin(face_region_gray):
            health_conditions.append("Pale Skin: Check iron levels and eat iron-rich foods.")

        # Detect Redness
        if detect_redness(frame, (x, y, w, h)):
            health_conditions.append("Redness: Avoid allergens and use sunscreen.")

        # Detect Wrinkles
        if detect_wrinkles(face_region_gray):
            health_conditions.append("Wrinkles: Use moisturizers and avoid excessive sun exposure.")

        # Detect Oily Skin
        if detect_oily_skin(frame, (x, y, w, h)):
            health_conditions.append("Oily Skin: Clean your face regularly and use oil-free moisturizers.")

        # Default healthy response
        if not health_conditions:
            health_conditions.append("Healthy: Keep maintaining a balanced lifestyle!")

        results.append((x, y, w, h, health_conditions))

    return results

def log_health_analysis(results):
    """Log the health analysis results to a file."""
    with open("health_analysis_log.txt", "a") as log_file:
        log_file.write(f"{datetime.datetime.now()}\n")
        for _, _, _, _, health_conditions in results:
            log_file.write("\n".join(health_conditions) + "\n")
        log_file.write("\n")

# Camera Initialization
print("Choose camera device:")
print("1. Laptop Camera")
print("2. Mobile Camera (requires IP webcam or similar app)")
choice = input("Enter your choice (1 or 2): ")

if choice == '1':
    cap = cv2.VideoCapture(0)
elif choice == '2':
    ip_url = input("Enter the IP camera URL (e.g., http://192.168.x.x:8080/video): ")
    cap = cv2.VideoCapture(ip_url)
else:
    print("Invalid choice. Exiting.")
    exit()

if not cap.isOpened():
    print("Error: Unable to open the camera.")
    exit()

cv2.namedWindow("Health Analysis Feed", cv2.WINDOW_NORMAL)
cv2.moveWindow("Health Analysis Feed", 100, 100)

while True:
    ret, frame = cap.read()
    if not ret:
        print("Error: Unable to read frame from camera.")
        break

    # Analyze health from the frame
    health_results = analyze_health(frame)

    # Log results
    if health_results:
        log_health_analysis(health_results)

    # Display the results on the video feed
    for (x, y, w, h, health_conditions) in health_results:
        cv2.rectangle(frame, (x, y), (x + w, y + h), (255, 0, 0), 2)
        y_offset = 30
        for condition in health_conditions:
            cv2.putText(frame, condition, (x, y - y_offset), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 255, 0), 1)
            y_offset += 20

    # Show the video feed with annotations
    cv2.imshow("Health Analysis Feed", frame)

    # Exit on 'q'
    key = cv2.waitKey(1)
    if key == ord('q'):
        print("Exiting...")
        break

cap.release()
cv2.destroyAllWindows()