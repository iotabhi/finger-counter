import cv2
import numpy as np
import math

# -------------------------
# Constants
# -------------------------
FRAME_WIDTH=640
FRAME_HEIGHT=480
ROI_TOP_LEFT=(50,50)
ROI_BOTTOM_RIGHT=(300,400)
ANGLE_THRESHOLD=90
MIN_CONTOUR_AREA=3000 #ignore small blobs
LOWER_SKIN = np.array([0, 30, 60])
UPPER_SKIN = np.array([25, 255, 255])

def preprocess_frame(frame: np.ndarray)-> np.ndarray:
    #This Flip,resize the raw webcam frame
    frame=cv2.flip(frame,1)
    frame=cv2.resize(frame,(FRAME_WIDTH,FRAME_HEIGHT))
    return frame

def get_skin_mask(roi: np.ndarray) -> np.ndarray:
    
    hsv = cv2.cvtColor(roi, cv2.COLOR_BGR2HSV)
    mask = cv2.inRange(hsv, LOWER_SKIN, UPPER_SKIN)
    kernel = np.ones((3, 3), np.uint8)
    mask = cv2.erode(mask, kernel, iterations=2)
    mask = cv2.dilate(mask, kernel, iterations=2)
    mask = cv2.GaussianBlur(mask, (5, 5), 0)

    return mask

def count_fingers(contour: np.ndarray, roi: np.ndarray) -> int:
    hull_indices = cv2.convexHull(contour, returnPoints=False)

    # Need at least 3 points for defects
    if hull_indices is None or len(hull_indices) < 3:
        return 0

    defects = cv2.convexityDefects(contour, hull_indices)

    if defects is None:
        return 0

    finger_count = 0

    for i in range(defects.shape[0]):
        s, e, f, d = defects[i, 0]

        start = tuple(contour[s][0])
        end   = tuple(contour[e][0])
        far   = tuple(contour[f][0])

        a = math.dist(start, end)
        b = math.dist(start, far)
        c = math.dist(end, far)

        # Avoid division by zero
        if b * c == 0:
            continue

        angle = math.degrees(
            math.acos(
                np.clip((b**2 + c**2 - a**2) / (2 * b * c), -1, 1)
            )#only accepts valuue bw -1 to 1 and clip forces to stay within limits
        )

        if angle < ANGLE_THRESHOLD:
            finger_count += 1
            cv2.circle(roi, far, 6, (0, 0, 255), -1)

    return finger_count + 1  # gaps + 1 = fingers

def draw_ui(frame: np.ndarray, finger_count: int) -> None:
    cv2.rectangle(frame, ROI_TOP_LEFT, ROI_BOTTOM_RIGHT, (255, 0, 0), 2)
    cv2.putText(
        frame,
        f"Fingers: {finger_count}",
        (350, 100),
        cv2.FONT_HERSHEY_SIMPLEX,
        1,
        (0, 255, 0),
        2
    )
    cv2.putText(
        frame,
        "Press ESC to quit",
        (350, 140),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.6,
        (200, 200, 200),
        1
    )


def main():
    cap = cv2.VideoCapture(0)

    # Check if webcam opened successfully
    if not cap.isOpened():
        print("Error: Could not open webcam.")
        return

    print("Finger Counter started. Place your hand in the blue box.")
    print("Press ESC to quit.")

    while True:
        ret, frame = cap.read()

        if not ret:
            print("Warning: Failed to grab frame.")
            break

        frame = preprocess_frame(frame)

        # Extract ROI using constants
        x1, y1 = ROI_TOP_LEFT
        x2, y2 = ROI_BOTTOM_RIGHT
        roi = frame[y1:y2, x1:x2]

        mask = get_skin_mask(roi)

        contours, _ = cv2.findContours(
            mask,
            cv2.RETR_TREE,
            cv2.CHAIN_APPROX_SIMPLE
        )

        finger_count = 0

        if contours:
            # Filter small noise contours
            valid = [c for c in contours if cv2.contourArea(c) > MIN_CONTOUR_AREA]

            if valid:
                contour = max(valid, key=cv2.contourArea)

                cv2.drawContours(roi, [contour], -1, (0, 255, 0), 2)

                hull = cv2.convexHull(contour)
                cv2.drawContours(roi, [hull], -1, (255, 165, 0), 2)

                finger_count = count_fingers(contour, roi)

        draw_ui(frame, finger_count)

        cv2.imshow("Skin Mask", mask)
        cv2.imshow("Finger Counter", frame)

        if cv2.waitKey(1) == 27:  # ESC key
            break
        if cv2.getWindowProperty("Finger Counter", cv2.WND_PROP_VISIBLE) < 1:
            break

    cap.release()
    cv2.destroyAllWindows()
    print("Finger Counter closed.")


if __name__ == "__main__":
    main()