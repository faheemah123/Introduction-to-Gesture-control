import cv2
import mediapipe as mp

# Initialize MediaPipe Hands
mp_hands = mp.solutions.hands
mp_draw = mp.solutions.drawing_utils

hands = mp_hands.Hands(
    static_image_mode=False,
    max_num_hands=1,
    min_detection_confidence=0.7,
    min_tracking_confidence=0.7
)

# Start webcam
cap = cv2.VideoCapture(0)

while True:
    success, frame = cap.read()

    if not success:
        break

    # Flip image
    frame = cv2.flip(frame, 1)

    # Convert to RGB
    rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)

    # Detect hands
    results = hands.process(rgb)

    gesture = "No Hand"

    if results.multi_hand_landmarks:

        for hand_landmarks in results.multi_hand_landmarks:

            # Draw landmarks
            mp_draw.draw_landmarks(
                frame,
                hand_landmarks,
                mp_hands.HAND_CONNECTIONS
            )

            fingers = []

            # Thumb
            if hand_landmarks.landmark[4].x < hand_landmarks.landmark[3].x:
                fingers.append(1)
            else:
                fingers.append(0)

            # Index Finger
            if hand_landmarks.landmark[8].y < hand_landmarks.landmark[6].y:
                fingers.append(1)
            else:
                fingers.append(0)

            # Middle Finger
            if hand_landmarks.landmark[12].y < hand_landmarks.landmark[10].y:
                fingers.append(1)
            else:
                fingers.append(0)

            # Ring Finger
            if hand_landmarks.landmark[16].y < hand_landmarks.landmark[14].y:
                fingers.append(1)
            else:
                fingers.append(0)

            # Little Finger
            if hand_landmarks.landmark[20].y < hand_landmarks.landmark[18].y:
                fingers.append(1)
            else:
                fingers.append(0)

            total_fingers = sum(fingers)

            if total_fingers >= 4:
                gesture = "OPEN HAND"
            elif total_fingers <= 1:
                gesture = "CLOSED FIST"
            else:
                gesture = f"{total_fingers} FINGERS"

            cv2.putText(
                frame,
                gesture,
                (20, 50),
                cv2.FONT_HERSHEY_SIMPLEX,
                1,
                (0, 255, 0),
                2
            )

    cv2.imshow("Hand Gesture Detection", frame)

    if cv2.waitKey(1) & 0xFF == ord('q'):
        break

cap.release()
cv2.destroyAllWindows()