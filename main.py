import cv2
import mediapipe as mp

mp_hands = mp.solutions.hands

hands = mp_hands.Hands(

    static_image_mode=False,

    max_num_hands=1,

    min_detection_confidence=0.7,

    min_tracking_confidence=0.7

)

mp_draw = mp.solutions.drawing_utils


cap = cv2.VideoCapture(0)

while True:
    success, frame = cap.read()

    if not success :
        break

    frame = cv2.flip(frame, 1)

    rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2HSV)

    results = hands.process(rgb)

    gesture = "No Hand"

    if results.multi_hand_landmarks:

        for hand_landmarks in results.multi_hand_landmarks:

            mp_draw.draw_landmarks(
                frame,
                hand_landmarks,
                mp_hands.HAND_CONNECTIONS

            )

            fingertips = [4,8,12,16,20]
            fingers_up = 0

            if hand_landmarks.landmarks[4].x < hand_landmarks.landmarks[3].x:
                fingers_up += 1

            for tip in [8,12,16,20]:
                if hand_landmarks.landmarks[tip].y < hand_landmarks.landmarks[tip - 2].y:
                   fingers_up += 1

            if fingers_up >= 4:
                gesture = "OPEN HAND"
            elif fingers_up <= 1:
                gesture = "CLOSED FIST"
            else:
                gesture = f"{fingers_up} Fingers"

            cv2.putText(
                frame,
                gesture,
                (20, 50),
                cv2.FONT_HERSHEY_SIMPLES,
                1,
                (0, 255, 0),
                2
            )
    
    cv2.imshow("Hand Gesture Detection", frame)

    if cv2.waitkey(1) & 0xFF == ord('q'):
       break

cap.release()
cv2.destroyAllWindows()

