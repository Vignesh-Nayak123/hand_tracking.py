# Requires: pip install mediapipe opencv-python
import cv2
import mediapipe as mp

mp_hands = mp.solutions.hands
mp_drawing = mp.solutions.drawing_utils

cap = cv2.VideoCapture(0)
with mp_hands.Hands(
    static_image_mode=False,
    max_num_hands=2,
    min_detection_confidence=0.6,
    min_tracking_confidence=0.5
) as hands:
    while True:
        ret, frame = cap.read()
        if not ret: break
        frame_rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        results = hands.process(frame_rgb)

        if results.multi_hand_landmarks:
            for hand_landmarks in results.multi_hand_landmarks:
                mp_drawing.draw_landmarks(frame, hand_landmarks, mp_hands.HAND_CONNECTIONS)
                # Example: get normalized x,y for wrist (landmark 0)
                x0 = hand_landmarks.landmark[0].x
                y0 = hand_landmarks.landmark[0].y
                # you can build features from all 21 landmarks for a classifier

        cv2.imshow('Hands', frame)
        if cv2.waitKey(1) & 0xFF == 27: # ESC to quit
            break
cap.release()
cv2.destroyAllWindows()
