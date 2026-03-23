import cv2
import mediapipe as mp

def run_hand_detection():

    mp_hands = mp.solutions.hands
    hands = mp_hands.Hands()

    mp_draw = mp.solutions.drawing_utils

    cap = cv2.VideoCapture(0)

    while True:

        success, frame = cap.read()
        frame = cv2.flip(frame,1)

        if not success:
            break

        h, w, c = frame.shape

        rgb_frame = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)

        results = hands.process(rgb_frame)

        if results.multi_hand_landmarks:
            for hand_landmarks in results.multi_hand_landmarks:

                mp_draw.draw_landmarks(frame, hand_landmarks, mp_hands.HAND_CONNECTIONS)

                index_finger = hand_landmarks.landmark[8]

                x = int(index_finger.x * w)
                y = int(index_finger.y * h)

                cv2.circle(frame,(x,y),10,(0,255,0),cv2.FILLED)

        cv2.imshow("Finger Tracking", frame)

        if cv2.waitKey(1) & 0xFF == ord('q'):
            break

    cap.release()
    cv2.destroyAllWindows()