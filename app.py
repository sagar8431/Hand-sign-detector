import streamlit as st
import cv2
import mediapipe as mp
import numpy as np
import joblib
import pyttsx3
import time

# -----------------------------
# TEXT TO SPEECH
# -----------------------------
engine = pyttsx3.init()

# -----------------------------
# LOAD LANDMARK MODEL
# -----------------------------
knn_model = joblib.load("models/landmark_knn_model.joblib")
label_encoder = joblib.load("models/landmark_label_encoder.joblib")

# -----------------------------
# STREAMLIT UI
# -----------------------------
st.title("Hand Sign & Air Drawing System")

mode = st.selectbox(
    "Choose Mode",
    ["Air Drawing", "Hand Sign Detection", "Sentence Maker"]
)

start = st.button("Start Camera")
clear = st.button("Clear Drawing")
predict = st.button("Predict Letter")
clear_sentence = st.button("Clear Sentence")
speak = st.button("🔊 Speak Sentence")

FRAME_WINDOW = st.image([])
sentence_box = st.empty()

# -----------------------------
# MEDIAPIPE
# -----------------------------
mp_hands = mp.solutions.hands

hands = mp_hands.Hands(
    max_num_hands=1,
    min_detection_confidence=0.7,
    min_tracking_confidence=0.7
)

mp_draw = mp.solutions.drawing_utils

# -----------------------------
# SESSION VARIABLES
# -----------------------------
if "points" not in st.session_state:
    st.session_state.points = []

if "canvas" not in st.session_state:
    st.session_state.canvas = None

if "sentence" not in st.session_state:
    st.session_state.sentence = ""

if "last_add_time" not in st.session_state:
    st.session_state.last_add_time = 0

sentence_box.write("Sentence: " + st.session_state.sentence)

# -----------------------------
# LETTER PREDICTION (AI MODEL)
# -----------------------------
def predict_letter(hand_landmarks):

    landmark_list = []

    for lm in hand_landmarks.landmark:
        landmark_list.append(lm.x)
        landmark_list.append(lm.y)

    landmark_array = np.array(landmark_list).reshape(1, -1)

    prediction = knn_model.predict(landmark_array)

    letter = label_encoder.inverse_transform(prediction)[0]

    return letter


# -----------------------------
# CAMERA LOOP
# -----------------------------
if start:

    cap = cv2.VideoCapture(0)

    while cap.isOpened():

        ret, frame = cap.read()

        if not ret:
            break

        frame = cv2.flip(frame, 1)

        if st.session_state.canvas is None:
            st.session_state.canvas = np.zeros_like(frame)

        rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)

        results = hands.process(rgb)

        if results.multi_hand_landmarks:

            for hand_landmarks in results.multi_hand_landmarks:

                mp_draw.draw_landmarks(
                    frame,
                    hand_landmarks,
                    mp_hands.HAND_CONNECTIONS
                )

                lm = hand_landmarks.landmark

                # -------------------------
                # AIR DRAWING
                # -------------------------
                if mode == "Air Drawing":

                    h, w, _ = frame.shape

                    index_tip = lm[8]
                    middle_tip = lm[12]

                    x = int(index_tip.x * w)
                    y = int(index_tip.y * h)

                    cv2.circle(frame, (x,y), 8, (0,255,0), -1)

                    if index_tip.y < lm[6].y and middle_tip.y > lm[10].y:

                        st.session_state.points.append((x,y))

                        if len(st.session_state.points) > 1:

                            cv2.line(
                                st.session_state.canvas,
                                st.session_state.points[-2],
                                st.session_state.points[-1],
                                (255,0,0),
                                5
                            )

                # -------------------------
                # HAND SIGN DETECTION
                # -------------------------
                if mode == "Hand Sign Detection":

                    fingers = []

                    # Thumb
                    if lm[4].x > lm[3].x:
                        fingers.append(1)
                    else:
                        fingers.append(0)

                    # Index
                    fingers.append(1 if lm[8].y < lm[6].y else 0)

                    # Middle
                    fingers.append(1 if lm[12].y < lm[10].y else 0)

                    # Ring
                    fingers.append(1 if lm[16].y < lm[14].y else 0)

                    # Pinky
                    fingers.append(1 if lm[20].y < lm[18].y else 0)

                    gesture = "Unknown"

                    if fingers == [0,0,0,0,0]:
                        gesture = "FIST"

                    elif fingers == [1,1,1,1,1]:
                        gesture = "OPEN HAND"

                    elif fingers == [0,1,0,0,0]:
                        gesture = "ONE"

                    elif fingers == [0,1,1,0,0]:
                        gesture = "PEACE"

                    elif fingers == [0,1,1,1,0]:
                        gesture = "THREE"

                    elif fingers == [1,0,0,0,0]:
                        gesture = "THUMBS UP"

                    elif fingers == [0,1,0,0,1]:
                        gesture = "ROCK"

                    elif fingers == [1,1,0,0,1]:
                        gesture = "OK"

                    cv2.putText(
                        frame,
                        gesture,
                        (50,80),
                        cv2.FONT_HERSHEY_SIMPLEX,
                        2,
                        (0,255,0),
                        3
                    )

                # -------------------------
                # SENTENCE MAKER
                # -------------------------
                if mode == "Sentence Maker":

                    letter = predict_letter(hand_landmarks)

                    cv2.putText(
                        frame,
                        letter,
                        (50,80),
                        cv2.FONT_HERSHEY_SIMPLEX,
                        2,
                        (255,0,0),
                        3
                    )

                    current_time = time.time()

                    if letter != "nothing":

                        if current_time - st.session_state.last_add_time > 1.2:

                            if letter == "space":
                                st.session_state.sentence += " "

                            elif letter == "del":
                                st.session_state.sentence = st.session_state.sentence[:-1]

                            else:
                                st.session_state.sentence += letter

                            st.session_state.last_add_time = current_time

                    sentence_box.write("Sentence: " + st.session_state.sentence)

        frame = cv2.add(frame, st.session_state.canvas)

        frame = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)

        FRAME_WINDOW.image(frame)

    cap.release()


# -----------------------------
# CLEAR DRAWING
# -----------------------------
if clear:
    st.session_state.canvas = None
    st.session_state.points = []


# -----------------------------
# AIR DRAWING RESULT
# -----------------------------
if predict and len(st.session_state.points) > 10:

    drawing = np.zeros((400,400,3),dtype=np.uint8)

    for i in range(1,len(st.session_state.points)):

        cv2.line(
            drawing,
            st.session_state.points[i-1],
            st.session_state.points[i],
            (255,255,255),
            5
        )

    st.image(drawing,caption="Captured Drawing")


# -----------------------------
# CLEAR SENTENCE
# -----------------------------
if clear_sentence:
    st.session_state.sentence = ""


# -----------------------------
# SPEAK SENTENCE
# -----------------------------
if speak and st.session_state.sentence != "":
    engine.say(st.session_state.sentence)
    engine.runAndWait()
