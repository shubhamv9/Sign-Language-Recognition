import pickle

import cv2
import mediapipe as mp
import numpy as np


with open('./model.p', 'rb') as model_file:
    model_dict = pickle.load(model_file)

model = model_dict['model']
class_names = model_dict.get('class_names')

CAMERA_INDEX = 0
cap = cv2.VideoCapture(CAMERA_INDEX)
if not cap.isOpened():
    raise RuntimeError(f'Could not open webcam at index {CAMERA_INDEX}.')

mp_hands = mp.solutions.hands
mp_drawing = mp.solutions.drawing_utils
mp_drawing_styles = mp.solutions.drawing_styles


def extract_hand_landmarks(hand_landmarks):
    data_aux = []
    x_coords = []
    y_coords = []

    for landmark in hand_landmarks.landmark:
        x_coords.append(landmark.x)
        y_coords.append(landmark.y)

    min_x = min(x_coords)
    min_y = min(y_coords)

    for landmark in hand_landmarks.landmark:
        data_aux.append(landmark.x - min_x)
        data_aux.append(landmark.y - min_y)

    return data_aux, x_coords, y_coords


with mp_hands.Hands(
    static_image_mode=False,
    max_num_hands=1,
    min_detection_confidence=0.5,
    min_tracking_confidence=0.5,
) as hands:
    while True:
        ret, frame = cap.read()
        if not ret:
            continue

        H, W, _ = frame.shape
        frame_rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        results = hands.process(frame_rgb)

        if results.multi_hand_landmarks:
            hand_landmarks = results.multi_hand_landmarks[0]
            mp_drawing.draw_landmarks(
                frame,
                hand_landmarks,
                mp_hands.HAND_CONNECTIONS,
                mp_drawing_styles.get_default_hand_landmarks_style(),
                mp_drawing_styles.get_default_hand_connections_style(),
            )

            data_aux, x_coords, y_coords = extract_hand_landmarks(hand_landmarks)
            prediction = model.predict([np.asarray(data_aux)])
            probabilities = model.predict_proba([np.asarray(data_aux)])[0]
            predicted_character = str(prediction[0])
            confidence = float(np.max(probabilities) * 100.0)

            x1 = max(int(min(x_coords) * W) - 10, 0)
            y1 = max(int(min(y_coords) * H) - 10, 0)
            x2 = min(int(max(x_coords) * W) + 10, W)
            y2 = min(int(max(y_coords) * H) + 10, H)

            cv2.rectangle(frame, (x1, y1), (x2, y2), (0, 0, 0), 4)
            cv2.putText(
                frame,
                f'{predicted_character} ({confidence:.1f}%)',
                (x1, max(y1 - 10, 30)),
                cv2.FONT_HERSHEY_SIMPLEX,
                1.3,
                (0, 0, 0),
                3,
                cv2.LINE_AA,
            )

        cv2.imshow('frame', frame)
        key = cv2.waitKey(1) & 0xFF
        if key == 27 or key == ord('q'):
            break

cap.release()
cv2.destroyAllWindows()

