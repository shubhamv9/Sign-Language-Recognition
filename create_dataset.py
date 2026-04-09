import os
import pickle

import cv2
import mediapipe as mp
from tqdm import tqdm


DATA_DIR = os.path.join('ASL_Alphabet_Dataset', 'asl_alphabet_train')
OUTPUT_FILE = 'data.pickle'
VALID_EXTENSIONS = {'.jpg', '.jpeg', '.png', '.bmp', '.webp'}

mp_hands = mp.solutions.hands
mp_drawing = mp.solutions.drawing_utils
mp_drawing_styles = mp.solutions.drawing_styles


def extract_hand_landmarks(results):
    data_aux = []
    x_coords = []
    y_coords = []

    for hand_landmarks in results.multi_hand_landmarks:
        for landmark in hand_landmarks.landmark:
            x_coords.append(landmark.x)
            y_coords.append(landmark.y)

        min_x = min(x_coords)
        min_y = min(y_coords)

        for landmark in hand_landmarks.landmark:
            data_aux.append(landmark.x - min_x)
            data_aux.append(landmark.y - min_y)

    return data_aux


def collect_image_paths(data_dir):
    image_records = []
    class_names = []

    for class_name in sorted(os.listdir(data_dir)):
        class_dir = os.path.join(data_dir, class_name)
        if not os.path.isdir(class_dir):
            continue

        class_names.append(class_name)
        for image_name in sorted(os.listdir(class_dir)):
            image_path = os.path.join(class_dir, image_name)
            if os.path.isfile(image_path) and os.path.splitext(image_name)[1].lower() in VALID_EXTENSIONS:
                image_records.append((class_name, image_path))

    return class_names, image_records


if not os.path.isdir(DATA_DIR):
    raise FileNotFoundError(f'Dataset directory not found: {DATA_DIR}')


data = []
labels = []
skipped_images = 0

class_names, image_records = collect_image_paths(DATA_DIR)

with mp_hands.Hands(
    static_image_mode=True,
    max_num_hands=1,
    min_detection_confidence=0.3,
) as hands:
    for class_name, image_path in tqdm(image_records, desc='Processing ASL images', unit='image'):
        img = cv2.imread(image_path)
        if img is None:
            skipped_images += 1
            continue

        img_rgb = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
        results = hands.process(img_rgb)
        preview = img.copy()

        if not results.multi_hand_landmarks:
            skipped_images += 1
            cv2.imshow('ASL Landmark Preview', preview)
            if cv2.waitKey(1) & 0xFF == 27:
                break
            continue

        for hand_landmarks in results.multi_hand_landmarks:
            mp_drawing.draw_landmarks(
                preview,
                hand_landmarks,
                mp_hands.HAND_CONNECTIONS,
                mp_drawing_styles.get_default_hand_landmarks_style(),
                mp_drawing_styles.get_default_hand_connections_style(),
            )

        data_aux = extract_hand_landmarks(results)
        data.append(data_aux)
        labels.append(class_name)

        cv2.putText(
            preview,
            class_name,
            (10, 30),
            cv2.FONT_HERSHEY_SIMPLEX,
            1,
            (0, 255, 0),
            2,
            cv2.LINE_AA,
        )
        cv2.imshow('ASL Landmark Preview', preview)
        if cv2.waitKey(1) & 0xFF == 27:
            break

cv2.destroyAllWindows()

with open(OUTPUT_FILE, 'wb') as output_file:
    pickle.dump(
        {
            'data': data,
            'labels': labels,
            'class_names': class_names,
            'dataset_dir': DATA_DIR,
        },
        output_file,
    )

print(f'Saved {len(data)} samples across {len(set(labels))} classes to {OUTPUT_FILE}')
print(f'Skipped {skipped_images} images with no readable hand landmarks.')
