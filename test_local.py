import os
import sys
import cv2
import numpy as np
import tensorflow as tf

plt = None
try:
    import matplotlib
    matplotlib.use('TkAgg')
    import matplotlib.pyplot as plt
except Exception:
    pass

MODEL_PATH = 'best_model.keras'
IMG_SIZE = 260

SYMPTOM_NAMES = sorted([
    'healthy', 'early_blight', 'late_blight', 'powdery_mildew',
    'downy_mildew', 'leaf_spot_fungal', 'bacterial_spot', 'rust_disease',
    'mosaic_virus', 'leaf_curl_virus', 'nutrient_deficiency',
    'root_rot_wilting', 'sooty_mold', 'anthracnose'
])

SYMPTOM_INFO = {
    'healthy': ('Healthy', 'No disease detected. Plant looks normal.'),
    'early_blight': ('Early Blight', 'Fungal. Dark concentric rings. Remove leaves, apply neem oil.'),
    'late_blight': ('Late Blight', 'Serious fungal. Dark watery patches. Act fast - spreads in hours.'),
    'powdery_mildew': ('Powdery Mildew', 'White powder on leaves. Improve airflow, spray diluted neem oil.'),
    'downy_mildew': ('Downy Mildew', 'Yellow patches on top, grey below. Reduce humidity, copper fungicide.'),
    'leaf_spot_fungal': ('Fungal Leaf Spot', 'Circular brown spots. Remove infected leaves, avoid overhead watering.'),
    'bacterial_spot': ('Bacterial Spot', 'Wet dark lesions. Apply copper-based bactericide.'),
    'rust_disease': ('Rust Disease', 'Orange/brown pustules. Apply sulfur fungicide immediately.'),
    'mosaic_virus': ('Mosaic Virus', 'Mottled yellow-green pattern. Remove plant, control aphids.'),
    'leaf_curl_virus': ('Leaf Curl Virus', 'Curling yellowing leaves. Spread by whitefly - use sticky traps.'),
    'nutrient_deficiency': ('Nutrient Deficiency', 'Pale yellowing between veins. Check soil pH, add fertilizer.'),
    'root_rot_wilting': ('Root Rot / Wilting', 'Drooping despite watering. Check roots, improve drainage.'),
    'sooty_mold': ('Sooty Mold', 'Black sticky coating. Treat the aphids/mealybugs causing it.'),
    'anthracnose': ('Anthracnose', 'Dark sunken lesions. Fungal - apply copper fungicide.'),
}


def load_keras_model():
    os.environ['TF_CPP_MIN_LOG_LEVEL'] = '3'
    if not os.path.exists(MODEL_PATH):
        print(f"Error: Model file '{MODEL_PATH}' not found!")
        sys.exit(1)
    return tf.keras.models.load_model(MODEL_PATH)


def preprocess_image(image_path):
    img_bgr = cv2.imread(image_path)
    if img_bgr is None:
        return None, None
    img_rgb = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2RGB)
    img_resized = cv2.resize(img_rgb, (IMG_SIZE, IMG_SIZE))
    input_tensor = np.expand_dims(img_resized.astype(np.float32), axis=0)
    return img_rgb, input_tensor


def predict_disease(model, input_tensor):
    probs = model.predict(input_tensor, verbose=0)[0]
    top_idx = np.argmax(probs)
    return SYMPTOM_NAMES[top_idx], float(probs[top_idx] * 100)


def display_result(image_path, disease, confidence):
    print(f'\n{"="*50}')
    print(f'  Target   : {image_path}')
    label, action = SYMPTOM_INFO.get(disease, (disease, ''))
    status = '[HEALTHY]' if disease == 'healthy' else '[DISEASED]'
    print(f'  Status   : {status}')
    print(f'  Disease  : {label} ({confidence:.1f}%)')
    print(f'  Action   : {action}')
    print(f'{"="*50}\n')

    if plt is not None:
        img = cv2.imread(image_path)
        if img is not None:
            img_rgb = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
            plt.figure(figsize=(6, 6))
            plt.imshow(img_rgb)
            color = 'green' if disease == 'healthy' else 'firebrick'
            plt.title(f'{label} ({confidence:.1f}%)', color=color, fontweight='bold', fontsize=14)
            plt.axis('off')
            plt.show()


def main():
    print('Plant Disease Detector')
    print('='*50)
    print('Loading model...')
    model = load_keras_model()
    print('Model loaded successfully!\n')

    while True:
        print('-'*50)
        user_input = input('Enter image filename (or "q" to quit): ').strip()
        if user_input.lower() == 'q':
            print('Goodbye!')
            break
        user_input = user_input.strip('"\'')
        if not user_input:
            continue
        if not os.path.exists(user_input):
            print(f'Error: File not found "{user_input}"')
            continue
        img_rgb, input_tensor = preprocess_image(user_input)
        if img_rgb is None:
            print(f'Error: Could not read image "{user_input}"')
            continue
        disease, confidence = predict_disease(model, input_tensor)
        display_result(user_input, disease, confidence)


if __name__ == '__main__':
    main()