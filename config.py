"""
Configuration settings for the Cyberbullying Detection System.
"""
import os

BASE_DIR = os.path.dirname(os.path.abspath(__file__))

# Flask Configuration
SECRET_KEY = os.environ.get('SECRET_KEY', 'cyberbully-detection-secret-key-2024')
DEBUG = os.environ.get('DEBUG', 'True').lower() == 'true'

# Database Configuration
DATABASE_URI = os.path.join(BASE_DIR, 'data', 'cyberbullying.db')

# Model Configuration
MODEL_NAME = 'distilbert-base-uncased'
MODEL_SAVE_PATH = os.path.join(BASE_DIR, 'models', 'cyberbullying_detector')
MAX_SEQ_LENGTH = 128
NUM_LABELS = 2  # bullying vs non-bullying
CONFIDENCE_THRESHOLD = 0.5

def update_model_paths():
    global MODEL_SAVE_PATH
    if MODEL_NAME == 'distilbert-base-uncased':
        MODEL_SAVE_PATH = os.path.join(BASE_DIR, 'models', 'cyberbullying_detector')
    else:
        MODEL_SAVE_PATH = os.path.join(BASE_DIR, 'models', f'cyberbullying_detector_{MODEL_NAME.replace("/", "_")}')


# Detection Categories
DETECTION_CATEGORIES = {
    0: 'Not Cyberbullying',
    1: 'Cyberbullying'
}

SEVERITY_LEVELS = {
    'low': (0.5, 0.65),
    'medium': (0.65, 0.8),
    'high': (0.8, 0.9),
    'critical': (0.9, 1.0)
}

# Subcategories for detailed classification
SUBCATEGORIES = [
    'Hate Speech',
    'Harassment',
    'Offensive Language',
    'Threat',
    'Discrimination',
    'Body Shaming',
    'Cyberstalking'
]

# Stream Configuration
STREAM_BUFFER_SIZE = 100
STREAM_INTERVAL = 2  # seconds between simulated messages

# XAI Configuration
SHAP_NUM_SAMPLES = 50
LIME_NUM_FEATURES = 10
LIME_NUM_SAMPLES = 100

# Data paths
DATA_DIR = os.path.join(BASE_DIR, 'data')
MODELS_DIR = os.path.join(BASE_DIR, 'models')

# Ensure directories exist
os.makedirs(DATA_DIR, exist_ok=True)
os.makedirs(MODELS_DIR, exist_ok=True)

# Settings persistence configuration
import json
SETTINGS_FILE = os.path.join(DATA_DIR, 'settings.json')

def load_settings():
    """Loads configuration settings from the persistent JSON file."""
    global CONFIDENCE_THRESHOLD, STREAM_INTERVAL, MODEL_NAME
    if os.path.exists(SETTINGS_FILE):
        try:
            with open(SETTINGS_FILE, 'r') as f:
                data = json.load(f)
                CONFIDENCE_THRESHOLD = data.get('confidence_threshold', CONFIDENCE_THRESHOLD)
                STREAM_INTERVAL = data.get('stream_interval', STREAM_INTERVAL)
                MODEL_NAME = data.get('model_name', MODEL_NAME)
                update_model_paths()
                print(f"[Config] Loaded settings from {SETTINGS_FILE}: Threshold={CONFIDENCE_THRESHOLD}, Interval={STREAM_INTERVAL}, Model={MODEL_NAME}")
        except Exception as e:
            print(f"[Config] Error loading settings: {e}")

def save_settings(data):
    """Saves and updates configuration settings in the persistent JSON file."""
    global CONFIDENCE_THRESHOLD, STREAM_INTERVAL, MODEL_NAME
    CONFIDENCE_THRESHOLD = float(data.get('confidence_threshold', CONFIDENCE_THRESHOLD))
    STREAM_INTERVAL = float(data.get('stream_interval', STREAM_INTERVAL))
    if 'model_name' in data:
        MODEL_NAME = data['model_name']
        update_model_paths()
    try:
        with open(SETTINGS_FILE, 'w') as f:
            json.dump({
                'confidence_threshold': CONFIDENCE_THRESHOLD,
                'stream_interval': STREAM_INTERVAL,
                'model_name': MODEL_NAME
            }, f, indent=4)
        print(f"[Config] Saved settings to {SETTINGS_FILE}: Threshold={CONFIDENCE_THRESHOLD}, Interval={STREAM_INTERVAL}, Model={MODEL_NAME}")
        return True
    except Exception as e:
        print(f"[Config] Error saving settings: {e}")
        return False

# Initialize settings
load_settings()
