import os
 
# Folder (relative to this file) where collected images / data.pickle / model.p live
BASE_DIR = os.path.dirname(os.path.abspath(__file__))
DATA_DIR = os.path.join(BASE_DIR, 'data')
DATA_PICKLE = os.path.join(BASE_DIR, 'data.pickle')
MODEL_PATH = os.path.join(BASE_DIR, 'model.p')
 
# How many distinct signs/classes you're collecting, and how many photos per class
NUMBER_OF_CLASSES = 3
DATASET_SIZE = 100
 
# Map class folder index -> the label shown at inference time
# MUST have exactly NUMBER_OF_CLASSES entries, keys 0..N-1
LABELS_DICT = {0: 'A', 1: 'B', 2: 'L'}
 
# Only ever look at one hand. This keeps every sample at a fixed 21*2 = 42 features,
# which is what actually fixes the "feature length mismatch" bug in the original code.
MAX_NUM_HANDS = 1
FEATURES_PER_HAND = 21 * 2  # 42