import pickle
import numpy as np
from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import train_test_split
from sklearn.metrics import accuracy_score, classification_report
from config import DATA_PICKLE, MODEL_PATH, FEATURES_PER_HAND
 
with open(DATA_PICKLE, 'rb') as f:
    data_dict = pickle.load(f)
 
lengths = {len(x) for x in data_dict['data']}
print("Number of samples:", len(data_dict['data']))
print("Distinct feature lengths found:", lengths)
 
# All samples should be FEATURES_PER_HAND long now (thanks to max_num_hands=1
# in create_dataset.py). If not, something upstream is off — fail loudly
# instead of silently padding/corrupting data like the original script did.
if lengths != {FEATURES_PER_HAND}:
    raise ValueError(
        f"Expected every sample to have {FEATURES_PER_HAND} features, "
        f"but found lengths {lengths}. Re-run create_dataset.py after "
        f"confirming MAX_NUM_HANDS=1 in config.py."
    )
 
data = np.array(data_dict['data'])
labels = np.asarray(data_dict['labels'])
 
x_train, x_test, y_train, y_test = train_test_split(
    data, labels, test_size=0.2, shuffle=True, stratify=labels, random_state=42
)
 
model = RandomForestClassifier(n_estimators=200, random_state=42)
model.fit(x_train, y_train)
 
y_predict = model.predict(x_test)
score = accuracy_score(y_test, y_predict)
print(f"\n{score * 100:.2f}% of test samples classified correctly!\n")
print(classification_report(y_test, y_predict))
 
with open(MODEL_PATH, 'wb') as f:
    pickle.dump({'model': model}, f)
 
print(f"Saved model to {MODEL_PATH}")