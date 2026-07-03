import os
import cv2
from config import DATA_DIR, NUMBER_OF_CLASSES, DATASET_SIZE
 
if not os.path.exists(DATA_DIR):
    os.makedirs(DATA_DIR)
 
cap = cv2.VideoCapture(0)
if not cap.isOpened():
    raise RuntimeError("Could not open webcam. Check camera index/permissions.")
 
for j in range(NUMBER_OF_CLASSES):
    class_dir = os.path.join(DATA_DIR, str(j))
    if not os.path.exists(class_dir):
        os.makedirs(class_dir)
 
    print(f'Collecting data for class {j}')
 
    # Wait screen: show live feed until user presses "q" to start capturing this class
    while True:
        ret, frame = cap.read()
        if not ret:
            continue
        cv2.putText(frame, f'Class {j} - Ready? Press "Q" ! :)', (50, 50),
                    cv2.FONT_HERSHEY_SIMPLEX, 1.0, (0, 255, 0), 3, cv2.LINE_AA)
        cv2.imshow('frame', frame)
        if cv2.waitKey(25) == ord('q'):
            break
 
    counter = 0
    while counter < DATASET_SIZE:
        ret, frame = cap.read()
        if not ret:
            continue
        cv2.imshow('frame', frame)
        cv2.waitKey(25)
        cv2.imwrite(os.path.join(class_dir, f'{counter}.jpg'), frame)
        counter += 1
        print(f'\r  {counter}/{DATASET_SIZE}', end='')
    print()
 
cap.release()
cv2.destroyAllWindows()
print("Done collecting images.")