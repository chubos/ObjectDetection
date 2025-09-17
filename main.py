import numpy as np
import cv2

image_path = "room_people.jpeg"
prototxt_path = "models/MobileNetSSD_deploy.prototxt"
model_path = "models/MobileNetSSD_deploy.caffemodel"
min_confidence = 0.2

classes = ['background',
           'aeroplane', 'bicycle', 'bird', 'boat',
           'bottle', 'bus', 'car', 'cat', 'chair',
           'cow', 'diningtable', 'dog', 'horse',
           'motorbike', 'person', 'pottedplant',
           'sheep', 'sofa', 'train', 'tvmonitor']

np.random.seed(543210)
colors = np.random.uniform(0, 255, size=(len(classes), 3))

net = cv2.dnn.readNetFromCaffe(prototxt_path, model_path)


#IMAGES DETECTION
image = cv2.imread(image_path)
height, width = image.shape[:2]
blob = cv2.dnn.blobFromImage(cv2.resize(image, (300, 300)), 0.007, (300, 300), 130)

net.setInput(blob)
detections = net.forward()
for i in range(detections.shape[2]):
    confidence = detections[0, 0, i, 2]
    if confidence > min_confidence:
        class_index = int(detections[0, 0, i, 1])
        upper_left_x = int(detections[0, 0, i, 3] * width)
        upper_left_y = int(detections[0, 0, i, 4] * height)
        lower_right_x = int(detections[0, 0, i, 5] * width)
        lower_right_y = int(detections[0, 0, i, 6] * height)
        prediction_text = f"{classes[class_index]}: {confidence*100:.2f}%"
        cv2.rectangle(image, (upper_left_x, upper_left_y), (lower_right_x, lower_right_y), colors[class_index], 3)
        cv2.putText(image, prediction_text, (upper_left_x, upper_left_y - 15 if upper_left_y > 30 else upper_left_y + 15), cv2.FONT_HERSHEY_SIMPLEX, 0.6, colors[class_index], 2)

scale = 1920 / width if width > 1920 else 1.0
new_width = int(width * scale)
new_height = int(height * scale)
resized_image = cv2.resize(image, (new_width, new_height))

cv2.imshow("Object Detection", resized_image)
cv2.waitKey(0)
cv2.destroyAllWindows()

"""
#VIDEO DETECTION
cap = cv2.VideoCapture(0)
while True:
    _, image = cap.read()
    height, width = image.shape[:2]
    blob = cv2.dnn.blobFromImage(cv2.resize(image, (300, 300)), 0.007, (300, 300), 130)

    net.setInput(blob)
    detections = net.forward()
    for i in range(detections.shape[2]):
        confidence = detections[0, 0, i, 2]
        if confidence > min_confidence:
            class_index = int(detections[0, 0, i, 1])
            upper_left_x = int(detections[0, 0, i, 3] * width)
            upper_left_y = int(detections[0, 0, i, 4] * height)
            lower_right_x = int(detections[0, 0, i, 5] * width)
            lower_right_y = int(detections[0, 0, i, 6] * height)
            prediction_text = f"{classes[class_index]}: {confidence * 100:.2f}%"
            cv2.rectangle(image, (upper_left_x, upper_left_y), (lower_right_x, lower_right_y), colors[class_index], 3)
            cv2.putText(image, prediction_text,
                        (upper_left_x, upper_left_y - 15 if upper_left_y > 30 else upper_left_y + 15),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.6, colors[class_index], 2)
    cv2.imshow("Object Detection", image)
    cv2.waitKey(5)
    if cv2.waitKey(1) & 0xFF == ord('q'):
        break
    if cv2.getWindowProperty("Object Detection", cv2.WND_PROP_VISIBLE) < 1:
        break
cv2.destroyAllWindows()
cap.release() #for camera only
"""

