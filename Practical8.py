import cv2
import numpy as np

# Load class labels MobileNet SSD was trained on
CLASSES = ["background", "aeroplane", "bicycle", "bird", "boat",
           "bottle", "bus", "car", "cat", "chair", "cow", "diningtable",
           "dog", "horse", "motorbike", "person", "pottedplant",
           "sheep", "sofa", "train", "tvmonitor"]

# Assign random colors for each class
COLORS = np.random.uniform(0, 255, size=(len(CLASSES), 3))

# Load pre-trained model and prototxt (download from OpenCV model zoo)
prototxt = "MobileNetSSD_deploy.prototxt.txt"
model = "MobileNetSSD_deploy.caffemodel"

# Load the model
net = cv2.dnn.readNetFromCaffe(prototxt, model)

# Load an image
image = cv2.imread("test_image.jpg")  # Replace with your image path
(h, w) = image.shape[:2]

# Convert image to blob for model input
blob = cv2.dnn.blobFromImage(cv2.resize(image, (300, 300)), 0.007843, (300, 300), 127.5)

# Set the blob as input and perform forward pass
net.setInput(blob)
detections = net.forward()

# Loop over detections
for i in range(detections.shape[2]):
    confidence = detections[0, 0, i, 2]

    # Filter weak detections
    if confidence > 0.2:
        idx = int(detections[0, 0, i, 1])
        box = detections[0, 0, i, 3:7] * np.array([w, h, w, h])
        (startX, startY, endX, endY) = box.astype("int")

        label = f"{CLASSES[idx]}: {confidence * 100:.2f}%"
        cv2.rectangle(image, (startX, startY), (endX, endY), COLORS[idx], 2)
        y = startY - 15 if startY - 15 > 15 else startY + 15
        cv2.putText(image, label, (startX, y), cv2.FONT_HERSHEY_SIMPLEX, 0.5, COLORS[idx], 2)

# Display output
cv2.imshow("Object Recognition", image)
cv2.waitKey(0)
cv2.destroyAllWindows()
