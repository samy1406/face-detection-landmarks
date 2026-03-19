import cv2
import mediapipe as mp

def load_image(image_path, save=0, save_path=None):
    if image_path is not None:
        image = cv2.imread(image_path)
        if image is not None:
            height, width, channels = image.shape
            print(f"Image Dimensions: ({width}px width, {height}px height, {channels} channels)")
            print(f"Image Height: {height}px")
            print(f"Image Width: {width}px")
            print(f"Number of Channels: {channels}")
            if save == 1 and cv2.imwrite(save_path, image) :
                print(f"Image written at path {save_path}")
                return image
            elif save == 0:
                return image
        else:
            print(f"Cannot find the image at path {image_path}")
            return

# task 2
def convert_to_RGB(image):
    rgb_image = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
    return rgb_image

def convert_to_grayscale(image):
    grayscale_img = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
    return grayscale_img

image = load_image("images/face2.jpg")
image_rgb = convert_to_RGB(image)
image_gray = convert_to_grayscale(image)

haar_image = image.copy()
mediaPipe_image = image.copy()
mesh_image = image.copy()

# ------------------------------------ HAAR FACE DETECTION------------------------------------
face_cascade = cv2.CascadeClassifier(cv2.data.haarcascades + 'haarcascade_frontalface_default.xml')

    # task 4
faces = face_cascade.detectMultiScale(image_gray, scaleFactor=1.1, minNeighbors=5)

# task 5
if len(faces) != 0:
    for (x,y,w,h) in faces:
        cv2.rectangle(haar_image, (x,y), (x+w, y+h), (255, 0, 0), 2)
cv2.putText(
    haar_image,          
    "Haar",        
    (10, 40),       
    cv2.FONT_HERSHEY_SIMPLEX,           
    2.0,     # try 1
    (255, 255, 255),          
    4,
    cv2.LINE_AA      
)

# --------------------------------------- FACE DETECTION -------------------------------------------------
# MediaPipe config for face detection
BaseOptionsDetection = mp.tasks.BaseOptions
FaceDetector = mp.tasks.vision.FaceDetector
FaceDetectorOptions = mp.tasks.vision.FaceDetectorOptions
VisionRunningModeDetection = mp.tasks.vision.RunningMode
optionsDetection = FaceDetectorOptions(
    base_options=BaseOptionsDetection(model_asset_path='models/detector.tflite'),
    running_mode=VisionRunningModeDetection.IMAGE,
    min_detection_confidence=0.7)

mp_image = mp.Image(image_format=mp.ImageFormat.SRGB, data=image_rgb)
with FaceDetector.create_from_options(optionsDetection) as detector:
        face_detector_result = detector.detect(mp_image)
for detection in face_detector_result.detections:
    x = int(detection.bounding_box.origin_x)
    y = int(detection.bounding_box.origin_y)
    w = int(detection.bounding_box.width)
    h = int(detection.bounding_box.height)
    score = detection.categories[0].score
    cv2.rectangle(mediaPipe_image, (x, y), (x+w, y+h), (0, 255, 0), 2)
    print(f"Confidence: {score:.2f}")
cv2.putText(
    mediaPipe_image,          
    "MP Image",        
    (10, 40),       
    cv2.FONT_HERSHEY_SIMPLEX,           
    2.0,     # try 1
    (255, 255, 255),          
    4,
    cv2.LINE_AA      
)
# ---------------------------------------- MESH DETECTION --------------------------------------------------

# MediaPipe config for face landmarks
BaseOptionsMesh = mp.tasks.BaseOptions
FaceLandmarker = mp.tasks.vision.FaceLandmarker
FaceLandmarkerOptions = mp.tasks.vision.FaceLandmarkerOptions
VisionRunningModeMesh = mp.tasks.vision.RunningMode
optionsMesh = FaceLandmarkerOptions(
    base_options=BaseOptionsMesh(model_asset_path='models/face_landmarker.task'),
    running_mode=VisionRunningModeMesh.IMAGE,
    num_faces=1
)

mp_image1 = mp.Image(image_format=mp.ImageFormat.SRGB, data=image_rgb)
    # Task 3
with FaceLandmarker.create_from_options(optionsMesh) as landmarker:
    face_landmarker_result = landmarker.detect(mp_image1)
for landmarks in face_landmarker_result.face_landmarks[0]:
    px = int(landmarks.x * sample.shape[1])
    py = int(landmarks.y * sample.shape[0])
    cv2.circle(mesh_image, center=(px, py), radius=1, color=(0, 255, 0), thickness=-1)

cv2.putText(
    mesh_image,          
    "Mesh Image",        
    (10, 40),       
    cv2.FONT_HERSHEY_SIMPLEX,           
    2.0,     # try 1
    (255, 255, 255),          
    4,
    cv2.LINE_AA      
)

#----------------------------------- MERGE IMAGES -----------------------------------
combined = cv2.hconcat([haar_image, mediaPipe_image, mesh_image])
cv2.imwrite("output/merged.jpg", combined)
