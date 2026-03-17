import cv2
import mediapipe as mp

# MediaPipe config
BaseOptions = mp.tasks.BaseOptions
FaceDetector = mp.tasks.vision.FaceDetector
FaceDetectorOptions = mp.tasks.vision.FaceDetectorOptions
VisionRunningMode = mp.tasks.vision.RunningMode
options = FaceDetectorOptions(
    base_options=BaseOptions(model_asset_path='models/detector.tflite'),
    running_mode=VisionRunningMode.IMAGE,
    min_detection_confidence=0.7)
# task 1
def load_and_save(image_path, save=0, save_path=None):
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

image = load_and_save("images/face2.jpg")
if image is not None:
    rgb_image = convert_to_RGB(image)
    sample = image.copy()
    mp_image = mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb_image)
    # Task 3
    with FaceDetector.create_from_options(options) as detector:
        face_detector_result = detector.detect(mp_image)
        # print(face_detector_result)
    for detection in face_detector_result.detections:
        x = int(detection.bounding_box.origin_x)
        y = int(detection.bounding_box.origin_y)
        w = int(detection.bounding_box.width)
        h = int(detection.bounding_box.height)
        score = detection.categories[0].score
        mediapipeImage = cv2.rectangle(sample, (x, y), (x+w, y+h), (0, 255, 0), 2)
        print(f"Confidence: {score:.2f}")
    
    if mediapipeImage is not None:
            cv2.imwrite("output/mediaPipeImage.jpg", mediapipeImage)        