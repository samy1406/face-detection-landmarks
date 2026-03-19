import cv2
import mediapipe as mp

# MediaPipe config
BaseOptions = mp.tasks.BaseOptions
FaceLandmarker = mp.tasks.vision.FaceLandmarker
FaceLandmarkerOptions = mp.tasks.vision.FaceLandmarkerOptions
VisionRunningMode = mp.tasks.vision.RunningMode
options = FaceLandmarkerOptions(
    base_options=BaseOptions(model_asset_path='models/face_landmarker.task'),
    running_mode=VisionRunningMode.IMAGE,
    num_faces=1
)
# task 1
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

image = load_image("images/face2.jpg")
if image is not None:
    rgb_image = convert_to_RGB(image)
    sample = image.copy()
    mp_image = mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb_image)
    # Task 3
    with FaceLandmarker.create_from_options(options) as landmarker:
        face_landmarker_result = landmarker.detect(mp_image)
        # print(face_detector_result)
    for landmarks in face_landmarker_result.face_landmarks[0]:
        px = int(landmarks.x * sample.shape[1])
        py = int(landmarks.y * sample.shape[0])
        cv2.circle(sample, center=(px, py), radius=1, color=(0, 255, 0), thickness=-1)

    if sample is not None:
        cv2.imwrite("output/mediaPipeLandmark.jpg", sample)
