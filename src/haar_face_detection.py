import cv2

#task 1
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
def convert_to_grayscale(image):
    grayscale_img = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
    return grayscale_img

image = load_and_save("images/face2.jpg")
if image is not None:
    grayscale_img = convert_to_grayscale(image)
    print(grayscale_img.shape)

    # task3
    face_cascade = cv2.CascadeClassifier(cv2.data.haarcascades + 'haarcascade_frontalface_default.xml')

    # task 4
    faces = face_cascade.detectMultiScale(grayscale_img, scaleFactor=1.1, minNeighbors=5)

    # task 5
    if len(faces) != 0:
        sample = image.copy()
        for (x,y,w,h) in faces:
            haar_image = cv2.rectangle(sample, (x,y), (x+w, y+h), (255, 0, 0), 2)
    
    # task 6
        print(f"Number of faces are {len(faces)}")
        cv2.imwrite(("output/haar_image.jpg"), haar_image)
