import cv2
INPUT_IMAGE = "images/face2.jpg"
OUTPUT_IMAGE = "output/output2.jpg"
image = cv2.imread(INPUT_IMAGE)
if image is not None:
    height, width, channels = image.shape
    print(f"Image Dimensions: ({width}px width, {height}px height, {channels} channels)")
    print(f"Image Height: {height}px")
    print(f"Image Width: {width}px")
    print(f"Number of Channels: {channels}")
    if cv2.imwrite(OUTPUT_IMAGE, image):
        print(f"Image written at path {OUTPUT_IMAGE}")
    else:
        print("Image failed to save")
else:
    print(f"Cannot find the image at path {INPUT_IMAGE}")


