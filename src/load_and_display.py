import cv2
INPUT_IMAGE = "images/face2.jpg"
OUTPUT_IMAGE = "output/output2.jpg"
image = cv2.imread(INPUT_IMAGE)
if image is not None:
    img_rgb = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
    height, width, channels = img_rgb.shape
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


