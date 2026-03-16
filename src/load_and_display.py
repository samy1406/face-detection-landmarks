import cv2
INPUT_IMAGE = "/workspaces/face-detection-landmarks/images/face2.jpg"
OUTPUT_IMAGE = "/workspaces/face-detection-landmarks/output/output2.jpg"
image = cv2.imread(INPUT_IMAGE)
if image is not None:
    cv2.imwrite(OUTPUT_IMAGE, image)
else:
    print(f"Cannot find the image at path {INPUT_IMAGE}")


