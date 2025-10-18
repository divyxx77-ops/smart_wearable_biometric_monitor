import cv2
import numpy as np

def preprocess_skin(image):
    """
    Convert to HSV and create a mask to detect skin regions.
    """
    hsv = cv2.cvtColor(image, cv2.COLOR_BGR2HSV)
    
    lower_skin = np.array([0, 20, 70], dtype=np.uint8)
    upper_skin = np.array([20, 255, 255], dtype=np.uint8)
    
    mask = cv2.inRange(hsv, lower_skin, upper_skin)
    skin = cv2.bitwise_and(image, image, mask=mask)
    
    return skin, mask

def extract_skin_features(skin_img):
    """
    Extract simple skin features: mean color, texture (std), and redness.
    """
    gray = cv2.cvtColor(skin_img, cv2.COLOR_BGR2GRAY)
    mean_intensity = np.mean(gray)
    std_intensity = np.std(gray)
    
    # Redness (R channel average)
    redness = np.mean(skin_img[:,:,2])
    
    return mean_intensity, std_intensity, redness

def detect_spots(skin_img, mask):
    """
    Detect potential spots or lesions using contour detection.
    """
    gray = cv2.cvtColor(skin_img, cv2.COLOR_BGR2GRAY)
    blur = cv2.GaussianBlur(gray, (7,7), 0)
    
    # Threshold to find dark spots
    _, thresh = cv2.threshold(blur, 50, 255, cv2.THRESH_BINARY_INV)
    thresh = cv2.bitwise_and(thresh, thresh, mask=mask)
    
    contours, _ = cv2.findContours(thresh, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    
    spots = []
    for cnt in contours:
        area = cv2.contourArea(cnt)
        if 50 < area < 1000:  # filter small/large noise
            x,y,w,h = cv2.boundingRect(cnt)
            spots.append((x,y,w,h))
    
    return spots
