import matplotlib.pyplot as plt
import numpy as np
import cv2
import math
from tkinter import Tk
from tkinter.filedialog import askopenfilename
import os


# Initialize global variables
cache = np.zeros(8, dtype='float32')
first_frame = 1

def interested_region(img, vertices):
    mask = np.zeros_like(img)
    if len(img.shape) > 2:
        mask_color_ignore = (255,) * img.shape[2]
    else:
        mask_color_ignore = 255
    cv2.fillPoly(mask, vertices, mask_color_ignore)
    return cv2.bitwise_and(img, mask)

def lines_drawn(img, lines, color=[255, 0, 0], thickness=6):
    global cache
    global first_frame
    slope_l, slope_r = [], []
    lane_l, lane_r = [], []

    

    α = 0.2

    if lines is None:
        print("No lines detected")
        return


    for line in lines:
        for x1, y1, x2, y2 in line:
            if x2 - x1 == 0:
                continue
            slope = (y2 - y1) / (x2 - x1)
            if slope > 0.4:
                slope_r.append(slope)
                lane_r.append(line)
            elif slope < -0.4:
                slope_l.append(slope)
                lane_l.append(line)

    if len(lane_l) == 0 or len(lane_r) == 0:
        print('No lane detected')
        return

    else:
        slope_mean_l = np.mean(slope_l)
        slope_mean_r = np.mean(slope_r)
        mean_l = np.mean(np.array(lane_l), axis=0)
        mean_r = np.mean(np.array(lane_r), axis=0)

        if slope_mean_r == 0 or slope_mean_l == 0:
            print('Dividing by zero')
            return

        y1_l = img.shape[0]
        y2_l = int(img.shape[0] * 0.6)
        y1_r = img.shape[0]
        y2_r = int(img.shape[0] * 0.6)

        x1_l = int((y1_l - mean_l[0][1] + (slope_mean_l * mean_l[0][0])) / slope_mean_l)
        x2_l = int((y2_l - mean_l[0][1] + (slope_mean_l * mean_l[0][0])) / slope_mean_l)
        x1_r = int((y1_r - mean_r[0][1] + (slope_mean_r * mean_r[0][0])) / slope_mean_r)
        x2_r = int((y2_r - mean_r[0][1] + (slope_mean_r * mean_r[0][0])) / slope_mean_r)

        present_frame = np.array([x1_l, y1_l, x2_l, y2_l, x1_r, y1_r, x2_r, y2_r], dtype="float32")

        if first_frame == 1:
            next_frame = present_frame
            first_frame = 0
        else:
            prev_frame = cache
            next_frame = (1 - α) * prev_frame + α * present_frame

        # Draw lanes
        cv2.line(img, (int(next_frame[0]), int(next_frame[1])), (int(next_frame[2]), int(next_frame[3])), color, thickness)
        cv2.line(img, (int(next_frame[4]), int(next_frame[5])), (int(next_frame[6]), int(next_frame[7])), color, thickness)

        cache = next_frame
        
        # Calculate curvature for left and right lanes
        curv_left = calculate_curvature(int(next_frame[0]), int(next_frame[1]), int(next_frame[2]), int(next_frame[3]))
        curv_right = calculate_curvature(int(next_frame[4]), int(next_frame[5]), int(next_frame[6]), int(next_frame[7]))
        avg_curvature = int((curv_left + curv_right) / 2)
        
        

        # Display curvature info
        cv2.putText(img, f"Curvature: {avg_curvature:.0f} px", (50, 90), cv2.FONT_HERSHEY_SIMPLEX, 1, (255, 200, 100), 2)

        # Optional: curve classification
        if avg_curvature > 3000:
            road_type = "Straight"
        elif avg_curvature > 1000:
            road_type = "Slight Curve"
        else:
            road_type = "Sharp Curve"

        cv2.putText(img, f"Road: {road_type}", (50, 130), cv2.FONT_HERSHEY_SIMPLEX, 1, (255, 150, 100), 2)
        
        

def hough_lines(img, rho, theta, threshold, min_line_len, max_line_gap):
    lines = cv2.HoughLinesP(img, rho, theta, threshold, np.array([]),
                            minLineLength=min_line_len, maxLineGap=max_line_gap)
    line_img = np.zeros((img.shape[0], img.shape[1], 3), dtype=np.uint8)
    lines_drawn(line_img, lines)
    return line_img

def weighted_img(img, initial_img, α=0.8, β=1., λ=0.):
    return cv2.addWeighted(initial_img, α, img, β, λ)

def calculate_curvature(x1, y1, x2, y2):
    
    # Fit a second degree polynomial to the two points
    fit = np.polyfit([y1, y2], [x1, x2], 2)  # y = [y1, y2], x = [x1, x2]
    A = fit[0]
    B = fit[1]
    y_eval = max(y1, y2)

    # Compute curvature
    if A == 0:
        return float('inf')  # Straight line
    curvature_radius = ((1 + (2 * A * y_eval + B) ** 2) ** 1.5) / abs(2 * A)
    return curvature_radius



def process_image(image):
    global first_frame
    gray_image = cv2.cvtColor(image, cv2.COLOR_RGB2GRAY)
    img_hsv = cv2.cvtColor(image, cv2.COLOR_RGB2HSV)

    lower_yellow = np.array([20, 100, 100], dtype="uint8")
    upper_yellow = np.array([30, 255, 255], dtype="uint8")

    mask_yellow = cv2.inRange(img_hsv, lower_yellow, upper_yellow)
    mask_white = cv2.inRange(gray_image, 200, 255)
    mask_yw = cv2.bitwise_or(mask_white, mask_yellow)
    mask_yw_image = cv2.bitwise_and(gray_image, mask_yw)

    gauss_gray = cv2.GaussianBlur(mask_yw_image, (5, 5), 0)
    canny_edges = cv2.Canny(gauss_gray, 50, 150)

    imshape = image.shape
    lower_left = [imshape[1] / 9, imshape[0]]
    lower_right = [imshape[1] - imshape[1] / 9, imshape[0]]
    top_left = [imshape[1] / 2 - imshape[1] / 8, imshape[0] / 2 + imshape[0] / 10]
    top_right = [imshape[1] / 2 + imshape[1] / 8, imshape[0] / 2 + imshape[0] / 10]
    vertices = [np.array([lower_left, top_left, top_right, lower_right], dtype=np.int32)]
    roi_image = interested_region(canny_edges, vertices)

    theta = np.pi / 180
    line_image = hough_lines(roi_image, 4, theta, 30, 100, 180)
    result = weighted_img(line_image, image)
    return result
"""
# Ask user to select an image
Tk().withdraw()  # Hide the root window
filename = askopenfilename(title="Select Image", filetypes=[("Image Files", "*.jpg *.png *.jpeg")])

if filename:
    input_image = cv2.imread(filename)
    input_image = cv2.cvtColor(input_image, cv2.COLOR_BGR2RGB)

    output_image = process_image(input_image)

    output_bgr = cv2.cvtColor(output_image, cv2.COLOR_RGB2BGR)

    cv2.imshow("Lane Detection", output_bgr)
    cv2.waitKey(0)
    cv2.destroyAllWindows()

    cv2.imwrite("lane_detected_output.jpg", output_bgr)
    print("Saved output as 'lane_detected_output.jpg'")
else:
    print("No image selected.")

# Load image and run the pipeline
input_image = cv2.imread("test_image.jpg")
input_image = cv2.cvtColor(input_image, cv2.COLOR_BGR2RGB)

output_image = process_image(input_image)

# Convert result back to BGR for OpenCV display
output_bgr = cv2.cvtColor(output_image, cv2.COLOR_RGB2BGR)

# Show image in a pop-up window
cv2.imshow("Lane Detection", output_bgr)
cv2.waitKey(0)
cv2.destroyAllWindows()

# Save output
cv2.imwrite("lane_detected_output.jpg", output_bgr)
"""


# Ask user to select a video

Tk().withdraw() # Hide the root window 
filename = askopenfilename(title="Select Video", filetypes=[("Video Files", "*.mp4 *.avi *.mov")])
if filename:
    cap = cv2.VideoCapture(filename)

    # Get video properties
    width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    fps = cap.get(cv2.CAP_PROP_FPS)

    # Create a VideoWriter to save the output
    output_filename = "lane_detected_output_video.avi"
    out = cv2.VideoWriter(output_filename, cv2.VideoWriter_fourcc(*'XVID'), fps, (width, height))

    while cap.isOpened():
        ret, frame = cap.read()
        if not ret:
            break

        # Convert BGR to RGB (to reuse your existing pipeline)
        rgb_frame = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        processed_frame = process_image(rgb_frame)
        output_frame = cv2.cvtColor(processed_frame, cv2.COLOR_RGB2BGR)

        out.write(output_frame)
        cv2.imshow("Lane Detection - Video", output_frame)

        # Press 'q' to quit early
        if cv2.waitKey(1) & 0xFF == ord('q'):
            break

    cap.release()
    out.release()
    cv2.destroyAllWindows()
    print(f"Video saved as '{output_filename}'")
else:
    print("No video selected.")
    
    

    