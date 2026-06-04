
import cv2
import numpy as np
from tkinter import Tk 
from tkinter.filedialog import askopenfilename
import os

class LaneDetector:
    def __init__(self):
        self.cache = np.zeros(8, dtype='float32')
        self.first_frame = True
        self.alpha = 0.2  # Smoothing factor

    def interested_region(self, img, vertices):
        mask = np.zeros_like(img)
        if len(img.shape) > 2:
            mask_color_ignore = (255,) * img.shape[2]
        else:
            mask_color_ignore = 255
        cv2.fillPoly(mask, vertices, mask_color_ignore)
        return cv2.bitwise_and(img, mask)

    def calculate_curvature(self, x1, y1, x2, y2):
        fit = np.polyfit([y1, y2], [x1, x2], 2)
        A = fit[0]
        B = fit[1]
        y_eval = max(y1, y2)

        if A == 0:
            return float('inf')
        curvature_radius = ((1 + (2 * A * y_eval + B) ** 2) ** 1.5) / abs(2 * A)
        return curvature_radius

    def draw_lines(self, img, lines, color=[255, 0, 0], thickness=6):
        if lines is None:
            print("No lines detected")
            return
        
        left_x, left_y, right_x, right_y = [], [], [], []
        slope_l, slope_r = [], []
        lane_l, lane_r = [], []
        
        

        for line in lines:
            for x1, y1, x2, y2 in line:
                if x2 - x1 == 0:
                    continue
                slope = (y2 - y1) / (x2 - x1)
                if slope < -0.4:
                    left_x.extend([x1, x2])
                    left_y.extend([y1, y2])
                    slope_l.append(slope)
                    lane_l.append([[x1, y1], [x2, y2]])
                elif slope > 0.4:
                    right_x.extend([x1, x2])
                    right_y.extend([y1, y2])
                    slope_r.append(slope)
                    lane_r.append([[x1, y1], [x2, y2]])

        if len(left_x) < 2 or len(right_x) < 2:
            print("Not enough points for fitting")
            return


        if len(lane_l) == 0 or len(lane_r) == 0:
            print("No left or right lane lines found.")
            return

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

        x1_l = int((y1_l - mean_l[0][1] + slope_mean_l * mean_l[0][0]) / slope_mean_l)
        x2_l = int((y2_l - mean_l[0][1] + slope_mean_l * mean_l[0][0]) / slope_mean_l)
        x1_r = int((y1_r - mean_r[0][1] + slope_mean_r * mean_r[0][0]) / slope_mean_r)
        x2_r = int((y2_r - mean_r[0][1] + slope_mean_r * mean_r[0][0]) / slope_mean_r)

        current_frame = np.array([x1_l, y1_l, x2_l, y2_l, x1_r, y1_r, x2_r, y2_r], dtype="float32")

        if self.first_frame:
            next_frame = current_frame
            self.first_frame = False
        else:
            next_frame = (1 - self.alpha) * self.cache + self.alpha * current_frame

        self.cache = next_frame

        cv2.line(img, (int(next_frame[0]), int(next_frame[1])), (int(next_frame[2]), int(next_frame[3])), color, thickness)
        cv2.line(img, (int(next_frame[4]), int(next_frame[5])), (int(next_frame[6]), int(next_frame[7])), color, thickness)

        # Curvature and road type
        curv_left = self.calculate_curvature(int(next_frame[0]), int(next_frame[1]), int(next_frame[2]), int(next_frame[3]))
        curv_right = self.calculate_curvature(int(next_frame[4]), int(next_frame[5]), int(next_frame[6]), int(next_frame[7]))
        avg_curvature = int((curv_left + curv_right) / 2)

        cv2.putText(img, f"Curvature: {avg_curvature:.0f} px", (50, 90), cv2.FONT_HERSHEY_SIMPLEX, 1, (255, 200, 100), 2)

        if avg_curvature > 3000:
            road_type = "Straight"
        elif avg_curvature > 1000:
            road_type = "Slight Curve"
        else:
            road_type = "Sharp Curve"

        cv2.putText(img, f"Road: {road_type}", (50, 120), cv2.FONT_HERSHEY_SIMPLEX, 1, (255, 150, 100), 2)

        # Optional: curvature calc and road type can be retained from your original logic

        if len(lane_l) == 0 or len(lane_r) == 0:
            print("No left or right lane lines found.")
            return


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

        x1_l = int((y1_l - mean_l[0][1] + slope_mean_l * mean_l[0][0]) / slope_mean_l)
        x2_l = int((y2_l - mean_l[0][1] + slope_mean_l * mean_l[0][0]) / slope_mean_l)
        x1_r = int((y1_r - mean_r[0][1] + slope_mean_r * mean_r[0][0]) / slope_mean_r)
        x2_r = int((y2_r - mean_r[0][1] + slope_mean_r * mean_r[0][0]) / slope_mean_r)

        current_frame = np.array([x1_l, y1_l, x2_l, y2_l, x1_r, y1_r, x2_r, y2_r], dtype="float32")

        if self.first_frame:
            next_frame = current_frame
            self.first_frame = False
        else:
            next_frame = (1 - self.alpha) * self.cache + self.alpha * current_frame

        self.cache = next_frame

        cv2.line(img, (int(next_frame[0]), int(next_frame[1])), (int(next_frame[2]), int(next_frame[3])), color, thickness)
        cv2.line(img, (int(next_frame[4]), int(next_frame[5])), (int(next_frame[6]), int(next_frame[7])), color, thickness)

        # Curvature and road type
        curv_left = self.calculate_curvature(int(next_frame[0]), int(next_frame[1]), int(next_frame[2]), int(next_frame[3]))
        curv_right = self.calculate_curvature(int(next_frame[4]), int(next_frame[5]), int(next_frame[6]), int(next_frame[7]))
        avg_curvature = int((curv_left + curv_right) / 2)

        cv2.putText(img, f"Curvature: {avg_curvature:.0f} px", (50, 90), cv2.FONT_HERSHEY_SIMPLEX, 1, (255, 200, 100), 2)

        if avg_curvature > 5000:
            road_type = "Straight"
        elif avg_curvature > 4000:
            road_type = "Slight Curve"
        else:
            road_type = "Sharp Curve"

        cv2.putText(img, f"Road: {road_type}", (50, 130), cv2.FONT_HERSHEY_SIMPLEX, 1, (255, 150, 100), 2)

    def hough_lines(self, img):
        lines = cv2.HoughLinesP(img, 4, np.pi / 180, 30, np.array([]), 100, 180)
        line_img = np.zeros((img.shape[0], img.shape[1], 3), dtype=np.uint8)
        self.draw_lines(line_img, lines)
        return line_img

    def process_frame(self, image):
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
        
        top_left = [imshape[1] / 2 - imshape[1] / 6, imshape[0] / 2]
        top_right = [imshape[1] / 2 + imshape[1] / 6, imshape[0] / 2]


        roi_image = self.interested_region(canny_edges, vertices)
        line_image = self.hough_lines(roi_image)
        result = cv2.addWeighted(image, 0.8, line_image, 1., 0.)
        return result


def process_video(detector, video_path):
    cap = cv2.VideoCapture(video_path)

    width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    fps = cap.get(cv2.CAP_PROP_FPS)

    out = cv2.VideoWriter("lane_detected_output_video.avi", cv2.VideoWriter_fourcc(*'XVID'), fps, (width, height))

    while cap.isOpened():
        ret, frame = cap.read()
        if not ret:
            break
        rgb_frame = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        processed_frame = detector.process_frame(rgb_frame)
        output_frame = cv2.cvtColor(processed_frame, cv2.COLOR_RGB2BGR)

        out.write(output_frame)
        cv2.imshow("Lane Detection - Video", output_frame)
        if cv2.waitKey(1) & 0xFF == ord('0'):
            break

    cap.release()
    out.release()
    cv2.destroyAllWindows()
    print("Video saved as 'lane_detected_output_video.avi'")


def process_image(detector, image_path):
    image = cv2.imread(image_path)
    rgb_image = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
    processed = detector.process_frame(rgb_image)
    output = cv2.cvtColor(processed, cv2.COLOR_RGB2BGR)

    cv2.imshow("Lane Detection - Image", output)
    cv2.waitKey(0)
    cv2.destroyAllWindows()

    cv2.imwrite("lane_detected_output_image.jpg", output)
    print("Image saved as 'lane_detected_output_image.jpg'")
    
    



def main():
    detector = LaneDetector()
    Tk().withdraw()
    file_path = askopenfilename(title="Select Image or Video", filetypes=[("Media Files", "*.jpg *.png *.jpeg *.mp4 *.avi *.mov")])

    if not file_path:
        print("No file selected.")
        return

    ext = os.path.splitext(file_path)[-1].lower()
    if ext in [".jpg", ".jpeg", ".png"]:
        process_image(detector, file_path)
    elif ext in [".mp4", ".avi", ".mov"]:
        process_video(detector, file_path)
    else:
        print("Unsupported file type.")
        
        
if __name__ == "__main__":
    main()
