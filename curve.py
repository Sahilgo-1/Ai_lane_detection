import cv2
import numpy as np
from tkinter import Tk
from tkinter.filedialog import askopenfilename
import os

class LaneDetector:
    def __init__(self):
        self.alpha = 0.15  # Smoothing factor (adjust if needed)
        self.left_fit_avg = None
        self.right_fit_avg = None

    def interested_region(self, img, vertices):
        mask = np.zeros_like(img)
        cv2.fillPoly(mask, vertices, 255)
        return cv2.bitwise_and(img, mask)

    def fit_polynomial(self, x_vals, y_vals):
        """ Fits a second-degree polynomial curve to lane points """
        if len(x_vals) > 0 and len(y_vals) > 0:
            return np.polyfit(y_vals, x_vals, 2)
        return None

    def smooth_fit(self, new_fit, old_fit):
        """ Applies exponential smoothing to stabilize lane detection """
        if old_fit is None:
            return new_fit
        return self.alpha * new_fit + (1 - self.alpha) * old_fit

    def draw_polynomial_curve(self, img, poly_fit, color=[255, 0, 0], thickness=6):
        """ Draws a polynomial lane curve """
        if poly_fit is None:
            return

        y_values = np.linspace(img.shape[0], img.shape[0] * 0.6, num=50)
        x_values = poly_fit[0] * (y_values ** 2) + poly_fit[1] * y_values + poly_fit[2]
        points = np.array([np.column_stack((x_values, y_values))], dtype=np.int32)
        cv2.polylines(img, points, isClosed=False, color=color, thickness=thickness)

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
        vertices = np.array([[(imshape[1] / 9, imshape[0]), (imshape[1] / 2 - imshape[1] / 8, imshape[0] / 2),
                              (imshape[1] / 2 + imshape[1] / 8, imshape[0] / 2), (imshape[1] - imshape[1] / 9, imshape[0])]],
                            dtype=np.int32)

        roi_image = self.interested_region(canny_edges, vertices)
        lines = cv2.HoughLinesP(roi_image, 4, np.pi / 180, 30, np.array([]), 100, 180)

        left_x, left_y, right_x, right_y = [], [], [], []

        if lines is not None:
            for line in lines:
                for x1, y1, x2, y2 in line:
                    slope = (y2 - y1) / (x2 - x1) if (x2 - x1) != 0 else 0
                    if slope < -0.4:
                        left_x.extend([x1, x2])
                        left_y.extend([y1, y2])
                    elif slope > 0.4:
                        right_x.extend([x1, x2])
                        right_y.extend([y1, y2])

        left_fit = self.fit_polynomial(left_x, left_y)
        right_fit = self.fit_polynomial(right_x, right_y)

        # Apply smoothing
        self.left_fit_avg = self.smooth_fit(left_fit, self.left_fit_avg)
        self.right_fit_avg = self.smooth_fit(right_fit, self.right_fit_avg)

        lane_image = np.zeros_like(image)
        self.draw_polynomial_curve(lane_image, self.left_fit_avg)
        self.draw_polynomial_curve(lane_image, self.right_fit_avg)

        result = cv2.addWeighted(image, 0.8, lane_image, 1., 0.)
        return result

def process_video(detector, video_path):
    cap = cv2.VideoCapture(video_path)
    width, height, fps = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH)), int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT)), cap.get(cv2.CAP_PROP_FPS)
    out = cv2.VideoWriter("lane_detected_output_video.avi", cv2.VideoWriter_fourcc(*'XVID'), fps, (width, height))

    while cap.isOpened():
        ret, frame = cap.read()
        if not ret:
            break
        processed_frame = detector.process_frame(cv2.cvtColor(frame, cv2.COLOR_BGR2RGB))
        out.write(cv2.cvtColor(processed_frame, cv2.COLOR_RGB2BGR))
        cv2.imshow("Lane Detection - Video", processed_frame)
        if cv2.waitKey(1) & 0xFF == ord('q'):
            break

    cap.release()
    out.release()
    cv2.destroyAllWindows()
    print("Video saved as 'lane_detected_output_video.avi'")

def main():
    detector = LaneDetector()
    Tk().withdraw()
    file_path = askopenfilename(title="Select Image or Video", filetypes=[("Media Files", "*.jpg *.png *.jpeg *.mp4 *.avi *.mov")])
    if file_path:
        process_video(detector, file_path) if file_path.endswith(('.mp4', '.avi', '.mov')) else print("Unsupported file type.")

if __name__ == "__main__":
    main()
