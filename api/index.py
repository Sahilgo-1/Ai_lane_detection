from fastapi import FastAPI, UploadFile, File, Form, HTTPException
from fastapi.middleware.cors import CORSMiddleware
import cv2
import numpy as np
import base64
import time
import io

app = FastAPI()

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

class LaneDetector:
    @staticmethod
    def interested_region(img, vertices):
        mask = np.zeros_like(img)
        if len(img.shape) > 2:
            mask_color_ignore = (255,) * img.shape[2]
        else:
            mask_color_ignore = 255
        cv2.fillPoly(mask, vertices, mask_color_ignore)
        return cv2.bitwise_and(img, mask)

    @staticmethod
    def calculate_curvature(x1, y1, x2, y2):
        try:
            fit = np.polyfit([y1, y2], [x1, x2], 2)
            A = fit[0]
            B = fit[1]
            y_eval = max(y1, y2)
            if A == 0:
                return float('inf')
            curvature_radius = ((1 + (2 * A * y_eval + B) ** 2) ** 1.5) / abs(2 * A)
            return curvature_radius
        except Exception:
            return float('inf')

    @staticmethod
    def calculate_poly_curvature(poly_fit, y_eval):
        try:
            A = poly_fit[0]
            B = poly_fit[1]
            if A == 0:
                return float('inf')
            curvature_radius = ((1 + (2 * A * y_eval + B) ** 2) ** 1.5) / abs(2 * A)
            return curvature_radius
        except Exception:
            return float('inf')

    def detect_lanes_linear(self, image, canny_low=50, canny_high=150):
        h, w = image.shape[:2]
        gray_image = cv2.cvtColor(image, cv2.COLOR_RGB2GRAY)
        img_hsv = cv2.cvtColor(image, cv2.COLOR_RGB2HSV)

        lower_yellow = np.array([20, 100, 100], dtype="uint8")
        upper_yellow = np.array([30, 255, 255], dtype="uint8")

        mask_yellow = cv2.inRange(img_hsv, lower_yellow, upper_yellow)
        mask_white = cv2.inRange(gray_image, 200, 255)
        mask_yw = cv2.bitwise_or(mask_white, mask_yellow)
        mask_yw_image = cv2.bitwise_and(gray_image, mask_yw)

        gauss_gray = cv2.GaussianBlur(mask_yw_image, (5, 5), 0)
        canny_edges = cv2.Canny(gauss_gray, canny_low, canny_high)

        # Region of Interest vertices
        lower_left = [w / 9, h]
        lower_right = [w - w / 9, h]
        top_left = [w / 2 - w / 8, h / 2 + h / 10]
        top_right = [w / 2 + w / 8, h / 2 + h / 10]
        vertices = [np.array([lower_left, top_left, top_right, lower_right], dtype=np.int32)]

        roi_image = self.interested_region(canny_edges, vertices)
        lines = cv2.HoughLinesP(roi_image, 4, np.pi / 180, 30, np.array([]), 100, 180)

        left_x, left_y, right_x, right_y = [], [], [], []
        slope_l, slope_r = [], []
        lane_l, lane_r = [], []

        if lines is not None:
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

        if len(left_x) < 2 or len(right_x) < 2 or len(lane_l) == 0 or len(lane_r) == 0:
            # Return original image with warning overlay
            output_image = image.copy()
            cv2.putText(output_image, "No lanes detected", (50, 90), cv2.FONT_HERSHEY_SIMPLEX, 1, (100, 100, 255), 2)
            return output_image, 0, "Undetected"

        slope_mean_l = np.mean(slope_l)
        slope_mean_r = np.mean(slope_r)
        mean_l = np.mean(np.array(lane_l), axis=0)
        mean_r = np.mean(np.array(lane_r), axis=0)

        if slope_mean_r == 0 or slope_mean_l == 0:
            output_image = image.copy()
            cv2.putText(output_image, "Dividing by zero", (50, 90), cv2.FONT_HERSHEY_SIMPLEX, 1, (100, 100, 255), 2)
            return output_image, 0, "Undetected"

        y1_l, y2_l = h, int(h * 0.6)
        y1_r, y2_r = h, int(h * 0.6)

        x1_l = int((y1_l - mean_l[0][1] + slope_mean_l * mean_l[0][0]) / slope_mean_l)
        x2_l = int((y2_l - mean_l[0][1] + slope_mean_l * mean_l[0][0]) / slope_mean_l)
        x1_r = int((y1_r - mean_r[0][1] + slope_mean_r * mean_r[0][0]) / slope_mean_r)
        x2_r = int((y2_r - mean_r[0][1] + slope_mean_r * mean_r[0][0]) / slope_mean_r)

        output_image = image.copy()
        cv2.line(output_image, (x1_l, y1_l), (x2_l, y2_l), [255, 0, 0], 8)
        cv2.line(output_image, (x1_r, y1_r), (x2_r, y2_r), [255, 0, 0], 8)

        # Draw transparent green polygon for detected lane area
        overlay = output_image.copy()
        lane_polygon = np.array([[[x1_l, y1_l], [x2_l, y2_l], [x2_r, y2_r], [x1_r, y1_r]]], dtype=np.int32)
        cv2.fillPoly(overlay, lane_polygon, (0, 255, 0))
        cv2.addWeighted(overlay, 0.3, output_image, 0.7, 0, output_image)

        # Curvature and road type
        curv_left = self.calculate_curvature(x1_l, y1_l, x2_l, y2_l)
        curv_right = self.calculate_curvature(x1_r, y1_r, x2_r, y2_r)
        avg_curvature = int((curv_left + curv_right) / 2) if (curv_left != float('inf') and curv_right != float('inf')) else 9999

        cv2.putText(output_image, f"Curvature: {avg_curvature:.0f} px", (50, 90), cv2.FONT_HERSHEY_SIMPLEX, 1, (255, 200, 100), 2)

        if avg_curvature > 5000:
            road_type = "Straight"
        elif avg_curvature > 2500:
            road_type = "Slight Curve"
        else:
            road_type = "Sharp Curve"

        cv2.putText(output_image, f"Road: {road_type}", (50, 130), cv2.FONT_HERSHEY_SIMPLEX, 1, (255, 150, 100), 2)

        return output_image, avg_curvature, road_type

    def detect_lanes_curve(self, image, canny_low=50, canny_high=150):
        h, w = image.shape[:2]
        gray_image = cv2.cvtColor(image, cv2.COLOR_RGB2GRAY)
        img_hsv = cv2.cvtColor(image, cv2.COLOR_RGB2HSV)

        lower_yellow = np.array([20, 100, 100], dtype="uint8")
        upper_yellow = np.array([30, 255, 255], dtype="uint8")

        mask_yellow = cv2.inRange(img_hsv, lower_yellow, upper_yellow)
        mask_white = cv2.inRange(gray_image, 200, 255)
        mask_yw = cv2.bitwise_or(mask_white, mask_yellow)
        mask_yw_image = cv2.bitwise_and(gray_image, mask_yw)

        gauss_gray = cv2.GaussianBlur(mask_yw_image, (5, 5), 0)
        canny_edges = cv2.Canny(gauss_gray, canny_low, canny_high)

        # Region of Interest vertices
        vertices = np.array([[(w / 9, h), (w / 2 - w / 8, h / 2),
                              (w / 2 + w / 8, h / 2), (w - w / 9, h)]],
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

        if len(left_x) < 3 or len(right_x) < 3:
            output_image = image.copy()
            cv2.putText(output_image, "No curves detected", (50, 90), cv2.FONT_HERSHEY_SIMPLEX, 1, (100, 100, 255), 2)
            return output_image, 0, "Undetected"

        left_fit = np.polyfit(left_y, left_x, 2)
        right_fit = np.polyfit(right_y, right_x, 2)

        output_image = image.copy()
        y_values = np.linspace(h, h * 0.6, num=50)

        # Left lane curve
        left_x_values = left_fit[0] * (y_values ** 2) + left_fit[1] * y_values + left_fit[2]
        left_pts = np.array([np.column_stack((left_x_values, y_values))], dtype=np.int32)
        cv2.polylines(output_image, left_pts, isClosed=False, color=[0, 0, 255], thickness=8)

        # Right lane curve
        right_x_values = right_fit[0] * (y_values ** 2) + right_fit[1] * y_values + right_fit[2]
        right_pts = np.array([np.column_stack((right_x_values, y_values))], dtype=np.int32)
        cv2.polylines(output_image, right_pts, isClosed=False, color=[0, 0, 255], thickness=8)

        # Draw semi-transparent lane polygon
        overlay = output_image.copy()
        # Rearrange points for polygon filling
        left_polygon_pts = np.column_stack((left_x_values, y_values))
        right_polygon_pts = np.column_stack((right_x_values, y_values))
        right_polygon_pts = np.flipud(right_polygon_pts) # Flip so it runs clockwise
        lane_polygon = np.array([np.concatenate((left_polygon_pts, right_polygon_pts), axis=0)], dtype=np.int32)
        cv2.fillPoly(overlay, lane_polygon, (0, 255, 0))
        cv2.addWeighted(overlay, 0.3, output_image, 0.7, 0, output_image)

        # Calculate curvature at bottom of image
        curv_left = self.calculate_poly_curvature(left_fit, h)
        curv_right = self.calculate_poly_curvature(right_fit, h)
        avg_curvature = int((curv_left + curv_right) / 2) if (curv_left != float('inf') and curv_right != float('inf')) else 9999

        cv2.putText(output_image, f"Curvature: {avg_curvature:.0f} px", (50, 90), cv2.FONT_HERSHEY_SIMPLEX, 1, (255, 200, 100), 2)

        if avg_curvature > 5000:
            road_type = "Straight"
        elif avg_curvature > 2000:
            road_type = "Slight Curve"
        else:
            road_type = "Sharp Curve"

        cv2.putText(output_image, f"Road: {road_type}", (50, 130), cv2.FONT_HERSHEY_SIMPLEX, 1, (255, 150, 100), 2)

        return output_image, avg_curvature, road_type

detector = LaneDetector()

@app.get("/api/health")
def health():
    return {"status": "ok", "message": "Lane Detection API is running"}

@app.post("/api/detect")
async def detect(
    file: UploadFile = File(...),
    method: str = Form("line"),
    canny_low: int = Form(50),
    canny_high: int = Form(150)
):
    try:
        contents = await file.read()
        nparr = np.frombuffer(contents, np.uint8)
        img = cv2.imdecode(nparr, cv2.IMREAD_COLOR)
        if img is None:
            raise HTTPException(status_code=400, detail="Invalid image format")

        # Convert to RGB (detector functions expect RGB input)
        img_rgb = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)

        start_time = time.time()
        if method == "curve":
            processed_img, curvature, road_type = detector.detect_lanes_curve(img_rgb, canny_low, canny_high)
        else:
            processed_img, curvature, road_type = detector.detect_lanes_linear(img_rgb, canny_low, canny_high)
        
        elapsed_time = (time.time() - start_time) * 1000 # in ms

        # Convert processed image back to BGR then encode to JPG
        processed_bgr = cv2.cvtColor(processed_img, cv2.COLOR_RGB2BGR)
        _, buffer = cv2.imencode('.jpg', processed_bgr)
        
        # Base64 encode the output image
        img_base64 = base64.b64encode(buffer).decode('utf-8')

        return {
            "success": True,
            "image": f"data:image/jpeg;base64,{img_base64}",
            "curvature": curvature,
            "road_type": road_type,
            "time_ms": round(elapsed_time, 2)
        }
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))

import os
from fastapi.responses import FileResponse

@app.get("/")
def read_index():
    return FileResponse(os.path.join(os.path.dirname(__file__), "../index.html"))

@app.get("/style.css")
def read_style():
    return FileResponse(os.path.join(os.path.dirname(__file__), "../style.css"))

@app.get("/script.js")
def read_script():
    return FileResponse(os.path.join(os.path.dirname(__file__), "../script.js"))

@app.get("/sample_road.png")
def read_sample_road():
    return FileResponse(os.path.join(os.path.dirname(__file__), "../sample_road.png"))

