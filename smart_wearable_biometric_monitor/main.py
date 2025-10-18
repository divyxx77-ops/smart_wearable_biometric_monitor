# -------------------------
# Fix for Matplotlib backend
# -------------------------
import matplotlib
matplotlib.use('Agg')  # Non-GUI backend compatible with OpenCV
import matplotlib.pyplot as plt

import cv2
from utils import preprocess_skin, extract_skin_features, detect_spots
from collections import deque
import numpy as np
import time
import csv
import os

# -------------------------
# Logging Setup
# -------------------------
csv_file = "skin_metrics_log.csv"
with open(csv_file, mode='w', newline='') as file:
    writer = csv.writer(file)
    writer.writerow(["Timestamp", "Mean Intensity", "Texture_STD", "Redness", "Spots Detected"])

# -------------------------
# Real-time Data Queues
# -------------------------
time_window = 50
mean_log = deque(maxlen=time_window)
texture_log = deque(maxlen=time_window)
redness_log = deque(maxlen=time_window)

# -------------------------
# Thresholds for Alerts
# -------------------------
MEAN_THRESHOLD = 100
TEXTURE_THRESHOLD = 30
REDNESS_THRESHOLD = 180
TREND_DURATION = 50

# Persistent alert trackers
persistent_redness_counter = 0
persistent_texture_counter = 0
persistent_mean_counter = 0

# -------------------------
# Matplotlib Figure for Plots
# -------------------------
plt.ioff()
fig, axs = plt.subplots(3,1, figsize=(4,6))

# -------------------------
# Frame Counter
# -------------------------
frame_count = 0

# -------------------------
# Paths for icons
# -------------------------
icon_paths = {
    "mean": "icons/water_drop.png",
    "texture": "icons/texture.png",
    "redness": "icons/redness.png",
    "alert": "icons/alert.png"
}

# -------------------------
# Helper Functions
# -------------------------
def get_plot_image():
    """Return matplotlib plots as OpenCV image with dark theme (backend-independent)"""
    colors = ['green', 'blue', 'red']
    titles = ['Mean Intensity', 'Texture STD', 'Redness']
    for i, log in enumerate([mean_log, texture_log, redness_log]):
        axs[i].cla()
        axs[i].plot(log, color=colors[i])
        axs[i].set_ylim(0, 255 if i != 1 else 100)
        axs[i].set_facecolor('#1c1c1c')
        axs[i].tick_params(colors='white', labelcolor='white')
        axs[i].spines['bottom'].set_color('white')
        axs[i].spines['left'].set_color('white')
        axs[i].set_title(titles[i], color='white')

    # Backend-independent buffer
    fig.canvas.draw()
    width, height = fig.canvas.get_width_height()
    buf, size = fig.canvas.print_to_buffer()
    img = np.frombuffer(buf, dtype=np.uint8).reshape(height, width, 4)
    img = cv2.cvtColor(img, cv2.COLOR_RGBA2BGR)
    return img

def draw_rounded_panel(img, x, y, w, h, color=(50,50,50), alpha=0.6, radius=15):
    overlay = img.copy()
    cv2.rectangle(overlay, (x+radius, y), (x+w-radius, y+h), color, -1)
    cv2.rectangle(overlay, (x, y+radius), (x+w, y+h-radius), color, -1)
    cv2.circle(overlay, (x+radius, y+radius), radius, color, -1)
    cv2.circle(overlay, (x+w-radius, y+radius), radius, color, -1)
    cv2.circle(overlay, (x+radius, y+h-radius), radius, color, -1)
    cv2.circle(overlay, (x+w-radius, y+h-radius), radius, color, -1)
    return cv2.addWeighted(overlay, alpha, img, 1-alpha, 0)

def draw_gradient_bar(img, x, y, w, h, start_color, end_color):
    for i in range(w):
        alpha = i / max(w,1)
        color = (
            int(start_color[0]*(1-alpha) + end_color[0]*alpha),
            int(start_color[1]*(1-alpha) + end_color[1]*alpha),
            int(start_color[2]*(1-alpha) + end_color[2]*alpha)
        )
        cv2.line(img, (x+i, y), (x+i, y+h), color, 1)

def overlay_icon(img, icon_path, x, y, scale=0.05):
    if not os.path.exists(icon_path):
        return img
    icon = cv2.imread(icon_path, cv2.IMREAD_UNCHANGED)
    h, w = icon.shape[:2]
    icon = cv2.resize(icon, (int(w*scale), int(h*scale)))

    if icon.shape[2] == 4:
        alpha_s = icon[:, :, 3] / 255.0
        alpha_l = 1.0 - alpha_s
        for c in range(0,3):
            img[y:y+icon.shape[0], x:x+icon.shape[1], c] = (alpha_s * icon[:,:,c] +
                                                             alpha_l * img[y:y+icon.shape[0], x:x+icon.shape[1], c])
    else:
        img[y:y+icon.shape[0], x:x+icon.shape[1]] = icon
    return img

# -------------------------
# Main Loop
# -------------------------
def main():
    global frame_count, persistent_redness_counter, persistent_texture_counter, persistent_mean_counter

    cap = cv2.VideoCapture(0)
    if not cap.isOpened():
        print("Error: Cannot open camera")
        return

    while True:
        ret, frame = cap.read()
        if not ret:
            break

        frame = cv2.flip(frame, 1)
        skin_img, mask = preprocess_skin(frame)
        mean_intensity, std_intensity, redness = extract_skin_features(skin_img)
        spots = detect_spots(skin_img, mask)

        # Update logs
        mean_log.append(mean_intensity)
        texture_log.append(std_intensity)
        redness_log.append(redness)

        # Draw spots
        for (x,y,w,h) in spots:
            cv2.rectangle(frame, (x,y), (x+w, y+h), (0,0,255), 2)

        # Alerts Logic
        alerts = []
        blink = frame_count % 20 < 10
        bar_color_mean = (0,255,0)
        bar_color_texture = (0,255,0)
        bar_color_redness = (0,255,0)

        if mean_intensity < MEAN_THRESHOLD:
            persistent_mean_counter += 1
            bar_color_mean = (0,255,255) if blink else (50,50,50)
        else: persistent_mean_counter = 0

        if std_intensity > TEXTURE_THRESHOLD:
            persistent_texture_counter += 1
            bar_color_texture = (0,165,255) if blink else (50,50,50)
        else: persistent_texture_counter = 0

        if redness > REDNESS_THRESHOLD:
            persistent_redness_counter += 1
            bar_color_redness = (0,0,255) if blink else (50,50,50)
        else: persistent_redness_counter = 0

        # Persistent alerts
        if persistent_mean_counter > TREND_DURATION:
            alerts.append("Sustained Low Hydration")
        if persistent_texture_counter > TREND_DURATION:
            alerts.append("Sustained High Roughness")
        if persistent_redness_counter > TREND_DURATION:
            alerts.append("Sustained High Redness")

        # Immediate alerts
        if mean_intensity < MEAN_THRESHOLD and persistent_mean_counter <= TREND_DURATION:
            alerts.append("Low Hydration")
        if std_intensity > TEXTURE_THRESHOLD and persistent_texture_counter <= TREND_DURATION:
            alerts.append("High Roughness")
        if redness > REDNESS_THRESHOLD and persistent_redness_counter <= TREND_DURATION:
            alerts.append("High Redness")

        # Draw UI panel
        frame = draw_rounded_panel(frame, 0,0,400,180,color=(20,20,50),alpha=0.8)

        # Overlay icons
        frame = overlay_icon(frame, icon_paths["mean"], 10, 25)
        frame = overlay_icon(frame, icon_paths["texture"], 10, 55)
        frame = overlay_icon(frame, icon_paths["redness"], 10, 85)

        # Overlay labels & metrics
        font_scale = 0.7
        thickness = 2
        cv2.putText(frame, "Hydration", (50,40), cv2.FONT_HERSHEY_DUPLEX, font_scale, (255,255,255), thickness)
        cv2.putText(frame, f"{mean_intensity:.1f}", (180,40), cv2.FONT_HERSHEY_DUPLEX, font_scale, (255,255,255), thickness)

        cv2.putText(frame, "Texture", (50,70), cv2.FONT_HERSHEY_DUPLEX, font_scale, (255,255,255), thickness)
        cv2.putText(frame, f"{std_intensity:.1f}", (180,70), cv2.FONT_HERSHEY_DUPLEX, font_scale, (255,255,255), thickness)

        cv2.putText(frame, "Redness", (50,100), cv2.FONT_HERSHEY_DUPLEX, font_scale, (255,255,255), thickness)
        cv2.putText(frame, f"{redness:.1f}", (180,100), cv2.FONT_HERSHEY_DUPLEX, font_scale, (255,255,255), thickness)

        cv2.putText(frame, f"Spots: {len(spots)}", (50,130), cv2.FONT_HERSHEY_DUPLEX, font_scale, (255,255,255), thickness)

        # Draw gradient bars
        draw_gradient_bar(frame, 250,35,int(mean_intensity),10,(0,150,255),bar_color_mean)
        draw_gradient_bar(frame, 250,65,int(std_intensity*2.5),10,(0,150,255),bar_color_texture)
        draw_gradient_bar(frame, 250,95,int(redness),10,(0,150,255),bar_color_redness)

        # Display alerts with icon
        if alerts and blink:
            frame = overlay_icon(frame, icon_paths["alert"], 10,150,scale=0.03)
            cv2.putText(frame, ", ".join(alerts), (40,165), cv2.FONT_HERSHEY_DUPLEX, 0.5, (255,50,50),2)

        # Combine webcam + mask
        mask_bgr = cv2.cvtColor(mask, cv2.COLOR_GRAY2BGR)
        combined = cv2.hconcat([frame, mask_bgr])

        # Add plots
        plot_img = get_plot_image()
        plot_img = cv2.resize(plot_img, (combined.shape[1], 300))
        dashboard = cv2.vconcat([combined, plot_img])

        cv2.imshow("Smart Wearable Dashboard", dashboard)

        # CSV log
        with open(csv_file, mode='a', newline='') as file:
            writer = csv.writer(file)
            writer.writerow([time.time(), mean_intensity, std_intensity, redness, len(spots)])

        frame_count += 1
        if cv2.waitKey(1) & 0xFF == ord('q'):
            break

    cap.release()
    cv2.destroyAllWindows()

if __name__ == "__main__":
    main()
