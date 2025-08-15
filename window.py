import tkinter as tk
from tkinter import filedialog
import cv2
from PIL import Image
import os
import convert 
def process_video(video_path):
    cap = cv2.VideoCapture(video_path)
    frames = []
    while True:
        ret, frame = cap.read()
        if not ret:
            break
        frames.append(frame)
    cap.release()
    # 假设直接保存第一帧
#    Image.fromarray(cv2.cvtColor(frames[0], cv2.COLOR_BGR2RGB)).save("output.png")
#    print("长截图已生成 output.png")
    convert.video2picture(video_path)

root = tk.Tk()
root.withdraw()  # 不显示主窗口
file_path = filedialog.askopenfilename(title="选择视频文件", filetypes=[("MP4 视频", "*.mp4")])
if file_path:
    process_video(file_path)
