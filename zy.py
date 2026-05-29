import os
os.environ["HF_ENDPOINT"] = "https://hf-mirror.com"

import cv2
import numpy as np
import torch
import threading
import queue
import time
import subprocess
from ultralytics import YOLO
from transformers import AutoProcessor, AutoModelForVision2Seq, BitsAndBytesConfig

# ====================== 配置区 ======================
RTSP_INPUT_URL = "rtsp://127.0.0.1:25544/input"
RTSP_OUTPUT_URL = "rtsp://127.0.0.1:25544/output"
YOLO_POSE_MODEL = "yolo11n-pose.pt"
LOCAL_VL_MODEL_PATH = "./Qwen2.5-VL-7B-Instruct"
VLM_INTERVAL_FRAMES = 60
MAX_QUEUE_SIZE = 2
DEVICE = "cuda" if torch.cuda.is_available() else "cpu"
# =====================================================

SKELETON_CONNECTIONS = [
    (0,1),(0,2),(1,3),(2,4),
    (5,6),(5,7),(7,9),(6,8),(8,10),
    (5,11),(6,12),(11,12),
    (11,13),(13,15),(12,14),(14,16)
]

frame_queue = queue.Queue(MAX_QUEUE_SIZE)
pose_queue = queue.Queue(1)
result_action = ""
result_vlm = ""
frame_count = 0
log_file = open("video_log.txt", "a", encoding="utf-8")

print("🔹 加载 YOLO11-Pose...")
pose_model = YOLO(YOLO_POSE_MODEL)

print("🔹 加载 4bit 量化版 Qwen2.5-VL-7B...")
bnb_config = BitsAndBytesConfig(
    load_in_4bit=True,
    bnb_4bit_use_double_quant=True,
    bnb_4bit_quant_type="nf4",
    bnb_4bit_compute_dtype=torch.float16
)
processor = AutoProcessor.from_pretrained(LOCAL_VL_MODEL_PATH, trust_remote_code=True)
model = AutoModelForVision2Seq.from_pretrained(
    LOCAL_VL_MODEL_PATH,
    quantization_config=bnb_config,
    device_map="auto",
    trust_remote_code=True
)
model.eval()

# ---------------------- 获取输入流的分辨率和帧率 ----------------------
def get_stream_info(url):
    cap = cv2.VideoCapture(url)
    if not cap.isOpened():
        print(f"❌ 无法打开 {url} 获取信息")
        return None, None, None
    width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    fps = cap.get(cv2.CAP_PROP_FPS)
    cap.release()
    return width, height, fps

print("🔍 获取输入流信息...")
W, H, FPS = get_stream_info(RTSP_INPUT_URL)
if W is None:
    print("❌ 无法获取视频信息，请检查推流是否已启动")
    exit(1)
print(f"✅ 输入流分辨率: {W}x{H}, 帧率: {FPS:.2f}")

# ---------------------- 推流进程（使用TCP，每帧关键帧） ----------------------
def start_rtsp_pusher():
    ffmpeg_cmd = [
        'ffmpeg', '-y',
        '-f', 'rawvideo',
        '-vcodec', 'rawvideo',
        '-pix_fmt', 'bgr24',
        '-s', f'{W}x{H}',
        '-r', str(FPS),
        '-i', '-',
        '-c:v', 'libx264',
        '-preset', 'ultrafast',
        '-tune', 'zerolatency',
        '-pix_fmt', 'yuv420p',
        '-g', '1',               # 关键帧间隔=1，每帧都是关键帧，彻底解决花屏
        '-b:v', '4M',            # 码率适当提高
        '-maxrate', '8M',
        '-bufsize', '8M',
        '-rtsp_transport', 'tcp', # 强制TCP，避免UDP丢包
        '-f', 'rtsp',
        RTSP_OUTPUT_URL
    ]
    print("🚀 启动 ffmpeg 推流命令:", " ".join(ffmpeg_cmd))
    process = subprocess.Popen(ffmpeg_cmd, stdin=subprocess.PIPE, stderr=subprocess.PIPE)
    return process

# ---------------------- 1. 视频读取线程 ----------------------
def capture_thread():
    cap = cv2.VideoCapture(RTSP_INPUT_URL)
    if not cap.isOpened():
        print(f"❌ 无法打开视频流 {RTSP_INPUT_URL}")
        return
    print("✅ 原始视频流已连接")
    while True:
        ret, frame = cap.read()
        if not ret:
            print("⚠️ 读取帧失败，尝试重新连接...")
            cap.release()
            time.sleep(1)
            cap = cv2.VideoCapture(RTSP_INPUT_URL)
            continue
        if not frame_queue.full():
            frame_queue.put(frame)
        # 不加 sleep，让读取尽量快
    cap.release()

# ---------------------- 2. 姿态检测 + 推流线程 ----------------------
def pose_and_push_thread():
    global frame_count
    pusher = start_rtsp_pusher()
    print("✅ RTSP 推流进程已启动")

    while True:
        if not frame_queue.empty():
            frame = frame_queue.get()
            frame_count += 1
            results = pose_model(frame, verbose=False)
            overlay = frame.copy()
            H, W_frame = frame.shape[:2]
            mask = np.zeros((H, W_frame), dtype=np.uint8)

            for res in results:
                if res.keypoints is not None and res.keypoints.xy is not None and len(res.keypoints.xy) > 0:
                    keypoints = res.keypoints.xy[0].cpu().numpy()
                else:
                    keypoints = []
                if res.boxes is not None and res.boxes.xyxy is not None and len(res.boxes.xyxy) > 0:
                    boxes = res.boxes.xyxy[0].cpu().numpy()
                else:
                    boxes = []

                if len(boxes) > 0:
                    x1, y1, x2, y2 = map(int, boxes)
                    cv2.rectangle(mask, (x1, y1), (x2, y2), 255, -1)

                for (s, e) in SKELETON_CONNECTIONS:
                    if s < len(keypoints) and e < len(keypoints):
                        xs, ys = keypoints[s]
                        xe, ye = keypoints[e]
                        if xs > 0 and ys > 0 and xe > 0 and ye > 0:
                            cv2.line(overlay, (int(xs), int(ys)), (int(xe), int(ye)), (0,255,0), 3)
                for x, y in keypoints:
                    if x > 0 and y > 0:
                        cv2.circle(overlay, (int(x), int(y)), 5, (0,0,255), -1)

            # 人物区域灰度化（可选）
            gray = cv2.cvtColor(overlay, cv2.COLOR_BGR2GRAY)
            gray = cv2.cvtColor(gray, cv2.COLOR_GRAY2BGR)
            mask_3 = cv2.merge([mask, mask, mask])
            frame_final = np.where(mask_3 == 255, gray, overlay)

            # 添加文字
            cv2.putText(frame_final, f"Frame: {frame_count}", (20, 40), cv2.FONT_HERSHEY_SIMPLEX, 1, (255,255,255), 2)
            cv2.putText(frame_final, f"Action: {result_action}", (20, 80), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0,255,255), 2)
            cv2.putText(frame_final, f"VLM: {result_vlm}", (20, 120), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255,0,255), 2)

            # 推流
            try:
                pusher.stdin.write(frame_final.tobytes())
            except (BrokenPipeError, AttributeError) as e:
                print(f"推流进程断开，尝试重启... {e}")
                pusher = start_rtsp_pusher()
                # 丢掉这一帧，避免阻塞
                continue

            # 放入本地显示队列
            if not pose_queue.full():
                pose_queue.put((frame_final, frame_count))

        time.sleep(0.001)  # 稍微让步

# ---------------------- 3. VLM 分析线程 ----------------------
def local_vlm_infer(frame):
    try:
        messages = [{"role": "user", "content": [{"type": "image"}, {"type": "text", "text": "用一句话描述人物动作：站立、行走、举手、握手、坐下、弯腰"}]}]
        text = processor.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
        inputs = processor(text=[text], images=[frame], return_tensors="pt").to(DEVICE)
        with torch.no_grad():
            outputs = model.generate(**inputs, max_new_tokens=128, temperature=0.1)
        return processor.decode(outputs[0], skip_special_tokens=True).strip()
    except Exception as e:
        return f"分析失败：{str(e)}"

def vlm_thread():
    global result_action, result_vlm
    while True:
        if not pose_queue.empty():
            frame, cnt = pose_queue.queue[0]
            if cnt % VLM_INTERVAL_FRAMES == 0:
                res = local_vlm_infer(frame)
                result_action = res
                result_vlm = res
                log_file.write(f"[Frame {cnt}]\n{res}\n\n")
                log_file.flush()
        time.sleep(0.05)

# ---------------------- 4. 本地显示主程序 ----------------------
if __name__ == "__main__":
    threading.Thread(target=capture_thread, daemon=True).start()
    threading.Thread(target=pose_and_push_thread, daemon=True).start()
    threading.Thread(target=vlm_thread, daemon=True).start()

    gray_mode = False
    print("✅ 所有线程已启动")
    print(f"📺 本地窗口显示处理结果，按 q 退出，g 切换灰度")
    print(f"📡 处理后的视频流正在推送到: {RTSP_OUTPUT_URL} (TCP + 每帧关键帧)")

    while True:
        if not pose_queue.empty():
            frame, cnt = pose_queue.get()
            show_frame = frame.copy()
            if gray_mode:
                show_frame = cv2.cvtColor(show_frame, cv2.COLOR_BGR2GRAY)
                show_frame = cv2.cvtColor(show_frame, cv2.COLOR_GRAY2BGR)
            cv2.imshow("Skeleton + Qwen2.5-VL (Pushing to RTSP)", show_frame)

        key = cv2.waitKey(1) & 0xFF
        if key == ord('q'):
            break
        if key == ord('g'):
            gray_mode = not gray_mode

    cv2.destroyAllWindows()
    log_file.close()