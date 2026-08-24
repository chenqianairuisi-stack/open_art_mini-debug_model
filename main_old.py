'''
@brief OpenMV 视觉识别与主控串口通信协议总结

一、通用帧结构格式 (Standard Frame Structure):
[包头1:0xAA] [包头2:0x55] [消息类型(Type)] [负载长度(Len)] [负载数据(Payload...)] [校验和(Sum)]
    - 帧头固定：0xAA 0x55
    - 消息类型定义：
        - 0x30: [主控 -> 视觉] 下发识别请求 (CMD_RECOG_START)
        - 0x40: [视觉 -> 主控] 拍照完毕确认 (ACK_CAPTURE_DONE)
        - 0x41: [视觉 -> 主控] 识别结果上报 (ACK_RESULT)
    - 校验和计算：Checksum = (Type + Len + SUM(Payload)) & 0xFF

二、核心识别逻辑 (Core Logic):
1. 监听触发：主循环只做预览与串口解析，收到 0x30 后等待 1 秒再抓取一帧。
2. 快速回执：拍完首帧马上回 0x40，主控无需等推理就能前往下一个目的地。
3. 后台推理：识别任务每次主循环只推理一帧，不阻塞串口解析。
4. 上报条件：当且仅当连续 2 帧分类结果一致时上报 0x41；超过 30 帧仍不稳定则放弃本次任务。
5. 模型切换：根据指令 Payload[1] 选择模型。
            - Payload[1] == 1 (箱子): 识别箱子上方的人物 -> person_model.tflite
            - Payload[1] == 0 (目标): 识别地面的数字   -> number_model.tflite

三、硬件参数 (Hardware Specs):
    - 分辨率：QVGA (320x240)
    - 曝光：手动控制 (1050)，增益/白平衡锁定，抑制动态模糊与色偏。
    - 通信：UART 2, 波特率 115200。
    - 无任何 print 输出，避免 IDE 回传占用帧率。
'''
# 初始化
import sensor
import tf
import gc
import os
import time
from machine import UART

uart = UART(2, baudrate=115200)

REQUIRED_STABLE_FRAMES = 2      # 连续多少帧结果一致才上报
MAX_RECOGNITION_FRAMES = 10     # 单次任务最多推理多少帧
RECOGNITION_ROI = (42, 9, 237, 208)
CAPTURE_DELAY_MS = 100         # 收到主控信号后等待 0.1 秒再拍照

# 文件名仅使用 ASCII 字符，确保在 OpenMV SD 卡上可读。
PERSON_LABELS = (
    "mickey_mouse",
    "pikachu",
    "spongebob_squarepants",
    "pleasant_sheep",
    "donald_duck",
    "nezha",
    "big_head_son",
    "gg_bond",
    "calabash_brothers",
    "grey_wolf",
)
NUMBER_LABELS = ("0", "1", "2", "3", "4", "5", "6", "7", "8", "9")
SD_REPLAY_DIR = "/sd/recognition"
save_sequence = 0

# 摄像头感光元件初始化
sensor.reset()
sensor.set_pixformat(sensor.RGB565)
sensor.set_framesize(sensor.QVGA)
sensor.skip_frames(time=500)
sensor.set_auto_exposure(False, 1050)
sensor.set_auto_gain(False)
sensor.set_auto_whitebal(False)

# 模型对象选择--人物--数字
# 分开 try：任一模型加载失败不影响另一个，另一路识别仍可正常工作
net_person = None
net_number = None

try:
    net_person = tf.load("person_model.tflite", load_to_fb=True)
except Exception:
    try:
# 当前 SD 卡中包含这个较新的文件名。
        net_person = tf.load("person_model_new.tflite", load_to_fb=True)
    except Exception:
        net_person = None

try:
    net_number = tf.load("number_model.tflite", load_to_fb=True)
except Exception:
    net_number = None


def ensure_replay_dir():
    try:
        os.stat(SD_REPLAY_DIR)
        return True
    except OSError:
        try:
            os.mkdir(SD_REPLAY_DIR)
            return True
        except OSError:
            return False


def result_label(is_person, semantic_id):
    labels = PERSON_LABELS if is_person else NUMBER_LABELS
    if 0 <= semantic_id < len(labels):
        return labels[semantic_id]
    return "class_%d" % semantic_id


def save_recognition_image(image, eid, is_person, semantic_id):
    global save_sequence

    if not ensure_replay_dir():
        return

    save_sequence = (save_sequence + 1) % 1000000
    kind = "person" if is_person else "number"
    label = result_label(is_person, semantic_id)
    filename = (
        "%s/eid_%d_%s_%s_id%d_t%d_%d.jpg"
        % (
            SD_REPLAY_DIR,
            eid,
            kind,
            label,
            semantic_id,
            time.ticks_ms(),
            save_sequence,
        )
    )
    try:
        image.save(filename, quality=90)
    except Exception:
# SD 卡已满或缺失都不能阻止 UART 结果数据包发送。
        pass


def send_packet(msg_type, payload):
    """封装并发送标准协议数据包"""
    length = len(payload)
    packet = bytearray([0xAA, 0x55, msg_type, length])
    packet.extend(payload)
    packet.append((msg_type + length + sum(payload)) & 0xFF)
    uart.write(packet)


recognition_task = None


def start_recognition(eid, is_box):
    """
    @brief 响应 0x30：等待 1 秒后拍照，再回执 0x40，推理留给主循环慢慢做
    @param eid: 实体ID
    @param is_box: 1代表箱子(对应person), 0代表目标点(对应number)
    """
    global recognition_task

    if is_box == 1:
        curr_net = net_person
    else:
        curr_net = net_number

    # 主控信号到达后先等待设备稳定，再按原流程拍照、回执和识别
    time.sleep_ms(CAPTURE_DELAY_MS)
    first_img = sensor.snapshot()
    send_packet(0x40, bytearray([eid]))

    if not curr_net:
        # 模型不可用：回执已发出，主控可以继续跑，本次不再上报结果
        recognition_task = None
        return

    recognition_task = {
        "eid": eid,
        "net": curr_net,
        "is_person": is_box == 1,
        "image": first_img,   # 首帧复用拍照结果，之后取实时帧
        "frame_count": 0,
        "last_id": None,
        "stable_count": 0,
    }


def process_recognition_frame():
    """每次主循环只推理识别任务的一帧"""
    global recognition_task

    task = recognition_task

    img = task["image"]
    if img is None:
        img = sensor.snapshot()
    task["image"] = None

    semantic_id = None
    try:
        objs = tf.classify(task["net"], img, roi=RECOGNITION_ROI)
        if objs:
            scores = objs[0].output()
            if len(scores) > 0:
                semantic_id = scores.index(max(scores))
    except Exception:
        semantic_id = None

    task["frame_count"] += 1

    if semantic_id is None:
        # 空结果或推理异常，打断连续计数
        task["last_id"] = None
        task["stable_count"] = 0
    elif semantic_id == task["last_id"]:
        task["stable_count"] += 1
    else:
        task["last_id"] = semantic_id
        task["stable_count"] = 1

    if task["stable_count"] >= REQUIRED_STABLE_FRAMES:
        # 连续两帧一致，上报一次后结束任务
        save_recognition_image(
            img,
            task["eid"],
            task["is_person"],
            semantic_id,
        )
        send_packet(0x41, bytearray([task["eid"], semantic_id & 0xFF]))
        recognition_task = None
        gc.collect()
    elif task["frame_count"] >= MAX_RECOGNITION_FRAMES:
        # 始终不稳定，放弃本次任务，不上报结果
        recognition_task = None
        gc.collect()


# 串口协议解析状态机
state = 0
msg_type = 0
payload_len = 0
payload_data = bytearray()

while True:
    if uart.any():
        data = uart.read(uart.any())
        for char in data:
            if state == 0 and char == 0xAA:
                state = 1
            elif state == 1 and char == 0x55:
                state = 2
            elif state == 2:
                msg_type = char
                state = 3
            elif state == 3:
                payload_len = char
                payload_data = bytearray()
                state = 4 if payload_len > 0 else 5
            elif state == 4:
                payload_data.append(char)
                if len(payload_data) >= payload_len:
                    state = 5
            elif state == 5:
                # 收到行动指令 0x30 [EID, Mode]
                if msg_type == 0x30 and len(payload_data) >= 2:
                    start_recognition(payload_data[0], payload_data[1])
                state = 0
            else:
                state = 0

    if recognition_task is not None:
        process_recognition_frame()
    else:
        # 空闲时保持出图，维持 OpenMV IDE 预览
        sensor.snapshot()
