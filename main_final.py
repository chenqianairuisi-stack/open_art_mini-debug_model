"""
ART2 OpenMV 识别程序。

请求帧：
    [0xAA, 0x55, type, len, payload..., checksum]
    checksum = (type + len + sum(payload)) & 0xFF

类型 0x30、长度 3：
    [entity_id, x, y] 箱子人物

类型 0x30、长度 9：
    [id0, x0, y0, id1, x1, y1, id2, x2, y2]目标数字
    目标槽位只有在 ID 为 0xFF 时才为空。相对位置 (x, y) 会选择下面 13 个
    数字识别状态之一；entity_id 只会原样写入匹配的结果帧。

每个有效请求都会在采集后收到确认：
    type 0x40, payload [0x00]

随后每个请求实体都会收到自己的结果帧：
    type 0x41, payload [entity_id, semantic_id]
"""

import sensor
import image
import tf
import gc
import math
import os
import time
from machine import UART


# -----------------------------------------------------------------------------
# 硬件与协议
# -----------------------------------------------------------------------------

UART_ID = 2
UART_BAUDRATE = 115200

FRAME_HEAD_1 = 0xAA
FRAME_HEAD_2 = 0x55
CMD_RECOGNIZE = 0x30
ACK_REQUEST = 0x40
RESULT_RECOGNITION = 0x41
BOX_PAYLOAD_LEN = 3
TARGET_PAYLOAD_LEN = 9
EMPTY_TARGET_ID = 0xFF
UART_FRAME_TIMEOUT_MS = 80
UART_REQUEST_LOG_PATH = "/sd/art2_uart_requests.log"
UART_SD_LOG_ENABLED = False
UART_TX_COMPLETE_TIMEOUT_MS = 20
UART_TX_FAILURE_LIMIT = 3
UART_TX_FAILURE_WINDOW_MS = 600
UART_TX_RESYNC_GAP_MS = 120
UART_FRAME_COPY_COUNT = 2
PENDING_REQUEST_LIMIT = 3
FRESH_CAPTURE_DISCARD_FRAMES = 1
# 保持应用层结果重发关闭。send_packet() 已在控制器 250 毫秒批次间隔保护期间
# 发送两个物理副本。
UART_RESULT_REPEAT_COUNT = 1
# 成功发送实体结果之间只保留很短的间隔。
UART_REPEAT_GAP_MS = 5

# Vision.cpp 要求 ACK 负载恰好包含一个字节。新的 ART2 协议将该字节定义为 0。
ACK_PAYLOAD = bytearray([0x00])
# 一次控制器请求对应一次 UART 事务。控制器不请求多帧投票：收到 ACK 后，
# 它会为每个实体等待一个 0x41 帧。
# 每次请求限制为单个推理帧，避免失败或过期帧让控制器一直停留在
# WAIT_ART2_CAPTURE 状态。
MAX_RECOGNITION_FRAMES = 1
PERSON_STABLE_FRAMES = 1
NUMBER_STABLE_FRAMES = 1
CAPTURE_DELAY_MS = 0
# 控制器没有失败结果数据包，并且会为每个请求实体等待一个 0x41 帧，
# 因此耗尽重试次数的任务仍必须返回合法类别。
TIMEOUT_SEMANTIC_ID = 0

uart = UART(UART_ID, baudrate=UART_BAUDRATE)


# -----------------------------------------------------------------------------
# 摄像头与模型
# -----------------------------------------------------------------------------

# 这是 model_debug _person.py 使用的精确 ROI。
PERSON_ROI = (32, 13, 258, 204)

# 这些状态 ID 和 ROI 与 model_debug_number.py 保持同步。
STATE_SINGLE_2 = 0
STATE_SINGLE_4 = 1
STATE_SINGLE_5 = 2
STATE_SINGLE_6 = 3
STATE_SINGLE_8 = 4
STATE_MULTI_45 = 5
STATE_MULTI_56 = 6
STATE_MULTI_15 = 7
STATE_MULTI_35 = 8
STATE_MULTI_456 = 9
STATE_MULTI_135 = 10
STATE_MULTI_345 = 11
STATE_MULTI_156 = 12
SINGLE_STATES = (
    STATE_SINGLE_2, STATE_SINGLE_4, STATE_SINGLE_5,
    STATE_SINGLE_6, STATE_SINGLE_8,
)
MULTI_STATES = (
    STATE_MULTI_45, STATE_MULTI_56, STATE_MULTI_15, STATE_MULTI_35,
    STATE_MULTI_456, STATE_MULTI_135, STATE_MULTI_345, STATE_MULTI_156,
)

# 类似数字键盘的位置编号描述摄像头坐标中的目标布局：
#   y=1：1 2 3，y=2：4 5 6，y=3：7 8 9，x=-1/0/1 从左到右排列。
# 控制器的 entity_id 与此布局无关，仅用于回传识别结果。
NUMBER_STATE_BY_POSITIONS = {
    (2,): STATE_SINGLE_2,
    (4,): STATE_SINGLE_4,
    (5,): STATE_SINGLE_5,
    (6,): STATE_SINGLE_6,
    (8,): STATE_SINGLE_8,
    (4, 5): STATE_MULTI_45,
    (5, 6): STATE_MULTI_56,
    (1, 5): STATE_MULTI_15,
    (3, 5): STATE_MULTI_35,
    (4, 5, 6): STATE_MULTI_456,
    (1, 3, 5): STATE_MULTI_135,
    (3, 4, 5): STATE_MULTI_345,
    (1, 5, 6): STATE_MULTI_156,
}

OUTER_ROI = (21, 11, 286, 206)
SINGLE_2_ROI = (41, 10, 250, 208)
SINGLE_4_ROI = (114, 64, 106, 108)
SINGLE_5_ROI = (122, 75, 88, 87)
SINGLE_LEFT_ROI = (33, 11, 114, 206)
SINGLE_RIGHT_ROI = (166, 11, 129, 206)

MULTI_FORBIDDEN_45 = ((20, 10, 97, 208), (285, 12, 23, 205))
MULTI_FORBIDDEN_56 = ((20, 10, 24, 208), (206, 14, 101, 204))
MULTI_FORBIDDEN_15 = ((20, 10, 106, 208), (261, 11, 47, 208))
MULTI_FORBIDDEN_35 = ((21, 10, 63, 208), (202, 13, 106, 204))
MULTI_FORBIDDEN_456 = ((22, 8, 20, 210), (285, 12, 23, 205))
MULTI_FORBIDDEN_135 = ((20, 10, 60, 208), (258, 14, 48, 205))
MULTI_FORBIDDEN_345 = ((21, 9, 56, 209), (284, 11, 24, 207))
MULTI_FORBIDDEN_156 = ((22, 13, 25, 205), (258, 14, 48, 205))

SINGLE_ROI_BY_STATE = {
    STATE_SINGLE_2: SINGLE_2_ROI,
    STATE_SINGLE_4: SINGLE_RIGHT_ROI,
    STATE_SINGLE_5: SINGLE_4_ROI,
    STATE_SINGLE_6: SINGLE_LEFT_ROI,
    STATE_SINGLE_8: SINGLE_5_ROI,
}
MULTI_FORBIDDEN_BY_STATE = {
    STATE_MULTI_45: MULTI_FORBIDDEN_45,
    STATE_MULTI_56: MULTI_FORBIDDEN_56,
    STATE_MULTI_15: MULTI_FORBIDDEN_15,
    STATE_MULTI_35: MULTI_FORBIDDEN_35,
    STATE_MULTI_456: MULTI_FORBIDDEN_456,
    STATE_MULTI_135: MULTI_FORBIDDEN_135,
    STATE_MULTI_345: MULTI_FORBIDDEN_345,
    STATE_MULTI_156: MULTI_FORBIDDEN_156,
}

SCAN_ROI = OUTER_ROI

NUMBER_LABELS = ("0", "1", "2", "3", "4", "5", "6", "7", "8", "9")
MODEL_INPUT_SIZE = 96
MAX_MULTI_TARGETS = 3

# 摄像头图像相对于真实场景是水平镜像的。
# 因此多目标框必须按图像从右到左的顺序读取。
SCAN_RIGHT_TO_LEFT = True

SINGLE_CROP_ASPECT = 1.10
SINGLE_CROP_HEIGHT_SCALE = 2.20
SINGLE_CROP_SIDE_MARGIN = 8
FAR_TARGET_HEIGHT_RATIO = 0.28
NEAR_TARGET_HEIGHT_RATIO = 0.85
NEAR_DIGIT_FILL_RATIO = 0.70
NEAR_CROP_ASPECT = 1.10
MEDIUM_ONE_MAX_ASPECT = 0.62
MEDIUM_ONE_MAX_WIDTH_RATIO = 0.30
MEDIUM_ONE_CONFIDENCE = 0.95
FAR_ONE_MAX_WRONG_CONFIDENCE = 0.80
FAR_ONE_CONFIDENCE = 0.90
FAR_ONE_DARK_RGB_MAX = 120
FAR_ONE_MIN_ROW_COVERAGE = 0.60
FAR_ONE_MAX_CENTRAL_SPAN_RATIO = 0.40
FAR_ONE_MAX_CENTER_DRIFT_RATIO = 0.20
SINGLE_MIN_DIGIT_HEIGHT_RATIO = 0.15
# 超近目标可能被 ROI 上下边界截断成整高连通域，因此允许等于 ROI 高度。
# 贯穿整高的窄边线仍由 is_structure_edge_line() 单独过滤。
SINGLE_MAX_DIGIT_HEIGHT_RATIO = 1.00
SINGLE_CENTER_X_LIMIT_RATIO = 0.25
SINGLE_CENTER_Y_LIMIT_RATIO = 0.30

DARK_THRESHOLDS = (
    (0, 45, -25, 25, -25, 25),
    (0, 60, -30, 30, -30, 30),
    (0, 75, -35, 35, -35, 35),
)
MIN_PIXELS = 80
MIN_AR = 0.04
MAX_AR = 0.95
EDGE_LINE_MIN_HEIGHT_RATIO = 0.95
EDGE_LINE_MAX_WIDTH = 10
EDGE_LINE_MAX_WIDTH_RATIO = 0.06
MERGE_X_OVERLAP = 0.45
MERGE_Y_OVERLAP = 0.35
MAX_DIGIT_INK_DENSITY = 0.72
DIGIT_BACKGROUND_GAP = 3
DIGIT_BACKGROUND_BAND = 4
DIGIT_BACKGROUND_MIN_L = 55
DIGIT_BACKGROUND_MIN_BRIGHT_SIDES = 2

PLATE_THRESHOLDS = (
    (60, 100, -20, 20, -25, 25),
    (48, 100, -28, 28, -32, 32),
)
PLATE_MIN_W = 120
PLATE_MIN_H = 55
PLATE_X_STRIDE = 8
PLATE_Y_STRIDE = 8
DIGIT_X_STRIDE = 2
DIGIT_Y_STRIDE = 2
DIGIT_MIN_HEIGHT_RATIO = 0.30
MULTI_MIN_DIGIT_HEIGHT = 18
ROW_MIN_Y_OVERLAP = 0.45
ROW_MIN_HEIGHT_RATIO = 0.35
CROP_PAD_RATIO = 0.16
CROP_WIDTH_HEIGHT_RATIO = 0.85
PERSPECTIVE_HEIGHT_RATIO = 1.40
PERSPECTIVE_ROW_SPAN_RATIO = 1.20
EXPECT_MIN = 1
MULTI_CANVAS_GROW_STEP = 16

BOX_TRACK_ALPHA = 0.35
BOX_TRACK_MAX_CENTER_JUMP = 24
BOX_TRACK_HOLD_FRAMES = 2
BOX_TRACK_PAD_MIN = 2
BOX_TRACK_PAD_MAX = 6

# 导入的数字辅助函数保留了可选的调试绘图支持。
# 集成程序中关闭该功能，避免在识别帧上绘制标注。
DRAW_FORBIDDEN = False
FORBIDDEN_COLOR = (255, 0, 0)
FORBIDDEN_THICKNESS = 2
# 可选调试辅助函数的默认值；数字任务会将各状态对应的禁用区域
# 直接传给识别函数。
multi_state = False
active_multi_forbidden = ()

# -----------------------------------------------------------------------------
# 识别结果存储
# -----------------------------------------------------------------------------

# 有意关闭结果存储。识别只通过 UART 通信，不创建文件、目录或延迟磁盘写入状态。

def initialize_camera_pipeline(settle_ms):
    """在请求驱动的采集开始前配置一次传感器。"""
    sensor.reset()
    sensor.set_pixformat(sensor.RGB565)
    sensor.set_framesize(sensor.QVGA)
    sensor.set_auto_exposure(False, 1050)
    sensor.set_auto_gain(False)
    sensor.set_auto_whitebal(False)
    sensor.skip_frames(time=settle_ms)

    try:
        buffer_count = sensor.get_framebuffers()
    except Exception:
        buffer_count = -1
    return buffer_count


initial_camera_framebuffers = initialize_camera_pipeline(500)

net_person = None
net_number = None
active_model_kind = None

PERSON_MODEL_PATHS = ("person_model.tflite", "person_model_new.tflite")
NUMBER_MODEL_PATHS = ("number_model.tflite",)


def load_persistent_model(paths):
    """加载一个常驻模型，同时不占用摄像头帧缓冲区槽位。"""
    for path in paths:
        try:
            return tf.load(path, load_to_fb=False)
        except Exception:
            pass
    return None


def unload_task_model():
    """保持常驻模型，只回收任务本地的堆对象。"""
    global active_model_kind

    active_model_kind = None
    gc.collect()


def load_task_model(kind):
    """选择启动时加载的模型，不改变帧缓冲区分配。"""
    global active_model_kind

    model = net_person if kind == "person" else net_number
    if model is None:
        return False
    active_model_kind = kind
    return True


# 保持两个模型常驻，避免识别在摄像头事务之间分配或释放模型内存。
# 由堆支持的模型可以在 sensor.reset() 后继续存在。
net_person = load_persistent_model(PERSON_MODEL_PATHS)
net_number = load_persistent_model(NUMBER_MODEL_PATHS)


# 使用一个可复用画布，避免每个多目标帧进行三次大块内存分配。
multi_digit_canvas = None
multi_canvas_width = 0
multi_canvas_height = 0


def release_multi_canvas():
    """切换到方框/人物任务时释放数字任务画布。"""
    global multi_digit_canvas
    global multi_canvas_width
    global multi_canvas_height
    multi_digit_canvas = None
    multi_canvas_width = 0
    multi_canvas_height = 0
    gc.collect()


# -----------------------------------------------------------------------------
# 数字识别辅助函数，与 model_debug_number.py 保持同步
# -----------------------------------------------------------------------------

def prediction_from_logits(scores):
    """
    把模型原始输出转换为“类别下标 + Softmax 置信度”。

    scores 是模型对 0～9 十个类别给出的原始分数。先减去最大值再计算指数，
    可以避免较大的模型分数让指数运算溢出。返回值中的类别下标仍对应
    NUMBER_LABELS，置信度范围为 0～1。
    """
    # 最大分数对应当前帧最可能的数字类别。
    best_logit = max(scores)
    best_index = scores.index(best_logit)
    # 使用“减最大值”的等价 Softmax 写法，保证指数值不会过大。
    denominator = 0.0
    for score in scores:
        denominator += math.exp(score - best_logit)
    return best_index, 1.0 / denominator


def find_single_digit_box(img, search_roi):
    """
    在单目标绿色搜索区域内查找最可能属于数字的黑色连通域。

    处理顺序：
    1. 使用 DARK_THRESHOLDS 从严到宽查找深色连通域。
    2. 根据高度、宽度过滤过小噪点和过大的背景区域。
    3. 要求候选中心靠近绿色 ROI 中央，排除左右墙体。
    4. 使用“黑色像素数 × 高度 × 中心权重”评分，选择最高分候选。

    返回 (x, y, width, height)；没有合格候选时返回 None。
    """
    search_x, search_y, search_w, search_h = search_roi
    # 单目标在场景中位于中央，后面用这个中心点过滤背景。
    roi_center_x = search_x + search_w // 2
    roi_center_y = search_y + search_h // 2
    if (isinstance(search_roi, (tuple, list)) and search_roi and
            isinstance(search_roi[0], (tuple, list))):
        search_rois = search_roi
    else:
        search_rois = (search_roi,)

    best = None
    best_score = 0.0

    # 严格阈值优先；严格阈值找到目标后就不再尝试更宽松的阈值。
    for threshold in DARK_THRESHOLDS:
        blobs = img.find_blobs(
            (threshold,),
            roi=search_roi,
            pixels_threshold=40,
            area_threshold=40,
            merge=True,
            margin=2,
        )
        for blob in blobs:
            x = blob.x()
            y = blob.y()
            width = blob.w()
            height = blob.h()
            # 高度范围同时兼容远距离小数字和超近距离大数字。
            if (height < search_h * SINGLE_MIN_DIGIT_HEIGHT_RATIO or
                    height > search_h * SINGLE_MAX_DIGIT_HEIGHT_RATIO):
                continue
            # 宽度不足 3 像素通常是噪声；过宽区域通常不是单个数字。
            if width < 3 or width > search_w * 0.82:
                continue
            if is_structure_edge_line(img, (x, y, width, height), search_h, search_w):
                continue

            center_x = x + width // 2
            center_y = y + height // 2
            # 远距离数字变小时，面积较大的左右墙体容易抢占最高分，
            # 因此先用中心位置做硬过滤，再计算候选评分。
            if abs(center_x - roi_center_x) > search_w * SINGLE_CENTER_X_LIMIT_RATIO:
                continue
            if abs(center_y - roi_center_y) > search_h * SINGLE_CENTER_Y_LIMIT_RATIO:
                continue
            # 候选越靠近绿色 ROI 中央，center_weight 越接近 1。
            distance_x = abs(center_x - roi_center_x) / float(search_w)
            distance_y = abs(center_y - roi_center_y) / float(search_h)
            center_weight = 1.0 / (1.0 + distance_x + distance_y)
            # 像素多且高度大的中央连通域更可能是真正的数字笔画。
            score = blob.pixels() * height * center_weight
            if score > best_score:
                best = (x, y, width, height)
                best_score = score

        # 找到候选后保留当前更严格的阈值结果，避免宽阈值引入额外背景。
        if best is not None:
            break

    return best


def is_far_one_shape(img, digit_box):
    """
    判断远距离笔画是否具有数字 1 的“稳定单竖线”结构。

    这个函数不会单独决定所有远距离数字。主循环只在模型低置信度输出 8 时
    调用它，用于修正已知的 1 -> 8 误判。

    检查方法：
    1. 忽略笔画框顶部和底部各 20%，避开数字 1 的横向顶帽与底脚。
    2. 对中间 60% 逐行寻找第一个和最后一个深色像素。
    3. 数字 1 的每行跨度较窄，且竖线中心随高度变化很小。
    4. 数字 8 有左右双边，行跨度会很大；数字 7 的斜线中心会明显漂移。
    """
    x, y, width, height = digit_box
    # 尺寸过小时无法可靠分析内部结构，直接放弃规则纠正。
    if width < 3 or height < 5:
        return False

    # 只采样中段 60%，避免顶帽、底脚影响数字 1 的竖线宽度。
    start_y = y + height // 5
    end_y = y + (height * 4) // 5
    sampled_rows = end_y - start_y
    valid_rows = 0
    span_total = 0.0
    minimum_center = x + width
    maximum_center = x

    # 逐行统计深色笔画的横向跨度和中心位置。
    for row_y in range(start_y, end_y):
        first_dark = -1
        last_dark = -1
        for column_x in range(x, x + width):
            pixel = img.get_pixel(column_x, row_y)
            # RGB 三通道都较低才算深色，避免把蓝色背景当成黑色笔画。
            if (pixel is not None and
                    pixel[0] <= FAR_ONE_DARK_RGB_MAX and
                    pixel[1] <= FAR_ONE_DARK_RGB_MAX and
                    pixel[2] <= FAR_ONE_DARK_RGB_MAX):
                if first_dark < 0:
                    first_dark = column_x
                last_dark = column_x

        if first_dark >= 0:
            valid_rows += 1
            span_total += last_dark - first_dark + 1
            # 保存每一行笔画的横向中心，用于检测斜向漂移。
            row_center = (first_dark + last_dark) * 0.5
            minimum_center = min(minimum_center, row_center)
            maximum_center = max(maximum_center, row_center)

    # 没有采样行，或有效行覆盖率不足时，不做任何类别纠正。
    if sampled_rows <= 0:
        return False
    if valid_rows < sampled_rows * FAR_ONE_MIN_ROW_COVERAGE:
        return False

    # 平均跨度用于区分单竖线和左右双边；中心漂移用于排除斜线。
    average_span_ratio = span_total / float(valid_rows * width)
    center_drift_ratio = (maximum_center - minimum_center) / float(width)
    return (
        average_span_ratio <= FAR_ONE_MAX_CENTRAL_SPAN_RATIO and
        center_drift_ratio <= FAR_ONE_MAX_CENTER_DRIFT_RATIO
    )


def single_model_roi(digit_box, search_roi, image_width, image_height):
    """
    根据远距离数字笔画生成隐藏模型裁剪框。

    裁剪框以笔画中心为中心，高度约为笔画高度的 2.20 倍，宽度约为高度的
    1.10 倍。宽度还必须覆盖数字本身和左右余量。最终坐标被限制在绿色 ROI
    与图像边界之内，因此不会出现负坐标或越界。
    """
    x, y, width, height = digit_box
    search_x, search_y, search_w, search_h = search_roi
    # 最小宽度保证任何横向笔画都不会被裁掉。
    minimum_width = width + SINGLE_CROP_SIDE_MARGIN
    # 先按目标比例放大上下文，再保证至少比原笔画高 12 像素。
    crop_h = int(max(height * SINGLE_CROP_HEIGHT_SCALE, height + 12))
    # 如果数字本身较宽，则继续增大高度，尽量维持设定宽高比。
    crop_h = max(crop_h, int(minimum_width / SINGLE_CROP_ASPECT))
    crop_h = min(crop_h, search_h, image_height)
    crop_w = max(int(crop_h * SINGLE_CROP_ASPECT), minimum_width)
    crop_w = min(crop_w, search_w, image_width)

    # 以黑色笔画中心生成裁剪框，然后把框夹在绿色 ROI 内。
    center_x = x + width // 2
    center_y = y + height // 2
    crop_x = center_x - crop_w // 2
    crop_y = center_y - crop_h // 2
    crop_x = max(search_x, min(crop_x, search_x + search_w - crop_w))
    crop_y = max(search_y, min(crop_y, search_y + search_h - crop_h))
    return (crop_x, crop_y, crop_w, crop_h)


def classify_far_single_target(img, digit_box, search_roi):
    """
    识别一个远距离单目标，并返回十个类别的原始模型分数。

    远距离数字在完整绿色 ROI 中占比太小，因此先按照 single_model_roi()
    生成紧凑裁剪，再用双线性插值缩放为 96×96。这里返回原始分数而不是
    最终类别，是为了让主循环先完成 Softmax，再决定是否检查 1 -> 8 误判。
    """
    # 计算隐藏裁剪区域；该区域只用于推理，不会画到 IDE 画面上。
    model_roi = single_model_roi(
        digit_box, search_roi, img.width(), img.height())
    # 复制原始图像中的干净区域，保证绿色框和文字不会进入模型输入。
    source = img.copy(roi=model_roi)
    # 模型固定要求 96×96 RGB565 输入。
    model_input = image.Image(MODEL_INPUT_SIZE, MODEL_INPUT_SIZE, sensor.RGB565)
    model_input.draw_image(
        source,
        0,
        0,
        x_scale=float(MODEL_INPUT_SIZE) / source.width(),
        y_scale=float(MODEL_INPUT_SIZE) / source.height(),
        hint=image.BILINEAR,
    )
    # 输入尺寸已经等于模型尺寸，因此固定 scale=1，只运行一次分类。
    objects = tf.classify(
        net_number,
        model_input,
        min_scale=1.0,
        scale_mul=0.5,
        x_overlap=0.0,
        y_overlap=0.0,
    )
    # 推理没有返回对象或分数时交由主循环按空结果处理。
    if not objects:
        return None

    scores = objects[0].output()
    if not scores:
        return None
    return scores


def near_model_roi(digit_box, image_width, image_height, limit_roi=OUTER_ROI):
    """
    为超近距离数字计算向外扩展的隐藏识别区域。

    超近距离数字几乎占满绿色 ROI，如果直接缩放会让上下笔画贴边。这里让
    数字约占扩展区域高度的 70%，并允许区域超出绿色 ROI，但不会超出整张图。
    """
    x, y, width, height = digit_box
    # height / 0.70 表示扩展后数字约占区域高度的 70%。
    crop_h = int(height / NEAR_DIGIT_FILL_RATIO)
    # 至少增加 20 像素上下文，同时不能超过原始图像高度。
    crop_h = min(max(crop_h, height + 20), image_height)
    crop_w = int(crop_h * NEAR_CROP_ASPECT)
    crop_w = min(max(crop_w, width + 20), image_width)

    # 以数字中心向四周扩展，并把最终区域限制在图像边界内。
    center_x = x + width // 2
    center_y = y + height // 2
    crop_x = center_x - crop_w // 2
    crop_y = center_y - crop_h // 2
    limit_x, limit_y, limit_w, limit_h = limit_roi
    limit_right = min(image_width, limit_x + limit_w)
    limit_bottom = min(image_height, limit_y + limit_h)
    crop_w = min(crop_w, max(1, limit_right - limit_x))
    crop_h = min(crop_h, max(1, limit_bottom - limit_y))
    crop_x = max(limit_x, min(crop_x, limit_right - crop_w))
    crop_y = max(limit_y, min(crop_y, limit_bottom - crop_h))
    return (crop_x, crop_y, crop_w, crop_h)


def classify_near_single_target(img, digit_box, search_roi=OUTER_ROI):
    """
    使用扩展后的隐藏区域识别超近距离目标。

    tf.classify 会根据模型输入尺寸缩放该 ROI。因为扩展区域已经补回留白，
    不需要再创建一张 96×96 临时图，可减少一次图像内存分配。
    """
    model_roi = near_model_roi(
        digit_box, img.width(), img.height(), search_roi)
    objects = tf.classify(net_number, img, roi=model_roi)
    if not objects:
        return (None, 0.0)

    scores = objects[0].output()
    if not scores:
        return (None, 0.0)
    return prediction_from_logits(scores)


def classify_direct_single_target(img, search_roi):
    """
    直接识别整个绿色 ROI。

    这是已验证稳定的常规距离处理方式。既不隐藏裁剪也不额外放大，主要用于
    中距离目标，以及没有找到可靠黑色笔画框时的安全回退。
    """
    objects = tf.classify(net_number, img, roi=search_roi)
    if not objects:
        return (None, 0.0)

    scores = objects[0].output()
    if not scores:
        return (None, 0.0)
    return prediction_from_logits(scores)


def digit_char(idx):
    """把模型类别下标转换为数字字符；空值或越界时返回问号。"""
    if idx is None:
        return "?"
    if 0 <= idx < len(NUMBER_LABELS):
        return NUMBER_LABELS[idx]
    return "?"


def digits_to_text(digits):
    """按当前读序把多个类别下标拼接成一段数字文本。"""
    text = ""
    for d in digits:
        text += digit_char(d)
    return text


def vertical_overlap(box_a, box_b):
    """返回两个外接框在竖直方向重叠的像素数；完全不重叠时返回值小于等于 0。"""
    top = max(box_a[1], box_b[1])
    bottom = min(box_a[1] + box_a[3], box_b[1] + box_b[3])
    return bottom - top


def merge_fragments(boxes):
    """
    合并属于同一数字的多个黑色碎片框。

    反光或笔画断裂可能把一个数字拆成多个连通域。只有两个框在 x 和 y 两个
    方向都明显重叠时，才把它们的最小外接矩形作为一个新框。相邻数字在 x 方向
    通常不重叠；数字上下的阴影虽然 x 方向重叠，但 y 方向几乎不重叠，因此都
    会保持分离，不会被合成一个又高又宽的框。
    """
    if len(boxes) <= 1:
        return boxes

    # 先从左到右排序，后续只需要和上一个已合并框比较。
    boxes = sorted(boxes, key=lambda b: b[0])
    merged = [boxes[0]]

    for box in boxes[1:]:
        last = merged[-1]
        left = max(last[0], box[0])
        right = min(last[0] + last[2], box[0] + box[2])
        overlap = right - left
        narrow = min(last[2], box[2])
        # 竖直重叠按较矮的那个框计算，避免大框吞掉与它无关的小碎片。
        y_overlap = vertical_overlap(last, box)
        short = min(last[3], box[3])

        # x 和 y 重叠同时达到指定比例时，用联合外接矩形代替两个碎片。
        if (overlap > 0 and overlap >= narrow * MERGE_X_OVERLAP and
                y_overlap > 0 and y_overlap >= short * MERGE_Y_OVERLAP):
            x0 = min(last[0], box[0])
            y0 = min(last[1], box[1])
            x1 = max(last[0] + last[2], box[0] + box[2])
            y1 = max(last[1] + last[3], box[1] + box[3])
            merged[-1] = (x0, y0, x1 - x0, y1 - y0)
        else:
            merged.append(box)

    return merged


def find_plate(img, search_roi=SCAN_ROI):
    """
    在多目标扫描区内查找完整亮色数字板。

    两组亮色阈值由严到宽依次尝试。候选必须满足最小宽高要求；如果同一帧
    出现多个亮色区域，返回面积最大的区域。没有找到时返回 None。

    阈值的 B 通道下限决定了板框上沿的位置：蓝色灯带的 B 是强负值，只要不把
    它算进亮色，板框就会停在白色牌面的真实上沿，后续的高度下限和取景范围
    才不会被拉偏。
    """
    if search_roi is None:
        search_rois = ()
    elif (isinstance(search_roi, (tuple, list)) and search_roi and
          isinstance(search_roi[0], (tuple, list))):
        search_rois = search_roi
    else:
        search_rois = (search_roi,)

    best = None
    best_area = 0
    for threshold in PLATE_THRESHOLDS:
        blobs = []
        for scan_roi in search_rois:
            if scan_roi is None:
                continue
            scan_min_plate_w = min(PLATE_MIN_W, max(80, scan_roi[2]))
            for blob in img.find_blobs(
                (threshold,),
                roi=scan_roi,
                x_stride=PLATE_X_STRIDE,
                y_stride=PLATE_Y_STRIDE,
                pixels_threshold=1000,
                area_threshold=2000,
                merge=True,
                margin=8,
            ):
                blobs.append((blob, scan_min_plate_w))
        for blob, scan_min_plate_w in blobs:
            # 小于数字板最小尺寸的高亮区域直接过滤。
            if blob.w() < scan_min_plate_w or blob.h() < PLATE_MIN_H:
                continue
            candidate = (blob.x(), blob.y(), blob.w(), blob.h())
# 不接受跨越禁用区域的明亮牌照。
            if not box_in_any_roi(candidate, search_rois):
                continue
            area = candidate[2] * candidate[3]
            if area > best_area:
                best = candidate
                best_area = area
        # 严格阈值已经找到数字板时，不再扩大颜色范围。
        if best is not None:
            break
    return best


def clamp_crop(x, y, w, h, img_w, img_h):
    """把给定裁剪矩形平移回图像范围内，并保持原有宽度和高度。"""
    # 先处理左边和上边越界，再处理右边和下边越界。
    if x < 0:
        x = 0
    if y < 0:
        y = 0
    if x + w > img_w:
        x = img_w - w
    if y + h > img_h:
        y = img_h - h
    return (x, y, w, h)


def intersect_rois(first, second):
    """返回两个 ROI 的交集；完全不重叠时返回 None。"""
    left = max(first[0], second[0])
    top = max(first[1], second[1])
    right = min(first[0] + first[2], second[0] + second[2])
    bottom = min(first[1] + first[3], second[1] + second[3])
    if right <= left or bottom <= top:
        return None
    return (left, top, right - left, bottom - top)


def subtract_rois(base_roi, forbidden_rois):
    """返回 base_roi 中位于 forbidden_rois 之外的矩形分块。

    禁用矩形可能只覆盖图像高度的一部分。只进行水平相减会错误丢弃矩形
    上方或下方的有效像素，因此要在每个裁剪后的 x/y 边界处分割，
    只保留不与禁用矩形相交的单元格。
    """
    if base_roi is None:
        return []
    pieces = [base_roi]
    for forbidden in forbidden_rois or ():
        next_pieces = []
        for piece in pieces:
            overlap = intersect_rois(piece, forbidden)
            if overlap is None:
                next_pieces.append(piece)
                continue

            px, py, pw, ph = piece
            pright = px + pw
            pbottom = py + ph
            ox, oy, ow, oh = overlap
            oright = ox + ow
            obottom = oy + oh

# 两个矩形的差集：裁剪后的禁用交集周围最多保留四个互不重叠的矩形。
            if py < oy:
                next_pieces.append((px, py, pw, oy - py))
            if obottom < pbottom:
                next_pieces.append((px, obottom, pw, pbottom - obottom))
            if px < ox:
                next_pieces.append((px, oy, ox - px, oh))
            if oright < pright:
                next_pieces.append((oright, oy, pright - oright, oh))
        pieces = next_pieces

    return [piece for piece in pieces if piece[2] > 0 and piece[3] > 0]


def box_in_any_roi(box, rois):
    """要求完整候选框保持在同一个允许扫描分块中。"""
    if not rois:
        return False
    box_right = box[0] + box[2]
    box_bottom = box[1] + box[3]
    for roi in rois:
        if (box[0] >= roi[0] and box[1] >= roi[1] and
                box_right <= roi[0] + roi[2] and
                box_bottom <= roi[1] + roi[3]):
            return True
    return False


def is_structure_edge_line(img, box, reference_height, reference_width=None):
    """拒绝看起来像连续方框交界边的候选框。"""
    _x, _y, width, height = box
    if reference_height <= 0:
        return False
    width_limit = EDGE_LINE_MAX_WIDTH
    if reference_width is not None:
        width_limit = max(width_limit, int(reference_width * EDGE_LINE_MAX_WIDTH_RATIO))
    if (height < reference_height * EDGE_LINE_MIN_HEIGHT_RATIO or
            width > width_limit):
        return False

# 纯几何计算可以让多目标路径保持现有的帧率预算。框边缘几乎占满搜索高度且很窄；
# 真正的数字 1 候选区域会短于此阈值。
    return (height >= reference_height * EDGE_LINE_MIN_HEIGHT_RATIO and
            width <= width_limit)


def constrain_digit_box(box, limits, img_w, img_h):
    """将候选框限制在一个允许的 ROI 和图像边界内。"""
    if box is None:
        return None
    x, y, width, height = box
    candidate = (x, y, width, height)
    if isinstance(limits, (tuple, list)) and limits and isinstance(limits[0], (tuple, list)):
        selected = None
        for roi in limits:
            if box_in_any_roi(box, (roi,)):
                selected = roi
                break
        limits = selected or limits[0]
    if limits is not None:
        left = max(0, limits[0])
        top = max(0, limits[1])
        right = min(img_w, limits[0] + limits[2])
        bottom = min(img_h, limits[1] + limits[3])
        candidate = (
            max(left, min(candidate[0], right - candidate[2])),
            max(top, min(candidate[1], bottom - candidate[3])),
            min(candidate[2], right - left),
            min(candidate[3], bottom - top),
        )
    return clamp_crop(candidate[0], candidate[1], candidate[2], candidate[3], img_w, img_h)


def padded_digit_box(box, limits, img_w, img_h):
    """添加一次小边距，然后将候选框限制在允许的 ROI 内。"""
    if box is None:
        return None
    x, y, width, height = box
    pad = max(BOX_TRACK_PAD_MIN, min(BOX_TRACK_PAD_MAX, int(height * 0.06)))
    return constrain_digit_box(
        (x - pad, y - pad, width + 2 * pad, height + 2 * pad),
        limits, img_w, img_h)


def smooth_box(previous, current, limits, img_w, img_h):
    """平滑方框中心，但始终保留完整的当前候选框。"""
    current = padded_digit_box(current, limits, img_w, img_h)
    if previous is None:
        return current
    current_limit = limits
    if (isinstance(limits, (tuple, list)) and limits and
            isinstance(limits[0], (tuple, list))):
        for roi in limits:
            if box_in_any_roi(current, (roi,)):
                current_limit = roi
                break
    previous = constrain_digit_box(previous, current_limit, img_w, img_h)
    old_center_x = previous[0] + previous[2] // 2
    old_center_y = previous[1] + previous[3] // 2
    new_center_x = current[0] + current[2] // 2
    new_center_y = current[1] + current[3] // 2
    if (abs(new_center_x - old_center_x) > BOX_TRACK_MAX_CENTER_JUMP or
            abs(new_center_y - old_center_y) > BOX_TRACK_MAX_CENTER_JUMP):
# 在固定摄像头环境中，单帧跳变更可能是碎片或误检斑块，而不是真实运动。
        return previous
    alpha = BOX_TRACK_ALPHA
    width = max(previous[2], current[2])
    height = max(previous[3], current[3])
    x = int(old_center_x * (1.0 - alpha) + new_center_x * alpha - width / 2.0)
    y = int(old_center_y * (1.0 - alpha) + new_center_y * alpha - height / 2.0)
    smoothed = constrain_digit_box((x, y, width, height), current_limit,
                                   img_w, img_h)
# 平滑处理绝不能裁掉当前已检测到的笔画。
    left = min(smoothed[0], current[0])
    top = min(smoothed[1], current[1])
    right = max(smoothed[0] + smoothed[2], current[0] + current[2])
    bottom = max(smoothed[1] + smoothed[3], current[1] + current[3])
    return constrain_digit_box((left, top, right - left, bottom - top),
                               current_limit, img_w, img_h)


def stabilize_multi_boxes(current, previous, limits, expected_count, img_w, img_h,
                          missing_frames):
    """在若干帧内独立跟踪每个多目标位置。"""
     if not current:
        if previous and missing_frames < BOX_TRACK_HOLD_FRAMES:
            return list(previous), missing_frames + 1
        return [], missing_frames + 1
    current = sorted(current, key=lambda box: box[0] + box[2] // 2)
    previous = sorted(previous or [], key=lambda box: box[0] + box[2] // 2)
    if expected_count and len(current) != expected_count:
        if len(previous) == expected_count and missing_frames < BOX_TRACK_HOLD_FRAMES:
            return list(previous), missing_frames + 1
        return [], missing_frames
    result = []
    for index, box in enumerate(current):
        old = previous[index] if index < len(previous) else None
        result.append(smooth_box(old, box, limits, img_w, img_h))
    return result, 0


def draw_debug_roi(img, roi, color=FORBIDDEN_COLOR,
                   thickness=FORBIDDEN_THICKNESS):
    """绘制一个合法 ROI；空 ROI 或零尺寸 ROI 直接忽略。"""
    if roi is None:
        return
    x, y, width, height = roi
    if width <= 0 or height <= 0:
        return
    img.draw_rectangle(x, y, width, height,
                       color=color, thickness=thickness)


def draw_forbidden_multi_target(img):
    """标出当前多目标状态的禁扫区域。"""
    # SCAN_ROI 外部不在当前调试视图中标红；只显示允许扫描范围内部仍有
    # 排除规则的两块区域。数字只允许在
    # MULTI_DIGIT_SCAN_ROI 内部出现。这里直接按两个 ROI 的边界计算，
    # 后续只需修改 MULTI_DIGIT_SCAN_ROI 就能同步看到红框变化。
    for roi in active_multi_forbidden:
        draw_debug_roi(img, intersect_rois(SCAN_ROI, roi))


def draw_forbidden_regions(img):
    """按当前识别状态绘制允许扫描区内部的禁扫范围。"""
    if not DRAW_FORBIDDEN:
        return

    if multi_state:
        draw_forbidden_multi_target(img)


def has_bright_digit_background(img, box):
    """
    检查黑色候选框周围是否存在足够的亮色号码牌背景。

    真正的印刷数字通常被白色牌面包围，因此上、下、左、右四条背景带中
    至少两条应具有较高 LAB 亮度。墙体或立柱虽然也可能满足黑色阈值，
    但其周围通常仍是蓝色、灰色或黑色区域，无法通过该检查。

    只有整帧仅剩一个候选时才使用这条检查：牌面上沿有蓝色灯带、右侧有阴影时，
    真实数字也可能只剩一侧够亮，多位数字之间用同排结构判断更可靠。
    """
    x, y, width, height = box
    image_width = img.width()
    image_height = img.height()
    band = DIGIT_BACKGROUND_BAND
    gap = DIGIT_BACKGROUND_GAP

    # 四条背景带均位于候选框之外，并夹紧到图像边界内。
    top_y = max(0, y - gap - band)
    bottom_y = min(image_height - band, y + height + gap)
    left_x = max(0, x - gap - band)
    right_x = min(image_width - band, x + width + gap)
    bands = (
        (x, top_y, width, band),
        (x, bottom_y, width, band),
        (left_x, y, band, height),
        (right_x, y, band, height),
    )

    bright_sides = 0
    for background_roi in bands:
        statistics = img.get_statistics(roi=background_roi)
        if statistics.l_mean() >= DIGIT_BACKGROUND_MIN_L:
            bright_sides += 1

    return bright_sides >= DIGIT_BACKGROUND_MIN_BRIGHT_SIDES


def select_digit_row(img, boxes, plate_found):
    """
    从板内候选中挑出属于同一排的数字，并按读序返回。

    判定方式：
    1. 以最高的候选作为基准，牌面上最高的黑色连通域基本就是最近那位数字。
    2. 与基准竖直重叠不足、或高度比值过小的候选按背景丢弃。用竖直重叠而不是
       绝对高度是关键：透视会让远端数字明显变小，但它仍和近端数字同排。
    3. 没找到数字板、或整帧只剩一个候选时缺少同排印证，改用亮色牌面检查兜底。
       其余情况不做这项检查，省下每框 4 次 get_statistics 的开销。
    4. 候选多于上限时保留面积最大的几个，最后按摄像头读序排序。

    返回的框只用来确定每位数字的位置和大小，不会原样送入模型。
    """
    if not boxes:
        return []

    reference = boxes[0]
    for box in boxes:
        if box[3] > reference[3]:
            reference = box

    row = []
    for box in boxes:
        # 竖直重叠按较矮的框计算，远端小数字才不会因为基准太高而被排除。
        short = min(box[3], reference[3])
        if vertical_overlap(box, reference) < short * ROW_MIN_Y_OVERLAP:
            continue
        if box[3] < reference[3] * ROW_MIN_HEIGHT_RATIO:
            continue
        row.append(box)

    # 缺少同排印证时，必须周围有亮色牌面才认为是数字。
    if not plate_found or len(row) == 1:
        checked = []
        for box in row:
            if has_bright_digit_background(img, box):
                checked.append(box)
        row = checked

    # 超出上限时优先保留面积最大的目标，避免边缘误检挤掉真正的数字。
    if len(row) > MAX_MULTI_TARGETS:
        row.sort(key=lambda box: box[2] * box[3], reverse=True)
        row = row[:MAX_MULTI_TARGETS]

    # 根据摄像头安装方向排序。reverse=True 表示从右向左读取。
    row.sort(key=lambda box: box[0] + box[2] // 2, reverse=SCAN_RIGHT_TO_LEFT)
    return row


def find_digit_boxes(img, search_roi, plate_h):
    """
    在数字板内查找每个数字的黑色笔画框。

    搜索范围限制在数字板内部，这既是速度的关键，也是稳定性的关键：全画面搜索
    会把立柱、货架和地面缝隙一起变成候选，随后再靠评分挑选很容易挑错。

    处理步骤：
    1. 在数字板内用 DARK_THRESHOLDS 从严到宽查找深色连通域，先保留碎片。
    2. 按高度范围和黑色像素密度过滤噪点、墙体和立柱。
    3. 合并同一数字因断笔产生的多个碎片，再用宽高比复核。

    返回 [(x, y, width, height), ...]；没有合格候选时返回空列表。
    """
    # 下限同时受数字板高度比例和绝对像素高度约束。
    min_height = max(int(plate_h * DIGIT_MIN_HEIGHT_RATIO), MULTI_MIN_DIGIT_HEIGHT)
    # 不要在第一组阈值找到一个数字后立即返回。边缘数字可能对严格阈值
    # 对比度不足，只有放宽阈值后才会出现；这里保留候选数量最多的一组，
    # 若数量相同则自然保留先出现的严格阈值结果。
    best_keep = []
    for threshold in DARK_THRESHOLDS:
        raw = []
        # merge=False：先保留断裂碎片，随后用自定义重叠规则合并。
        blobs = img.find_blobs(
            (threshold,),
            roi=search_roi,
            x_stride=DIGIT_X_STRIDE,
            y_stride=DIGIT_Y_STRIDE,
            pixels_threshold=MIN_PIXELS,
            area_threshold=MIN_PIXELS,
            merge=False,
        )
        for b in blobs:
            height = b.h()
            if height < min_height or height > plate_h:
                continue
            # 实心程度过高的连通域通常来自墙体或立柱，而不是带空隙的印刷数字。
            ink_density = float(b.pixels()) / float(b.w() * height)
            if ink_density > MAX_DIGIT_INK_DENSITY:
                continue
            raw.append((b.x(), b.y(), b.w(), height))

        if not raw:
            continue

        keep = []
        for (x, y, width, height) in merge_fragments(raw):
            # 合并后的框可能超出高度范围，需要重新复核一次。
            if height < min_height or height > plate_h:
                continue
            # 数字 1 很窄，因此下限较低；过宽框通常是多个数字或背景粘连。
            aspect = float(width) / float(height)
            if aspect < MIN_AR or aspect > MAX_AR:
                continue
            if is_structure_edge_line(img, (x, y, width, height), plate_h,
                                      search_roi[2]):
                continue
            keep.append((x, y, width, height))

        if len(keep) > len(best_keep):
            best_keep = keep

    return best_keep


def boxes_to_crops(boxes, img_w, img_h, crop_limit=None):
    """
    根据多个数字笔画框生成每一位数字的模型输入参数。

    透视较小时，取景上下边界仍由整排数字共同决定，保持原来稳定的公共画布。
    当最高/最矮数字高度差过大，或整排上下错位过大时，每位数字改用自己的
    高度和留白。这样远处的小数字不会因为近处大数字而缩得太小，黄色源图区域
    也不会横向变宽到混入相邻数字。

    横向以本位数字中心为中心，并被相邻数字中心的中线限制住。若单个源区域
    不够宽，classify_crop() 会用数字旁边的干净背景补齐到画布宽度。

    每个返回项格式为：
        (源图区域, 背景采样区域, 目标画布宽度, 目标画布高度)
    """
    # 单目标侧边流程不传 crop_limit，仍可使用整张图。多目标流程传入固定
    # 有效区，使黄色模型输入框也不能扩张进左右禁扫区。
    crop_limits = None
    if (isinstance(crop_limit, (tuple, list)) and crop_limit and
            isinstance(crop_limit[0], (tuple, list))):
        crop_limits = crop_limit
        crop_limit = crop_limits[0]

    if crop_limit is None:
        limit_left = 0
        limit_top = 0
        limit_right = img_w
        limit_bottom = img_h
    elif crop_limits:
# 第一个允许区域可能只是禁用矩形上方 1-2 像素的窄条。
# 共享行几何使用所有允许区域边界的并集；下面会将每个源裁剪限制在自身区域内，
# 因此不会重新引入禁用像素。
        limit_left = min(max(0, roi[0]) for roi in crop_limits)
        limit_top = min(max(0, roi[1]) for roi in crop_limits)
        limit_right = max(min(img_w, roi[0] + roi[2]) for roi in crop_limits)
        limit_bottom = max(min(img_h, roi[1] + roi[3]) for roi in crop_limits)
    else:
        limit_left = max(0, crop_limit[0])
        limit_top = max(0, crop_limit[1])
        limit_right = min(img_w, crop_limit[0] + crop_limit[2])
        limit_bottom = min(img_h, crop_limit[1] + crop_limit[3])

    # 边界计算必须先按图像坐标从左到右排序，与最终输出读序无关。
    spatial_boxes = sorted(boxes, key=lambda box: box[0] + box[2] // 2)
    per_box_limits = []
    for box in spatial_boxes:
        selected_limit = crop_limit
        if crop_limits:
            for candidate_limit in crop_limits:
                if box_in_any_roi(box, (candidate_limit,)):
                    selected_limit = candidate_limit
                    break
        per_box_limits.append(selected_limit)
    centers = []
    row_top = spatial_boxes[0][1]
    row_bottom = spatial_boxes[0][1] + spatial_boxes[0][3]
    tallest = 0
    shortest = spatial_boxes[0][3]
    for box in spatial_boxes:
        centers.append(box[0] + box[2] // 2)
        row_top = min(row_top, box[1])
        row_bottom = max(row_bottom, box[1] + box[3])
        tallest = max(tallest, box[3])
        shortest = min(shortest, box[3])

    row_span = row_bottom - row_top
    perspective_crop = (
        len(spatial_boxes) > 1 and
        (
            tallest > shortest * PERSPECTIVE_HEIGHT_RATIO or
            row_span > tallest * PERSPECTIVE_ROW_SPAN_RATIO
        )
    )

    # 正常视角保留原来的公共上下边界和公共画布宽度。
    shared_pad = int(tallest * CROP_PAD_RATIO)
    shared_crop_y = max(limit_top, row_top - shared_pad)
    shared_crop_bottom = min(limit_bottom, row_bottom + shared_pad)
    shared_crop_h = max(1, shared_crop_bottom - shared_crop_y)
    shared_canvas_w = int(shared_crop_h * CROP_WIDTH_HEIGHT_RATIO)

    inputs = []
    for i in range(len(spatial_boxes)):
        box = spatial_boxes[i]
        box_limit = per_box_limits[i]
        box_limit_left = max(0, box_limit[0])
        box_limit_top = max(0, box_limit[1])
        box_limit_right = min(img_w, box_limit[0] + box_limit[2])
        box_limit_bottom = min(img_h, box_limit[1] + box_limit[3])
        x = box[0]
        y = box[1]
        width = box[2]
        height = box[3]
        center_x = centers[i]

        if perspective_crop:
            # 大透视场景按本位数字独立补上下留白，使每位数字在模型输入中的
            # 高度占比保持接近，不再受最靠近摄像头的那一位影响。
            digit_pad = int(height * CROP_PAD_RATIO)
            crop_y = max(box_limit_top, y - digit_pad)
            crop_bottom = min(box_limit_bottom, y + height + digit_pad)
            crop_h = max(1, crop_bottom - crop_y)
            canvas_w = int(crop_h * CROP_WIDTH_HEIGHT_RATIO)
        else:
# 被禁用矩形分割后的允许 ROI，在其上方和下方可能有不同的垂直范围。
# 将源裁剪保持在包含候选区域的分块内，不要复用可能重新引入禁用像素的共享 y 范围。
            crop_y = max(box_limit_top, shared_crop_y)
            crop_bottom = min(box_limit_bottom, shared_crop_y + shared_crop_h)
            if crop_bottom <= crop_y:
                crop_y = max(box_limit_top, min(y, box_limit_bottom - 1))
                crop_bottom = min(box_limit_bottom, crop_y + shared_crop_h)
            crop_h = max(1, crop_bottom - crop_y)
            canvas_w = shared_canvas_w

        # 极宽的笔画不能被画布切掉。这里用局部变量放宽本位画布宽度，
        # 避免某一位改变其他数字的画布宽度。
        digit_canvas_w = max(canvas_w, width)

        left = center_x - digit_canvas_w // 2
        right = left + digit_canvas_w
        # 相邻数字中线是硬边界：宁可少给上下文，也不要混入旁边的数字。
        if i > 0 and per_box_limits[i - 1] == box_limit:
            left = max(left, (centers[i - 1] + center_x) // 2)
        if i + 1 < len(centers) and per_box_limits[i + 1] == box_limit:
            right = min(right, (center_x + centers[i + 1]) // 2)
        # 无论上面怎么收缩，本位笔画必须完整保留。
        left = max(box_limit_left, min(left, x))
        right = min(box_limit_right, max(right, x + width))
        # 数字间距很大时中线之间可能宽于画布，这时改回以本位中心截取。
        if right - left > digit_canvas_w:
            left = max(box_limit_left, center_x - digit_canvas_w // 2)
            right = min(box_limit_right, left + digit_canvas_w)

        source = (left, crop_y, right - left, crop_h)

        # 数字之间的空隙通常只有牌面颜色，取 4 列作为该位数字的背景填充纹理。
        band = DIGIT_BACKGROUND_BAND
        separator_x = right - band if i + 1 < len(centers) else left
        separator_x = max(
            box_limit_left,
            min(separator_x, box_limit_right - band),
        )
        background = (separator_x, crop_y, band, crop_h)
        inputs.append((source, background, digit_canvas_w, crop_h))

    # 上面为便于几何计算使用左到右顺序；这里恢复真实输出顺序。
    if SCAN_RIGHT_TO_LEFT:
        inputs.reverse()
    return inputs


def ensure_multi_canvas(input_specs):
    """
    返回一张能够容纳本帧所有数字裁剪的复用画布。

    旧流程每识别一位数字都会创建一张临时 RGB565 图像，三位数字就是每帧三次
    大块内存申请，随后还必须每帧执行一次完整垃圾回收。这里改为只保留一张画布：
    同一帧的三位数字依次覆盖它并立即推理，下一帧继续复用。

    画布的物理尺寸可以比当前数字稍大，但 classify_crop() 只会把左上角
    canvas_w × canvas_h 的有效区域交给模型。因此模型看到的有效尺寸、像素内容和
    原来的临时画布完全相同，不会引入提前缩放或改变数字构图。
    """
    global multi_digit_canvas
    global multi_canvas_width
    global multi_canvas_height

    if not input_specs:
        return None

    # 一次找出本帧所需的最大尺寸，避免同一帧识别到较宽数字时中途再次扩容。
    required_width = 0
    required_height = 0
    for input_spec in input_specs:
        required_width = max(required_width, input_spec[2])
        required_height = max(required_height, input_spec[3])

    # 已有画布足够大时直接返回，不产生新的图像对象。
    if (multi_digit_canvas is not None and
            multi_canvas_width >= required_width and
            multi_canvas_height >= required_height):
        return multi_digit_canvas

    # 向上取整到固定台阶，吸收框选结果的小幅抖动，减少后续重新分配次数。
    step = MULTI_CANVAS_GROW_STEP
    new_width = ((required_width + step - 1) // step) * step
    new_height = ((required_height + step - 1) // step) * step
    new_width = max(new_width, multi_canvas_width)
    new_height = max(new_height, multi_canvas_height)

    try:
        # 先释放已经不够大的旧画布，再申请新画布，避免扩容瞬间同时占用两块内存。
        multi_digit_canvas = None
        gc.collect()
        multi_digit_canvas = image.Image(new_width, new_height, sensor.RGB565)
        multi_canvas_width = new_width
        multi_canvas_height = new_height
        return multi_digit_canvas
    except Exception:
        # 复用画布申请失败时保留原来的逐位临时画布路径，识别功能不会因此中断。
        multi_digit_canvas = None
        multi_canvas_width = 0
        multi_canvas_height = 0
        return None


def classify_crop(img, input_spec, reusable_canvas=None):
    """
    根据一位数字的输入参数创建画布并执行一次模型分类。

    先用数字间的干净背景铺满画布，再把真实数字源图居中贴入。这样既保持数字
    画布有效尺寸保持 boxes_to_crops() 算出的 canvas_w × canvas_h，缩放到模型输入
    这一步交给 tf.classify 内部完成。不要在这里预先缩放到 96×96：实测那样做
    会让识别结果全错，说明 tf.classify 的缩放方式和手工 draw_image 缩放并不
    等价，而模型是按前者的结果训练和验证的。

    reusable_canvas 不为空时，当前数字会写入复用画布左上角，并且只对有效区域
    分类；物理画布多出来的右侧和下侧像素不会进入模型。为空时退回原来的临时
    画布方式，便于内存不足时继续运行。

    返回 (类别下标, Softmax 置信度)；推理失败时返回 (None, 0.0)。
    """
    try:
        source, background, canvas_w, canvas_h = input_spec
        # 正常情况下复用同一张画布；只有复用画布申请失败时才逐位临时创建。
        if reusable_canvas is not None:
            digit_img = reusable_canvas
        else:
            digit_img = image.Image(canvas_w, canvas_h, sensor.RGB565)
        # 只有该区域属于当前数字。复用画布右侧和下侧的旧像素不会参与推理。
        canvas_roi = (0, 0, canvas_w, canvas_h)
        # 把 4 列干净背景横向拉伸，先铺满整张画布。
        digit_img.draw_image(
            img,
            0,
            0,
            roi=background,
            x_scale=float(canvas_w) / background[2],
            y_scale=1.0,
            hint=image.BILINEAR,
        )
        # 保持源图原尺寸，将它水平居中贴到背景画布上。
        paste_x = (canvas_w - source[2]) // 2
        digit_img.draw_image(img, paste_x, 0, roi=source)

        # 画布已经只包含单个数字。min_scale=1.0 配合零重叠表示只对整张图
        # 推理一次，不做滑窗；缩放到模型输入尺寸由 tf.classify 自己完成。
        objs = tf.classify(
            net_number,
            digit_img,
            roi=canvas_roi,
            min_scale=1.0,
            scale_mul=0.5,
            x_overlap=0.0,
            y_overlap=0.0,
        )
    except Exception:
        # 内存不足、图像创建失败或模型异常都统一返回空结果，主循环继续运行。
        return (None, 0.0)

    if not objs:
        return (None, 0.0)

    scores = objs[0].output()
    if not scores:
        return (None, 0.0)

    # 与单目标流程保持一致，返回 0～1 的 Softmax 置信度而不是模型原始分数。
    return prediction_from_logits(scores)


def number_position_for_entity(entity):
    """将控制器摄像头坐标转换为调试状态中的数字键盘位置。"""
    relative_x = entity[1]
    relative_y = entity[2]
    if relative_x < -1 or relative_x > 1 or relative_y < 1 or relative_y > 3:
        return None
    return (relative_y - 1) * 3 + relative_x + 2


def number_state_for_entities(entities):
    """根据相对位置返回状态，与负载中的实体顺序无关。"""
    positions = []
    for entity in entities:
        position = number_position_for_entity(entity)
        if position is None:
            return None
        positions.append(position)
    positions.sort()
    return NUMBER_STATE_BY_POSITIONS.get(tuple(positions))

def classify_single_number(img, state, previous_box=None, missing_frames=0):
    """直接从状态对应的固定 ROI 识别一个数字。"""
    search_roi = SINGLE_ROI_BY_STATE.get(state)
    if search_roi is None:
        return (None, 0.0, None, 0, None)

    # 单数字直接使用固定 ROI 正常推理，不再检测笔画或生成黄色裁剪画布
    idx, confidence = classify_direct_single_target(img, search_roi)
    return (idx, confidence, None, 0, None)


def classify_multiple_numbers(img, state, expected_count,
                             previous_boxes=None, missing_frames=0):
    """通过短期方框跟踪识别状态对应的一行数字。"""
    forbidden = MULTI_FORBIDDEN_BY_STATE.get(state)
    if forbidden is None:
        return ([], previous_boxes or [], missing_frames, [])

    allowed_rois = subtract_rois(SCAN_ROI, forbidden)
    if not allowed_rois:
        return ([], previous_boxes or [], missing_frames, [])

    plate = find_plate(img, allowed_rois)
    if plate is not None:
        digit_rois = [intersect_rois(plate, roi) for roi in allowed_rois]
        digit_rois = [roi for roi in digit_rois if roi is not None]
        search_height = plate[3]
    else:
        digit_rois = allowed_rois
        search_height = SCAN_ROI[3]

    candidates = []
    for roi in digit_rois:
        candidates.extend(find_digit_boxes(img, roi, search_height))
    candidates = [box for box in candidates if box_in_any_roi(box, allowed_rois)]
    boxes = select_digit_row(img, candidates, plate is not None)

    boxes, missing_frames = stabilize_multi_boxes(
        boxes,
        previous_boxes,
        allowed_rois,
        expected_count,
        img.width(),
        img.height(),
        missing_frames,
    )
    if boxes:
        previous_boxes = list(boxes)
    elif missing_frames > BOX_TRACK_HOLD_FRAMES:
        previous_boxes = []

    if len(boxes) != expected_count:
        return ([], previous_boxes or [], missing_frames, [])

    input_specs = boxes_to_crops(
        boxes, img.width(), img.height(), allowed_rois)
    if len(input_specs) != expected_count:
        return ([], previous_boxes or [], missing_frames, [])

    reusable_canvas = ensure_multi_canvas(input_specs)
    digits = []
    for input_spec in input_specs:
        idx, _confidence = classify_crop(img, input_spec, reusable_canvas)
        if not is_valid_semantic_id(idx):
            return ([], previous_boxes or [], missing_frames, [])
        digits.append(idx)
    return (digits, previous_boxes or [], missing_frames, input_specs)




# 请求状态机与识别调度
# -----------------------------------------------------------------------------

def is_valid_semantic_id(value):
    return value is not None and 0 <= value <= 9


def signed_int8(value):
    return value - 256 if value >= 0x80 else value


def send_packet(msg_type, payload):
    length = len(payload)
    packet = bytearray([FRAME_HEAD_1, FRAME_HEAD_2, msg_type, length])
    packet.extend(payload)
    packet.append((msg_type + length + sum(payload)) & 0xFF)
    try:
        for copy_index in range(UART_FRAME_COPY_COUNT):
            written = uart.write(packet)
# 不同 OpenMV 固件版本可能返回 None 或字节数。
            if written is not None and written < len(packet):
                return False
            try:
                uart.flush(UART_TX_COMPLETE_TIMEOUT_MS)
            except (TypeError, AttributeError):
                pass
        return True
    except Exception:
        return False


def send_result(entity_id, semantic_id):
    return send_packet(
        RESULT_RECOGNITION,
        bytearray([entity_id & 0xFF, semantic_id & 0xFF]),
    )


recognition_task = None
task_cleanup_pending = False
pending_request_payloads = []
received_request_count = 0
finished_task_seq = 0
finished_task_kind = "unknown"


def payload_hex(payload):
    """不依赖 binascii，返回紧凑的大写十六进制字符串。"""
    text = ""
    for value in payload:
        text += "%02X" % value
    return text


def camera_buffer_count():
    """固件提供该接口时返回已配置的摄像头缓冲区数量。"""
    try:
        return sensor.get_framebuffers()
    except Exception:
        return -1


def append_stage_log(request_seq, stage, details=""):
    """可选地追加诊断信息，正常运行时不访问 SD 卡。"""
    if not UART_SD_LOG_ENABLED:
        return
    try:
        line = "seq=%d ticks_ms=%d stage=%s" % (
            request_seq,
            time.ticks_ms(),
            stage,
        )
        if details:
            line += " " + details
        with open(UART_REQUEST_LOG_PATH, "a") as log_file:
            log_file.write(line + "\n")
            try:
                log_file.flush()
            except Exception:
                pass
    except Exception:
# 日志记录绝不能阻止 ACK 或结果发送
        pass


def log_task_stage(task, stage, details=""):
    """为识别任务所属的请求追加一个阶段记录。"""
    append_stage_log(task.get("request_seq", 0), stage, details)


def log_controller_request(msg_type, payload):
    """统计有效请求，并可选地持久化 UART 诊断信息。"""
    global received_request_count

    received_request_count += 1
    if not UART_SD_LOG_ENABLED:
        return
    if len(payload) == BOX_PAYLOAD_LEN:
        request_kind = "box"
    elif len(payload) == TARGET_PAYLOAD_LEN:
        request_kind = "target"
    else:
        request_kind = "unknown"

# 每次请求都打开并关闭文件，确保即使模型推理随后冻结，日志行也能写入 SD 卡。
    try:
        with open(UART_REQUEST_LOG_PATH, "a") as log_file:
            log_file.write(
                "seq=%d ticks_ms=%d type=0x%02X len=%d payload=%s "
                "kind=%s busy=%d stage=REQUEST\n" % (
                    received_request_count,
                    time.ticks_ms(),
                    msg_type,
                    len(payload),
                    payload_hex(payload),
                    request_kind,
                    1 if recognition_task is not None else 0,
                )
            )
            try:
                log_file.flush()
            except Exception:
                pass
    except Exception:
# 日志记录绝不能阻止 ACK 或结果发送
        pass


def collect_finished_task():
    """释放任务图像和画布，同时保留常驻模型。"""
    append_stage_log(
        finished_task_seq,
        "TASK_CLEANUP_START",
        "kind=%s" % finished_task_kind,
    )
# 多目标画布属于任务本地，模型帧缓冲区槽位保持固定。
    release_multi_canvas()
    unload_task_model()
    append_stage_log(
        finished_task_seq,
        "TASK_CLEANUP_DONE",
        "kind=%s" % finished_task_kind,
    )
    append_stage_log(
        finished_task_seq,
        "UART_IDLE",
        "kind=%s" % finished_task_kind,
    )


def start_box_request(entity):
    global recognition_task

    recognition_task = {
        "request_seq": received_request_count,
        "kind": "person",
        "entities": [entity],
        "first_image": None,
        "capture_prepared": False,
        "capture_pending": True,
        "capture_started_ms": 0,
        "attempts": 0,
        "last_id": None,
        "stable_count": 0,
        "best_id": None,
        "best_score": -1.0,
        "ack_pending": True,
        "ack_payload": ACK_PAYLOAD,
        "ack_tx_failures": 0,
        "ack_tx_failure_started_ms": 0,
        "ack_tx_next_ms": 0,
    }
    log_task_stage(recognition_task, "TASK_QUEUED", "kind=person")


def start_target_request(entities):
    global recognition_task

    state = number_state_for_entities(entities)
    if state is None:
        queue_result_only_task(entities)
        return False

    recognition_task = {
        "request_seq": received_request_count,
        "kind": "number_single" if state in SINGLE_STATES else "number_multi",
        "entities": entities,
        "state": state,
        "first_image": None,
        "capture_prepared": False,
        "capture_pending": True,
        "capture_started_ms": 0,
        "attempts": 0,
        "previous_box": None,
        "previous_boxes": [],
        "missing_frames": 0,
        "last_id": None,
        "last_digits": None,
        "last_complete_digits": None,
        "stable_count": 0,
        "best_id": None,
        "best_confidence": -1.0,
        "ack_pending": True,
        "ack_payload": ACK_PAYLOAD,
        "ack_tx_failures": 0,
        "ack_tx_failure_started_ms": 0,
        "ack_tx_next_ms": 0,
    }
    log_task_stage(recognition_task, "TASK_QUEUED", "kind=%s" % recognition_task["kind"])
    return True


def queue_result_only_task(entities):
    """初始化失败后创建一个可重试的仅结果事务。"""
    global recognition_task

    recognition_task = {
        "request_seq": received_request_count,
        "kind": "result_only",
        "entities": entities,
        "first_image": None,
        "capture_prepared": False,
        "capture_pending": True,
        "capture_started_ms": 0,
        "final_results": [TIMEOUT_SEMANTIC_ID] * len(entities),
        "ack_pending": True,
        "ack_payload": ACK_PAYLOAD,
        "ack_tx_failures": 0,
        "ack_tx_failure_started_ms": 0,
        "ack_tx_next_ms": 0,
    }
    log_task_stage(recognition_task, "TASK_QUEUED", "kind=result_only")


def dispatch_request(payload):
    """工作线程空闲时启动一个已验证的识别请求。"""
    if len(payload) == BOX_PAYLOAD_LEN:
        entity = (
            payload[0],
            signed_int8(payload[1]),
            signed_int8(payload[2]),
        )
        start_box_request(entity)
        recognition_task["request_payload"] = bytearray(payload)
        return

    if len(payload) != TARGET_PAYLOAD_LEN:
        return

    entities = []
    for offset in range(0, TARGET_PAYLOAD_LEN, 3):
        entity_id = payload[offset]
# 空目标槽位只能由 ID 判断。有效目标的坐标可以是 -1，绝不能将其作为空槽标记。
        if entity_id == EMPTY_TARGET_ID:
            continue
        entities.append((
            entity_id,
            signed_int8(payload[offset + 1]),
            signed_int8(payload[offset + 2]),
        ))

    if 1 <= len(entities) <= MAX_MULTI_TARGETS:
        start_target_request(entities)
        recognition_task["request_payload"] = bytearray(payload)


def emergency_complete_request(payload):
    """任务尚未创建且初始化失败时，完成已解析的请求。"""
    if len(payload) == BOX_PAYLOAD_LEN:
        entity_ids = (payload[0],)
    elif len(payload) == TARGET_PAYLOAD_LEN:
        entity_ids = tuple(
            payload[offset]
            for offset in range(0, TARGET_PAYLOAD_LEN, 3)
            if payload[offset] != EMPTY_TARGET_ID
        )
        if not entity_ids or len(entity_ids) > MAX_MULTI_TARGETS:
            return
    else:
        return

    queue_result_only_task([(entity_id, 0, 0) for entity_id in entity_ids])
    recognition_task["request_payload"] = bytearray(payload)
    return True


def queue_pending_request(payload):
    """合并控制器重试，并在忙碌时保留后续事务。"""
    payload_copy = bytearray(payload)
    for queued_payload in pending_request_payloads:
        if queued_payload == payload_copy:
            return True
    if len(pending_request_payloads) >= PENDING_REQUEST_LIMIT:
        return False
    pending_request_payloads.append(payload_copy)
    return True


def replay_active_response(task):
    """控制器重复某个事务时重放协议响应。"""
    if not task.get("ack_pending"):
        task["ack_pending"] = True
        task["ack_tx_failures"] = 0
        task["ack_tx_failure_started_ms"] = 0
        task["ack_tx_next_ms"] = time.ticks_ms()
    if task.get("final_results") is not None:
        task["result_tx_pending"] = False
        task["result_tx_gc_pending"] = False
        task["result_tx_failures"] = 0
        task["result_tx_failure_started_ms"] = 0


def start_next_pending_request():
    """摄像头空闲后启动排队时间最早的控制器事务。"""
    if recognition_task is not None or not pending_request_payloads:
        return False
    payload = pending_request_payloads.pop(0)
    try:
        dispatch_request(payload)
    except Exception:
        if recognition_task is None:
            emergency_complete_request(payload)
    return recognition_task is not None


def handle_request(msg_type, payload):
    """为识别工作线程排队一个有效的控制器请求。"""
    if msg_type != CMD_RECOGNIZE:
        append_stage_log(received_request_count, "REQUEST_IGNORED", "reason=type")
        return
    if recognition_task is not None:
        if recognition_task.get("request_payload") == payload:
            replay_active_response(recognition_task)
        else:
            queue_pending_request(payload)
        return

    try:
        dispatch_request(payload)
    except Exception:
# 即使采集或初始化失败，也要用 ACK 加上每个请求 ID 的一个合法回退结果
# 完成已接受的事务。
        if recognition_task is None:
            emergency_complete_request(payload)


def finish_task(results):
    entities = recognition_task["entities"]
    final_results = recognition_task.get("final_results")
    if final_results is None:
        if len(results) != len(entities):
            return False
        for semantic_id in results:
            if not is_valid_semantic_id(semantic_id):
                return False
# 结果一旦选定，在重试部分 UART 写入时绝不能再次运行识别来替换它。
        final_results = list(results)
        recognition_task["final_results"] = final_results

# 控制器会丢弃在 0x40 之前收到的所有 0x41。保持已选结果排队，直到
# process_recognition_task() 发送采集 ACK；即使初始化或快照代码抛出异常也一样。
# 该检查必须放在这里，不能只放在正常工作路径中，以免 fail_current_task()
# 意外造成单向死锁。
    if recognition_task.get("ack_pending"):
        return False

    if not recognition_task.get("result_tx_pending"):
        recognition_task["result_tx_pending"] = True
        recognition_task["result_tx_gc_pending"] = True
        recognition_task["result_tx_index"] = 0
        recognition_task["result_tx_copy"] = 0
        recognition_task["result_tx_failures"] = 0
        recognition_task["result_tx_failure_started_ms"] = 0
        recognition_task["result_tx_next_ms"] = time.ticks_ms()
        log_task_stage(
            recognition_task,
            "RESULT_QUEUED",
            "results=%s" % final_results)
    return True


def note_tx_failure(task, prefix, now):
    """UART 失败次数达到有限预算后返回 True。"""
    failure_count_key = prefix + "_tx_failures"
    failure_started_key = prefix + "_tx_failure_started_ms"
    failures = task.get(failure_count_key, 0) + 1
    started_ms = task.get(failure_started_key, 0)
    if started_ms == 0:
        started_ms = now
    task[failure_count_key] = failures
    task[failure_started_key] = started_ms
    return (
        failures >= UART_TX_FAILURE_LIMIT or
        time.ticks_diff(now, started_ms) >= UART_TX_FAILURE_WINDOW_MS
    )


def abandon_current_task(reason):
    """释放 UART 无法继续推进的事务。"""
    global recognition_task
    global task_cleanup_pending
    global finished_task_seq
    global finished_task_kind

    if recognition_task is None:
        return
    log_task_stage(recognition_task, "TASK_ABANDONED", "reason=%s" % reason)
    finished_task_seq = recognition_task.get("request_seq", 0)
    finished_task_kind = recognition_task.get("kind", "unknown")
    recognition_task = None
    task_cleanup_pending = True


def process_result_transmission(task):
    """Send cached results only after model-frame locals have been released."""
    global recognition_task
    global task_cleanup_pending
    global finished_task_seq
    global finished_task_kind

    if task.get("result_tx_gc_pending"):
        task["first_image"] = None
        gc.collect()
        task["result_tx_gc_pending"] = False
        task["result_tx_next_ms"] = time.ticks_ms()
        log_task_stage(task, "RESULT_MEMORY_RELEASED")
        return

    now = time.ticks_ms()
    if time.ticks_diff(now, task["result_tx_next_ms"]) < 0:
        return

    index = task["result_tx_index"]
    copy_index = task["result_tx_copy"]
    entity_id = task["entities"][index][0]
    semantic_id = task["final_results"][index]
    details = "entity=%d semantic=%d index=%d copy=%d" % (
        entity_id, semantic_id, index, copy_index + 1)

    log_task_stage(task, "RESULT_SEND_START", details)
# 阶段日志记录器会分配短生命周期字符串和文件对象。在进入 UART 驱动前回收它们，
# 让结果发送从空闲堆开始。
    gc.collect()
    if not send_result(entity_id, semantic_id):
        log_task_stage(task, "RESULT_SEND_FAILED", details)
        now = time.ticks_ms()
        if note_tx_failure(task, "result", now):
            abandon_current_task("result_tx")
            return
        task["result_tx_next_ms"] = now + UART_TX_RESYNC_GAP_MS
        return
    task["result_tx_failures"] = 0
    task["result_tx_failure_started_ms"] = 0
    log_task_stage(task, "RESULT_SENT", details)

    copy_index += 1
    if copy_index < UART_RESULT_REPEAT_COUNT:
        task["result_tx_copy"] = copy_index
        task["result_tx_next_ms"] = time.ticks_ms() + UART_REPEAT_GAP_MS
        return

    index += 1
    if index < len(task["entities"]):
        task["result_tx_index"] = index
        task["result_tx_copy"] = 0
        task["result_tx_next_ms"] = time.ticks_ms() + UART_REPEAT_GAP_MS
        return

    log_task_stage(task, "TASK_DONE", "results=%s" % task["final_results"])
    finished_task_seq = task.get("request_seq", 0)
    finished_task_kind = task.get("kind", "unknown")
    recognition_task = None
    task_cleanup_pending = True


def fail_current_task(error):
    """Finish a failed transaction so one camera exception cannot stop UART."""
    if recognition_task is None:
        return
    log_task_stage(
        recognition_task,
        "TASK_EXCEPTION",
        "error=%s" % str(error).replace("\n", " "))
    recognition_task["capture_pending"] = False
    finish_task([TIMEOUT_SEMANTIC_ID] * len(recognition_task["entities"]))


def process_person_task():
    task = recognition_task
    task["attempts"] += 1
    semantic_id = None
    score = -1.0
    img = task.get("first_image")
    task["first_image"] = None

    log_task_stage(task, "MODEL_START", "kind=person")
    if img is not None and net_person is not None:
        try:
            objects = tf.classify(net_person, img, roi=PERSON_ROI)
            if objects:
                scores = objects[0].output()
                if scores:
                    semantic_id = scores.index(max(scores))
                    score = max(scores)
        except Exception:
            semantic_id = None
    log_task_stage(
        task,
        "MODEL_DONE",
        "kind=person semantic=%s" % semantic_id)

    if is_valid_semantic_id(semantic_id):
        if score > task["best_score"]:
            task["best_score"] = score
            task["best_id"] = semantic_id

        if semantic_id == task["last_id"]:
            task["stable_count"] += 1
        else:
            task["last_id"] = semantic_id
            task["stable_count"] = 1
    else:
        task["last_id"] = None
        task["stable_count"] = 0

    if task["stable_count"] >= PERSON_STABLE_FRAMES:
        finish_task([semantic_id])
    elif task["attempts"] >= MAX_RECOGNITION_FRAMES:
# 模型漏检时绝不能让控制器永久等待。
        result = (task["best_id"] if is_valid_semantic_id(task["best_id"])
                  else TIMEOUT_SEMANTIC_ID)
        finish_task([result])
    else:
        gc.collect()


def process_single_number_task():
    task = recognition_task
    task["attempts"] += 1
    img = task.get("first_image")
    task["first_image"] = None
    semantic_id = None

    log_task_stage(task, "MODEL_START", "kind=number_single")
    if img is not None and net_number is not None:
        try:
            (semantic_id, confidence, task["previous_box"],
             task["missing_frames"], input_spec) = classify_single_number(
                img,
                task["state"],
                task["previous_box"],
                task["missing_frames"],
            )
        except Exception:
            semantic_id = None
    log_task_stage(
        task,
        "MODEL_DONE",
        "kind=number_single semantic=%s" % semantic_id)

    if is_valid_semantic_id(semantic_id):
        if confidence > task["best_confidence"]:
            task["best_id"] = semantic_id
            task["best_confidence"] = confidence
        if semantic_id == task["last_id"]:
            task["stable_count"] += 1
        else:
            task["last_id"] = semantic_id
            task["stable_count"] = 1
    else:
        task["last_id"] = None
        task["stable_count"] = 0

    if task["stable_count"] >= NUMBER_STABLE_FRAMES:
        finish_task([semantic_id])
    elif task["attempts"] >= MAX_RECOGNITION_FRAMES:
        result = task["best_id"]
        finish_task([result if is_valid_semantic_id(result)
                     else TIMEOUT_SEMANTIC_ID])
    else:
        gc.collect()


def process_multi_number_task():
    task = recognition_task
    task["attempts"] += 1
    img = task.get("first_image")
    task["first_image"] = None
    digits = []
    input_specs = []

    log_task_stage(
        task,
        "MODEL_START",
        "kind=number_multi count=%d" % len(task["entities"]))
    if img is not None and net_number is not None:
        try:
            (digits, task["previous_boxes"], task["missing_frames"],
             input_specs) = (
                classify_multiple_numbers(
                    img,
                    task["state"],
                    len(task["entities"]),
                    task["previous_boxes"],
                    task["missing_frames"],
                )
            )
        except Exception:
            digits = []
    log_task_stage(
        task,
        "MODEL_DONE",
        "kind=number_multi results=%s" % digits)

    if len(digits) == len(task["entities"]):
# 保留 UART 请求中的实体顺序，因此完整结果元组可以像单个目标数字一样确认。
        task["last_complete_digits"] = list(digits)
        if digits == task["last_digits"]:
            task["stable_count"] += 1
        else:
            task["last_digits"] = list(digits)
            task["stable_count"] = 1
    else:
        task["last_digits"] = None
        task["stable_count"] = 0

    if task["stable_count"] >= NUMBER_STABLE_FRAMES:
        finish_task(digits)
    elif task["attempts"] >= MAX_RECOGNITION_FRAMES:
# 完整但不稳定的批次仍比伪造的一行零更有信息量。仅在 OCR 完全失败时保留零，
# 因为该 UART 协议没有错误结果的表示方式。
        result = task["last_complete_digits"]
        if result is None:
            result = [TIMEOUT_SEMANTIC_ID] * len(task["entities"])
        finish_task(result)
    else:
        gc.collect()


def process_recognition_task():
    task = recognition_task

# 接收帧只负责创建任务。摄像头准备和采集在此处执行，确保 UART 解析器立即返回，
# 并能干净地重新同步。
    if task.get("capture_pending"):
        if not task.get("capture_prepared"):
            log_task_stage(task, "CAPTURE_PREPARE_START", "kind=%s" % task["kind"])
            release_multi_canvas()
            unload_task_model()
            log_task_stage(
                task,
                "CAMERA_STREAM_READY",
                "kind=%s framebuffers=%d" % (
                    task["kind"], camera_buffer_count()))
            task["capture_prepared"] = True
            task["capture_started_ms"] = time.ticks_ms()
            log_task_stage(task, "CAPTURE_PREPARED", "kind=%s" % task["kind"])
            return

        if (time.ticks_diff(time.ticks_ms(), task["capture_started_ms"]) <
                CAPTURE_DELAY_MS):
            return
# 请求帧前释放解析器和日志记录器的短生命周期对象。
        gc.collect()
        log_task_stage(
            task,
            "CAPTURE_START",
            "kind=%s heap_free=%d framebuffers=%d" % (
                task["kind"], gc.mem_free(), camera_buffer_count()))
        try:
            discard_count = camera_buffer_count()
            if discard_count < FRESH_CAPTURE_DISCARD_FRAMES:
                discard_count = FRESH_CAPTURE_DISCARD_FRAMES
            for discard_index in range(discard_count):
                sensor.snapshot()
            task["first_image"] = sensor.snapshot()
            log_task_stage(
                task,
                "CAPTURE_DONE",
                "kind=%s source=request discard=%d" % (
                    task["kind"], discard_count))
        except Exception as error:
            task["first_image"] = None
            log_task_stage(
                task,
                "CAPTURE_FAILED",
                "error=%s" % str(error).replace("\n", " "))
        task["capture_pending"] = False

# 控制器收到采集 ACK 前，结果对它都是无效的。先重试单字节 ACK，成功前绝不发送结果。
    if task.get("ack_pending"):
        now = time.ticks_ms()
        next_ack_ms = task.get("ack_tx_next_ms", 0)
        if next_ack_ms and time.ticks_diff(now, next_ack_ms) < 0:
            return
        log_task_stage(task, "ACK_SEND_START")
        if not send_packet(
                ACK_REQUEST,
                task.get("ack_payload", ACK_PAYLOAD)):
            log_task_stage(task, "ACK_SEND_FAILED")
            if note_tx_failure(task, "ack", now):
                abandon_current_task("ack_tx")
                return
            task["ack_tx_next_ms"] = now + UART_TX_RESYNC_GAP_MS
            return
        task["ack_pending"] = False
        task["ack_tx_failures"] = 0
        task["ack_tx_failure_started_ms"] = 0
        log_task_stage(task, "ACK_SENT")

    if (task.get("first_image") is not None and
            not task.get("model_load_attempted")):
        model_kind = "person" if task["kind"] == "person" else "number"
        log_task_stage(task, "MODEL_LOAD_START", "kind=%s" % model_kind)
        model_loaded = load_task_model(model_kind)
        task["model_load_attempted"] = True
        log_task_stage(
            task,
            "MODEL_LOAD_DONE",
            "kind=%s loaded=%d" % (model_kind, 1 if model_loaded else 0))

# 上一次 UART 写入在事务中途停止。重试完全相同的待发送结果帧，绝不再次调用模型或改变语义 ID。
    if task.get("final_results") is not None:
        if not task.get("result_tx_pending"):
            finish_task(task["final_results"])
            return
        process_result_transmission(task)
        return
    if task["kind"] == "person":
        process_person_task()
    elif task["kind"] == "number_single":
        process_single_number_task()
    elif task["kind"] == "number_multi":
        process_multi_number_task()
    else:
        finish_task([TIMEOUT_SEMANTIC_ID] * len(task["entities"]))


# UART 解析器状态。
RX_HEAD_1 = 0
RX_HEAD_2 = 1
RX_TYPE = 2
RX_LENGTH = 3
RX_PAYLOAD = 4
RX_CHECKSUM = 5

rx_state = RX_HEAD_1
rx_type = 0
rx_length = 0
rx_payload = bytearray(TARGET_PAYLOAD_LEN)
rx_payload_index = 0
rx_last_byte_ms = 0


def reset_uart_parser():
    global rx_state
    global rx_type
    global rx_length
    global rx_payload_index
    global rx_last_byte_ms

    rx_state = RX_HEAD_1
    rx_type = 0
    rx_length = 0
    rx_payload_index = 0
    rx_last_byte_ms = 0


def parse_uart_byte(value):
    global rx_state
    global rx_type
    global rx_length
    global rx_payload
    global rx_payload_index
    global rx_last_byte_ms

    rx_last_byte_ms = time.ticks_ms()

    if rx_state == RX_HEAD_1:
        if value == FRAME_HEAD_1:
            rx_state = RX_HEAD_2
        return

    if rx_state == RX_HEAD_2:
        if value == FRAME_HEAD_2:
            rx_state = RX_TYPE
        elif value != FRAME_HEAD_1:
            rx_state = RX_HEAD_1
        return

    if rx_state == RX_TYPE:
        rx_type = value
        rx_state = RX_LENGTH
        return

    if rx_state == RX_LENGTH:
        rx_length = value
# 损坏的长度字节不能让解析器永久把后续帧当作负载消费，否则控制器会一直等待。
        if (rx_type != CMD_RECOGNIZE or
                (rx_length != BOX_PAYLOAD_LEN and
                 rx_length != TARGET_PAYLOAD_LEN)):
            reset_uart_parser()
            return
        rx_payload_index = 0
        rx_state = RX_PAYLOAD
        return

    if rx_state == RX_PAYLOAD:
        rx_payload[rx_payload_index] = value
        rx_payload_index += 1
        if rx_payload_index >= rx_length:
            rx_state = RX_CHECKSUM
        return

    if rx_state == RX_CHECKSUM:
        payload = rx_payload[:rx_length]
        expected = (rx_type + rx_length + sum(payload)) & 0xFF
        if value == expected:
            log_controller_request(rx_type, payload)
            handle_request(rx_type, payload)
        reset_uart_parser()
        return

    reset_uart_parser()


def main_loop():
    global task_cleanup_pending

    while True:
# 如果 UART 帧只收到一部分，在下一条命令到达前丢弃它。
# 否则一个坏字节就可能让解析器无限停留在 RX_PAYLOAD 中，污染后续所有请求。
        if (rx_state != RX_HEAD_1 and rx_last_byte_ms and
                time.ticks_diff(time.ticks_ms(), rx_last_byte_ms) >
                UART_FRAME_TIMEOUT_MS):
            reset_uart_parser()

        available = uart.any()
        if available:
            data = uart.read(available)
            if data:
                for value in data:
                    parse_uart_byte(value)

        if recognition_task is not None:
            try:
                process_recognition_task()
            except Exception as error:
# sensor.snapshot() 和图像分配可能在较窄的推理 try 块之外抛出异常。
# 绝不能让它们终止 UART 服务，使控制器在下一次请求时陷入等待。
                fail_current_task(error)

        if recognition_task is None:
            if task_cleanup_pending:
                collect_finished_task()
                task_cleanup_pending = False
            if start_next_pending_request():
                continue
# 保持传感器持续采集，但绝不保留这张请求前帧。
# 请求路径会在使用新采集图像推理前清空所有已配置的帧缓冲区。
            try:
                sensor.snapshot()
            except Exception:
                pass


if __name__ == "__main__":
    main_loop()


