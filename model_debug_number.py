# sensor：控制 OpenMV 摄像头，包括分辨率、曝光、增益和拍照。
import sensor
# image：创建模型输入画布、缩放图像以及绘制调试框。
import image
# tf：加载并运行 TensorFlow Lite 数字分类模型。
import tf
# gc：主动回收临时图像占用的内存，降低长时间运行时的内存压力。
import gc
# time：保留给 OpenMV 现场调试时增加延时或计时使用。
import time
# math：计算 Softmax 置信度时需要指数函数。
import math

# ============================================================================
# 文件用途和总体流程
# ============================================================================
# 本文件用于单独调试 number_model.tflite，不负责串口协议和任务调度。
#
# 单目标模式包含 5 个独立状态：{2}、{4}、{5}、{6}、{8}。
#   1. 每个状态使用自己的固定绿色 ROI，不再靠手工注释代码切换位置。
#   2. 左侧和右侧目标先在各自 ROI 中寻找数字笔画，再使用与多目标相同的
#      黄色裁剪预处理识别；黄色框就是本帧真正送入模型的有效源图区域。
#   3. 正中央的 {2}/{4}/{5} 继续使用已经调好的距离分流：远距离隐藏裁剪并放大，
#      中距离通常直接识别绿色 ROI，超近距离向绿色框外扩展取景。
#      {6}/{8} 使用左右单目标搜索流程并生成黄色裁剪框。
#   4. 正中央的中距离数字 1 和远距离 1 -> 8 误判保留原有几何兜底规则。
#   5. 所有状态都只使用当前帧，不进行连续多帧等待或平均。
#
# 多目标模式：
#   1. 先找白色数字板，黑色笔画只在板内搜索，速度快且背景干扰少。
#      板的亮色阈值把 B 通道限制在 0 附近，蓝色灯带不会被并进板子里。
#   2. 板内候选再按竖直重叠归为同一排，排除板边阴影和缝隙。
#   3. 正常视角下三位数字共用同一取景高度；透视差异过大时自动改为每位独立
#      取景，既保持普通场景稳定，也避免远处数字被近处大数字压缩得过小。
#   4. 按相邻数字中心线切开，每个数字只推理一次。
#   5. 按实际读序输出，且一帧最多识别 3 个目标。
#   6. 黄色框表示真正送入多目标模型预处理流程的源图区域。
#   7. 每位数字的画布尺寸由公共或自适应取景高度决定，缩放到模型输入尺寸
#      交给 tf.classify 内部完成。不要在脚本里预先把画布缩放到 96×96，
#      实测那样做会让识别结果全错。

# ==================== 功能开关 ====================
# 13 个识别状态的编号：5 个单目标状态、4 个双目标状态、4 个三目标状态。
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

# 只修改这一行即可切换识别状态。13 个状态均使用各自的 ROI/禁扫配置；
# 单目标状态均使用黄色裁剪框，多目标状态按配置的目标数量严格验收。
RECOGNITION_STATE = STATE_SINGLE_2
# 多目标模式的硬上限。切分阶段和推理阶段都会受此限制。
MAX_MULTI_TARGETS = 3

# True：按照摄像头画面从右向左输出。
# 当前摄像头画面相对实际场景是倒置的，例如 IDE 中看到 "9273"，
# 从右向左读取后才是实际顺序 "3729"。
SCAN_RIGHT_TO_LEFT = True

# 是否在多目标模式额外绘制扫描区、数字板和每位结果文字。
# 黄色目标裁剪框不受这个开关控制，多目标模式下始终绘制。
DRAW_DEBUG = False
# 是否用红色框显示“允许扫描区内部，但数字识别明确跳过”的区域。
# 当前只有多目标模式显示左右禁扫带；红框在推理完成后绘制，不会进入模型输入。
DRAW_FORBIDDEN = True
FORBIDDEN_COLOR = (255, 0, 0)
FORBIDDEN_THICKNESS = 2
# 是否把多目标模式第一帧的模型输入保存为 BMP。
# 写盘会明显降低帧率，只在核对模型实际输入时临时开启。
EXPORT_MODEL_INPUTS = False
# 是否每 PRINT_INTERVAL 帧打印一次多目标各阶段耗时和实测帧率。
# 帧率仍然不达标时打开它，可以直接看出时间花在找板、切分还是模型推理上。
MULTI_PROFILE = False
# 多目标复用画布按 16 像素为一级扩容。画布只会在当前尺寸装不下目标时增长，
# 不会随每帧一两个像素的框选抖动反复申请内存。
MULTI_CANVAS_GROW_STEP = 16

# ==================== 感光元件初始化 ====================
# 重置摄像头，清除上一次脚本留下的传感器设置。
sensor.reset()
# RGB565 与数字模型训练图片的彩色输入格式一致。
sensor.set_pixformat(sensor.RGB565)

# QVGA 为 320×240。它能控制帧缓冲区大小，给模型和临时裁剪图留出内存。
# 如果改为 VGA，OpenMV M7 可能因帧缓冲区过大而出现内存不足。
sensor.set_framesize(sensor.QVGA)
# 等待 500 毫秒，让传感器在初始化后输出稳定画面。
sensor.skip_frames(time = 500)

# 固定曝光、增益和白平衡，避免同一目标因自动调节而在不同帧发生亮度或色偏变化。
# 1050 是当前场景使用的曝光时间；现场光照改变较大时应重新标定。
sensor.set_auto_exposure(False, 1050)
sensor.set_auto_gain(False)
sensor.set_auto_whitebal(False)

# 三个单目标状态各自的固定搜索区域，格式为 (左上角 x, 左上角 y, 宽度, 高度)。
# 状态切换只改变当前使用的区域，不会修改多目标的 SCAN_ROI。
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

# 多目标找板只在这个外层范围内执行，范围外完全不参与扫描。
SCAN_ROI = OUTER_ROI
# 左侧固定背景区域不允许参与数字候选搜索。右侧边界保留一个可调缓冲，
# 以容纳贴近右边缘的数字；如果数字仍漏检，可继续增大 RIGHT_DIGIT_LIMIT_X。
LEFT_EXCLUDE_ROI = (20, 12, 46, 206)
RIGHT_DIGIT_LIMIT_X = 280
RIGHT_EXCLUDE_ROI = (RIGHT_DIGIT_LIMIT_X, 11, 17, 206)
# 两块禁扫区几乎贯穿外层 ROI 的完整高度，因此有效数字扫描区就是它们之间
# 的中间矩形。左边界为 20 + 46 = 66，右边界为 RIGHT_DIGIT_LIMIT_X。
MULTI_DIGIT_SCAN_ROI = (
    LEFT_EXCLUDE_ROI[0] + LEFT_EXCLUDE_ROI[2],
    SCAN_ROI[1],
    RIGHT_DIGIT_LIMIT_X - (LEFT_EXCLUDE_ROI[0] + LEFT_EXCLUDE_ROI[2]),
    SCAN_ROI[3],
)

# 模型输出下标与数字字符的对应表。
# 摄像头倒置只影响多个数字的读取顺序，不改变单个模型类别的下标。
NUMBER_LABELS = ("0", "1", "2", "3", "4", "5", "6", "7", "8", "9")
# 数字模型固定输入为 96×96；远距离裁剪会先缩放到这个尺寸再推理。
MODEL_INPUT_SIZE = 96
# 远距离隐藏裁剪的宽高比。1.10 与绿色 ROI 的构图接近，避免额外拉伸。
SINGLE_CROP_ASPECT = 1.10
# 裁剪高度约为黑色笔画高度的 2.20 倍，因此数字约占输入高度的 45%。
# 这样可以把远距离小数字放大到模型已经能稳定识别的中距离比例。
SINGLE_CROP_HEIGHT_SCALE = 2.20
# 在裁剪宽度计算中至少给数字左右合计保留 8 像素余量，防止切断横向笔画。
SINGLE_CROP_SIDE_MARGIN = 8
# 黑色笔画高度低于绿色 ROI 高度的 28% 时，判定为远距离目标。
# 只有这一档会进入隐藏放大裁剪；中距离继续使用原始绿色 ROI。
FAR_TARGET_HEIGHT_RATIO = 0.28
# 黑色笔画高度超过绿色 ROI 高度的 85% 时，判定为超近距离目标。
# 超近目标会向绿色框外扩展，使数字重新约占模型输入高度的 70%。
NEAR_TARGET_HEIGHT_RATIO = 0.85
NEAR_DIGIT_FILL_RATIO = 0.70
# 超近距离扩展区域的宽高比，接近当前绿色 ROI 的宽高比。
NEAR_CROP_ASPECT = 1.10
# 中距离数字 1 的几何兜底条件：外接框必须同时满足“细长”和“足够窄”。
MEDIUM_ONE_MAX_ASPECT = 0.62
MEDIUM_ONE_MAX_WIDTH_RATIO = 0.30
# 这是几何规则的显示置信度，不是模型输出的置信度。
MEDIUM_ONE_CONFIDENCE = 0.95
# 远距离先正常运行模型。只有模型以低置信度输出 8 时，才检查 1 的笔画结构。
FAR_ONE_MAX_WRONG_CONFIDENCE = 0.80
# 远距离结构规则确认是 1 后使用的显示置信度，不是模型置信度。
FAR_ONE_CONFIDENCE = 0.90
# RGB 三通道都不大于 120 时，把该像素看作数字的深色笔画。
FAR_ONE_DARK_RGB_MAX = 120
# 数字中段至少 60% 的采样行必须包含深色像素，否则结构信息不足。
FAR_ONE_MIN_ROW_COVERAGE = 0.60
# 数字 1 的中段应为窄竖线，平均横向跨度不能超过整个笔画框宽度的 40%。
FAR_ONE_MAX_CENTRAL_SPAN_RATIO = 0.40
# 各行笔画中心的最大漂移不能超过框宽的 20%，借此排除斜向数字 7。
FAR_ONE_MAX_CENTER_DRIFT_RATIO = 0.20
# 单目标候选笔画允许占绿色 ROI 高度的 15%～100%。
# 超近目标会被 ROI 上下边界截断成整高连通域，因此上限必须允许等于 ROI 高度。
# 贯穿整高的窄边线仍会由 is_structure_edge_line() 单独过滤。
SINGLE_MIN_DIGIT_HEIGHT_RATIO = 0.15
SINGLE_MAX_DIGIT_HEIGHT_RATIO = 1.00
# 单目标始终位于画面中央。候选中心超出横向 25% 或纵向 30% 时直接排除，
# 防止绿色 ROI 两侧的墙体、箱体等大块深色背景抢占最高评分。
SINGLE_CENTER_X_LIMIT_RATIO = 0.25
SINGLE_CENTER_Y_LIMIT_RATIO = 0.30
BOX_TRACK_ALPHA = 0.35
BOX_TRACK_MAX_CENTER_JUMP = 24
BOX_TRACK_HOLD_FRAMES = 2
BOX_TRACK_PAD_MIN = 2
BOX_TRACK_PAD_MAX = 6
# 每 5 帧打印一次识别结果，避免 IDE 串行终端刷新拖慢推理。
PRINT_INTERVAL = 5
# 单目标模式每 30 帧主动回收一次临时图像内存。
GC_INTERVAL = 30

# ==================== 黑色笔画与数字板切分参数 ====================
# LAB 阈值格式为 (L最小, L最大, A最小, A最大, B最小, B最大)。
# 黑色数字的 L 较低；蓝色背景的 B 通道为强负值，因此把 B 限制在 0 附近，
# 可以排除蓝色墙面。三组阈值由严到宽依次尝试，用于适应轻微曝光变化。
DARK_THRESHOLDS = (
    (0, 45, -25, 25, -25, 25),
    (0, 60, -30, 30, -30, 30),
    (0, 75, -35, 35, -35, 35),
)

# 多目标模式下，一个黑色连通域至少要有 80 个像素，避免把噪点当数字。
MIN_PIXELS = 80
# 数字笔画外接框的宽高比范围。下限需要兼容很细的数字 1。
MIN_AR = 0.04
MAX_AR = 0.95
EDGE_LINE_MIN_HEIGHT_RATIO = 0.95
EDGE_LINE_MAX_WIDTH = 10
EDGE_LINE_MAX_WIDTH_RATIO = 0.06
# 两个碎片在 x 方向的重叠达到较窄框宽度的 45% 时，才可能属于同一数字。
MERGE_X_OVERLAP = 0.45
# 只有竖直方向也明显重叠的碎片才允许合并。否则数字容易和上下的阴影、
# 地面缝隙连成一个又高又宽的框，随后被宽高比过滤掉，整位数字直接丢失。
MERGE_Y_OVERLAP = 0.35
# 印刷数字的外接框内部会包含白色空隙；墙体、立柱等误检通常接近实心黑块。
# 黑色像素超过外接框面积的 72% 时，按高密度背景块过滤。
MAX_DIGIT_INK_DENSITY = 0.72
# 在候选框上下左右留出 3 像素间隔，再各采样一条 4 像素宽的背景带。
DIGIT_BACKGROUND_GAP = 3
DIGIT_BACKGROUND_BAND = 4
# 至少两侧背景带的 LAB 亮度均值达到 55，才认为数字位于亮色号码牌上。
# 板内搜索时同排结构已经能排除大部分背景，这条检查只用于没找到数字板的兜底
# 帧，以及整帧只剩一个候选、没有同排数字可以互相印证的情况。
# 每次检查要做 4 次 get_statistics，逐框都调用会明显拉低帧率。
DIGIT_BACKGROUND_MIN_L = 55
DIGIT_BACKGROUND_MIN_BRIGHT_SIDES = 2

# 多目标模式先用以下 LAB 阈值寻找亮色数字板，再在板内查找黑色数字。
# 关键是 B 通道下限：蓝色灯带的 B 是强负值（现场约 -60 以下），把下限收到
# -25 后蓝色不再满足亮色阈值，板框上边界就会停在白色牌面的真实上沿。
PLATE_THRESHOLDS = (
    (60, 100, -20, 20, -25, 25),
    (48, 100, -28, 28, -32, 32),
)
# 数字板的最小尺寸，用于过滤地面和货架的小块高亮区域。
PLATE_MIN_W = 120
PLATE_MIN_H = 55

# find_blobs 的搜索步长。步长只影响“从哪些像素开始尝试生长连通域”，
# 一旦命中，填充算法仍然逐像素精确，因此外接框不会因为放大步长而变差。
# 数字板至少 120×55，用 8 像素步长去找它绝不会漏，但扫描区 312×232 的
# 种子点数量会降到默认值的十几分之一。
PLATE_X_STRIDE = 8
PLATE_Y_STRIDE = 8
# 数字笔画最小高度 22 像素、宽度通常在 10 像素以上，2 像素步长是安全的。
# 默认 y_stride 为 1，改成 2 可以省掉一半的种子扫描。
DIGIT_X_STRIDE = 2
DIGIT_Y_STRIDE = 2

# 多目标数字笔画至少应达到数字板高度的 30%。
# 透视会让远端那一位明显变小，比例定得太高会把它整位筛掉。
DIGIT_MIN_HEIGHT_RATIO = 0.30
# 不论数字板多大，笔画绝对高度低于该值一律按噪点丢弃。
MULTI_MIN_DIGIT_HEIGHT = 18
# 同排判定：候选与最高数字的竖直重叠必须达到较矮框高度的 45%。
# 板边阴影、牌面缝隙虽然也可能满足黑色阈值，但很少和数字处在同一排高度。
ROW_MIN_Y_OVERLAP = 0.45
# 同排数字相对最高数字的高度比值下限，同样为透视预留余量。
ROW_MIN_HEIGHT_RATIO = 0.35

# 取景高度按数字笔画高度上下各扩展 16%。透视较小时，同一帧内三位数字仍
# 共用同一组上下边界；透视过大时改为每位独立计算，避免近处大数字把远处
# 数字的黄色框同时撑高、撑宽，最终把相邻数字或背景混入模型输入。
CROP_PAD_RATIO = 0.16
# 每位数字补背景后的画布宽度约为画布高度的 85%。
CROP_WIDTH_HEIGHT_RATIO = 0.85
# 最高数字超过最矮数字的 1.60 倍时，认为透视差异较大，切换独立裁剪。
# 数值调小会更早启用独立裁剪；调大则会更多地保留原来的公共裁剪。
PERSPECTIVE_HEIGHT_RATIO = 1.40
# 即使各位高度接近，只要整排上下跨度超过最高数字的 1.35 倍，也切换独立
# 裁剪，用于处理同排数字在画面中上下错位明显的情况。
PERSPECTIVE_ROW_SPAN_RATIO = 1.20

# 至少找到一个有效数字后才返回多目标切分结果。
EXPECT_MIN = 1

# ==================== 加载数字模型 ====================
net = None
try:
    # 模型加载到帧缓冲区，可提高推理速度；当前 QVGA 配置有足够内存。
    # 如果将分辨率改为 VGA 并出现内存不足，应把 load_to_fb 改为 False。
    net = tf.load("number_model.tflite", load_to_fb=True)
    print("Number Model Loaded Successfully!")
except Exception as e:
    print("Model Load Failed:", e)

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
        net,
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
    objects = tf.classify(net, img, roi=model_roi)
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
    objects = tf.classify(net, img, roi=search_roi)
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
    except Exception as e:
        # 复用画布申请失败时保留原来的逐位临时画布路径，识别功能不会因此中断。
        multi_digit_canvas = None
        multi_canvas_width = 0
        multi_canvas_height = 0
        print("Multi canvas allocation failed:", e)
        return None


def classify_crop(img, input_spec, export_index=None, reusable_canvas=None):
    """
    根据一位数字的输入参数创建画布并执行一次模型分类。

    先用数字间的干净背景铺满画布，再把真实数字源图居中贴入。这样既保持数字
    原始比例，又不会用纯黑或纯白硬边填充。export_index 不为 None 时，会把
    当前画布保存到摄像头文件系统，方便核对模型实际看到的图像。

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

        # 只在指定导出帧保存，避免持续写盘拖慢实时识别。
        if export_index is not None:
            filename = "/model_input_%d.bmp" % export_index
            digit_img.save(filename, roi=canvas_roi)
            print("Saved %s size=%dx%d source=%s" % (
                filename, canvas_w, canvas_h, str(source)))
        # 画布已经只包含单个数字。min_scale=1.0 配合零重叠表示只对整张图
        # 推理一次，不做滑窗；缩放到模型输入尺寸由 tf.classify 自己完成。
        objs = tf.classify(
            net,
            digit_img,
            roi=canvas_roi,
            min_scale=1.0,
            scale_mul=0.5,
            x_overlap=0.0,
            y_overlap=0.0,
        )
    except Exception as e:
        # 内存不足、图像创建失败或模型异常都统一返回空结果，主循环继续运行。
        print("Inference Error:", e)
        return (None, 0.0)

    if not objs:
        return (None, 0.0)

    scores = objs[0].output()
    if not scores:
        return (None, 0.0)

    # 与单目标流程保持一致，返回 0～1 的 Softmax 置信度而不是模型原始分数。
    return prediction_from_logits(scores)


def classify_side_single_target(img, digit_box, crop_limit=None):
    """
    使用黄色裁剪预处理识别左侧或右侧的一个目标。

    左右侧的固定 ROI 只负责排除画面中央和另一侧的目标。找到黑色数字笔画后，
    仍然调用 boxes_to_crops() 生成与多目标完全相同的取景高度、左右留白和背景
    填充参数，再调用 classify_crop() 推理一次。这样左右目标能使用已经验证正确的
    黄色框构图，同时又不会进入多目标找板、排序或最多三位的流程。

    返回值为 (类别下标, 置信度, 黄色框参数, 复用画布)。找不到有效裁剪时，
    类别下标和黄色框参数均返回 None。
    """
    input_specs = boxes_to_crops(
        [digit_box], img.width(), img.height(), crop_limit) \
        if digit_box is not None else []
    if not input_specs:
        return (None, 0.0, None, None)

    # 单目标只取第一项；列表形式是为了直接复用多目标画布接口。
    input_spec = input_specs[0]
    reusable_canvas = ensure_multi_canvas(input_specs)
    idx, confidence = classify_crop(
        img, input_spec, None, reusable_canvas)
    return (idx, confidence, input_spec, reusable_canvas)


def report_result(digits, confs):
    """
    汇总并打印多目标识别结果。

    当前调试脚本只输出到 IDE 终端。接入正式程序时，可在此处按照
    main_final.py 的 0x41 协议封装实体编号、数字数量和各位数字。
    """
    text = digits_to_text(digits)
    # 把每位数字的置信度格式化为两位小数，保持与数字顺序一致。
    detail = ""
    for c in confs:
        detail += "%0.2f " % c
    print(">>> NUMBERS: %s   conf: %s" % (text, detail))

    # 正式接入 main_final.py 时，按以下顺序构造变长负载：
    # [实体编号, 数字数量, 第一个数字, 第二个数字, ...]。
    # 然后使用正式程序中的数据包发送函数，以 0x41 作为消息类型发送。
    return text


# 根据顶部状态选择当前状态的搜索区域、黄色裁剪上限和多目标禁扫带。
single_roi_by_state = {
    STATE_SINGLE_2: SINGLE_2_ROI,
    STATE_SINGLE_4: SINGLE_RIGHT_ROI,
    STATE_SINGLE_5: SINGLE_4_ROI,
    STATE_SINGLE_6: SINGLE_LEFT_ROI,
    STATE_SINGLE_8: SINGLE_5_ROI,
}
multi_forbidden_by_state = {
    STATE_MULTI_45: MULTI_FORBIDDEN_45,
    STATE_MULTI_56: MULTI_FORBIDDEN_56,
    STATE_MULTI_15: MULTI_FORBIDDEN_15,
    STATE_MULTI_35: MULTI_FORBIDDEN_35,
    STATE_MULTI_456: MULTI_FORBIDDEN_456,
    STATE_MULTI_135: MULTI_FORBIDDEN_135,
    STATE_MULTI_345: MULTI_FORBIDDEN_345,
    STATE_MULTI_156: MULTI_FORBIDDEN_156,
}
multi_target_count_by_state = {
    STATE_MULTI_45: 2,
    STATE_MULTI_56: 2,
    STATE_MULTI_15: 2,
    STATE_MULTI_35: 2,
    STATE_MULTI_456: 3,
    STATE_MULTI_135: 3,
    STATE_MULTI_345: 3,
    STATE_MULTI_156: 3,
}
if RECOGNITION_STATE in single_roi_by_state:
    active_single_roi = intersect_rois(single_roi_by_state[RECOGNITION_STATE], OUTER_ROI)
    active_multi_forbidden = ()
    active_target_count = 1
    single_state_name = str(RECOGNITION_STATE)
elif RECOGNITION_STATE in multi_forbidden_by_state:
    active_single_roi = None
    active_multi_forbidden = multi_forbidden_by_state[RECOGNITION_STATE]
    active_target_count = multi_target_count_by_state[RECOGNITION_STATE]
    single_state_name = None
else:
    RECOGNITION_STATE = STATE_SINGLE_6
    active_single_roi = intersect_rois(SINGLE_LEFT_ROI, OUTER_ROI)
    active_multi_forbidden = ()
    active_target_count = 1
    single_state_name = str(RECOGNITION_STATE)
    print("Invalid recognition state, fallback to single 6")

multi_state = RECOGNITION_STATE in MULTI_STATES

# 启动时打印当前状态，便于确认顶部 RECOGNITION_STATE 是否已经生效。
if multi_state:
    print("Starting Multi-Target Detection (max %d)..." % MAX_MULTI_TARGETS)
else:
    print("Starting Single-Target Detection (%s)..." % single_state_name)

# 多目标导出标记：保证一次启动过程中只导出一帧模型输入。
model_inputs_exported = False
# 多目标帧计数：只用于控制终端打印频率，不参与多帧稳定判断。
multi_frame_count = 0
# 多目标复用画布及其物理尺寸。首次真正找到数字后才申请，空画面不占额外内存。
multi_digit_canvas = None
multi_canvas_width = 0
multi_canvas_height = 0
# MULTI_PROFILE 打开时用于计算实测帧率的上一次打印时刻。
profile_last_ms = time.ticks_ms()
# 单目标帧计数：控制打印与垃圾回收频率，不参与多帧稳定判断。
single_roi_frame_count = 0
single_previous_box = None
single_missing_frames = 0
multi_previous_boxes = []
multi_missing_frames = 0

# ==================== 实时识别主循环 ====================
while(True):
    # 每轮只拍摄一帧；所有定位、裁剪、分类和绘制均在这一帧内完成。
    img = sensor.snapshot()

    # 模型加载失败时不执行任何推理，回收内存后继续拍照，避免脚本退出。
    if not net:
        gc.collect()
        continue

    # ---------- 单目标识别流程 ----------
    # 单目标每帧的执行顺序：
    #   1. 在当前左、右或中央绿色 ROI 内找黑色数字笔画框。
    #   2. 五个单目标状态都根据笔画框生成一个黄色裁剪。
    #   3. 当前帧只推理一次，不等待后续帧，也不进行多帧平均。
    #   4. 推理结束后才绘制文字、绿色框和可能存在的黄色框。
    if not multi_state:
        # 保存本帧真正送入模型的黄色裁剪参数。
        side_input_spec = None
        side_reusable_canvas = None
        try:
            single_roi_frame_count += 1
            # digit_box 只描述黑色笔画，不等同于真正送入模型的图像区域。
            detected_box = find_single_digit_box(img, active_single_roi)
            if detected_box is not None:
                digit_box = smooth_box(
                    single_previous_box,
                    detected_box,
                    active_single_roi,
                    img.width(),
                    img.height(),
                )
                single_previous_box = digit_box
                single_missing_frames = 0
            elif (single_previous_box is not None and
                  single_missing_frames < BOX_TRACK_HOLD_FRAMES):
                digit_box = single_previous_box
                single_missing_frames += 1
            else:
                digit_box = None
                single_previous_box = None
                single_missing_frames += 1

            # 五个单目标状态统一使用黄色裁剪预处理；crop_limit 会把黄色
            # 框的四条边严格夹在当前状态的绿色 ROI 内。
            idx, confidence, side_input_spec, side_reusable_canvas = (
                classify_side_single_target(img, digit_box, active_single_roi)
            )

            # 为降低 IDE 串行输出开销，终端每 PRINT_INTERVAL 帧打印一次。
            # 画面文字仍每帧更新，方便实时观察当前类别。
            if idx is not None:
                if single_roi_frame_count % PRINT_INTERVAL == 0:
                    print("Detected Number: %d, Confidence: %0.2f" % (
                        idx, confidence))
                img.draw_string(10, 10, "ID: %d (Conf: %0.2f)" % (idx, confidence),
                                 color=(255, 0, 0), scale=2)
            elif single_roi_frame_count % PRINT_INTERVAL == 0:
                print("No digit found in ROI")
        except Exception as e:
            # 单帧异常不终止主循环，下一帧会重新定位并推理。
            print("Inference Error:", e)

        # 绿色框始终表示当前状态的固定搜索区域。
        img.draw_rectangle(active_single_roi[0], active_single_roi[1],
                           active_single_roi[2], active_single_roi[3],
                           color=(0, 255, 0), thickness=2)
        # 画出真正送入模型预处理的黄色源图区域。
        # 必须在推理结束后绘制，保证黄色像素不会进入当前帧模型输入。
        if side_input_spec is not None:
            side_source = side_input_spec[0]
            img.draw_rectangle(side_source[0], side_source[1],
                               side_source[2], side_source[3],
                               color=(255, 255, 0), thickness=2)
        # 红框状态机必须最后绘制，便于确认当前识别允许范围；这些标记不会
        # 进入下一帧模型输入。
        draw_forbidden_regions(img)
        # 正常每 30 帧回收一次。若侧边复用画布申请失败并退回临时画布，
        # 则当前帧立即回收，防止连续申请大图像耗尽内存。
        if ((side_input_spec is not None and side_reusable_canvas is None) or
                single_roi_frame_count % GC_INTERVAL == 0):
            gc.collect()
        # 单目标模式处理完当前帧后直接进入下一轮，不执行下面的多目标流程。
        continue

    # ---------- 多目标识别流程 ----------
    # 多目标每帧的执行顺序：找数字板 -> 板内找笔画 -> 归为同一排 ->
    # 生成每位输入 -> 逐位分类。
    # 所有框线都在推理完成后绘制，确保每位模型输入来自未修改的原始相机图像。
    multi_frame_count += 1
    if MULTI_PROFILE:
        stage_start = time.ticks_ms()
    # 第一步：寻找白色数字板，把后面的黑色搜索限制在板内。
    allowed_multi_rois = subtract_rois(SCAN_ROI, active_multi_forbidden)
    allowed_multi_roi = allowed_multi_rois[0] if len(allowed_multi_rois) == 1 else None
    plate = find_plate(img, allowed_multi_rois)
    # 第二步：黑色笔画始终只能在固定中间有效区内搜索。找到数字板时再取
    # 数字板与有效区的交集，左右墙体、立柱以及外层 ROI 之外都不会参与扫描。
    if plate is not None:
        digit_search_rois = [intersect_rois(plate, roi) for roi in allowed_multi_rois]
        digit_search_rois = [roi for roi in digit_search_rois if roi is not None]
        digit_search_roi = digit_search_rois[0] if len(digit_search_rois) == 1 else None
        search_height = plate[3]
    else:
        digit_search_roi = allowed_multi_roi
        search_height = SCAN_ROI[3]
    candidates = []
    for scan_piece in (digit_search_rois if plate is not None else allowed_multi_rois):
        candidates.extend(find_digit_boxes(img, scan_piece, search_height))
    # 右边缘目标可能只露出部分白色数字板，导致“数字板交集”过窄。
    # 候选少于两个时，在完整有效扫描区补搜一次；仍然不会进入左侧禁区或
    # RIGHT_DIGIT_LIMIT_X 之外的背景区域。
    candidates = [box for box in candidates if box_in_any_roi(box, allowed_multi_rois)]
    # 第三步：按竖直重叠归为同一排，得到本帧真正要识别的数字。
    boxes = select_digit_row(img, candidates, plate is not None)
    if len(boxes) != active_target_count:
        boxes = []
    boxes, multi_missing_frames = stabilize_multi_boxes(
        boxes,
        multi_previous_boxes,
        allowed_multi_rois,
        active_target_count,
        img.width(),
        img.height(),
        multi_missing_frames,
    )
    if boxes:
        multi_previous_boxes = list(boxes)
    elif multi_missing_frames > BOX_TRACK_HOLD_FRAMES:
        multi_previous_boxes = []
    # 第四步：生成每位数字的源图和背景填充参数；大透视时自动独立取景。
    input_specs = boxes_to_crops(
        boxes,
        img.width(),
        img.height(),
        allowed_multi_rois,
    ) if boxes else []
    # 再做一次硬截断，防止以后修改切分函数时突破 3 个目标的上限。
    input_specs = input_specs[:MAX_MULTI_TARGETS]
    if MULTI_PROFILE:
        # 到这里为止的耗时全部属于定位和切分，还没有调用模型。
        locate_ms = time.ticks_diff(time.ticks_ms(), stage_start)
        stage_start = time.ticks_ms()
    digits = []
    confs = []
    # 只有导出开关开启、尚未导出且当前确实找到数字时，才导出这一帧。
    export_this_frame = (
        EXPORT_MODEL_INPUTS and not model_inputs_exported and len(input_specs) > 0)
    # 三位数字依次使用同一张画布，去掉每位一次的大块图像内存申请。
    reusable_canvas = ensure_multi_canvas(input_specs)
    # 第五步：按照读序逐位分类，每个目标只调用一次模型。
    for i in range(len(input_specs)):
        input_spec = input_specs[i]
        export_index = i if export_this_frame else None
        idx, conf = classify_crop(img, input_spec, export_index, reusable_canvas)
        digits.append(idx)
        confs.append(conf)

    if MULTI_PROFILE:
        # 这段耗时包含画布贴图和每位一次的模型推理。
        infer_ms = time.ticks_diff(time.ticks_ms(), stage_start)
        if multi_frame_count % PRINT_INTERVAL == 0:
            now = time.ticks_ms()
            frame_ms = time.ticks_diff(now, profile_last_ms) / PRINT_INTERVAL
            profile_last_ms = now
            print("locate %dms  infer %dms(%d)  frame %dms  fps %.1f" % (
                locate_ms, infer_ms, len(input_specs), frame_ms,
                1000.0 / frame_ms if frame_ms > 0 else 0.0))

    # 导出成功后锁定标记，本次脚本运行期间不再重复写盘。
    if export_this_frame:
        model_inputs_exported = True
        print("Model input export complete: %d image(s), camera root directory" % len(boxes))

    # 至少有一个数字时才拼接结果文本。
    # IDE 串行终端每帧打印会明显拖慢帧率，因此和单目标一样按间隔打印，
    # 画面上的文字仍每帧更新。
    result_text = ""
    if digits:
        result_text = digits_to_text(digits)
        if multi_frame_count % PRINT_INTERVAL == 0:
            report_result(digits, confs)

    # 黄色框表示多目标模式中每个数字的真实源图区域。
    # 绘制发生在全部推理之后，所以黄色像素绝不会进入本帧模型输入。
    for input_spec in input_specs:
        source = input_spec[0]
        img.draw_rectangle(source[0], source[1], source[2], source[3],
                           color=(255, 255, 0), thickness=2)

    # 额外调试信息默认关闭，避免画面过于拥挤。
    if DRAW_DEBUG:
        # 绿色细框：排除左右固定背景后的真实数字扫描范围。
        debug_multi_roi = allowed_multi_roi or SCAN_ROI
        img.draw_rectangle(debug_multi_roi[0], debug_multi_roi[1],
                           debug_multi_roi[2], debug_multi_roi[3],
                           color=(0, 255, 0), thickness=1)
        if plate is not None:
            # 青色框：检测到的白色数字板。上边界应贴着牌面，不应伸进蓝色区域。
            img.draw_rectangle(plate[0], plate[1], plate[2], plate[3],
                               color=(0, 255, 255), thickness=1)
        # 品红细框：被判为同一排的每个黑色笔画框，用于核对是否漏位。
        for box in boxes:
            img.draw_rectangle(box[0], box[1], box[2], box[3],
                               color=(255, 0, 255), thickness=1)
        # 红色文字：每个黄色裁剪区域对应的分类结果。
        for i in range(len(input_specs)):
            source = input_specs[i][0]
            img.draw_string(source[0], max(0, source[1] - 14), digit_char(digits[i]),
                            color=(255, 0, 0), scale=1)
        if result_text:
            # 左上角绿色文字：按真实读序拼接后的完整数字串。
            img.draw_string(6, 6, result_text, color=(0, 255, 0), scale=2)

    # 红框状态机最后绘制，标出本帧不允许参与多目标识别的区域。
    draw_forbidden_regions(img)

    # 复用画布长期保留，不需要每帧回收；模型返回对象等小块临时内存每 30 帧
    # 集中清理一次即可。若复用画布申请失败并退回临时画布，则仍每帧回收，
    # 防止连续创建大图像导致内存不足。
    if ((input_specs and reusable_canvas is None) or
            multi_frame_count % GC_INTERVAL == 0):
        gc.collect()
