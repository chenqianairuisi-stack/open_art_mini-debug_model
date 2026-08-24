import sensor
import tf
import gc

# 1. 初始化感光元件
sensor.reset()
sensor.set_pixformat(sensor.RGB565)

# 【提示】如果你发现运行一段时间后报错 Memory Error，请将 VGA 改为 QVGA
sensor.set_framesize(sensor.QVGA)
sensor.skip_frames(time = 500)

# 固定曝光，有利于 AI 识别稳定性
sensor.set_auto_exposure(False, 1050)
sensor.set_auto_gain(False)
sensor.set_auto_whitebal(False)

ROI = (32, 13, 258, 204)
# 2. 加载数字模型
net = None
try:
    # 修改为你的数字模型文件名
    # 注意：VGA 模式下建议 load_to_fb=False 以节省空间给图像
    net = tf.load("person_model.tflite", load_to_fb=True)
    #net = tf.load("number_model.tflite", load_to_fb=True)
    print("Number Model Loaded Successfully!")
except Exception as e:
    print("Model Load Failed:", e)

print("Starting Number Detection...")

while(True):
    # 拍照
    img = sensor.snapshot()

    if net:
        try:
            # 运行识别：使用标准 tf.classify 引用格式
            # 只识别截图中的 ROI 区域
            objs = tf.classify(net, img, roi=ROI)

            if objs:
                # 获取概率分布
                scores = objs[0].output()
                max_score = max(scores)
                idx = scores.index(max_score)

                # 1. 在 OpenMV IDE 左下角的终端打印结果
                print("Detected Number: %d, Confidence: %0.2f" % (idx, max_score))

                # 2. 在 OpenMV IDE 的缓冲区画面上绘制文字（红色）
                # 参数说明：坐标(10,10)，文字内容，颜色
                img.draw_string(10, 10, "ID: %d (Conf: %0.2f)" % (idx, max_score), color=(255, 0, 0), scale=2)

                # 3. 顺便画出 ROI 框，便于在 OpenMV IDE 里确认位置
                img.draw_rectangle(ROI[0], ROI[1], ROI[2], ROI[3], color=(0, 255, 0), thickness=2)

        except Exception as e:
            print("Inference Error:", e)

    # 显式清理内存
    gc.collect()
