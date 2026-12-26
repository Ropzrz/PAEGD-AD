from ultralytics import YOLO

# 1. 加载预训练模型
model = YOLO('yolov8n.pt') 

# 2. 对图片进行推理
# 可以传入单张图片、图片列表、甚至是一个视频文件
results = model.predict(source='./multi_view_outputs/view_0023_comparison.jpg', save=True, conf=0.25)

# 3. 解析结果
for result in results:
    # 打印检测到的类别 ID 和坐标
    print(result.boxes)
    
    # 展示结果（会弹出一个窗口）
    result.show()