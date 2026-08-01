基于深度学习的UNet的医学心脏图像语义分割项目 MSD心脏分割数据集 
以下文字及代码仅供参考。
Task02_Heart
@[toc]
![在这里插入图片描述](https://i-blog.csdnimg.cn/direct/6576acca411b405b813c9c71885f3333.png)



MSD Cardiac (也称 MSD Heart) 数据集是 MSD (Medical Segmentation Decathlon, 医学图像分割十项全能挑战赛) 中的 Task02 即第 2 个子任务，目标是从单模态 MR 图像中分割出左心房![在这里插入图片描述](https://i-blog.csdnimg.cn/direct/0820b1a0b5e1475aa950cf8c07451ea7.png)


数据集划分为训练集和验证集，其中训练集有989个样本，验证集有248个。

该医学图像心脏分割项目基于UNet网络实现，深度学习框架为PyTorch1.10


## 主要代码

1.1主要程序文件

1.2训练脚本 run.py

1.3交互式 ui.py

1.4指标图绘制和计算 plot. py

构建一个基于UNet的医学心脏图像语义分割项目，使用MSD心脏分割数据集（Task02_Heart），涉及以下几个关键步骤：

1. **环境搭建**
2. **数据准备**
3. **模型训练**
4. **UI界面设计**
5. **性能评估**

### 1. 环境搭建

#### 安装依赖库

首先，确保安装了所需的Python版本和相关库。可以使用以下命令来创建一个新的虚拟环境并安装必要的库：

```bash
conda create -n unet_cardiac python=3.8
conda activate unet_cardiac
pip install -r requirements.txt
```

`requirements.txt` 文件中应包含所有必要的库，例如 `torch`, `numpy`, `opencv-python`, `matplotlib` 等。

### 2. 数据准备

#### 数据集划分

假设你已经有了切片保存脚本和数据集划分脚本，这些脚本应该能够将原始的 `.nii.gz` 文件转换为 `.png` 格式，并且已经进行了适当的预处理（如过滤过小的标签）。

```python
# 示例代码：数据集划分脚本
import os
import random
from shutil import copyfile

def split_dataset(data_dir, train_ratio=0.8):
    # 获取所有文件路径
    all_files = [os.path.join(data_dir, f) for f in os.listdir(data_dir)]
    
    # 打乱文件列表
    random.shuffle(all_files)
    
    # 划分数据集
    split_index = int(len(all_files) * train_ratio)
    train_files = all_files[:split_index]
    val_files = all_files[split_index:]
    
    # 创建目录
    os.makedirs('train', exist_ok=True)
    os.makedirs('val', exist_ok=True)
    
    # 复制文件到相应目录
    for file in train_files:
        copyfile(file, os.path.join('train', os.path.basename(file)))
    for file in val_files:
        copyfile(file, os.path.join('val', os.path.basename(file)))

# 使用示例
split_dataset('path_to_data')
```

### 3. 模型训练
![在这里插入图片描述](https://i-blog.csdnimg.cn/direct/82e4eca167e9479485d379d3afb7b249.png)

#### UNet模型定义

```python
import torch
import torch.nn as nn
import torch.nn.functional as F

class UNet(nn.Module):
    def __init__(self, in_channels=1, out_channels=1):
        super(UNet, self).__init__()
        
        # Encoder
        self.encoder1 = self.conv_block(in_channels, 64)
        self.encoder2 = self.conv_block(64, 128)
        self.encoder3 = self.conv_block(128, 256)
        self.encoder4 = self.conv_block(256, 512)
        
        # Decoder
        self.decoder1 = self.conv_block(512 + 256, 256)
        self.decoder2 = self.conv_block(256 + 128, 128)
        self.decoder3 = self.conv_block(128 + 64, 64)
        self.final_conv = nn.Conv2d(64, out_channels, kernel_size=1)
        
    def conv_block(self, in_channels, out_channels):
        return nn.Sequential(
            nn.Conv2d(in_channels, out_channels, kernel_size=3, padding=1),
            nn.ReLU(inplace=True),
            nn.Conv2d(out_channels, out_channels, kernel_size=3, padding=1),
            nn.ReLU(inplace=True)
        )
    
    def forward(self, x):
        # Encoder
        e1 = self.encoder1(x)
        e2 = self.encoder2(F.max_pool2d(e1, 2))
        e3 = self.encoder3(F.max_pool2d(e2, 2))
        e4 = self.encoder4(F.max_pool2d(e3, 2))
        
        # Decoder
        d1 = self.decoder1(torch.cat([F.interpolate(e4, scale_factor=2), e3], dim=1))
        d2 = self.decoder2(torch.cat([F.interpolate(d1, scale_factor=2), e2], dim=1))
        d3 = self.decoder3(torch.cat([F.interpolate(d2, scale_factor=2), e1], dim=1))
        
        # Final convolution
        output = self.final_conv(d3)
        
        return output
```

#### 训练脚本

```python
import torch
import torch.optim as optim
from torch.utils.data import DataLoader
from torchvision.transforms import ToTensor
from dataset import CardiacDataset  # 假设你有一个自定义的数据集类

def train_model(model, device, train_loader, val_loader, num_epochs=10):
    model.to(device)
    criterion = nn.BCEWithLogitsLoss()
    optimizer = optim.Adam(model.parameters(), lr=0.001)
    
    for epoch in range(num_epochs):
        model.train()
        for batch_idx, (data, target) in enumerate(train_loader):
            data, target = data.to(device), target.to(device)
            optimizer.zero_grad()
            output = model(data)
            loss = criterion(output, target)
            loss.backward()
            optimizer.step()
            
            if batch_idx % 10 == 0:
                print(f'Train Epoch: {epoch} [{batch_idx}/{len(train_loader)}]\tLoss: {loss.item():.6f}')
        
        # Validation
        model.eval()
        val_loss = 0
        with torch.no_grad():
            for data, target in val_loader:
                data, target = data.to(device), target.to(device)
                output = model(data)
                val_loss += criterion(output, target).item()
        
        val_loss /= len(val_loader)
        print(f'Validation Loss: {val_loss:.6f}')

# 使用示例
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
model = UNet().to(device)
train_loader = DataLoader(CardiacDataset('train'), batch_size=4, shuffle=True)
val_loader = DataLoader(CardiacDataset('val'), batch_size=4, shuffle=False)
train_model(model, device, train_loader, val_loader)
```

### 4. UI界面设计

#### 使用PyQt5实现交互式UI

```python
import sys
from PyQt5.QtWidgets import QApplication, QMainWindow, QLabel, QPushButton, QVBoxLayout, QWidget, QFileDialog
from PyQt5.QtGui import QPixmap
import cv2
import numpy as np

class CardiacSegmentationApp(QMainWindow):
    def __init__(self):
        super().__init__()
        self.initUI()
        self.model = torch.load('path_to_model.pth')  # 加载已训练的模型
        
    def initUI(self):
        self.setWindowTitle('基于UNet的MSD心脏分割')
        self.setGeometry(100, 100, 800, 600)
        
        layout = QVBoxLayout()
        
        self.image_label = QLabel(self)
        layout.addWidget(self.image_label)
        
        self.load_button = QPushButton('上传图片', self)
        self.load_button.clicked.connect(self.load_image)
        layout.addWidget(self.load_button)
        
        self.segment_button = QPushButton('开始检测', self)
        self.segment_button.clicked.connect(self.segment_image)
        layout.addWidget(self.segment_button)
        
        container = QWidget()
        container.setLayout(layout)
        self.setCentralWidget(container)
        
    def load_image(self):
        options = QFileDialog.Options()
        file_name, _ = QFileDialog.getOpenFileName(self, '选择图像文件', '', 'Images (*.png *.jpg *.jpeg)', options=options)
        if file_name:
            self.image_path = file_name
            pixmap = QPixmap(file_name)
            self.image_label.setPixmap(pixmap.scaled(640, 640))
            
    def segment_image(self):
        if hasattr(self, 'image_path'):
            img = cv2.imread(self.image_path)
            img = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
            img = cv2.resize(img, (256, 256))  # 调整图像大小以适应模型输入
            
            # 预处理
            img_tensor = torch.from_numpy(img.transpose((2, 0, 1))).float().unsqueeze(0)
            img_tensor = img_tensor / 255.0  # 归一化
            
            # 推理
            self.model.eval()
            with torch.no_grad():
                output = self.model(img_tensor)
            
            # 后处理
            mask = (output.squeeze().cpu().numpy() > 0.5).astype(np.uint8) * 255
            mask = cv2.resize(mask, (img.shape[1], img.shape[0]))
            
            # 显示结果
            result_img = cv2.addWeighted(img, 1, mask, 0.5, 0)
            result_pixmap = QPixmap(result_img)
            self.image_label.setPixmap(result_pixmap)

if __name__ == '__main__':
    app = QApplication(sys.argv)
    ex = CardiacSegmentationApp()
    ex.show()
    sys.exit(app.exec_())
```
![在这里插入图片描述](https://i-blog.csdnimg.cn/direct/488c188768d44604b9bf6b23f3717454.png)

### 5. 性能评估

#### 绘制指标图

```python
import matplotlib.pyplot as plt
import numpy as np

def plot_metrics(history):
    plt.figure(figsize=(12, 4))
    
    plt.subplot(1, 2, 1)
    plt.plot(history['train_loss'], label='Train Loss')
    plt.plot(history['val_loss'], label='Validation Loss')
    plt.xlabel('Epochs')
    plt.ylabel('Loss')
    plt.legend

这段代码主要用于训练和验证基于UNet的医学心脏图像分割模型，并保存最佳模型权重。以下是代码的关键部分及其解释：

```python
def main(EPOCHES, BATCH_SIZE):
    train_log = training.run(train_data_loader)
    valid_log = validating.run(val_data_loader)

    if i > 30:
        scheduler.step()  # 更新学习率

    for k in train_log:
        if not k in train_logs:
            train_logs[k] = []
        train_logs[k].append(train_log[k])

    for k in valid_log:
        if not k in valid_logs:
            valid_logs[k] = []
        valid_logs[k].append(valid_log[k])

    if best_iou < valid_log['iou']:
        best_iou = valid_log['iou']
        # 保存模型
        torch.save(model.state_dict(), './weights/UNet.pt')

    plot(train_logs, valid_logs, os.path.join(sys.path[0], 'metrics'))

if __name__ == '__main__':
    os.makedirs(os.path.join(sys.path[0], 'weights'), exist_ok=True)

    EPOCHES = 50  # 算法迭代次数
    BATCH_SIZE = 4  # 批次大小

    main(EPOCHES, BATCH_SIZE)
```

### 代码解释

1. **函数定义**：
   - `main` 函数接受两个参数：`EPOCHES`（训练轮数）和 `BATCH_SIZE`（批次大小）。

2. **训练和验证**：
   - `train_log` 和 `valid_log` 分别存储训练和验证的日志信息。
   - 如果当前轮数 `i` 大于 30，则更新学习率。

3. **日志记录**：
   - 将训练和验证的日志信息分别添加到 `train_logs` 和 `valid_logs` 列表中。

4. **模型保存**：
   - 如果当前验证集的交并比（IoU）大于之前的最佳 IoU，则更新最佳 IoU 并保存模型权重到 `./weights/UNet.pt`。

5. **绘图**：
   - 使用 `plot` 函数绘制训练和验证的日志信息，并保存到 `metrics` 目录下。

6. **主程序**：
   - 创建 `weights` 目录（如果不存在）。
   - 设置训练轮数为 50，批次大小为 4。
   - 调用 `main` 函数开始训练。

### 注意事项

- 确保 `training.run` 和 `validating.run` 函数已经正确实现，并且返回了训练和验证的日志信息。
- `scheduler.step()` 用于调整学习率，确保 `scheduler` 已经正确初始化。
- `plot` 函数用于绘制训练和验证的日志信息，确保该函数已经实现。

### 示例代码

以下是 `plot` 函数的一个简单示例：

```python
import matplotlib.pyplot as plt
import numpy as np

def plot(train_logs, valid_logs, save_path):
    epochs = range(1, len(train_logs['loss']) + 1)

    plt.figure(figsize=(12, 6))
    plt.plot(epochs, train_logs['loss'], 'b', label='Training loss')
    plt.plot(epochs, valid_logs['loss'], 'r', label='Validation loss')
    plt.title('Training and Validation Loss')
    plt.xlabel('Epochs')
    plt.ylabel('Loss')
    plt.legend()
    plt.savefig(os.path.join(save_path, 'loss.png'))
    plt.show()

    plt.figure(figsize=(12, 6))
    plt.plot(epochs, train_logs['iou'], 'b', label='Training IoU')
    plt.plot(epochs, valid_logs['iou'], 'r', label='Validation IoU')
    plt.title('Training and Validation IoU')
    plt.xlabel('Epochs')
    plt.ylabel('IoU')
    plt.legend()
    plt.savefig(os.path.join(save_path, 'iou.png'))
    plt.show()
```

这个 `plot` 函数会绘制训练和验证的损失曲线以及 IoU 曲线，并将结果保存到指定路径。

![在这里插入图片描述](https://i-blog.csdnimg.cn/direct/9805c12eb6cc49f9b2f228e34bd3cbe0.png)

从图片中可以看到 JupyterLab 的终端输出，显示了基于 UNet 的医学心脏图像分割模型的训练和验证过程。以下是终端输出的关键信息：

### 终端输出解释

1. **训练和验证进度**：
   - 每个 epoch 结束时，会显示训练集和验证集的进度条。
   - 进度条旁边是当前 epoch 的完成百分比。

2. **性能指标**：
   - `train` 和 `valid` 行分别表示训练集和验证集的性能指标。
   - 主要指标包括：
     - `loss`：损失值
     - `iou`：交并比（Intersection over Union）
     - `dice`：Dice 系数
     - `hd`：Hausdorff 距离
     - `hd95`：95% Hausdorff 距离
     - `recall`：召回率
     - `specificity`：特异性
     - `precision`：精确率

3. **时间信息**：
   - 每个 epoch 的开始时间和结束时间。

### 示例代码

以下是 `run.py` 文件的部分代码示例，用于训练和验证模型：

```python
def main(EPOCHES, BATCH_SIZE):
    train_log = training.run(train_data_loader)
    valid_log = validating.run(val_data_loader)

    if i > 30:
        scheduler.step()  # 更新学习率

    for k in train_log:
        if not k in train_logs:
            train_logs[k] = []
        train_logs[k].append(train_log[k])

    for k in valid_log:
        if not k in valid_logs:
            valid_logs[k] = []
        valid_logs[k].append(valid_log[k])

    if best_iou < valid_log['iou']:
        best_iou = valid_log['iou']
        # 保存模型
        torch.save(model.state_dict(), './weights/UNet.pt')

    plot(train_logs, valid_logs, os.path.join(sys.path[0], 'metrics'))

if __name__ == '__main__':
    os.makedirs(os.path.join(sys.path[0], 'weights'), exist_ok=True)

    EPOCHES = 50  # 算法迭代次数
    BATCH_SIZE = 4  # 批次大小

    main(EPOCHES, BATCH_SIZE)
```

### 绘制指标图

以下是绘制训练和验证指标图的示例代码：

```python
import matplotlib.pyplot as plt
import numpy as np

def plot_metrics(train_logs, valid_logs, save_path):
    epochs = range(1, len(train_logs['loss']) + 1)

    plt.figure(figsize=(12, 6))
    plt.plot(epochs, train_logs['loss'], 'b', label='Training loss')
    plt.plot(epochs, valid_logs['loss'], 'r', label='Validation loss')
    plt.title('Training and Validation Loss')
    plt.xlabel('Epochs')
    plt.ylabel('Loss')
    plt.legend()
    plt.savefig(os.path.join(save_path, 'loss.png'))
    plt.show()

    plt.figure(figsize=(12, 6))
    plt.plot(epochs, train_logs['iou'], 'b', label='Training IoU')
    plt.plot(epochs, valid_logs['iou'], 'r', label='Validation IoU')
    plt.title('Training and Validation IoU')
    plt.xlabel('Epochs')
    plt.ylabel('IoU')
    plt.legend()
    plt.savefig(os.path.join(save_path, 'iou.png'))
    plt.show()

    plt.figure(figsize=(12, 6))
    plt.plot(epochs, train_logs['dice'], 'b', label='Training Dice')
    plt.plot(epochs, valid_logs['dice'], 'r', label='Validation Dice')
    plt.title('Training and Validation Dice')
    plt.xlabel('Epochs')
    plt.ylabel('Dice')
    plt.legend()
    plt.savefig(os.path.join(save_path, 'dice.png'))
    plt.show()

    plt.figure(figsize=(12, 6))
    plt.plot(epochs, train_logs['hd'], 'b', label='Training HD')
    plt.plot(epochs, valid_logs['hd'], 'r', label='Validation HD')
    plt.title('Training and Validation HD')
    plt.xlabel('Epochs')
    plt.ylabel('HD')
    plt.legend()
    plt.savefig(os.path.join(save_path, 'hd.png'))
    plt.show()

    plt.figure(figsize=(12, 6))
    plt.plot(epochs, train_logs['hd95'], 'b', label='Training HD95')
    plt.plot(epochs, valid_logs['hd95'], 'r', label='Validation HD95')
    plt.title('Training and Validation HD95')
    plt.xlabel('Epochs')
    plt.ylabel('HD95')
    plt.legend()
    plt.savefig(os.path.join(save_path, 'hd95.png'))
    plt.show()

    plt.figure(figsize=(12, 6))
    plt.plot(epochs, train_logs['recall'], 'b', label='Training Recall')
    plt.plot(epochs, valid_logs['recall'], 'r', label='Validation Recall')
    plt.title('Training and Validation Recall')
    plt.xlabel('Epochs')
    plt.ylabel('Recall')
    plt.legend()
    plt.savefig(os.path.join(save_path, 'recall.png'))
    plt.show()

    plt.figure(figsize=(12, 6))
    plt.plot(epochs, train_logs['specificity'], 'b', label='Training Specificity')
    plt.plot(epochs, valid_logs['specificity'], 'r', label='Validation Specificity')
    plt.title('Training and Validation Specificity')
    plt.xlabel('Epochs')
    plt.ylabel('Specificity')
    plt.legend()
    plt.savefig(os.path.join(save_path, 'specificity.png'))
    plt.show()

    plt.figure(figsize=(12, 6))
    plt.plot(epochs, train_logs['precision'], 'b', label='Training Precision')
    plt.plot(epochs, valid_logs['precision'], 'r', label='Validation Precision')
    plt.title('Training and Validation Precision')
    plt.xlabel('Epochs')
    plt.ylabel('Precision')
    plt.legend()
    plt.savefig(os.path.join(save_path, 'precision.png'))
    plt.show()

# 使用示例
plot_metrics(train_logs, valid_logs, './metrics')
```

### 总结

- **训练和验证**：使用 `training.run` 和 `validating.run` 函数进行训练和验证，并记录日志。
- **模型保存**：在验证集上达到最佳 IoU 时保存模型权重。
- **绘图**：使用 `matplotlib` 绘制训练和验证的损失、IoU、Dice、Hausdorff 距离、召回率、特异性和精确率曲线。

确保所有函数和模块已经正确实现，并且路径和文件名符合项目结构。
