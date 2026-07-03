#模型单独的对算术份额部分进行分类，
import torch
import torch.nn as nn
import torch.optim as optim
from matplotlib import pyplot as plt, cm
from torch.utils.data import Dataset, DataLoader, Subset
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import confusion_matrix
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
# 改进的数据集类
class SafeDataset(Dataset):
    def __init__(self, data_path, label_path, noise_std=0):
        # 加载数据
        self.raw_data = np.load(data_path).astype(np.float32)
        self.labels = np.load(label_path).squeeze().astype(np.int32)

        self.data = self.raw_data[:, 200:2200]
        # 数据验证
        assert np.abs(self.raw_data).max() > 1e-3, "检测到无效数据(全零)"
        assert len(np.unique(self.labels)) >= 2, "需要至少两个类别"
        assert self.data.ndim == 2, "数据应为二维数组 [样本数, 特征数]"
        assert len(self.data) == len(self.labels), "数据与标签数量不匹配"
        assert np.issubdtype(self.labels.dtype, np.integer), "标签必须为整数"

        # 自动处理类别不平衡
        class_counts = np.bincount(self.labels)
        self.weights = 1. / torch.tensor(class_counts, dtype=torch.float)

        print(f"\n类别权重: {dict(zip(range(len(class_counts)), 1 / class_counts))}")

        self.feature_size = self.data.shape[1]
        print(f"截取后特征维度: {self.feature_size}")

        # 显示数据信息
        print("\n数据集信息:")
        print(f"样本数量: {len(self)}")
        print(f"特征维度: {self.feature_size}")
        unique, counts = np.unique(self.labels, return_counts=True)
        print("类别分布:")
        for cls, cnt in zip(unique, counts):
            print(f"  Class {cls}: {cnt} ({cnt / len(self):.2%})")

    def __len__(self):
        return len(self.data)

    def __getitem__(self, idx):
        signal = self.data[idx]  # 输入原始信号数据
        label = self.labels[idx] # 以及对应的标签

        return (
            torch.FloatTensor(signal).unsqueeze(0),  # (1, feature_size)
            torch.LongTensor([label])
        )


# CNN模型
class SafeCNN(nn.Module):
    def __init__(self, input_size):
        super().__init__()
# 通道，卷积核，窗口大小，填充
        '''
        self.features = nn.Sequential(
            nn.Conv1d(1, 32, 10, stride=2, padding=4),
            nn.BatchNorm1d(32),
            nn.ReLU(),
            nn.AdaptiveAvgPool1d(64)
        )
         '''
        self.features = nn.Sequential(
            nn.Conv1d(1, 16, 5, padding=2),
            nn.ReLU(),
            nn.Conv1d(16, 32, 10, stride=2, padding=4),
            nn.BatchNorm1d(32),
            nn.AdaptiveAvgPool1d(64)  
        )


        # 动态全连接层计算
        with torch.no_grad():
            test_input = torch.randn(2, 1, input_size)  # 至少2个样本
            conv_out = self.features(test_input)
            self.fc_in = conv_out.view(2, -1).shape[1]
            print(f"\n维度验证:")
            print(f"输入维度: {test_input.shape}")
            print(f"卷积输出: {conv_out.shape}")
            print(f"全连接层输入: {self.fc_in}")

        self.classifier = nn.Sequential(
            nn.Linear(self.fc_in, 128),
            nn.ReLU(),
            nn.Dropout(0.5),
            nn.Linear(128, 2)
        )

    def forward(self, x):
        x = self.features(x)
        x = x.view(x.size(0), -1)
        return self.classifier(x)


# 安全训练器
class SafeTrainer:
    def __init__(self, model, train_loader, val_loader,class_weights=None):
        self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        self.model = model.to(self.device)
        self.train_loader = train_loader
        self.val_loader = val_loader

        self.optimizer = optim.AdamW(model.parameters(), lr=1e-5, weight_decay=1e-3) # 学习率

        self.scheduler = optim.lr_scheduler.ReduceLROnPlateau(
            self.optimizer,
            mode='max',  # 监控验证准确率
            factor=0.5,  # 学习率衰减系数
            patience=5,  # 连续5个epoch无提升则衰减
            verbose=True,  # 显示调整日志
            threshold=0.001,  # 认为0.1%以上的提升才有效
            threshold_mode='rel'
        )
        if class_weights is not None:
            self.criterion = nn.CrossEntropyLoss(weight=class_weights.to(self.device))
        else:
            self.criterion = nn.CrossEntropyLoss()

        self.scaler = torch.cuda.amp.GradScaler()

    def train_epoch(self, epoch):
        self.model.train()
        total_loss = 0.0
        correct = 0

        for inputs, labels in self.train_loader:
            inputs = inputs.to(self.device)
            labels = labels.squeeze().to(self.device)

            # 混合精度训练
            with torch.cuda.amp.autocast():
                outputs = self.model(inputs)
                loss = self.criterion(outputs, labels)

            # 反向传播
            self.optimizer.zero_grad()
            self.scaler.scale(loss).backward()

            # 梯度裁剪
            self.scaler.unscale_(self.optimizer)
            torch.nn.utils.clip_grad_norm_(self.model.parameters(), 1.0)

            # 参数更新
            self.scaler.step(self.optimizer)
            self.scaler.update()

            # 统计指标
            total_loss += loss.item()
            preds = outputs.argmax(dim=1)
            correct += (preds == labels).sum().item()

        return total_loss / len(self.train_loader), correct / len(self.train_loader.dataset)

    def validate(self):
        self.model.eval()
        val_loss = 0.0
        correct = 0

        with torch.no_grad():
            for inputs, labels in self.val_loader:
                inputs = inputs.to(self.device)
                labels = labels.squeeze().to(self.device)

                outputs = self.model(inputs)
                loss = self.criterion(outputs, labels)

                val_loss += loss.item()
                preds = outputs.argmax(dim=1)
                correct += (preds == labels).sum().item()

        return val_loss / len(self.val_loader), correct / len(self.val_loader.dataset)

    def run(self, epochs=30):
        history = {
            'train_loss': [],
            'val_loss': [],
            'train_acc': [],
            'val_acc': []
        }

        # 准备日志文件
        log_filename = "training_log_1bitSPOG.txt"

        # 创建日志文件并写入表头
        with open(log_filename, 'w') as log_file:
            log_file.write("Epoch\tTrain Loss\tTrain Acc\tVal Loss\tVal Acc\tLR\tBest Model\n")

        best_acc = 0.0
        for epoch in range(epochs):
            train_loss, train_acc = self.train_epoch(epoch)
            val_loss, val_acc = self.validate()

            history['train_loss'].append(train_loss)
            history['val_loss'].append(val_loss)
            history['train_acc'].append(train_acc)
            history['val_acc'].append(val_acc)
            model_saved = "No"
            if val_acc > best_acc:
                best_acc = val_acc
                torch.save(self.model.state_dict(), "best_model_CGTZ24_A_1.pth")
                model_saved = "Yes"

            self.scheduler.step(val_acc)
            current_lr = self.optimizer.param_groups[0]['lr']

            print(f"\nEpoch {epoch + 1}/{epochs}")
            print(f"Train Loss: {train_loss:.4f} | Acc: {train_acc:.2%}")
            print(f"Val Loss: {val_loss:.4f} | Acc: {val_acc:.2%}")
            print(f"当前学习率: {current_lr:.2e}")

            # 保存到日志文件（追加模式）
            with open(log_filename, 'a') as log_file:
                log_line = (
                    f"{epoch + 1}\t"
                    f"{train_loss:.4f}\t"
                    f"{train_acc:.4f}\t"
                    f"{val_loss:.4f}\t"
                    f"{val_acc:.4f}\t"
                    f"{current_lr:.2e}\t"
                    f"{model_saved}\n"
                )
                log_file.write(log_line)

        # 训练结束后添加指标输出
        self.plot_training_curves(history)
        self._print_final_metrics(history)

        return history

    def _print_final_metrics(self, history):
        """打印最终指标和混淆矩阵"""
        # 加载最佳模型
        self.model.load_state_dict(torch.load("best_model_CGTZ24_A_1.pth"))

        # 收集验证集预测结果
        all_preds = []
        all_labels = []
        self.model.eval()
        with torch.no_grad():
            for inputs, labels in self.val_loader:
                inputs = inputs.to(self.device)
                labels = labels.squeeze().to(self.device)
                outputs = self.model(inputs)
                _, preds = torch.max(outputs, 1)
                all_preds.extend(preds.cpu().numpy())
                all_labels.extend(labels.cpu().numpy())

        # 打印最终指标
        print("\n=== 训练结果 ===")
        print(f"最终训练损失: {history['train_loss'][-1]:.4f}")
        print(f"最终验证损失: {history['val_loss'][-1]:.4f}")
        print(f"最高验证准确率: {max(history['val_acc']):.2%}")

        # 生成并保存混淆矩阵图片
        cm = confusion_matrix(all_labels, all_preds)
        plt.figure(figsize=(8, 6))
        sns.heatmap(
            cm,
            annot=True,
            fmt="d",
            cmap="Blues",
            xticklabels=['Negative', 'Positive'],
            yticklabels=['Negative', 'Positive']
        )
        plt.title("Confusion Matrix")
        plt.xlabel("Predicted Label")
        plt.ylabel("True Label")
        plt.savefig("confusion_matrix_CGTZ24_A_1.png", dpi=300, bbox_inches='tight')  # 保存为图片
        plt.close()  # 关闭图形避免内存泄漏

        # 打印文本信息
        print("\n混淆矩阵:")
        print(cm)
        print("\n分类报告:")
        print(f"真阴性(TN): {cm[0][0]} | 假阳性(FP): {cm[0][1]}")
        print(f"假阴性(FN): {cm[1][0]} | 真阳性(TP): {cm[1][1]}")
        print(f"总样本数: {np.sum(cm)}")

    def plot_training_curves(self, history, save_path="training_curves_CGTZ24_A_1.png"):
        """绘制训练和验证的损失、准确率曲线"""
        plt.figure(figsize=(12, 5))

        # 损失曲线
        plt.subplot(1, 2, 1)
        plt.plot(history['train_loss'], label='Train Loss', color='blue', marker='o')
        plt.plot(history['val_loss'], label='Val Loss', color='red', marker='s')
        plt.title("Training and Validation Loss")
        plt.xlabel("Epochs")
        plt.ylabel("Loss")
        plt.legend()
        plt.grid(True, linestyle='--', alpha=0.7)

        # 准确率曲线
        plt.subplot(1, 2, 2)
        plt.plot(history['train_acc'], label='Train Acc', color='blue', marker='o')
        plt.plot(history['val_acc'], label='Val Acc', color='red', marker='s')
        plt.title("Training and Validation Accuracy")
        plt.xlabel("Epochs")
        plt.ylabel("Accuracy")
        plt.legend()
        plt.grid(True, linestyle='--', alpha=0.7)

        plt.tight_layout()
        plt.savefig(save_path, dpi=300, bbox_inches='tight')
        plt.close()
        print(f"\n训练曲线已保存至 {save_path}")

if __name__ == "__main__":
    # 数据集配置
    DATA_PATH = "CGTZ24_wave_update_dataset.npy"
    LABEL_PATH = "CGTZ24_wave_update_lable.npy"

    # 初始化数据集（未标准化）
    dataset = SafeDataset(DATA_PATH, LABEL_PATH)

    # 安全数据划分
    train_idx, val_idx = train_test_split(
        np.arange(len(dataset)),
        test_size=0.2,
        stratify=dataset.labels,
        random_state=42
    )

    # 标准化处理
    scaler = StandardScaler()
    scaler.fit(dataset.data[train_idx])
    # 分别转换训练集和验证集
    dataset.data[train_idx] = scaler.transform(dataset.data[train_idx])

    dataset.data[val_idx] = scaler.transform(dataset.data[val_idx])

    # 创建安全数据加载器
    train_loader = DataLoader(
        Subset(dataset, train_idx),
        batch_size=32, #可增加到64或者128批次
        shuffle=True, #数据打乱
        drop_last=True,
        num_workers=0
    )
    val_loader = DataLoader(
        Subset(dataset, val_idx),
        batch_size=32,
        drop_last=True,
        num_workers=0 #数据加载线程数
    )

    # 初始化安全模型
    model = SafeCNN(input_size=dataset.feature_size)

    # 启动安全训练
    trainer = SafeTrainer(model, train_loader, val_loader, class_weights=dataset.weights)
    trainer.run(epochs=100)