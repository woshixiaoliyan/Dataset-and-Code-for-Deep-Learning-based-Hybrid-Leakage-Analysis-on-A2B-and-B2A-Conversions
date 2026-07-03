import joblib
import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import Dataset, DataLoader, Subset
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import confusion_matrix
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
import os

os.environ["PYTORCH_CUDA_ALLOC_CONF"] = "max_split_size_mb:128"



class CrossModalAttention(nn.Module):

    def __init__(self, bool_dim, arith_dim, proj_dim=512):
        super().__init__()
        self.bool_proj = nn.Sequential(
            nn.Linear(bool_dim, proj_dim),
            nn.LayerNorm(proj_dim)
        )
        # 算术特征投影层 (4096 -> 512)
        self.arith_proj = nn.Sequential(
            nn.Linear(arith_dim, proj_dim),
            nn.LayerNorm(proj_dim)
        )

        # 注意力参数
        self.scale = 1.0 / (proj_dim ** 0.5)
        self.norm = nn.LayerNorm(proj_dim)

    def forward(self, features):
        bool_feat, arith_feat = features

        # 统一投影到512维

        #Q = self.bool_proj(bool_feat)  # [B,512]
        #K = self.arith_proj(arith_feat)  # [B,512]
        #V = self.arith_proj(arith_feat)  # [B,512]

        Q = self.arith_proj(arith_feat)  # [B,512]
        K = self.bool_proj(bool_feat)  # [B,512]
        V = self.bool_proj(bool_feat)  # [B,512]

        # 注意力计算
        attn_scores = torch.bmm(
            Q.unsqueeze(1),  # [B,1,512]
            K.unsqueeze(1).transpose(1, 2)  # [B,512,1]
        ) * self.scale  # [B,1,1]

        attn_weights = torch.softmax(attn_scores, dim=-1)
        context = attn_weights * V.unsqueeze(1)  # [B,1,512]

        # 维度匹配相加
        enhanced = Q + context.squeeze(1)  # [B,512]
        return self.norm(enhanced)

class DynamicWeightFusion(nn.Module):

    def __init__(self, in_dim):
        super().__init__()
        self.gate = nn.Sequential(
            nn.Linear(in_dim, 128),
            nn.ReLU(),
            nn.Linear(128, 1),
            nn.Sigmoid()
        )

    def forward(self, x):
        weight = self.gate(x)
        return weight * x


class FeatureEnhancement(nn.Module):

    def __init__(self, in_features):
        super().__init__()
        self.attention = nn.Sequential(
            nn.Linear(in_features, in_features // 16),
            nn.ReLU(),
            nn.Linear(in_features // 16, in_features),
            nn.Sigmoid()
        )
        self.norm = nn.LayerNorm(in_features)

    def forward(self, x):
        attn = self.attention(x)
        return self.norm(x * attn + x)


# 数据集类
class DualPeakDataset(Dataset):
    def __init__(self, data_path, label_path,
                 bool_range=(11000, 12300),
                 arith_range=(1, 11000)):

        self.full_data = np.load(data_path).astype(np.float32)
        raw_labels = np.load(label_path)

        self.bool_labels = raw_labels[:, 0].astype(np.int8)
        self.arith_labels = raw_labels[:, 0].astype(np.int8)
        self.bool_slice = slice(*bool_range)
        self.arith_slice = slice(*arith_range)

        assert self.full_data.shape[1] >= arith_range[1], "特征维度不足"
        assert len(self.bool_labels) == len(self.arith_labels) == len(self.full_data)

    def __len__(self):
        return len(self.full_data)

    def __getitem__(self, idx):
        return (
            (
                torch.FloatTensor(self.full_data[idx, self.bool_slice]).unsqueeze(0),
                torch.FloatTensor(self.full_data[idx, self.arith_slice]).unsqueeze(0)
            ),
            torch.LongTensor([self.bool_labels[idx]])
        )


# 改进的双分支网络
class EnhancedFusion(nn.Module):
    def __init__(self, bool_dim, arith_dim):
        super().__init__()
        # 布尔特征分支
        self.bool_branch = nn.Sequential(
            nn.Conv1d(1, 32, 25, padding=12),
            nn.BatchNorm1d(32),
            nn.ReLU(),
            nn.AdaptiveAvgPool1d(64)
        )

        # 算术特征分支
        self.arith_branch = nn.Sequential(
            nn.Conv1d(1, 32, 15, padding=7),
            nn.BatchNorm1d(32),
            nn.ReLU(),
            nn.AdaptiveAvgPool1d(128)
        )

        # 动态维度计算
        with torch.no_grad():
            bool_test = self.bool_branch(torch.randn(1, 1, bool_dim))
            arith_test = self.arith_branch(torch.randn(1, 1, arith_dim))
            # 展平
            self.bool_flatten_dim = bool_test.shape[1] * bool_test.shape[2]  # 32 * 64=2048
            self.arith_flatten_dim = arith_test.shape[1] * arith_test.shape[2]  # 32 * 128=4096

        # 特征融合模块
        self.fusion = nn.Sequential(
            CrossModalAttention(
                self.bool_flatten_dim,  # 2048
                self.arith_flatten_dim,  # 4096
                proj_dim=512
            ),
            DynamicWeightFusion(512),
            FeatureEnhancement(512)
        )

        # 分类器
        self.classifier = nn.Sequential(
            nn.Linear(512, 256),
            nn.ReLU(),
            nn.Dropout(0.3),
            nn.Linear(256, 2)
        )

    def forward(self, bool_input, arith_input):
        # 特征提取
        bool_feat = self.bool_branch(bool_input).flatten(1)  # [B, 2048]
        arith_feat = self.arith_branch(arith_input).flatten(1)  # [B, 4096]

        # 特征融合
        fused = self.fusion((bool_feat, arith_feat))  # [B, 512]
        return self.classifier(fused)


# 训练器类verbose=
class DualTrainer:
    def __init__(self, model, train_loader, val_loader):
        self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        self.model = model.to(self.device)
        self.train_loader = train_loader
        self.val_loader = val_loader

        self.optimizer = optim.AdamW(model.parameters(), lr=1e-5, weight_decay=1e-4)
        self.scheduler = optim.lr_scheduler.ReduceLROnPlateau(
            self.optimizer, mode='max', patience=5, factor=0.5 )
        self.criterion = nn.CrossEntropyLoss()
        self.scaler = torch.cuda.amp.GradScaler('cuda')




    def train_epoch(self, epoch):
        self.model.train()
        total_loss, correct = 0.0, 0

        for batch_idx, ((bool_in, arith_in), labels) in enumerate(self.train_loader):
            bool_in = bool_in.to(self.device, non_blocking=True)
            arith_in = arith_in.to(self.device, non_blocking=True)
            labels = labels.squeeze().to(self.device, non_blocking=True)

            # 混合精度训练
            with torch.cuda.amp.autocast():
                outputs = self.model(bool_in, arith_in)
                loss = self.criterion(outputs, labels) / 4

            self.scaler.scale(loss).backward()

            # 梯度累积
            if (batch_idx + 1) % 4 == 0:
                self.scaler.unscale_(self.optimizer)
                torch.nn.utils.clip_grad_norm_(self.model.parameters(), 0.5)
                self.scaler.step(self.optimizer)
                self.scaler.update()
                self.optimizer.zero_grad(set_to_none=True)

            total_loss += loss.item() * 4
            correct += outputs.argmax(dim=1).eq(labels).sum().item()

        return total_loss / len(self.train_loader), correct / len(self.train_loader.dataset)

    def validate(self):
        self.model.eval()
        val_loss, correct = 0.0, 0

        with torch.no_grad():
            for (bool_in, arith_in), labels in self.val_loader:
                bool_in = bool_in.to(self.device)
                arith_in = arith_in.to(self.device)
                labels = labels.squeeze().to(self.device)

                outputs = self.model(bool_in, arith_in)
                val_loss += self.criterion(outputs, labels).item()
                correct += outputs.argmax(dim=1).eq(labels).sum().item()

        return val_loss / len(self.val_loader), correct / len(self.val_loader.dataset)

    def run(self, epochs=100):
        history = {'train_loss': [], 'val_loss': [], 'train_acc': [], 'val_acc': []}
        best_acc = 0.0

        # 创建日志文件
        log_filename = "training_log_CompressA2B_update.txt"

        # 写入日志文件头部（表格格式）
        with open(log_filename, 'w') as f:
            # 写入表格标题
            header = "Epoch\tTrain Loss\tTrain Acc\tVal Loss\tVal Acc\tBest Model"
            f.write(header + "\n")
            f.write("-" * len(header.expandtabs(12)) + "\n")  # 添加分隔线

        for epoch in range(epochs):
            train_loss, train_acc = self.train_epoch(epoch)
            val_loss, val_acc = self.validate()

            self.scheduler.step(val_acc)

            # 检查是否最佳模型
            best_model = "No"
            if val_acc > best_acc:
                best_acc = val_acc
                torch.save(self.model.state_dict(), "best_model_CompressA2B_update.pth")
                best_model = "Yes"

            history['train_loss'].append(train_loss)
            history['val_loss'].append(val_loss)
            history['train_acc'].append(train_acc)
            history['val_acc'].append(val_acc)

            # 打印到控制台（原始格式）
            print(f"\nEpoch {epoch + 1}/{epochs}")
            print(f"Train Loss: {train_loss:.4f} | Acc: {train_acc:.4f}")
            print(f"Val Loss: {val_loss:.4f} | Acc: {val_acc:.4f}")
            # 准备要保存的信息

            # 保存到文件（表格格式）
            with open(log_filename, 'a') as f:
                f.write(f"{epoch + 1}\t")
                f.write(f"{train_loss:.4f}\t")
                f.write(f"{train_acc:.4f}\t")
                f.write(f"{val_loss:.4f}\t")
                f.write(f"{val_acc:.4f}\t")
                f.write(f"{best_model}\n")

            # 可视化与评估
            self._visualize(history)

            # 训练结束时添加总结
            if epoch == epochs - 1:
                with open(log_filename, 'a') as f:
                    f.write("\nTraining completed!\n")
                    f.write(f"Best validation accuracy: {best_acc:.4f}\n")
                    f.write("Visualization files saved:\n")
                    f.write("  - training_curves_CompressA2B_update.png\n")
                    f.write("  - confusion_matrix_CompressA2B_update.png\n")

        return history

    def _visualize(self, history):
        plt.figure(figsize=(12, 5))
        plt.subplot(121)
        plt.plot(history['train_loss'], label='Train')
        plt.plot(history['val_loss'], label='Val')
        plt.title('Loss Curve')
        plt.legend()

        plt.subplot(122)
        plt.plot(history['train_acc'], label='Train')
        plt.plot(history['val_acc'], label='Val')
        plt.title('Accuracy Curve')
        plt.legend()
        plt.savefig('training_curves_CompressB2A.png', dpi=300)
        plt.close()

        # 混淆矩阵
        self.model.load_state_dict(torch.load("best_model_CompressA2B_update.pth"))
        self.model.eval()
        all_preds, all_labels = [], []

        with torch.no_grad():
            for (bool_in, arith_in), labels in self.val_loader:
                bool_in = bool_in.to(self.device)
                arith_in = arith_in.to(self.device)
                outputs = self.model(bool_in, arith_in)
                all_preds.extend(outputs.argmax(1).cpu().numpy())
                all_labels.extend(labels.squeeze().cpu().numpy())

        cm = confusion_matrix(all_labels, all_preds)
        plt.figure(figsize=(6, 4))
        sns.heatmap(cm, annot=True, fmt='d', cmap='Blues')
        plt.title('Confusion Matrix')
        plt.savefig('confusion_matrix_CompressA2B_update.png', dpi=300)
        plt.close()


if __name__ == "__main__":
    os.makedirs("scalers", exist_ok=True)
    # 配置参数
    DATA_PATH = r"G:\BaiduNetdiskDownload\B2A_update\Ac_Platform_ng_202505172111_seccompress\Seccompress_wave_update_dataset.npy"
    LABEL_PATH = r"G:\BaiduNetdiskDownload\B2A_update\Ac_Platform_ng_202505172111_seccompress\Seccompress_wave_lable.npy"
    BOOL_RANGE = (11000, 12000)
    ARITH_RANGE = (5400, 12200)

    # 初始化数据集
    dataset = DualPeakDataset(DATA_PATH, LABEL_PATH, BOOL_RANGE, ARITH_RANGE)

    # 数据分割
    train_idx, val_idx = train_test_split(
        np.arange(len(dataset)),
        test_size=0.2,
        stratify=dataset.bool_labels,
        random_state=42
    )

    # 标准化处理（修正后的正确方法）
    bool_scaler = StandardScaler().fit(dataset.full_data[train_idx][:, BOOL_RANGE[0]:BOOL_RANGE[1]])
    arith_scaler = StandardScaler().fit(dataset.full_data[train_idx][:, ARITH_RANGE[0]:ARITH_RANGE[1]])

    dataset.full_data[:, BOOL_RANGE[0]:BOOL_RANGE[1]] = bool_scaler.transform(
        dataset.full_data[:, BOOL_RANGE[0]:BOOL_RANGE[1]])
    dataset.full_data[:, ARITH_RANGE[0]:ARITH_RANGE[1]] = arith_scaler.transform(
        dataset.full_data[:, ARITH_RANGE[0]:ARITH_RANGE[1]])

    # ===================================================
    # 保存标准化参数 - 用于后续攻击研究
    # ===================================================

    # 保存布尔特征标准化参数
    np.save("scalerss/bool_mean.npy", bool_scaler.mean_)
    np.save("scalerss/bool_std.npy", bool_scaler.scale_)
    np.save("scalerss/bool_range.npy", np.array(BOOL_RANGE))

    # 保存算术特征标准化参数
    np.save("scalerss/arith_mean.npy", arith_scaler.mean_)
    np.save("scalerss/arith_std.npy", arith_scaler.scale_)
    np.save("scalerss/arith_range.npy", np.array(ARITH_RANGE))

    # 同时保存一个整合文件（可选）
    np.savez("scalerss/all_standardization_params.npy",
             bool_mean=bool_scaler.mean_,
             bool_std=bool_scaler.scale_,
             bool_range=np.array(BOOL_RANGE),
             arith_mean=arith_scaler.mean_,
             arith_std=arith_scaler.scale_,
             arith_range=np.array(ARITH_RANGE))

    print("标准化参数已保存为.npy格式：")
    print("布尔特征:")
    print(f"  - 均值: scalerss/bool_mean.npy (shape: {bool_scaler.mean_.shape})")
    print(f"  - 标准差: scalerss/bool_std.npy (shape: {bool_scaler.scale_.shape})")
    print(f"  - 范围: scalerss/bool_range.npy (values: {BOOL_RANGE})")
    print("算术特征:")
    print(f"  - 均值: scalerss/arith_mean.npy (shape: {arith_scaler.mean_.shape})")
    print(f"  - 标准差: scalerss/arith_std.npy (shape: {arith_scaler.scale_.shape})")
    print(f"  - 范围: scalerss/arith_range.npy (values: {ARITH_RANGE})")
    print(f"整合文件: scalerss/all_standardization_params.npz")

    # 创建数据加载器
    train_loader = DataLoader(
        Subset(dataset, train_idx),
        batch_size=16,
        shuffle=True,
        num_workers=0,
        pin_memory=True
    )
    val_loader = DataLoader(
        Subset(dataset, val_idx),
        batch_size=16,
        shuffle=True,
        num_workers=0,
        pin_memory=True
    )

    # 初始化模型和训练器
    model = EnhancedFusion(
        bool_dim=BOOL_RANGE[1] - BOOL_RANGE[0],
        arith_dim=ARITH_RANGE[1] - ARITH_RANGE[0]
    )
    trainer = DualTrainer(model, train_loader, val_loader)

    # 开始训练
    history = trainer.run(epochs=100)