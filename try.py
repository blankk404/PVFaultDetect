'''导入必要的包'''
import matplotlib.pyplot as plt
from sklearn.model_selection import train_test_split
import torch.nn.functional as F
import os
import pandas as pd
from sklearn.preprocessing import MinMaxScaler
import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader,TensorDataset
import numpy as np
from sklearn.metrics import confusion_matrix,roc_curve,auc
import seaborn as sns


# 配置matplotlib库中的绘图参数，以确保在绘图时能够正确显示中文和负号
plt.rcParams['font.sans-serif'] = ['Microsoft YaHei']
plt.rcParams['axes.unicode_minus'] = False


'''设置随机种子'''
# 确保在PyTorch和NumPy中进行的所有随机操作都是可重复的,确保实验可重复性
seed_value = 40
torch.manual_seed(seed_value)
torch.cuda.manual_seed(seed_value)
torch.cuda.manual_seed_all(seed_value)
np.random.seed(seed_value)
torch.backends.cudnn.deterministic = True
torch.backends.cudnn.benchmark = False


'''数据预处理阶段'''
# 主文件夹路径
main_folder_path = r'data'

# 初始化一个空列表，用于存储所有数据和标签
all_data = []
all_labels = []

# 遍历主文件夹中的每个子文件夹
for label, sub_folder in enumerate(os.listdir(main_folder_path)):
    # 构建子文件夹路径
    sub_folder_path = os.path.join(main_folder_path, sub_folder)

    # 检查是否是文件夹
    if os.path.isdir(sub_folder_path):
        print(f"Processing folder: {sub_folder} with label: {label}")

        # 遍历子文件夹中的所有文件
        for file_name in os.listdir(sub_folder_path):
            # 检查文件是否是 Excel 文件
            if file_name.endswith('.xlsx') or file_name.endswith('.xls'):
                # 构建完整的样本文件路径
                file_path = os.path.join(sub_folder_path, file_name)
                # 读取 Excel 文件
                data = pd.read_excel(file_path)
                print(f"File: {file_name}, Shape: {data.shape}")

                # 检查是否存在 NaN 值（无效值）
                if data.isna().any().any():
                    nan_count = data.isna().sum().sum()
                    data = data.fillna(0)  # 将 NaN 替换为 0


                # 为数据添加标签
                # 创建了一个与data行数相同、每行都包含label值的NumPy数组。这个数组将作为标签列
                labels=np.full((data.shape[0],1),label)     # 创建标签列
                # 创建了一个新的NumPy数组，其中包含了从原始数据的第4列开始的所有列，以及一个附加的标签列
                labeled_data=np.hstack((data.iloc[:,3:].values,labels))     # 将标签列拼接到数据中

                # 将带标签的数据添加到 all_data 列表中
                all_data.append(labeled_data)


# 将所有数据按行拼接成一个 NumPy 数组
combined_data = np.vstack(all_data)

# 分离数据和标签
result_array = combined_data[:, :-1]  # 数据部分（去掉最后一列）
labels_array = combined_data[:, -1]   # 标签部分（最后一列）

# 如果 result_array 是 object 类型，尝试转换为 float32
if result_array.dtype == np.object_:
    try:
        # 将非数值类型替换为 0
        result_array = np.where(result_array == '', 0, result_array)  # 替换空字符串为 0
        result_array = np.where(result_array == 'NaN', 0, result_array)  # 替换 'NaN' 字符串为 0
        result_array = result_array.astype(np.float32)  # 转换为 float32

    except ValueError as e:
        raise e


# 加载数据和标签
scaler = MinMaxScaler(feature_range=(0, 1))  # 将数据归一化到 [0, 1] 范围
# 使用MinMaxScaler对数据进行拟合和转换，将结果存回loaded_result_array
loaded_result_array = scaler.fit_transform(result_array)
loaded_labels_array = labels_array

# 将数据转换为 PyTorch 张量
# PyTorch张量是进行深度学习计算的基本数据结构
data = torch.tensor(loaded_result_array, dtype=torch.float32)
labels = torch.tensor(loaded_labels_array, dtype=torch.long)

# 调整数据形状，满足模型输入需求
# 在数据的第二维（索引为1）上增加了一个大小为1的新维度，unsqueeze(-1)则在数据的最后一个维度上同样增加了一个大小为1的新维度
data = data.unsqueeze(1).unsqueeze(-1)

# 划分训练集和测试集（8:2）
# X是特征数据，y是对应标签数据
X_train, X_test, y_train, y_test = train_test_split(data, labels, test_size=0.2, random_state=42)

# 创建数据集
train_dataset = TensorDataset(X_train, y_train)
test_dataset = TensorDataset(X_test, y_test)

# 创建数据加载器
train_loader = DataLoader(train_dataset, batch_size=256, shuffle=True)
test_loader = DataLoader(test_dataset, batch_size=256, shuffle=False)


''' 定义 bp 模型'''
class BP(nn.Module):
    def __init__(self):
        super(BP, self).__init__()
        self.fc1 = nn.Linear(1 * 19 , 128)  # 输入层到隐藏层，输入大小为展平后的卷积输入大小(输入数据被展平为19维)
        self.fc2 = nn.Linear(128, 6)  # 隐藏层到输出层，输出大小为类别数

    #前向传播
    def forward(self, x):
        x = x.view(-1, 1 * 19 )  # 展平输入
        # 通过第一个全连接层，并应用ReLU激活函数
        x = F.relu(self.fc1(x))
        # 通过第二个全连接层，得到输出
        x = self.fc2(x)
        return x


# 初始化模型、损失函数和优化器
model = BP()
criterion = nn.CrossEntropyLoss()
optimizer = optim.Adam(model.parameters(), lr=0.001)

# 创建保存图像的文件夹
os.makedirs('plots', exist_ok=True)


'''训练和测试'''
# 初始化记录变量
train_losses = []
test_losses = []
train_accuracies = []
test_accuracies = []

best_accuracy = 0.0

for epoch in range(1000):
    model.train()
    train_correct = 0
    train_total = 0
    train_loss = 0.0
    # 使用训练数据加载器train_loader遍历训练数据
    for inputs, targets in train_loader:
        optimizer.zero_grad()       # 清除之前梯度计算的结果，为新的梯度计算做准备
        outputs = model(inputs)     # 通过模型前向传播得到预测结果
        loss = criterion(outputs, targets)  # 计算预测结果与实际标签之间的损失
        loss.backward()             # 反向传播计算梯度
        optimizer.step()            # 根据梯度更新模型参数

        _, predicted = torch.max(outputs.data, 1)   # 获取预测类别
        train_total += targets.size(0)    # 返回targets张量的第一个维度的大小，即当前批次中的样本数。
        train_correct += (predicted == targets).sum().item()
        train_loss += loss.item()

    train_accuracy = 100 * train_correct / train_total
    # 计算当前训练周期的平均训练损失。通过将总损失 train_loss 除以批次总数，得到了每个样本的平均损失值
    train_losses.append(train_loss / len(train_loader))
    train_accuracies.append(train_accuracy)

    # 将模型设置为评估模式
    model.eval()
    test_correct = 0
    test_total = 0
    test_loss = 0.0

    # 禁用梯度计算，评估阶段不需要进行反向传播
    with torch.no_grad():
        for inputs, targets in test_loader:
            outputs = model(inputs)
            loss = criterion(outputs, targets)
            _, predicted = torch.max(outputs.data, 1)
            test_total += targets.size(0)
            test_correct += (predicted == targets).sum().item()
            test_loss += loss.item()

    test_accuracy = 100 * test_correct / test_total
    test_losses.append(test_loss / len(test_loader))
    test_accuracies.append(test_accuracy)

    # 打印每个 epoch（轮次） 的结果
    print(f"Epoch {epoch + 1}, Train Loss: {train_losses[-1]:.4f}, Train Accuracy: {train_accuracy:.2f}%, "
          f"Test Loss: {test_losses[-1]:.4f}, Test Accuracy: {test_accuracy:.2f}%")

    # 保存最优模型
    if test_accuracy>best_accuracy:
        best_accuracy=test_accuracy
        # 保存当前模型的状态字典到文件'best_model.pth'中
        # model.state_dict()是一个包含模型所有权重和偏置的Python字典对象
        torch.save(model.state_dict(),'best_model.pth')

# 打印最优精度
print(f"最优测试集精度: {best_accuracy:.2f}%")


'''图像绘制'''
# 绘制损失曲线
plt.figure(figsize=(12, 5))
plt.subplot(1, 2, 1)
plt.plot(train_losses, label='Train Loss')
plt.plot(test_losses, label='Test Loss')
plt.xlabel('Epoch')
plt.ylabel('Loss')
plt.title('Loss Curve')
plt.legend()

# 绘制精度曲线
plt.subplot(1, 2, 2)
plt.plot(train_accuracies, label='Train Accuracy')
plt.plot(test_accuracies, label='Test Accuracy')
plt.xlabel('Epoch')
plt.ylabel('Accuracy (%)')
plt.title('Accuracy Curve')
plt.legend()

plt.tight_layout()
plt.savefig('plots/loss_accuracy_curves.png')  # 保存图像
plt.show()

# 加载最优模型
model.load_state_dict(torch.load('best_model.pth'))
model.eval()

# 测试集预测
# 初始化三个列表y_true、y_pred和y_scores来存储真实的标签、预测的标签和每个类别的得分
y_true = []
y_pred = []
y_scores = []

with torch.no_grad():
    for inputs, targets in test_loader:
        outputs = model(inputs)
        _, predicted = torch.max(outputs.data, 1)
        # 将真实标签targets、预测标签predicted和输出得分outputs从GPU（如果使用了的话）转移到CPU
        # 并转换为NumPy数组，然后分别扩展到y_true、y_pred和y_scores列表中。
        y_true.extend(targets.cpu().numpy())
        y_pred.extend(predicted.cpu().numpy())
        y_scores.extend(outputs.cpu().numpy())

# 绘制混淆矩阵
conf_matrix = confusion_matrix(y_true, y_pred)
plt.figure(figsize=(8, 6))
sns.heatmap(conf_matrix, annot=True, fmt='d', cmap='Blues', xticklabels=['保护范围', '少串组', '脏污数据', '遮挡数据', '逆变器故障', '高电压'],
            yticklabels=['保护范围', '少串组', '脏污数据', '遮挡数据', '逆变器故障', '高电压'])
plt.xlabel('Predicted')
plt.ylabel('True')
plt.title('Confusion Matrix')
plt.savefig('plots/confusion_matrix.png')  # 保存图像
plt.show()

# 绘制 ROC 曲线
y_true = np.array(y_true)
y_scores = np.array(y_scores)

# 计算每个类别的 ROC 曲线和 AUC
fpr = dict()
tpr = dict()
roc_auc = dict()
n_classes = len(np.unique(y_true))

for i in range(n_classes):
    fpr[i], tpr[i], _ = roc_curve((y_true == i).astype(int), y_scores[:, i])
    roc_auc[i] = auc(fpr[i], tpr[i])

# 绘制多类 ROC 曲线
plt.figure(figsize=(8, 6))
for i in range(n_classes):
    plt.plot(fpr[i], tpr[i], label=f'Class {i} (AUC = {roc_auc[i]:.2f})')

plt.plot([0, 1], [0, 1], 'k--')
plt.xlabel('False Positive Rate')
plt.ylabel('True Positive Rate')
plt.title('ROC Curve')
plt.legend()
plt.savefig('plots/roc_curve.png')  # 保存图像
plt.show()