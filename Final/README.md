# MyShit：自研 CUDA 卷积神经网络框架使用说明

MyShit（My Slow Hybrid Implementation Torch，底层扩展模块名 `mytensor.pyd`）是基于 CUDA、cuBLAS、pybind11 和 Python 实现的轻量级深度学习框架。卷积、池化、全连接、归一化、交叉熵与参数更新均在 GPU 上通过 CUDA kernel / cuBLAS 执行，Python 端提供计算图自动微分（显式栈拓扑排序）以及接近 PyTorch 的层与模型封装。

## 1. 环境要求

- **Python 3.10**（`mytensor.pyd` 链接 `python310.dll`，请勿直接用默认的 Python 3.9 运行，否则会报 `DLL load failed`）
- 依赖包：`numpy`、`pybind11`
- 从源码编译时需要：**CUDA Toolkit 13.4**（或修改 `setup.py` 中的路径）以及 MSVC C++ 编译器
- NVIDIA GPU 与对应驱动（预编译脚本默认目标架构为 `sm_120`，即 Blackwell 架构如 RTX 50 系；其他显卡需修改 `setup.py` 中的 `gencode`）

## 2. 目录结构与数据准备

```text
MyShit/
  ops.py               # Op、Value 基类与基于显式栈的自动微分 compute_gradient
  tensor.py            # Python Tensor 包装类与 TensorOp 算子定义
  layers.py            # 网络层、容器、优化器、调度器与预设模型
  train.py             # CIFAR-10 读取、数据增强与训练/验证/测试主脚本
  assets/
    compiled/          # 底层源码、setup.py 与编译产物 mytensor.pyd
    dataset/           # CIFAR-10 数据集目录
    runs/              # 训练过程 CSV 日志
    saves/             # 模型权重 .pkl 存档
  report.pdf           # 实验报告
```

数据集默认放置在 `assets/dataset/cifar-10-batches-py/`，即该目录下应直接包含 `data_batch_1` ~ `data_batch_5` 和 `test_batch`（标准 Python 版 CIFAR-10 解压后的结构），启动训练前请先自行下载数据集。

## 3. 编译与运行

**所有训练命令请在项目根目录执行**（`dataloader`、日志和存档读写使用的是相对路径）。

### 3.1 从源码编译扩展（可选，已附带编译好的 `mytensor.pyd`）

在「x64 Native Tools Command Prompt for VS」或配置好 MSVC 环境的终端中执行：

```bash
cd assets/compiled
py -3.10 setup.py
cd ../..
```

若 CUDA 安装路径不同，修改 `assets/compiled/setup.py` 中的 `CUDA` 路径；若显卡非 `sm_120`，将 `-gencode=arch=compute_120,code=sm_120` 改为对应架构（如 Ada 架构 `compute_89,code=sm_89`、Ampere 架构 `compute_86,code=sm_86`）。

### 3.2 启动默认训练

```bash
py -3.10 train.py
```

默认入口配置（见 `train.py` 末尾）：

- 模型：`MyResNet(10)`（可在入口注释切换 `simple_cnn(10)`、`ResNet18(10)` 或自定义层列表）
- 超参数：30 epochs，batchsize=128，SGD（lr=0.02，动量 0.9），StepLR（step_size=20，gamma=0.1）
- 数据划分：50,000 张训练图像中固定切出末尾 1,000 张做验证集（49,000 张训练），官方测试集 10,000 张仅用于测试
- 预处理与增强：像素除以 255 缩放到 $[0,1]$；训练 batch 使用 4 像素零填充随机裁剪 + 50% 水平翻转

## 4. 结果、日志与模型加载说明

- **训练日志**：每个 epoch 的训练 loss 和验证准确率追加写入 `assets/runs/<name>_SGD_<start_epoch>.csv`。
- **保存策略**：每当验证准确率刷新历史最优值时，自动将权重与 BN 运行统计量保存到 `assets/saves/<name>_<optimizer>_<epoch>.pkl`。默认 `name=None`，文件名以 `None_SGD_` 开头；做对比实验时建议指定一个有意义的 `name` 避免覆盖日志。
- **重要注意**：训练结束后 `train.py` 直接调用 `test(x_te, y_te, net)`，评估的是**最后一个 epoch** 的模型状态，**不会自动加载验证集最优权重**。若要评估最佳模型，需手动加载：

```python
from layers import *
from train import dataloader, test

x_tr, y_tr, x_te, y_te = dataloader()
model = MyResNet(10)
net = Net(
    model=model, optimizer=SGD, scheduler=StepLR,
    args={'epochs': 30, 'batchsize': 128},
    optimizer_args={'lr': 0.02},
    scheduler_args={'step_size': 20, 'gamma': 0.1},
    name='MyResNet_Run'
)
# 加载最优权重（传入不含 .pkl 后缀的文件名；也可带子目录如 'history_best/xxx'）
net.load('None_SGD_25')   # 替换为实际的存档文件名
net.eval()                # 切换到推理模式（BN 使用 running_mean/var）
test(x_te, y_te, net)     # 输出测试集准确率
```

## 5. 核心 API 速查

### 5.1 预设模型与自定义网络

`layers.py` 提供预设构造函数：`simple_cnn(10)`、`MyResNet(10)`、`ResNet18(10)`、`ResNet50(10)`。

模型以层对象列表的形式传给 `Net`：

```python
model = [
    Conv2dLayer(3, 64, kernel=3, stride=1, add_bias=False),
    BatchNormLayer(64),
    ReLULayer(),
    MaxPoolLayer(kernel=2, stride=2),
    GlobalAveragePoolLayer(),
    LinearLayer(64, 10),
]
```

- **容器**：`Sequential(*layers)` 顺序组合层；`ResidualBlock(fn, proj=None)` 构建残差块（`fn` 为 `Sequential`，`proj` 用于跨形状对齐投影，无投影时也可省略并在内部写 `Sequential` 或包装类调用 `add`）。
- **层类**：`Conv2dLayer`、`LinearLayer`、`BatchNormLayer`、`LayerNormLayer`、`ReLULayer`、`SigmoidLayer`、`MaxPoolLayer`、`GlobalAveragePoolLayer`。（注：`DropoutLayer` 目前为占位接口，调用会抛出 `NotImplementedError`。）
- **优化器**：`SGD`（支持动量 `beta`）、`Adam`（支持 `b1`、`b2`）；学习率调度器：`StepLR(optimizer, step_size, gamma)`。

### 5.2 底层自动微分与张量接口

- 创建可训练张量：`Tensor(array)`（numpy 数组自动拷入 GPU）；整型标签用 `mt.assign_int(arr, mt.Device.GPU)`（`tensor_int` 辅助函数已实现）。
- 函数式算子：`add`、`multiply`、`add_scalar`、`mul_scalar`、`divide`、`divide_scalar`、`matmul`、`conv2d`、`conv2dNoBias`、`maxpool2d`、`gapool2d`、`linear`、`relu`、`sigmoid`、`batchnorm`、`layernorm`、`scale2d`、`celoss` 等。
- 反向传播：对损失标量调用 `loss.backward()`，梯度保存在各参数节点 `p.grad` 上，随后由 `net.optimizer.step()` 在 CUDA 上原地更新参数。无需手动 `zero_grad()`（每次前向重建计算图节点）。

## 6. 参考结果（实测）

在默认超参下从头训练 30 轮 `MyResNet(10)`（参数量约 248.7 万）：验证集最高准确率 **89.3%**（第 26 轮），加载该最优存档在官方测试集上实测准确率 **87.8%**。预设 `ResNet18(10)` 存档实测测试准确率 **92.5%**。详细实验数据与讨论见 `report.pdf`。
