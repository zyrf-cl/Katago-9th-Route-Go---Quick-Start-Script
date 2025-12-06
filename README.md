# KataGo 9x9 一键训练脚本

> 简化版 KataGo 9x9 训练方案，使用单个脚本完成所有操作

## 概述

本项目提供了一个简化的 KataGo 9x9 训练方案，通过单个 `start_training.sh` 脚本完成从环境安装到模型训练的全过程。

## 硬件要求

| 组件 | 最低要求 | 推荐配置 |
|------|----------|----------|
| GPU | NVIDIA GTX 1080 | RTX 4090 (24GB) |
| 内存 | 16 GB | 64 GB |
| 存储 | 100 GB SSD | 500 GB NVMe SSD |
| CPU | 8 核 | 16+ 核 |

## 快速开始

### 1. 上传脚本到服务器

```bash
# 在本地 Windows 上打包脚本
cd C:\Users\c\Desktop\Katago9-9
tar -cvf katago-scripts.tar start_training.sh

# 上传到服务器 (使用 scp 或其他方式)
scp katago-scripts.tar user@your-server:/home/

# 在服务器上解压
ssh user@your-server
cd /home
tar -xvf katago-scripts.tar
chmod +x start_training.sh
```

### 2. 一键启动

```bash
# 完整安装和训练 (首次运行)
sudo ./start_training.sh full

# 或者进入自动循环训练模式
./start_training.sh loop
```

## 脚本使用说明

### 基本用法

```bash
./start_training.sh [模式] [选项]
```

### 模式说明

| 模式 | 功能 | 说明 |
|------|------|------|
| `full` | 完整流程 | 安装依赖、编译KataGo、生成配置并开始训练 (默认) |
| `loop` | 训练循环 | 仅运行训练循环 (遵循后台/前台设置) |
| `build` | 编译KataGo | 仅编译KataGo |
| `config` | 生成配置 | 仅生成配置文件 |
| `loop-foreground` | 前台训练 | (内部) 前台运行训练循环 |
| `stop` | 停止训练 | 停止后台训练循环 |

### 选项说明

| 选项 | 功能 |
|------|------|
| `--background` | 后台运行并写日志 (默认) |
| `--foreground` | 前台运行 |

### 示例

```bash
# 完整安装并开始训练 (默认后台运行)
sudo ./start_training.sh full

# 完整安装并开始训练 (前台运行)
sudo ./start_training.sh full --foreground

# 仅运行训练循环 (后台)
./start_training.sh loop

# 仅运行训练循环 (前台)
./start_training.sh loop --foreground

# 停止后台训练
./start_training.sh stop
```

## 配置参数

脚本中的主要配置参数 (可根据需要修改):

```bash
# 工作目录
BASEDIR="/home/katago-train"

# 训练名称
TRAININGNAME="kata9x9"
NAMEPREFIX="kata9x9"

# 网络架构 (可选: b4c32, b6c96, b10c128, b15c192, b20c256)
MODELKIND="b6c96"

# 批次大小 (RTX 4090 可用 256-512)
BATCHSIZE=128

# 每个循环的游戏数
NUM_GAMES_PER_CYCLE=500

# 最大训练时长 (秒)，0 表示不限时
MAX_TRAIN_SECONDS=$((6*3600))  # 6小时
```

## 目录结构

训练过程中会自动创建以下目录结构:

```
/home/katago-train/
├── bin/                  # KataGo 可执行文件
├── src/                  # 源代码
│   └── KataGo/          # KataGo 仓库
├── models/              # 训练的模型
├── selfplay/            # 自对弈数据
├── shuffleddata/        # 洗牌后的训练数据
├── shufflescratch/      # 洗牌临时目录
├── modelstobetested/    # 待测试模型
├── rejectedmodels/      # 被拒绝的模型
├── torchmodels_toexport/ # 待导出的模型
├── train/               # 训练数据
│   └── kata9x9/        # 训练名称目录
├── logs/                # 日志
├── gatekeepersgf/       # 门控 SGF
└── configs/             # 配置文件
```

## 训练流程

脚本会自动执行以下循环:

1. **Selfplay** - 使用当前模型进行自对弈，生成训练数据
2. **Shuffle** - 将自对弈数据打乱顺序
3. **Train** - 使用洗牌后的数据训练神经网络
4. **Export** - 导出训练好的模型用于下一轮自对弈

## 监控训练

```bash
# 查看训练日志
tail -f /home/katago-train/logs/train_loop_*.log

# 查看 TensorBoard (如果启用)
# 浏览器访问: http://your-server-ip:6006
```

## 常见问题

### Q: CUDA 版本不匹配怎么办？

检查驱动和 CUDA 版本兼容性:
```bash
nvidia-smi  # 查看驱动支持的最高 CUDA 版本
nvcc --version  # 查看安装的 CUDA 版本
```

### Q: 训练时 GPU 显存不足

减小 batch size (修改脚本中的 BATCHSIZE 值):
```bash
# 编辑 start_training.sh
BATCHSIZE=64  # 或更小
```

### Q: 如何调整训练时长？

修改脚本中的 MAX_TRAIN_SECONDS 值:
```bash
# 编辑 start_training.sh
MAX_TRAIN_SECONDS=$((12*3600))  # 12小时
```

### Q: 如何从检查点恢复训练？

训练脚本会自动检测并恢复最近的检查点。

## 训练时间估计

以 RTX 4090 为例 (9x9 棋盘, b6c96 网络):

| 阶段 | 预计时间 |
|------|----------|
| 环境安装 | 10-30 分钟 |
| 编译 KataGo | 5-10 分钟 |
| 收集 10k 局数据 | 2-4 小时 |
| 训练 50k 步 | 1-2 小时 |
| 达到业余高段 | 1-2 周 |

## 参考资源

- [KataGo 官方仓库](https://github.com/lightvector/KataGo)
- [KataGo 训练文档](https://github.com/lightvector/KataGo/blob/master/SelfplayTraining.md)
- [NVIDIA CUDA 文档](https://docs.nvidia.com/cuda/)

## 许可证

本项目脚本遵循 MIT 许可证。KataGo 本身遵循其原有许可证。

---

**祝训练顺利！** 🎮