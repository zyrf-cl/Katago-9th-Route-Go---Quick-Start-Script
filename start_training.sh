#!/bin/bash
###############################################################################
#
#  KataGo 9x9 一键训练启动脚本
#  直接使用官方脚本，仅修改参数
#
#  使用: chmod +x start_training.sh && sudo ./start_training.sh
#
###############################################################################

set -e

# 当前脚本路径
SCRIPT_DIR="$(cd "$(dirname "$0")" && pwd)"
SCRIPT_PATH="$SCRIPT_DIR/$(basename "$0")"

# =============================================================================
# 配置参数 (根据需要修改)
# =============================================================================

# 工作目录
BASEDIR="/home/katago-train"

# 训练名称
TRAININGNAME="kata9x9"
NAMEPREFIX="kata9x9"

# 网络架构 (官方支持的模型类型)
# 可选: b4c32(最小), b6c96(小), b10c128(中), b15c192(大), b20c256(很大)
# 9x9 推荐使用 b4c32 或 b6c96
MODELKIND="b6c96"

# 批次大小 (V100 16GB 用 128)
BATCHSIZE=128

# 每个循环的游戏数
NUM_GAMES_PER_CYCLE=500

# 洗牌线程数
NUM_THREADS_FOR_SHUFFLING=8

# 训练参数
NUM_TRAIN_SAMPLES_PER_EPOCH=100000
NUM_TRAIN_SAMPLES_PER_SWA=80000
MAX_TRAIN_PER_DATA=8
MAX_TRAIN_SAMPLES_PER_CYCLE=500000

# 后台运行默认值 (1=后台运行并写日志, 0=前台运行)
RUN_IN_BACKGROUND_DEFAULT=1
RUN_IN_BACKGROUND=$RUN_IN_BACKGROUND_DEFAULT

# 最大训练时长 (秒)，到达后停止循环；0 表示不限时
# 示例: 6 小时 = 6 * 3600 = 21600
MAX_TRAIN_SECONDS=$((6*3600))

format_duration() {
    local total=${1:-0}
    if [ "$total" -lt 0 ]; then
        total=0
    fi
    local hours=$((total / 3600))
    local minutes=$(((total % 3600) / 60))
    local seconds=$((total % 60))
    printf "%02d:%02d:%02d" "$hours" "$minutes" "$seconds"
}

set_background_mode() {
    if [ "$#" -eq 0 ]; then
        return
    fi
    for arg in "$@"; do
        case "$arg" in
            --background)
                RUN_IN_BACKGROUND=1
                ;;
            --foreground)
                RUN_IN_BACKGROUND=0
                ;;
            *)
                echo "未知参数: $arg"
                exit 1
                ;;
        esac
    done
}

# 洗牌参数
SHUFFLE_MINROWS=100000
SHUFFLE_KEEPROWS=600000
TAPER_WINDOW_SCALE=50000

# 门控 (0=不使用, 1=使用)
USEGATING=0

# CUDA 架构 (V100=70, RTX 4090=89)
CUDA_ARCH="70"

# =============================================================================
# 安装环境
# =============================================================================

install_deps() {
    echo "=== 安装依赖 ==="
    apt-get update
    apt-get install -y build-essential cmake git wget curl \
        libzip-dev zlib1g-dev libboost-all-dev libssl-dev \
        python3 python3-pip python3-venv
    
    # 安装 CUDA Toolkit 12.8
    echo "=== 安装 CUDA Toolkit ==="
    if ! command -v nvcc &> /dev/null; then
        wget https://developer.download.nvidia.com/compute/cuda/repos/ubuntu2204/x86_64/cuda-keyring_1.1-1_all.deb
        dpkg -i cuda-keyring_1.1-1_all.deb
        apt-get update
        apt-get install -y cuda-toolkit-12-8
        rm -f cuda-keyring_1.1-1_all.deb
        
        # 设置环境变量
        echo 'export PATH=/usr/local/cuda-12.8/bin:$PATH' >> /etc/profile.d/cuda.sh
        echo 'export LD_LIBRARY_PATH=/usr/local/cuda-12.8/lib64:$LD_LIBRARY_PATH' >> /etc/profile.d/cuda.sh
        source /etc/profile.d/cuda.sh
    fi
    
    # 确保当前 shell 有 CUDA 路径
    export PATH=/usr/local/cuda-12.8/bin:$PATH
    export LD_LIBRARY_PATH=/usr/local/cuda-12.8/lib64:$LD_LIBRARY_PATH
    
    echo "CUDA: $(nvcc --version | grep release)"
    
    # 安装 PyTorch
    pip3 install torch torchvision torchaudio --index-url https://download.pytorch.org/whl/cu121
    pip3 install numpy pandas tensorboard
}

# =============================================================================
# 克隆和编译 KataGo
# =============================================================================

build_katago() {
    echo "=== 编译 KataGo ==="
    
    # 确保 CUDA 路径
    export PATH=/usr/local/cuda-12.8/bin:$PATH
    export LD_LIBRARY_PATH=/usr/local/cuda-12.8/lib64:$LD_LIBRARY_PATH
    export CUDACXX=/usr/local/cuda-12.8/bin/nvcc
    
    mkdir -p "$BASEDIR/src"
    cd "$BASEDIR/src"
    
    if [ ! -d "KataGo" ]; then
        git clone https://github.com/lightvector/KataGo.git
    fi
    
    cd KataGo/cpp
    
    # 清理旧编译
    rm -rf CMakeCache.txt CMakeFiles
    
    cmake . \
        -DUSE_BACKEND=CUDA \
        -DCMAKE_CUDA_COMPILER=/usr/local/cuda-12.8/bin/nvcc \
        -DCUDA_TOOLKIT_ROOT_DIR=/usr/local/cuda-12.8
    
    make -j$(nproc)
    
    mkdir -p "$BASEDIR/bin"
    cp katago "$BASEDIR/bin/"
    
    echo "KataGo 编译完成: $BASEDIR/bin/katago"
}

# =============================================================================
# 创建目录结构 (官方格式)
# =============================================================================

create_dirs() {
    echo "=== 创建目录 ==="
    mkdir -p "$BASEDIR"/{selfplay,shuffleddata,shufflescratch,models}
    mkdir -p "$BASEDIR"/{modelstobetested,rejectedmodels,torchmodels_toexport}
    mkdir -p "$BASEDIR"/train/"$TRAININGNAME"
    mkdir -p "$BASEDIR"/{logs,gatekeepersgf,configs}
}

# =============================================================================
# 生成 selfplay 配置 (基于官方 selfplay1.cfg，仅改棋盘大小)
# =============================================================================

create_config() {
    echo "=== 生成配置文件 ==="
    
    local KATAGO_SRC="$BASEDIR/src/KataGo"
    local CONFIG_SRC="$KATAGO_SRC/cpp/configs/training/selfplay1.cfg"
    local CONFIG_DST="$BASEDIR/configs/selfplay.cfg"
    
    # 复制官方配置并修改 9x9 相关参数
    cp "$CONFIG_SRC" "$CONFIG_DST"
    
    # 修改棋盘大小为 9x9
    sed -i 's/^dataBoardLen = .*/dataBoardLen = 9/' "$CONFIG_DST"
    sed -i 's/^bSizes = .*/bSizes = 9/' "$CONFIG_DST"
    sed -i 's/^bSizeRelProbs = .*/bSizeRelProbs = 1/' "$CONFIG_DST"
    sed -i 's/^allowRectangleProb = .*/allowRectangleProb = 0.0/' "$CONFIG_DST"
    sed -i 's/^maxMovesPerGame = .*/maxMovesPerGame = 200/' "$CONFIG_DST"
    
    echo "配置文件: $CONFIG_DST"
}

# =============================================================================
# 运行官方训练循环 (直接调用官方脚本)
# =============================================================================

training_loop_foreground() {
    echo "=== 启动训练循环 (前台) ==="

    local KATAGO_SRC="$BASEDIR/src/KataGo"
    local SCRATCHDIR="$BASEDIR/shufflescratch"
    local START_TS=$(date +%s)
    local DEADLINE=0

    if [ "$MAX_TRAIN_SECONDS" -gt 0 ]; then
        DEADLINE=$((START_TS + MAX_TRAIN_SECONDS))
        echo "最大训练时长: $(format_duration "$MAX_TRAIN_SECONDS")"
        if DEADLINE_STR=$(date -d "@${DEADLINE}" '+%Y-%m-%d %H:%M:%S' 2>/dev/null); then
            echo "预计结束时间: $DEADLINE_STR"
        else
            echo "预计结束时间: 未能计算 (date -d 不可用)"
        fi
    else
        echo "未设置训练时长限制 (MAX_TRAIN_SECONDS=0)"
    fi

    # 切换到 python 目录 (官方要求)
    cd "$KATAGO_SRC/python"

    local ITERATION=1

    # 无限循环: selfplay -> shuffle -> train -> export
    while true; do
        echo ""
        echo "============================================"
        echo "  训练迭代 #$ITERATION - $(date)"
        echo "============================================"

        # 1. Selfplay (官方命令)
        echo ">>> Selfplay..."
        "$BASEDIR/bin/katago" selfplay \
            -max-games-total "$NUM_GAMES_PER_CYCLE" \
            -output-dir "$BASEDIR/selfplay" \
            -models-dir "$BASEDIR/models" \
            -config "$BASEDIR/configs/selfplay.cfg"

        # 2. Shuffle (从 python 目录调用 selfplay/shuffle.sh)
        echo ">>> Shuffle..."
        SKIP_VALIDATE=1 ./selfplay/shuffle.sh \
            "$BASEDIR" \
            "$SCRATCHDIR" \
            "$NUM_THREADS_FOR_SHUFFLING" \
            "$BATCHSIZE" \
            -min-rows "$SHUFFLE_MINROWS" \
            -keep-target-rows "$SHUFFLE_KEEPROWS" \
            -taper-window-scale "$TAPER_WINDOW_SCALE"

        # 3. Train (从 python 目录调用 selfplay/train.sh)
        echo ">>> Train..."
        ./selfplay/train.sh \
            "$BASEDIR" \
            "$TRAININGNAME" \
            "$MODELKIND" \
            "$BATCHSIZE" \
            main \
            -samples-per-epoch "$NUM_TRAIN_SAMPLES_PER_EPOCH" \
            -swa-period-samples "$NUM_TRAIN_SAMPLES_PER_SWA" \
            -pos-len 9 \
            -quit-if-no-data \
            -stop-when-train-bucket-limited \
            -no-repeat-files \
            -max-train-bucket-per-new-data "$MAX_TRAIN_PER_DATA" \
            -max-train-bucket-size "$MAX_TRAIN_SAMPLES_PER_CYCLE"

        # 4. Export (从 python 目录调用 selfplay/export_model_for_selfplay.sh)
        echo ">>> Export..."
        ./selfplay/export_model_for_selfplay.sh \
            "$NAMEPREFIX" \
            "$BASEDIR" \
            "$USEGATING"

        local NOW_TS=$(date +%s)
        local ELAPSED=$((NOW_TS - START_TS))
        echo ">>> 迭代 #$ITERATION 完成，累计用时 $(format_duration "$ELAPSED")"

        if [ "$MAX_TRAIN_SECONDS" -gt 0 ] && [ "$ELAPSED" -ge "$MAX_TRAIN_SECONDS" ]; then
            echo "达到预设训练时长，停止训练循环。"
            break
        fi

        ITERATION=$((ITERATION + 1))
        echo ">>> 继续下一轮..."
    done

    local END_TS=$(date +%s)
    local TOTAL=$((END_TS - START_TS))
    echo "=== 训练循环结束。总耗时 $(format_duration "$TOTAL")，结束时间 $(date '+%Y-%m-%d %H:%M:%S'). ==="
}

launch_training_loop() {
    local LOG_DIR="$BASEDIR/logs"
    mkdir -p "$LOG_DIR"
    local LOG_FILE="$LOG_DIR/train_loop_$(date +%Y%m%d_%H%M%S).log"

    if [ "$RUN_IN_BACKGROUND" -eq 1 ]; then
        echo "训练循环将后台运行。日志: $LOG_FILE"
        nohup "$SCRIPT_PATH" loop-foreground >> "$LOG_FILE" 2>&1 &
        local LOOP_PID=$!
        echo "$LOOP_PID" > "$LOG_DIR/last_loop.pid"
        disown "$LOOP_PID" 2>/dev/null || true
        echo "后台 PID: $LOOP_PID"
    else
        echo "训练循环将在前台运行。日志: $LOG_FILE"
        training_loop_foreground | tee "$LOG_FILE"
    fi
}

stop_background_loop() {
    local LOG_DIR="$BASEDIR/logs"
    local PID_FILE="$LOG_DIR/last_loop.pid"

    if [ ! -f "$PID_FILE" ]; then
        echo "未找到后台 PID 文件: $PID_FILE"
        return 1
    fi

    local LOOP_PID
    LOOP_PID=$(cat "$PID_FILE" 2>/dev/null)

    if [ -z "$LOOP_PID" ]; then
        echo "PID 文件为空: $PID_FILE"
        rm -f "$PID_FILE"
        return 1
    fi

    if ! kill -0 "$LOOP_PID" 2>/dev/null; then
        echo "后台进程 $LOOP_PID 已不在运行"
        rm -f "$PID_FILE"
        return 0
    fi

    echo "正在停止后台进程 $LOOP_PID ..."
    kill "$LOOP_PID" 2>/dev/null || true
    kill -- "-$LOOP_PID" 2>/dev/null || true
    sleep 1

    if kill -0 "$LOOP_PID" 2>/dev/null; then
        echo "后台进程未退出，发送 SIGKILL"
        kill -9 "$LOOP_PID" 2>/dev/null || true
        kill -9 -- "-$LOOP_PID" 2>/dev/null || true
        sleep 1
    fi

    if kill -0 "$LOOP_PID" 2>/dev/null; then
        echo "警告: 后台进程 $LOOP_PID 仍然存在，请手动检查"
    else
        echo "后台进程已停止"
        rm -f "$PID_FILE"
    fi
}

# =============================================================================
# 主函数
# =============================================================================

main() {
    echo ""
    echo "╔══════════════════════════════════════════════════════════════╗"
    echo "║       KataGo 9x9 训练 - 使用官方脚本                         ║"
    echo "╚══════════════════════════════════════════════════════════════╝"
    echo ""
    
    local MODE="${1:-full}"
    if [ "$#" -gt 0 ]; then
        shift
    fi

    RUN_IN_BACKGROUND=$RUN_IN_BACKGROUND_DEFAULT
    set_background_mode "$@"

    case "$MODE" in
        full)
            install_deps
            create_dirs
            build_katago
            create_config
            launch_training_loop
            ;;
        loop)
            launch_training_loop
            ;;
        loop-foreground)
            RUN_IN_BACKGROUND=0
            training_loop_foreground
            ;;
        build)
            build_katago
            ;;
        config)
            create_config
            ;;
        stop)
            stop_background_loop
            ;;
        *)
            echo "用法: $0 [full|loop|build|config]"
            echo "  full  - 完整安装并开始训练 (默认)"
            echo "  loop  - 仅运行训练循环 (遵循 RUN_IN_BACKGROUND 设置)"
            echo "  build - 仅编译 KataGo"
            echo "  config - 仅生成配置文件"
            echo "  loop-foreground - (内部) 前台运行训练循环"
            echo "  stop  - 停止后台训练循环"
            echo "可选参数: --background / --foreground"
            ;;
    esac
}

main "$@"
