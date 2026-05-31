# 联邦学习训练与评估平台

一个完整的联邦学习（Federated Learning）平台，包含 Coordinator（协调器）、Aggregator（聚合器）和 Client（客户端）三个核心组件。

## 架构

```
┌─────────────────┐     gRPC      ┌─────────────────┐
│   Coordinator   │ ◄──────────── │   Aggregator    │
│   (Go)          │ ─────────────►│   (Python)      │
└────────┬────────┘               └─────────────────┘
         │ gRPC
         │
    ┌────┴────┐
    │         │
┌───▼───┐ ┌───▼───┐
│Client1│ │Client2│  ...
│(Python)│ │(Python)│
└───────┘ └───────┘
```

### 组件说明

1. **Coordinator (Go)**:
   - 管理训练任务生命周期
   - 客户端注册和心跳检测（支持超时自动清理）
   - 模型版本控制
   - **FedProx 动态近端参数 μ 调节**（基于数据 Non-IID 程度）
   - 连接池/客户端数量限制
   - **数据分布异常检测**
   - 存储：PostgreSQL + MinIO

2. **Aggregator (Python + PyTorch)**:
   - FedAvg 聚合算法
   - 梯度裁剪（Gradient Clipping）防止梯度爆炸
   - 异常值检测（Z-score + IQR）检测恶意客户端
   - 差分隐私（Gaussian Mechanism）
   - 安全聚合（Shamir 秘密共享）

3. **Client (Python)**:
   - MNIST 数据集本地训练
   - **FedProx 个性化训练**（近端项约束）
   - 数据分布统计与上传
   - gRPC 客户端
   - 模型上传/下载
   - 支持 IID 和 non-IID 数据分区

4. **Visualization (Flask + Chart.js)**:
   - **t-SNE / UMAP 数据分布降维可视化**
   - 客户端标签分布图表
   - 近端参数 μ 分布展示
   - 异常客户端标记
   - 实时数据刷新

## 快速开始

### 1. 启动基础设施

```bash
docker-compose up -d
```

这将启动 PostgreSQL 和 MinIO 服务。

- PostgreSQL: localhost:5432
- MinIO Console: http://localhost:9001 (minioadmin/minioadmin)

### 2. 生成 gRPC 代码

Windows:
```batch
generate_proto.bat
```

Linux/Mac:
```bash
chmod +x generate_proto.sh
./generate_proto.sh
```

### 3. 安装依赖

**Coordinator (Go)**:
```bash
cd coordinator
go mod download
```

**Aggregator**:
```bash
cd aggregator
pip install -r requirements.txt
```

**Client**:
```bash
cd client
pip install -r requirements.txt
```

### 4. 启动服务

启动 Aggregator:
```bash
cd aggregator
python main.py
```

启动 Coordinator:
```bash
cd coordinator
go run cmd/main.go
```

### 5. 创建训练任务

```bash
cd client
python client.py --create-task --task-name "MNIST FL" --rounds 10 --min-clients 2
```

### 6. 启动客户端

启动客户端 1:
```bash
cd client
python client.py --config config.yaml
```

启动客户端 2 (另一个终端):
```bash
cd client
python client.py --config config.yaml --client-id client_002
```

## 详细使用说明

### Coordinator API

gRPC 服务 `CoordinatorService`:

- `RegisterClient`: 客户端注册
- `Heartbeat`: 心跳检测
- `GetGlobalModel`: 获取全局模型
- `UploadModelUpdate`: 上传模型更新
- `CreateTrainingTask`: 创建训练任务
- `GetTaskStatus`: 获取任务状态
- `ListTasks`: 列出所有任务

### Aggregator API

gRPC 服务 `AggregatorService`:

- `AggregateUpdates`: 聚合客户端更新
- `GetAggregatedModel`: 获取聚合后的模型

### 配置文件

**Coordinator 配置** (`coordinator/config/config.yaml`):

```yaml
server:
  host: 0.0.0.0
  port: 50051

db:
  host: localhost
  port: 5432
  user: postgres
  password: postgres
  dbname: fl_coordinator
  sslmode: disable

minio:
  endpoint: localhost:9000
  accesskey: minioadmin
  secretkey: minioadmin
  bucket: fl-models
```

**Aggregator 配置** (`aggregator/config.yaml`):

```yaml
server:
  host: 0.0.0.0
  port: 50052

differential_privacy:
  noise_multiplier: 1.0
  max_grad_norm: 1.0

secure_aggregation:
  n_shares: 5
  threshold: 3
```

**Client 配置** (`client/config.yaml`):

```yaml
coordinator:
  address: localhost:50051

training:
  batch_size: 32
  epochs_per_round: 1
  learning_rate: 0.01
```

## 核心功能

### 1. FedAvg 聚合

基于样本数量的加权平均聚合：

```python
aggregated_weights = sum(w_i * model_i) / sum(w_i)
```

### 2. 差分隐私

使用 Gaussian Mechanism 添加噪声：

- 梯度裁剪 (Gradient Clipping)
- 高斯噪声注入
- 隐私预算计算 (ε, δ)

### 3. 安全聚合

Shamir 秘密共享：

- 将模型参数分割为 N 个份额
- 至少需要 K 个份额才能重建
- 支持容错

### 4. 数据分区

- **IID**: 独立同分布，数据随机分配
- **Non-IID**: 基于 Dirichlet 分布的标签不平衡分区

## 项目结构

```
├── proto/
│   └── fl.proto              # gRPC 协议定义
├── coordinator/
│   ├── cmd/
│   │   └── main.go           # 入口
│   ├── internal/
│   │   ├── server/           # gRPC 服务实现（含 FedProx 动态 μ 调节）
│   │   ├── storage/          # 数据库和 MinIO
│   │   └── model/            # 数据模型
│   ├── config/               # 配置文件
│   └── go.mod
├── aggregator/
│   ├── fl_aggregator/
│   │   ├── fedavg.py         # FedAvg 算法 + 梯度裁剪 + 异常检测
│   │   ├── diff_privacy.py   # 差分隐私
│   │   ├── shamir.py         # 秘密共享
│   │   ├── model_utils.py    # 模型序列化
│   │   └── server.py         # gRPC 服务
│   ├── proto/                # 生成的 proto 代码
│   ├── requirements.txt
│   └── main.py
├── client/
│   ├── fl_client/
│   │   ├── models.py         # MNIST 模型
│   │   ├── data.py           # 数据加载
│   │   ├── train.py          # 本地训练（FedAvg）
│   │   ├── fedprox.py        # FedProx 训练器
│   │   ├── distribution.py   # 数据分布统计
│   │   └── grpc_client.py    # gRPC 客户端
│   ├── proto/                # 生成的 proto 代码
│   ├── requirements.txt
│   └── client.py
├── visualization/
│   ├── app.py                # Flask 后端
│   ├── templates/
│   │   └── index.html        # 前端可视化页面
│   └── requirements.txt
├── configs/                  # 配置文件示例
└── docker-compose.yml        # 基础设施
```

## 扩展自定义数据集

修改 `client/fl_client/data.py` 中的 `CustomDataset`:

```python
class CustomDataset(Dataset):
    def __init__(self, data, targets, transform=None):
        self.data = data
        self.targets = targets
        self.transform = transform
```

## 注意事项

1. 生产环境请启用 TLS 加密 gRPC 通信
2. 配置适当的数据库和 MinIO 认证
3. 根据实际情况调整差分隐私和安全参数：
   - 梯度裁剪阈值 (`max_grad_norm`) 根据模型大小调整
   - 异常值检测阈值 (`zscore_threshold`) 影响召回率/精确率
   - 心跳超时时间根据网络延迟调整
4. 大规模部署考虑使用 Kubernetes 编排
5. 监控恶意客户端检测日志，及时发现并处理攻击

## 故障排查

### 内存占用过高
- 检查 `max_clients` 配置，限制连接数量
- 调整 `heartbeat_timeout`，确保及时清理失效连接

### 模型不收敛 / Loss 上升
- 检查是否有恶意客户端提交异常梯度，查看 Aggregator 日志
- 调整 `max_grad_norm`，增强梯度裁剪强度
- 降低学习率，确保训练稳定

## 许可证

MIT
