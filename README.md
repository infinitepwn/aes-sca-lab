# AES SCA Lab

面向自有或授权嵌入式设备的 AES 功耗侧信道分析实训原型。

**当前版本：v0.1 初稿。** 包含研究方案与可运行的软件流程；尚未完成真实设备采集和正式性能实验。所有自带演示均为**合成数据烟测**，不能用于宣称真实 AES 密钥恢复能力。

## 先看项目怎么做

- [项目初稿：技术路线、资源、12 周计划、交付与风险](docs/project-proposal.md)
- [实验协议：采集、批次隔离、扰动矩阵与评价指标](docs/experiment-protocol.md)
- [数据字典：NPZ 格式、有效长度、元数据与追溯](docs/data-schema.md)
- [本次验证记录](docs/validation.md)

主线是：标准 AES-128 未掩码实现 → 自采功耗 → CPA/DPA 单字节基线 → 1D CNN → 独立批次评价 → 噪声、错位和样本规模实验 → 展示。先跑通 byte 0，再扩展 16 字节。模型效果以密钥排名和成功率评估；分类准确率只用来诊断训练过程。

## 当前功能与后续工作

| 功能 | v0.1 状态 |
| --- | --- |
| 标准 AES S-box、NPZ 校验、有效长度检查 | 已实现 |
| 按采集批次划分、仅训练集拟合标准化 | 已实现 |
| CPA、单比特 DPA、候选排名、GE/SR/N95 | 已实现 |
| 1D CNN、验证集选模型、分测试批次评估 | 已实现，合成流程烟测通过 |
| 离线交互报告：波形、候选、GE/SR、CNN 训练曲线 | 已实现 |
| 实际硬件采集、固件与标准向量验证 | 待设备确定后实现 |
| 自动噪声/错位/训练样本量实验调度 | 协议已设计，代码待实现 |
| 对齐、POI、HW 分类、模板攻击/MLP | 后续扩展 |
| 16 字节联合恢复、视频、展板 | 后续阶段 |

## 快速开始

使用独立虚拟环境。建议从 Python 3.12 起步；PyTorch 安装需要与 Python、系统架构匹配。本次验证环境另见验证记录。

```bash
python3.12 -m venv .venv
source .venv/bin/activate
python -m pip install -e '.[dev]'

# 1. 生成 6 个模拟批次，每批 256 条；只模拟 byte 0 的 HW 泄露。
python -m scalab.cli synthetic --output data/synthetic.npz --seed 42

# 2. 同一固定密钥测试批次中的 CPA/DPA（默认窗口 [0,128)）。
python -m scalab.cli baseline --data data/synthetic.npz \
  --batch test-0 --byte 0 --repeats 10 --output runs/baseline.json

# 3. 输出单文件离线报告，用浏览器打开 runs/demo.html。
python -m scalab.report --data data/synthetic.npz \
  --metrics runs/baseline.json --output runs/demo.html

# 4. 验证核心算法与数据隔离。
python -m pytest -q
```

合成器不执行 AES 加密，不虚构密文；它只注入首轮中间值的汉明重量脉冲。默认模型窗口按合成信号位置预设，真实数据必须在试验/训练阶段选窗，并转换成一致窗口后输入当前 CLI。`valid_lengths` 之外的尾部补零不得作为功耗样本。

### CNN 流程

```bash
python -m pip install -e '.[ml]'
python -m scalab.cli train --data data/synthetic.npz \
  --train-batches train-0 train-1 --val-batches val-0 \
  --test-batches test-0 test-1 test-2 \
  --epochs 3 --device cpu --output runs/cnn
python -m scalab.report --data data/synthetic.npz \
  --metrics runs/cnn/metrics.json --output runs/cnn.html
```

保存 `model.pt`、`standardizer.npz`、`config.json`、`metrics.json`。训练集提供标准化参数，验证集交叉熵选择最佳 epoch；各攻击批次必须使用固定密钥，并分开计算指标。模型只接收功耗。报告保存数据 SHA-256、配置、版本和随机种子。

默认 512 条训练样本可能未覆盖全部 256 类，而且合成器只有 HW 泄露；这是训练、保存、评分流程测试，**不要求 CNN 成功，也不用于比较 CNN 与 CPA 的真实性能**。正式训练需更多自采数据并检查类别覆盖。未标为合成的数据若缺失训练类别，当前 CLI 会报错。

## 评价口径

- **Rank**：0 基排名，0 为唯一最高分；并列采用最不利排名，所有分数相同记 255。
- **GE**：同一轨迹数下多次排列的平均 Rank。
- **SR**：Rank=0 的排列比例。重复排列并不是独立硬件采集。
- **N95**：SR 达到 0.95 且在之后所有测量点均保持达标的最小轨迹数。基线只在离散 checkpoints 上估计，`null` 表示预算内未达到。
- **完整 AES-128 恢复**：必须联合恢复 16 字节并校验明密文；本仓库当前 CLI 报告单字节效果。

真实数据使用 [统一数据格式](docs/data-schema.md)，原始数据和权重默认不提交 GitHub。通过文件路径本地运行，不把实验密钥或大规模轨迹上传到仓库。

## 目录

| 路径 | 内容 |
| --- | --- |
| `docs/` | 初稿、实验协议、数据格式与验证记录 |
| `src/scalab/aes.py` | 标准 AES S-box 与汉明重量表 |
| `src/scalab/data.py` | 加载、校验、批次划分、标准化 |
| `src/scalab/attacks.py` | CPA 与单比特 DPA |
| `src/scalab/metrics.py` | 密钥评分与攻击评价 |
| `src/scalab/models.py` | 小型 1D CNN |
| `src/scalab/cli.py` | 数据生成、基线、训练命令 |
| `src/scalab/report.py` | 无 CDN 依赖的离线 HTML 报告 |
| `tests/test_core.py` | 数学指标、边界条件和数据隔离测试 |
| `examples/` | 明确标记为 synthetic 的本次烟测结果与报告 |

## 参考资料

- [NIST FIPS 197](https://csrc.nist.gov/pubs/fips/197/final)
- [ChipWhisperer Capture API](https://chipwhisperer.readthedocs.io/en/latest/capture-api.html)
- [ANSSI ASCAD](https://github.com/ANSSI-FR/ASCAD)

ASCAD 提供独立参考任务，不直接替代本项目自采实验；掩码目标需要适配标签与泄露假设。仓库中的实验安排与资源预算是拟定计划，不是已经取得的研究结论。
