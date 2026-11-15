# 数据格式约定 v0.1

本项目采用 NPZ 作为首版交换格式；真实采集还应维护相邻 JSON 元数据。当前 CLI 直接读取 NPZ，不会自动读取或校验相邻 JSON；后文的详细采集元数据是正式实验需补齐的记录规范。真实数据只在本地保存；Git 仓库保存格式、配置、代码和不含真实实验密钥的汇总结果。大规模采集可以迁移至分块 HDF5/Zarr，但迁移前保持字段语义不变。

## 1. NPZ 核心字段

令 `N` 为轨迹数量，`L` 为存储的统一波形宽度。加载时使用 `numpy.load(path, allow_pickle=False)`；不接受依赖 pickle 的 object 数组。

| 字段 | dtype | 形状 | 含义与约束 |
| --- | --- | --- | --- |
| `traces` | `float32` | `(N,L)` | 功耗相关采样值；有限数；单位由 JSON 指定；尾部可补零 |
| `plaintexts` | `uint8` | `(N,16)` | 每条轨迹对应的 16 字节明文 |
| `keys` | `uint8` | `(N,16)` | 本地受控实验真密钥；仅用于标签与评分，不传入模型 |
| `batch_ids` | Unicode，例如 `<U64` | `(N,)` | 独立真实采集会话标识，不能用任意分块编号冒充 |
| `valid_lengths` | `int64` | `(N,)` | 每条轨迹真实有效样本数，满足 `1<=length<=L` |
| `sample_interval_ns` | 浮点 | 标量 `()` | 相邻样本间隔，单位 ns，严格大于 0 |
| `ciphertexts` | `uint8` | `(N,16)` | 可选；真实 AES 采集应保存，用于通信及加密结果验证 |
| `triggers` | 数值 | `(N,L)` | 可选；与功耗同一时间轴的触发通道；不同采样率需先显式重采样 |
| `data_source` | Unicode | 标量 `()` | 建议必填的来源标记，如 `real_capture`、`public_benchmark`、`synthetic_hw`；当前报告直接读取它 |

`sample_interval_ns` 在同一文件内必须一致。不同采样率或截取语义的数据应分文件处理，不能仅拼接后保留一个标量。形状正确不等于采集正确：还须检查数值有限性、标签范围、明文/密文对应关系、重复轨迹和批次来源。

没有真实密钥的部署数据可制作无 `keys` 的输入包，但它不属于首版有监督训练/真排名评分数据集；不能伪造全零密钥以满足校验。当前合成器用 NPZ 的 `data_source="synthetic_hw"` 标记来源，不自动生成采集元数据 JSON；如另行维护 JSON，其 `data_kind` 必须注明 `synthetic`。

## 2. 有效长度、补零与触发

每条有效波形是 `traces[i,:valid_lengths[i]]`。尾部补零只用于统一矩阵形状，不参与均值、标准差、相关分析或学习。固定窗口 `[start,stop)` 应落在该条轨迹的有效区间内；首版最简单且可审计的做法是使用满足 `stop<=min(valid_lengths)` 的公共窗口。

若丢弃不足以覆盖窗口的轨迹，必须在训练前冻结这一规则，输出丢弃索引及原因，并对全部方法使用相同轨迹集合。不能依据攻击是否成功决定保留轨迹。

`valid_lengths` 来源于采集器的有效样本计数或经过核查的记录方式；它不是由“最后一个非零点”猜测而来。真实波形可能恰好为零，触发通道末尾也可能一直为高。触发宽度表示目标信号状态，不自动等于采集长度。时间轴为：

```python
time_us = np.arange(int(valid_lengths[i])) * float(sample_interval_ns) / 1000
```

触发数据缺失就省略 `triggers`，不要创建假的全零触发并声称来自设备。

## 3. 相邻元数据 JSON

文件示例：`capture_20261115_A.npz` 与 `capture_20261115_A.metadata.json`。下列仅是填写模板，`replace_me` 字段不得作为正式实验记录。

```json
{
  "schema_version": "0.1",
  "data_kind": "real_capture",
  "dataset_id": "replace_me",
  "npz_sha256": "replace_me",
  "created_at": "2026-11-15T12:00:00Z",
  "authorization_ref": "local_lab_inventory_or_permission_record",
  "algorithm": "AES-128",
  "implementation": "unmasked_software",
  "sbox": "FIPS197",
  "target": {
    "board_model": "replace_me",
    "device_id": "replace_me",
    "firmware_sha256": "replace_me",
    "source_commit": "replace_me",
    "compiler_and_flags": "replace_me",
    "clock_hz": null
  },
  "capture": {
    "instrument_model": "replace_me",
    "instrument_id": "replace_me",
    "software_version": "replace_me",
    "sample_rate_hz": null,
    "sample_interval_ns": null,
    "voltage_range": null,
    "gain": null,
    "coupling": "replace_me",
    "trace_unit": "replace_me",
    "trigger_source": "replace_me",
    "trigger_level": null,
    "pretrigger_samples": null,
    "requested_samples": null,
    "valid_length_source": "replace_me"
  },
  "batches": [
    {
      "batch_id": "session_A",
      "restart_event": "power_cycle_and_reconnect",
      "role": "train",
      "key_policy": "random_per_trace",
      "plaintext_policy": "uniform_random",
      "seed": 42,
      "attempted": 0,
      "accepted": 0,
      "timeouts": 0,
      "ciphertext_mismatches": 0,
      "saturation_rejections": 0
    }
  ],
  "aes_known_answer_test": {
    "status": "not_run",
    "vector_source": "NIST FIPS 197"
  },
  "processing": {
    "is_raw": true,
    "parent_sha256": null,
    "source_sample_start": 0,
    "crop_start": null,
    "crop_stop": null,
    "normalization_artifact": null,
    "alignment_artifact": null
  }
}
```

`data_kind` 使用 `real_capture`、`public_benchmark` 或 `synthetic`。公开基准另外记录出处 URL、版本、许可证、下载文件哈希及转换脚本提交哈希。合成数据另外记录生成种子、泄露模型、噪声和位移参数；不伪造板卡编号或真实采集时间。

## 4. 划分清单

以 JSON 或 CSV 保存批次分配，例如：

```json
{
  "split_id": "split_v1",
  "frozen_before_training": true,
  "train_batches": ["session_A", "session_B", "session_C"],
  "validation_batches": ["session_D"],
  "test_batches": ["session_E", "session_F"],
  "source_sha256": "replace_me",
  "policy": "whole_acquisition_session"
}
```

当前切分代码拒绝批次重叠、未知批次、空集合和未分配批次。真实采集还须人工或通过后续来源校验脚本检查重复文件/重复来源轨迹；首版不会自动根据波形内容判定独立性。合成数据可以模拟批次差异用于程序检查，但这些批次不具有真实独立重新采集的证据效力。

攻击评分前，检查当前评分组的目标字节密钥恒定；若要报告整把密钥恢复，还要检查整组 16 字节密钥恒定。多密钥数据先按实验密钥组拆开，分别得到曲线后再做跨组统计。

## 5. 派生数据与结果

建议目录：

| 路径 | 内容 | 默认是否提交 Git |
| --- | --- | --- |
| `data/raw/` | 原始采集、密钥与触发 | 否 |
| `data/processed/` | 截取、对齐、标准化后的数据 | 否 |
| `configs/` | 不含真实密钥的实验配置、批次清单 | 是 |
| `runs/` 或 `outputs/` | 权重、训练日志、逐次评估结果 | 否，精选脱敏汇总另行整理 |
| `reports/` | 经过核查的图表、实验报告 | 是，标注数据来源 |

预处理产物保存窗口、每采样点均值/标准差、训练来源哈希、对齐模板以及参数版本。模型 checkpoint 保存结构、标签类型、目标字节、输入长度和训练配置；加载时不能只凭权重文件名猜测。

结果至少能追溯到 `run_id → code_commit + config + dataset_hash + split_id + seeds`。未完成实验保留 `not_run` 状态，未恢复保留删失标志；不能用占位的 0 充当真实实验成功率或排名。

## 6. 首版与后续扩展边界

首版交换格式不强制自动采集驱动、分块存储、跨采样率重采样和多设备校准。这些能力应在拿到实际硬件后按独立模块实现，并补充校验。统一字段的目的，是让同一套预处理、基线、CNN 和可视化组件可以复用，而不是掩盖不同设备、算法或批次之间的差异。
