# quant\_flash\_mla C4A16 精度测试套件

MLA A16C4（`quant_compute_mode=2`，Q BF16 不量化 + KV `PA_COMBINE_C4` MXFP4 E2M1/BF16 scale per-block32）
算子的 pytest 精度测试。

**本套件只覆盖精度，不含性能测试。**

## 目录结构

```
tests/
├── README.md                        # 本文件
└── pytest/
    ├── conftest.py                  # pytest 插件（--golden-mode / --cache-dir / --device）
    ├── pytest.ini                   # marker 定义
    ├── qfmla_paramset_a16c4.py      # 全部用例集：公共展开 + L2/L3/L5 网格
    ├── test_qfmla_a16c4.py          # L2/L3/L5 测试入口（mixed_quant_flash_mla）
    └── common/
        ├── __init__.py
        ├── qfmla_golden.py          # MXFP4 原语 + COMBINE_C4 行布局 + A16C4 golden
        └── test_runner.py           # 四阶段执行器 + 精度判据 + L4 诊断指标
```

组织形式与 `attention/mixed_quant_flash_mla` 基线测试一致：入口 `test_<op>_<suite>.py` +
用例集 `<op>_paramset_<suite>.py` + `common/` 支撑包 + `conftest.py` / `pytest.ini`。

## 用例分层

| 层 | 入口 | 内容 | full | small |
|----|------|------|------|-------|
| L2 | `test_qfmla_a16c4.py` | 主功能网格：KV 长度 / heads / seq\_q / block\_size / 数据分布 | 656 | 42 |
| L3 | `test_qfmla_a16c4.py` | 长链与混合长度 batch、NZ 布局、大 KV | 33 | 8 |
| L5 | `test_qfmla_a16c4.py` | 边界：空序列、单 token、非对齐尾块、极值 | 12 | 12 |
| — | 合计 | | **701** | **62** |

用例 id 即 `params["name"]`，形如 `Decode_A16C4_MXFP4_BF16_MLA_L0_B1_N16_Sq1_Skv128_..._0042`。

## 环境依赖

- CANN 9.2.1（`source $ASCEND_HOME_PATH/set_env.sh`）
- 用 flashinfer 原生 AOT 产物运行，依赖 `flashinfer.mixed_quant_flash_mla` 与
  `flashinfer.quant_flash_mla_metadata`（顶层 `flashinfer` 命名空间自动暴露，
  需已安装本仓构建的 flashinfer 包）
- Python 3.12 + `torch` + `torch_npu` + `pytest` + `numpy`；`ml_dtypes` 可选
  （缺失时 MXFP4 原语自动走内置位级实现）

## 运行方法

所有命令都在 `tests/pytest` 目录下执行。

### 1. 全量精度（701 用例）

```bash
cd tests/pytest
export ASCEND_RT_VISIBLE_DEVICES=6          # 选物理卡；容器内编号随之从 0 开始
C4A16_SCOPE=full python -m pytest test_qfmla_a16c4.py -q \
  --golden-mode all --device 0 --cache-dir /path/to/cache
```

### 2. 冒烟（62 用例）

先按第 1 节设好 `ASCEND_RT_VISIBLE_DEVICES`，否则默认用物理 0 卡（可能已被他人占用）。

```bash
C4A16_SCOPE=small python -m pytest test_qfmla_a16c4.py -q --device 0
```

### 3. 单用例复跑

`C4A16_CASE_ID` 按子串匹配用例名：

```bash
C4A16_CASE_ID=Edge_A16C4_special_midpoint python -m pytest test_qfmla_a16c4.py -q --device 0
```

### 4. 分阶段执行（`--golden-mode`）

| 模式 | 说明 |
|------|------|
| `all`（默认） | 全流程：生成数据 → CPU golden → NPU 执行 → 精度比对 |
| `gen` | 仅生成输入数据 |
| `cpu` | 仅跑 CPU golden |
| `npu` | 仅跑 NPU |
| `compare` | 仅做精度比对（复用缓存产物） |

```bash
python -m pytest test_qfmla_a16c4.py -q --golden-mode npu,compare --cache-dir /path/to/cache
```

分阶段复跑必须指向**同一个 `--cache-dir`**：跳过的阶段直接读该目录下已有产物
（`npu,compare` 需要先前 `gen,cpu` 留下的 `input.pt` / `cpu.pt`，缺失会报文件不存在）。

`gen/cpu/compare` 可在无 NPU 时运行；`npu` 阶段无设备时显式 skip（不计入通过）。
`cpu` 阶段会尝试取 metadata 做分段 golden，NPU 不可用时自动降级为 global 分段并告警。

### 5. 环境变量与选项

| 名称 | 默认 | 说明 |
|------|------|------|
| `C4A16_SCOPE` | `full` | 用例规模：`full` / `small` |
| `C4A16_SEED` | `0` | 数据种子偏移，用于换种子复现 |
| `C4A16_CASE_ID` | 空 | 用例名子串过滤 |
| `ASCEND_RT_VISIBLE_DEVICES` | 未设 | 物理卡选择；优先空闲且健康的卡 |
| `--device` | `0` | 可见设备内的编号，配合上一项使用 |
| `--cache-dir` | `tests/pytest/reports/cache` | 输入/golden/NPU 产物与比对报告目录 |
| `--golden-mode` | `all` | 阶段选择，见上表 |

## 精度判据

双指标比对（`common/test_runner.py` 的 `check_result`），两项都要达标才 PASS：

| 输出 | dtype | rtol | atol | 达标率 | max EB |
|------|-------|------|------|--------|--------|
| `attn_out` | BF16 | 2^-7 = 0.0078125 | 1e-4 | ≥99.5% | < 10 |
| `softmax_lse` | FP32 | 0.005 | 2.5e-5 | ≥99.5% | < 2000 |

`EB = |a-b| / (max(|a|,|b|, 2^-14/0.005) + 1e-10)`，只统计 `isclose` 未达标的元素。

附加硬校验（`hard_check_outputs`，任一不满足直接 FAIL）：

- `attn_out` shape `(T, N, 512)` / dtype BF16，且与 golden shape 一致
- golden 有限位置不得出现 NaN/Inf；NaN 位置必须与 golden 逐一相同
- `softmax_lse` shape `(N, T)` / dtype FP32，不含 NaN 与 -inf，`+inf`（空行/全掩码行）位置与 golden 逐一相等
- TND padding 行：`attn_out` 全 0、`softmax_lse` 全 `+inf`

L4 诊断（仅报告、不放行）：cosine / relative\_L2 / RMSE / max\_abs / mean\_abs，
分别对 fp64 参考与量化前 BF16 基线各算一组；只在用例 `strategy == "B"` 且输入含 `ckv_bf16` 时产出，
计算异常只告警不影响门限判定。

## 产物与缓存

产物按用例落在缓存目录下：

```
<cache-dir>/<case_name>/
├── input.pt          # gen 阶段输入
├── cpu.pt            # cpu 阶段 golden（含 sectioned 标记）
├── npu.pt            # npu 阶段设备输出
└── comparison.json   # 判据结果 + 硬校验 + L4 诊断
```

未指定 `--cache-dir` 时默认落在 `tests/pytest/reports/cache/`。
全量一轮缓存约 6.5 GB；磁盘紧张时跑完一个 case-set 即可删除缓存目录，下次运行自动重新生成。