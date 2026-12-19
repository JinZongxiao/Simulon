# Simulon

[中文] | [English](README.md)

Simulon 是一个基于 PyTorch 的分子动力学（MD）引擎，支持经典势函数与机器学习原子间势。原子状态全程驻留在张量中，支持正交与三斜周期性边界条件下的 NVE / NVT / NPT 系综模拟，并附带可选的命令行智能体入口。

## 安装

安装核心引擎（PyTorch CPU/GPU）：

```bash
git clone https://github.com/JinZongxiao/Simulon.git
cd Simulon
pip install -e .
```

按需安装可选组件：

```bash
# NVIDIA ALCHEMI Warp O(N) 近邻表 + MACE (cuEquivariance)
pip install -e ".[alchemi]"

# 交互式命令行模拟智能体
pip install -e ".[agent]"

# 编译可选自定义 CUDA 内核（需本机具备 nvcc）
SIMULON_BUILD_CUDA=1 pip install -e . --no-build-isolation
```

## 快速上手

以体心立方钨的 EAM NVT 模拟为例（见 `examples/02_tungsten_eam_nvt.py`）：

```python
import torch
from simulon import (
    BaseModel, EAMForce, EAMParser, MDSimulator,
    SumBackboneInterface, System, VerletIntegrator,
)

device = "cuda" if torch.cuda.is_available() else "cpu"
parser = EAMParser("run_data/W/WRe_YC2.eam.fs", device=device)
system = System("run_data/W/W_bcc_stable.xyz", box_length=9.6, cutoff=5.5,
                skin_thickness=0.8, is_fs=True, device=device)

force = EAMForce(parser, system)
integrator = VerletIntegrator(system, dt=0.002, force_field=force,
                              ensemble="NVT", temperature=(600.0, 600.0), gamma=5.0)
model = BaseModel(SumBackboneInterface([force], system), integrator, system)

sim = MDSimulator(model, num_steps=200, print_interval=50)
sim.run(enable_minimize_energy=False)
```

若使用 GPU 原生 MACE 与 ALCHEMI Warp 近邻表，将 `EAMForce` 替换为：

```python
from simulon import MachineLearningForce

force = MachineLearningForce(
    molecular=system,
    mlp_model_name="alchemi_mace",
    mlps_model_path="path/to/mace.model",
    enable_cueq=True,
)
```

## 命令行智能体（接入外部 API / 本地大模型）

命令行智能体基于 OpenAI 兼容接口实现，既可以接任意外部 API，也可以直接接本地部署的模型。配置优先读取 `~/.simulon/config.json`（启动 `simulon` 后也可用 `/setup` 交互配置），未配置时自动读取环境变量。

### 接入外部 API（DeepSeek / OpenAI / 通义千问 DashScope）

```bash
export SIMULON_API_BASE="https://api.deepseek.com/v1"
export SIMULON_API_KEY="你的API_KEY"
export SIMULON_MODEL="deepseek-chat"
simulon
```

若使用通义千问百炼 API，把 `SIMULON_API_BASE` 改为 `https://dashscope.aliyuncs.com/compatible-mode/v1`、`SIMULON_MODEL` 改为 `qwen-plus` 即可。

### 接入本地大模型（以本地 Qwen 为例）

方式 1：**vLLM**（GPU 服务器推荐，需开启工具调用以支持智能体执行模拟）：

```bash
vllm serve Qwen/Qwen2.5-7B-Instruct \
  --port 8000 \
  --enable-auto-tool-choice \
  --tool-call-parser hermes
```

随后把 Simulon 指向本地服务地址（`SIMULON_API_KEY` 填任意非空字符串即可）：

```bash
export SIMULON_API_BASE="http://localhost:8000/v1"
export SIMULON_API_KEY="local"
export SIMULON_MODEL="Qwen/Qwen2.5-7B-Instruct"
simulon
```

方式 2：**Ollama**（个人电脑 / 工作站快速本地运行）：

```bash
ollama pull qwen2.5:7b
export SIMULON_API_BASE="http://localhost:11434/v1"
export SIMULON_API_KEY="ollama"
export SIMULON_MODEL="qwen2.5:7b"
simulon
```

## 目录结构

```text
simulon/                      统一 Python 接口
core/                         周期盒、积分器 (NVE/NVT/NPT)、经典力场、ALCHEMI 后端
io_utils/                     XYZ/EAM 读取、断点续跑、结构构建工具
machine_learning_potentials/  机器学习势封装 (ALCHEMI-MACE, CHGNet)
postprocess/                  力学后处理（裂纹、DBTT）
simulation_agent/             命令行模拟智能体
csrc/                         可选自定义 CUDA 内核源码
examples/                     精简可运行示例
run_scripts/                  钨力学与晶界参考工作流脚本
tests/                        pytest 测试集
```

## 测试

```bash
pip install -e ".[dev]"
pytest
```

## 开源协议

MIT License，详见 [LICENSE](LICENSE)。
