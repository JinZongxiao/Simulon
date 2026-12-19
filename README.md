# Simulon

[English] | [中文](README_zh-CN.md)

Simulon is a PyTorch-based molecular dynamics (MD) engine for classical and machine-learning interatomic potentials. It keeps atomic state on GPU tensors, supports NVE / NVT / NPT ensembles with orthogonal or triclinic periodic boundaries, and includes an optional interactive CLI agent.

## Installation

Core engine (PyTorch CPU/GPU):

```bash
git clone https://github.com/JinZongxiao/Simulon.git
cd Simulon
pip install -e .
```

Optional extras:

```bash
# NVIDIA ALCHEMI Warp O(N) neighbor list + MACE (cuEquivariance)
pip install -e ".[alchemi]"

# Interactive CLI simulation agent
pip install -e ".[agent]"

# Custom CUDA extensions for LJ / EAM / neighbor search (requires nvcc)
SIMULON_BUILD_CUDA=1 pip install -e . --no-build-isolation
```

## Quickstart

Run a BCC tungsten NVT simulation with an EAM potential (`examples/02_tungsten_eam_nvt.py`):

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

For GPU-resident MACE inference with NVIDIA ALCHEMI Warp neighbor lists, swap `EAMForce` for:

```python
from simulon import MachineLearningForce

force = MachineLearningForce(
    molecular=system,
    mlp_model_name="alchemi_mace",
    mlps_model_path="path/to/mace.model",
    enable_cueq=True,
)
```

## CLI Agent (External API & Local LLM)

The CLI agent uses the OpenAI chat-completions protocol, so it works with any OpenAI-compatible external API or locally served model. Configuration is read from `~/.simulon/config.json` (or set interactively with `/setup` after launching `simulon`) and falls back to environment variables.

### External API (DeepSeek / OpenAI / Qwen DashScope)

```bash
export SIMULON_API_BASE="https://api.deepseek.com/v1"
export SIMULON_API_KEY="your-api-key"
export SIMULON_MODEL="deepseek-chat"
simulon
```

For Qwen cloud API (DashScope), set `SIMULON_API_BASE="https://dashscope.aliyuncs.com/compatible-mode/v1"` and `SIMULON_MODEL="qwen-plus"`.

### Local LLM (Qwen via vLLM or Ollama)

With **vLLM** (recommended on GPU servers; enable tool calling for agent actions):

```bash
vllm serve Qwen/Qwen2.5-7B-Instruct \
  --port 8000 \
  --enable-auto-tool-choice \
  --tool-call-parser hermes
```

Then point Simulon to the local server (any non-empty `SIMULON_API_KEY` works):

```bash
export SIMULON_API_BASE="http://localhost:8000/v1"
export SIMULON_API_KEY="local"
export SIMULON_MODEL="Qwen/Qwen2.5-7B-Instruct"
simulon
```

With **Ollama** (local workstation / laptop):

```bash
ollama pull qwen2.5:7b
export SIMULON_API_BASE="http://localhost:11434/v1"
export SIMULON_API_KEY="ollama"
export SIMULON_MODEL="qwen2.5:7b"
simulon
```

## Layout

```text
simulon/                      Public Python API
core/                         Box PBC, integrators (NVE/NVT/NPT), force fields, ALCHEMI backend
io_utils/                     XYZ/EAM readers, checkpoints, structure builders
machine_learning_potentials/  MLIP force wrappers (ALCHEMI-MACE, CHGNet)
postprocess/                  Mechanical post-processing (crack, DBTT)
simulation_agent/             CLI simulation agent
csrc/                         Optional CUDA kernels
examples/                     Minimal runnable scripts
run_scripts/                  Reference workflows (tensile, indentation, crack, DBTT, GB)
tests/                        pytest suite
```

## Testing

```bash
pip install -e ".[dev]"
pytest
```

## License

MIT License. See [LICENSE](LICENSE).
