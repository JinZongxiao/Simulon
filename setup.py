import os
from setuptools import find_packages, setup

ext_modules = []
cmdclass = {}

# Compile optional custom CUDA kernels only when explicitly requested:
#   SIMULON_BUILD_CUDA=1 pip install -e . --no-build-isolation
if os.environ.get("SIMULON_BUILD_CUDA", "0").lower() in ("1", "true", "yes"):
    from torch.utils.cpp_extension import BuildExtension, CUDAExtension

    ext_modules.append(
        CUDAExtension(
            name="simulon_cuda",
            sources=[
                "csrc/ops.cpp",
                "csrc/lj_energy_force_kernel.cu",
                "csrc/lj_energy_force.cpp",
                "csrc/neighbor_search_kernel.cu",
                "csrc/neighbor_search.cpp",
                "csrc/eam_cuda_ext.cpp",
                "csrc/eam_cuda_ext_kernel.cu",
            ],
            extra_compile_args={"cxx": ["-O3"], "nvcc": ["-O3"]},
        )
    )
    cmdclass["build_ext"] = BuildExtension

setup(
    name="simulon",
    version="1.0.0",
    packages=find_packages(
        include=[
            "simulon*",
            "core*",
            "io_utils*",
            "machine_learning_potentials*",
            "postprocess*",
            "simulation_agent*",
        ]
    ),
    ext_modules=ext_modules,
    cmdclass=cmdclass,
)
