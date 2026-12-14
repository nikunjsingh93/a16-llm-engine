#!/bin/bash
# Makes src/gpu/kernels.ptx from kernels.cu. Needs NVIDIA's nvcc, on any machine; only after a change to kernels.cu.
cd "$(dirname "$0")/../src/gpu" && nvcc -ptx -O3 --gpu-architecture=compute_75 -o kernels.ptx kernels.cu && sed -i '/^\/\//d' kernels.ptx && wc -c kernels.ptx
