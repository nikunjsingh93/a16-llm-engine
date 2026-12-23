#!/bin/bash
# Makes src/gpu/kernels.ptx and nano.ptx from their .cu files. Needs NVIDIA's nvcc, on any machine; only after a change to one of them.
cd "$(dirname "$0")/../src/gpu" && for f in kernels nano; do nvcc -ptx -O3 --gpu-architecture=compute_75 -o $f.ptx $f.cu && sed -i "/^\/\//d" $f.ptx && wc -c $f.ptx || exit 1; done
