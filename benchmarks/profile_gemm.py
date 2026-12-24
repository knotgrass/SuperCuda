"""nsys demo: naive gemm vs cuBLAS, with NVTX ranges and one hidden sync.
conda activate cxx
./script/nsys.sh gemm python ./benchmarks/profile_gemm.py
nsys-ui reports/gemm.nsys-rep
nsys stats --force-export=true --timeunit msec -r cuda_gpu_kern_sum:nvtx-name:base,cuda_api_sum reports/gemm.nsys-rep 2>&1 | tee reports/nsys_all.log
nsys stats --force-export=true --timeunit msec --filter-nvtx measure -r cuda_gpu_kern_sum:base,cuda_api_sum reports/gemm.nsys-rep &>reports/nsys_measure.log
nsys stats --force-export=true --timeunit msec -r nvtx_sum,nvtx_gpu_proj_sum reports/gemm.nsys-rep &>reports/nsys_nvtx_range.log
"""


import os, sys
sys.path.append(os.path.abspath(os.path.join(__file__, '..', '..', 'torch_ext')))

import torch
import gemm


torch.backends.cuda.matmul.allow_tf32 = False
n = 1024
A = torch.randn(n, n, device="cuda")
B = torch.randn(n, n, device="cuda")
C = torch.randn(n, n, device="cuda")

with torch.cuda.nvtx.range("warmup"):
    gemm.naive(A, B, C, 0.5, -0.1).sum().item()
    torch.addmm(C, A, B, beta=-0.1, alpha=0.5)
    torch.cuda.synchronize()

with torch.cuda.nvtx.range("measure"):
    for _ in range(5):
        with torch.cuda.nvtx.range("naive"):
            gemm.naive(A, B, C, 0.5, -0.1)
        with torch.cuda.nvtx.range("cublas"):
            torch.addmm(C, A, B, beta=-0.1, alpha=0.5)
    torch.cuda.synchronize()

with torch.cuda.nvtx.range("item_in_loop"):
    total = 0.0
    for _ in range(5):
        total += gemm.naive(A, B, C, 0.5, -0.1).sum().item() # .item() waits for the GPU
    torch.cuda.synchronize()

print("done", total)
