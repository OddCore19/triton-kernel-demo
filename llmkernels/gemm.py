"""
Group-ordered GEMM kernel
"""
import triton
import triton.language as tl
import torch

DEVICE = torch.device(f'cuda:{torch.cuda.current_device()}')


### matmul of a(M, K) @ b(K, N) = c(M, N)
def matmul(a, b):
    assert a.ndim == b.ndim == 2
    assert a.shape[1] == b.shape[0]
    assert a.device == b.device

    (M, K), (_, N) = a.shape, b.shape

    c = torch.empty((M, N), device=a.device, dtype=torch.float16)

    grid = lambda meta: (
        triton.cdiv(M, meta["BLOCK_SIZE_M"]) * triton.cdiv(N, meta["BLOCK_SIZE_N"])
    )

    _matmul_kernel[grid](
        a, b, c,
        M, N, K,
        a.stride(0), a.stride(1),
        b.stride(0), b.stride(1),
        c.stride(0), c.stride(1),
        
    )


### GROUP_SIZE: number of rows within a group (each group is a contiguous set of rows)
def _matmul_kernel(
        a_ptr,
        b_ptr,
        c_ptr,
        M, N, K,
        stride_a_M, stride_a_K, 
        stride_b_K, stride_b_N, 
        stride_c_M, stride_c_N, 
        BLOCK_SIZE_M: tl.constexpr,
        BLOCK_SIZE_N: tl.constexpr,
        BLOCK_SIZE_K: tl.constexpr,
        GROUP_SIZE: tl.constexpr):
    pid = tl.program_id(axis=0)
    num_block_dimM, num_block_dimN, num_block_dimK = tl.cdiv(M, BLOCK_SIZE_M), tl.cdiv(N, BLOCK_SIZE_N), tl.cdiv(K, BLOCK_SIZE_K)
    num_block_per_group = num_block_dimN * GROUP_SIZE
    group_id = pid // num_block_per_group  # which group current block belongs to

    start_block_idx = group_id * GROUP_SIZE  # index of the 1st block row in this group
    current_group_size = min(num_block_dimM - start_block_idx, GROUP_SIZE)  # handles the short last block edge case where num_block_dimM is not divisible by GROUP_SIZE

    pid_M = start_block_idx + (pid % num_block_per_group) % current_group_size  # 1st row of group + #row within (relative idx in group mod group size) -> abs row position
    pid_N = (pid % num_block_per_group) // current_group_size  # relative idx in group {floor_div} group size -> col position

    offsets_M = pid_M * BLOCK_SIZE_M + tl.arange(0, BLOCK_SIZE_M)
    offsets_N = pid_N * BLOCK_SIZE_N + tl.arange(0, BLOCK_SIZE_N)
    offsets_K = tl.arange(0, BLOCK_SIZE_K)

    a_offsets = offsets_M[:, None] * stride_a_M + offsets_K[None, :] * stride_a_K  # broadcast: (ptrs of 1st entries for each row, newaxis) + (newaxis, offsets within a row)
    b_offsets = offsets_K[:, None] * stride_b_K + offsets_N[None, :] * stride_b_N
    c_offsets = offsets_M[:, None] * stride_c_M + offsets_N[None, :] * stride_c_N

    accumulator = tl.zeros((BLOCK_SIZE_M, BLOCK_SIZE_N), dtype=tl.float32)

    for k in range(0, num_block_dimK):
        mask = offsets_K < K - k * BLOCK_SIZE_K
        a = tl.load(a_ptr + a_offsets, mask=mask[None, :], other=0.0)
        b = tl.load(b_ptr + b_offsets, mask=mask[:, None], other=0.0)
        accumulator = tl.dot(a, b, acc=accumulator)

        # shift offsets along dim K
        a_offsets += BLOCK_SIZE_K * stride_a_K
        b_offsets += BLOCK_SIZE_K * stride_b_K

    accumulator = accumulator.to(tl.float16)

    write_mask = (offsets_M[:, None] < M) & (offsets_N[None, :] < N)
    tl.store(c_ptr + c_offsets, accumulator, mask=write_mask)
