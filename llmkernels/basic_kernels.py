import triton
import triton.language as tl
import torch

DEVICE = triton.runtime.driver.active.get_active_torch_device()
properties = triton.runtime.driver.active.utils.get_device_properties(DEVICE.index)

NUM_SM = properties["multiprocessor_count"]
NUM_REGS = properties["max_num_regs"]
TOTAL_SRAM_PER_SM = properties["max_shared_mem"]
WARP_SIZE = properties["warpSize"]

### Add kernel ###
@triton.jit
def _add_kernel(a_ptr,
               b_ptr,
               out_ptr,
               n_elements,
               BLOCK_SIZE: tl.constexpr
               ):
    pid = tl.program_id(axis=0)
    start = pid * BLOCK_SIZE
    offset = start + tl.arange(0, BLOCK_SIZE)

    mask = offset < n_elements

    a = tl.load(a_ptr + offset, mask=mask)
    b = tl.load(b_ptr + offset, mask=mask)

    output = a + b

    tl.store(out_ptr, output, mask=mask)

### Add wrapper func ###
def add(x, y):
    output = torch.empty_like(x)

    assert x.device == DEVICE and y.device == DEVICE

    n_elements = output.numel()

    grid = lambda meta: (triton.cdiv(n_elements, meta['BLOCK_SIZE']))

    _add_kernel[grid](
        x,
        y,
        output,
        n_elements,
        BLOCK_SIZE=1024
    )

    return output


### Softmax kernel ###
# Input shape (M, N)
@triton.jit
def _softmax_kernel(
    in_ptr,
    out_ptr,
    row_stride,
    n_rows,
    n_cols,
    BLOCK_SIZE: tl.constexpr,
    num_stages: tl.constexpr
):
    pid = tl.program_id(axis=0)
    step_size = tl.num_programs(0)

    for row_idx in tl.range(pid, n_rows, step_size, num_stages=num_stages):
        load_start = in_ptr + row_idx * row_stride
        offsets = tl.arange(0, BLOCK_SIZE)
        mask = offsets < n_cols
        row = tl.load(load_start + offsets, mask=mask, other=float("-inf"))  # set invalid entries as -inf

        cent_row = row - tl.max(row, axis=0)
        row_exp = tl.exp(cent_row)  # (BLOCK_SIZE, 1)
        row_exp_sum = tl.sum(row_exp)  # scalar
        row_out = row_exp / row_exp_sum  # (BLOCK_SIZE, 1)

        store_start = out_ptr + row_idx * row_stride
        tl.store(store_start + offsets, row_out, mask=mask)


### Softmax wrapper func ###
def softmax(x):
    assert x.ndim == 2
    n_rows, n_cols = x.shape

    BLOCK_SIZE = triton.next_power_of_2(n_cols)  # so each block contains 1 row

    num_warps = 4
    if BLOCK_SIZE >= 2048:
        num_warps = 8
    if BLOCK_SIZE >= 4096:
        num_warps = 16

    num_stages = 4 if TOTAL_SRAM_PER_SM >= 200_000 else 2

    output = torch.empty_like(x)
    assert x.stride(0) == output.stride(0)

    kernel = _softmax_kernel.warmup(
        x,
        output,
        x.stride(0),
        n_rows, n_cols,
        BLOCK_SIZE=BLOCK_SIZE,
        num_stages=num_stages
    )

    # Calculate occupancies to determine grid size
    kernel._init_handles()
    n_regs = kernel.n_regs
    sram_needed_per_program = kernel.metadata.shared

    reg_occupancy = NUM_REGS // (n_regs * num_warps * WARP_SIZE)  # total regs // reg per program -> max #program in each SM by reg
    mem_occupancy = TOTAL_SRAM_PER_SM // sram_needed_per_program  # max #program in each SM by sram
    max_prog_per_sm = min(reg_occupancy, mem_occupancy)
    num_prog = min(NUM_SM * max_prog_per_sm, n_rows)
    # if n_rows <= max capacity, each row in the matrix will be parallelized within 1 cycle
    # else the for loop within kernel will kick in (step_size == num_programs), at least one program instance will take more than 1 row

    grid = (num_prog, 1, 1)

    kernel[grid](
        x,
        output,
        x.stride(0),
        n_rows,
        n_cols
    )
    # Reusing kernel instance and Not passing in BLOCK_SIZE/num_stage: these are constexpr that will spawn a new instance upon new val

    return output


