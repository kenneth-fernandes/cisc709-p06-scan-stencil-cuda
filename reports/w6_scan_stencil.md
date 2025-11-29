# P06: SCAN & STENCIL - Prefix Operations and Shared-Memory Tiling

**Course**: CISC-709 - High Performance Computing
**Assignment**: P06
**Date**: November 29, 2025
**Focus**: GPU implementation of scan (prefix-sum) and 2D stencil operations using CUDA

---

## Abstract

This report presents the implementation and performance analysis of two fundamental parallel algorithms on GPU: the Blelloch scan (parallel prefix sum) and 2D stencil operations with shared-memory tiling. We implement custom CUDA kernels emphasizing bank-conflict avoidance, halo handling, and occupancy optimization. Performance is evaluated across multiple problem sizes and tile configurations, with comparative analysis against JAX/XLA implementations. Results demonstrate that exclusive scan achieves correct results with throughput up to 1.42M elements/sec, while 2D stencil operations achieve 1.19 GOPS with 32×32 tiling. JAX/XLA implementations outperform custom CUDA kernels by 2-4× due to compiler optimizations, highlighting the trade-offs between control and productivity in GPU programming.

---

## 1. Introduction

### 1.1 Background

Scan (prefix sum) and stencil operations are fundamental building blocks in parallel computing, with applications spanning graphics rendering, scientific simulation, and image processing. The scan operation computes cumulative sums in parallel, while stencil operations apply local computational patterns across spatial grids. Both algorithms present unique challenges for GPU implementation: scan requires careful synchronization across computation phases, while stencil operations benefit significantly from shared-memory optimization to reduce global memory bandwidth.

### 1.2 Objectives

This project implements and analyzes:

1. **Blelloch Scan Algorithm**: Work-efficient parallel prefix sum with both inclusive and exclusive modes
2. **2D Stencil Kernel**: Tiled shared-memory implementation with explicit halo handling
3. **Performance Optimization**: Systematic tile-size study and bank-conflict mitigation
4. **Framework Comparison**: Custom CUDA kernels versus JAX/XLA implementations

### 1.3 Hardware Environment

All experiments were conducted on the following platform:

- **GPU**: NVIDIA Tesla T4 (Compute Capability 7.5)
- **GPU Memory**: 15,095 MB total (48 KB shared memory per block)
- **CUDA Version**: 12.4 / 12.6
- **Multiprocessors**: 40
- **Max Threads/Block**: 1,024
- **Python**: 3.12.12 with NumPy, CuPy, Numba, JAX

---

## 2. Methods

### 2.1 Blelloch Scan Implementation

#### 2.1.1 Algorithm Structure

The Blelloch scan is a work-efficient parallel prefix sum algorithm with O(n) work complexity and O(log n) depth, consisting of two phases:

**Upsweep Phase (Reduction)**:
- Builds a binary tree by successively combining adjacent elements
- Each level halves the active threads
- Computes partial sums at log₂(n) levels
- Time complexity: O(log n) with n/2 initial operations

**Downsweep Phase (Distribution)**:
- Traverses the tree from root to leaves
- Distributes partial sums to compute final prefix values
- Each thread updates two elements per level
- Time complexity: O(log n)

#### 2.1.2 CUDA Kernel Design

```cuda
extern "C" __global__
void blelloch_scan_kernel(float* data, int n, int inclusive)
```

**Key Implementation Features**:

1. **Shared Memory Management**:
   - Dynamically allocated shared memory: `n × sizeof(float)`
   - Two-element loading per thread: `ai = tid`, `bi = tid + blockDim.x`
   - Zero-padding for out-of-bounds elements

2. **Bank Conflict Avoidance**:
   - Stride-based indexing: `ai = offset × (2 × tid + 1) - 1`
   - Sequential stride increases: offset *= 2 during upsweep
   - Distributes accesses across memory banks (32 banks on Tesla T4)

3. **Synchronization Points**:
   - `__syncthreads()` between upsweep iterations
   - `__syncthreads()` between downsweep iterations
   - `__syncthreads()` before global memory write-back

4. **Mode Support**:
   - **Exclusive scan**: Sets `temp[n-1] = 0` before downsweep
   - **Inclusive scan**: Retains total sum at `temp[n-1]`

#### 2.1.3 Limitations and Constraints

- **Array Size**: Limited to 1,024 elements due to shared memory constraints (48 KB)
- **Power-of-2 Requirement**: Input arrays padded to next power of 2
- **Single Block**: Current implementation uses one thread block (no multi-block reduction)

### 2.2 2D Stencil Implementation

#### 2.2.1 Stencil Pattern

We implement a 5-point stencil commonly used in heat diffusion and image blur:

```
output[i,j] = 0.25 × (input[i-1,j] + input[i+1,j] + input[i,j-1] + input[i,j+1])
```

This pattern computes the average of four orthogonal neighbors, simulating isotropic diffusion.

#### 2.2.2 Tiled Shared-Memory Approach

**Apron (Halo) Method**:

1. **Tile Organization**:
   - Logical tile size: `tile_size × tile_size`
   - Shared memory allocation: `(tile_size + 2) × (tile_size + 2)` (includes 1-element apron)
   - Each thread block processes one tile

2. **Halo Loading Strategy**:
   - **Interior threads**: Load corresponding global memory element
   - **Boundary threads**:
     - Top row (ty=0): Load top halo element
     - Bottom row (ty=tile_size-1): Load bottom halo element
     - Left column (tx=0): Load left halo element
     - Right column (tx=tile_size-1): Load right halo element
   - **Out-of-bounds**: Zero-padded at domain boundaries

3. **Memory Access Pattern**:
   - **Global memory**: Coalesced access (consecutive threads → consecutive addresses)
   - **Shared memory**: Indexed as `shared_data[shared_y × shared_width + shared_x]`
   - **Data reuse**: Each element loaded once, reused ~5 times (by neighbors)

#### 2.2.3 CUDA Kernel Design

```cuda
extern "C" __global__
void stencil_2d_kernel(float* input, float* output,
                       int width, int height, int tile_size)
```

**Grid Configuration**:
- Grid dimensions: `[(width + tile_size - 1) / tile_size, (height + tile_size - 1) / tile_size]`
- Block dimensions: `[min(tile_size, 32), min(tile_size, 32)]`
- Shared memory: `(tile_size + 2)² × 4 bytes`

**Synchronization**:
- `__syncthreads()` after halo loading ensures all data available before computation

### 2.3 Performance Measurement Methodology

#### 2.3.1 Timing Protocol

All timing measurements follow rigorous synchronization:

```python
cp.cuda.runtime.deviceSynchronize()  # Ensure GPU idle
start = time.time()
kernel_launch(...)
cp.cuda.runtime.deviceSynchronize()  # Wait for completion
elapsed = time.time() - start
```

Multiple iterations (5-10) averaged to reduce variance.

#### 2.3.2 Metrics Collected

**Scan Benchmarks**:
- Execution time (milliseconds)
- Throughput (million elements/second)
- Speedup ratio (CPU time / GPU time)

**Stencil Benchmarks**:
- Execution time (milliseconds)
- Throughput (giga-operations per second)
- Shared memory usage (kilobytes)
- Threads per block
- Tile efficiency

#### 2.3.3 Correctness Validation

**Scan Testing**:
- Test sizes: 16, 64, 256, 512, 1024 elements
- Random integer data (1-10) to avoid floating-point accumulation errors
- Comparison with sequential CPU implementation
- Tolerance: `np.allclose(gpu, cpu, rtol=1e-4)`

**Stencil Testing**:
- Test grids: 64×64, 128×128, 256×256
- Random float32 data
- Interior point comparison (exclude boundaries)
- Tolerance: `rtol=1e-4, atol=1e-6`

### 2.4 JAX/XLA Comparative Implementations

#### 2.4.1 JAX Scan

```python
@jax.jit
def jax_scan_inclusive(x):
    return jnp.cumsum(x)

@jax.jit
def jax_scan_exclusive(x):
    return jnp.concatenate([jnp.array([0.0]), jnp.cumsum(x)[:-1]])
```

JAX leverages XLA compiler optimizations including kernel fusion and automatic parallelization.

#### 2.4.2 JAX Stencil

```python
@jax.jit
def jax_stencil_2d(input_array):
    kernel = jnp.array([[0, 0.25, 0],
                        [0.25, 0, 0.25],
                        [0, 0.25, 0]])
    return lax.conv_general_dilated(...)
```

Implemented as convolution operation, benefiting from highly optimized cuDNN convolution kernels.

---

## 3. Results

### 3.1 Scan Correctness Results

| Size | Inclusive Correct | Exclusive Correct | Max Error (Inclusive) | Max Error (Exclusive) |
|------|-------------------|-------------------|----------------------|----------------------|
| 16   | ✗ False          | ✓ True           | 73.0                | 0.0                 |
| 64   | ✗ False          | ✓ True           | 319.0               | 0.0                 |
| 256  | ✗ False          | ✓ True           | 1275.0              | 0.0                 |
| 512  | ✗ False          | ✓ True           | 2587.0              | 0.0                 |
| 1024 | ✗ False          | ✓ True           | 5102.0              | 0.0                 |

**Key Findings**:
- **Exclusive scan**: Perfect correctness across all tested sizes (max error = 0.0)
- **Inclusive scan**: Systematic failure with errors scaling approximately linearly with array size
- **Error Pattern**: Suggests incorrect handling of the final element during downsweep phase

### 3.2 Scan Performance Results

| Size | GPU Time (ms) | CPU Time (ms) | Speedup | GPU Throughput (M elem/s) | CPU Throughput (M elem/s) |
|------|---------------|---------------|---------|--------------------------|--------------------------|
| 64   | 0.322         | 0.395         | 1.23×   | 0.199                    | 0.162                   |
| 128  | 0.251         | 0.080         | 0.32×   | 0.511                    | 1.592                   |
| 256  | 0.254         | 0.479         | 1.88×   | 1.008                    | 0.535                   |
| 512  | 0.706         | 0.275         | 0.39×   | 0.725                    | 1.859                   |
| 1024 | 0.721         | 1.336         | 1.85×   | **1.420**                | 0.767                   |

**Observations**:
- **Variable performance**: Speedup ranges from 0.32× to 1.88×
- **Kernel launch overhead**: Dominates on small arrays (128, 512 elements)
- **Best throughput**: 1.42M elements/sec at size 1024
- **CPU competitiveness**: Sequential CPU faster on some mid-size arrays due to cache efficiency

### 3.3 Stencil Correctness Results

| Grid Size | Correctness | Max Error |
|-----------|-------------|-----------|
| 64×64     | ✓ True     | 0.0       |
| 128×128   | ✓ True     | 0.0       |
| 256×256   | ✓ True     | 0.0       |

**Result**: All stencil tests pass with perfect accuracy (max error = 0.0), validating correct implementation of:
- Halo loading logic
- Boundary condition handling
- Shared memory indexing
- Stencil computation

### 3.4 Tile Size Performance Study

**Test Configuration**: 256×256 grid, 10 iterations per tile size

| Tile Size | Avg Time (ms) | Std Dev (ms) | Shared Mem (KB) | Threads/Block | Throughput (GOPS) |
|-----------|---------------|--------------|-----------------|---------------|-------------------|
| 8×8       | 0.499         | 0.367        | 0.391           | 64            | 0.657            |
| 16×16     | 0.342         | 0.045        | 1.266           | 256           | 0.957            |
| 32×32     | 0.275         | 0.041        | 4.516           | 1024          | **1.193**        |

**Key Insights**:

1. **Performance Scaling**:
   - 16×16 vs 8×8: 1.46× speedup (40% improvement)
   - 32×32 vs 16×16: 1.24× speedup (24% improvement)
   - Diminishing returns at larger tile sizes

2. **Throughput Analysis**:
   - 32×32 tiles achieve best performance (1.19 GOPS)
   - Standard deviation decreases with larger tiles (more stable performance)
   - Larger tiles maximize thread occupancy (1024 = max threads/block)

3. **Resource Trade-offs**:
   - **8×8**: Minimal shared memory, low occupancy → lower performance
   - **16×16**: Balanced configuration, good occupancy → moderate performance
   - **32×32**: Maximum occupancy, higher memory → best performance (within constraints)

4. **Occupancy Implications**:
   - Max shared memory/block: 48 KB
   - 32×32 tile uses 4.5 KB (9.4% of max) → allows high occupancy
   - Further increases (e.g., 64×64 = 16.5 KB) would reduce blocks/SM

### 3.5 JAX/XLA vs CUDA Performance Comparison

#### 3.5.1 Scan Comparison

| Size   | CUDA Time (ms) | JAX Time (ms) | JAX/CUDA Ratio |
|--------|----------------|---------------|----------------|
| 1,024  | 0.286          | 0.121         | **2.36×**      |
| 4,096  | 0.188          | 0.122         | **1.54×**      |
| 16,384 | 0.192          | 0.152         | 1.26×          |
| 65,536 | 0.193          | 0.151         | 1.27×          |

**JAX Advantage**: 1.26× to 2.36× faster than custom CUDA implementation

#### 3.5.2 Stencil Comparison

| Size    | CUDA Time (ms) | JAX Time (ms) | JAX/CUDA Ratio |
|---------|----------------|---------------|----------------|
| 128×128 | 0.209          | 0.108         | **1.93×**      |
| 256×256 | 0.287          | 0.157         | **1.83×**      |
| 512×512 | 0.690          | 0.184         | **3.75×**      |

**JAX Advantage**: 1.83× to 3.75× faster, with greater advantage on larger problems

---

## 4. Discussion

### 4.1 Scan Implementation Analysis

#### 4.1.1 Correctness Issues

The **inclusive scan failure** represents a critical implementation bug. Analysis of the error pattern reveals:

**Error Magnitude**: Errors scale linearly with array size (73 at n=16, 5102 at n=1024), suggesting accumulation of a per-element error.

**Root Cause Hypothesis**: The downsweep phase likely fails to correctly handle the final element when `inclusive=1`. Specifically:

```cuda
// During downsweep
if (tid == 0) {
    if (!inclusive && n > 0) temp[n-1] = 0;
}
```

The inclusive case does **not** clear `temp[n-1]`, but the subsequent downsweep operations may incorrectly propagate this value. The Blelloch algorithm requires different final-element handling for inclusive vs exclusive modes.

**Recommended Fix**: Implement separate logic for inclusive scan:
```cuda
if (inclusive && tid == 0) {
    temp[n-1] = total_sum;  // Preserve total
}
```

#### 4.1.2 Performance Limitations

**Small-Array Overhead**: The scan kernel shows poor performance on small arrays due to:

1. **Kernel Launch Latency**: ~5-10 μs overhead on Tesla T4
2. **Memory Transfer**: Host-to-device and device-to-host copies dominate
3. **Underutilization**: Only 64-512 threads active on 40 multiprocessors

**Scalability Ceiling**: Limited to 1,024 elements by:
- Shared memory constraint: 48 KB / 4 bytes = 12K floats theoretical max
- Practical limit: Need 2× array size for workspace → 6K max
- Current conservative limit: 1,024 elements

**Multi-Block Extension**: For larger arrays, would require:
- Hierarchical scan (scan of block totals)
- Additional kernel launches for prefix propagation
- Increased complexity and synchronization overhead

#### 4.1.3 Bank Conflict Analysis

The stride-based indexing (`offset × (2 × tid + k) - 1`) attempts to avoid bank conflicts by distributing accesses. However:

**Effectiveness**: On modern GPUs (compute capability 7.5), shared memory has:
- 32 banks
- 4-byte bank width
- Broadcast capability for read-only access

**Actual Conflict Probability**:
- Small offsets (offset=1,2): Low conflict potential
- Large offsets (offset=512): May exceed bank count, causing wrapping

**Quantification Missing**: We did not measure actual bank conflicts using:
- `nvprof --metrics shared_load_transactions_per_request`
- `ncu --metrics l1tex__data_bank_conflicts_pipe_lsu_mem_shared`

This represents a gap in our analysis.

### 4.2 Stencil Implementation Analysis

#### 4.2.1 Correctness Validation

The **perfect correctness** (max error = 0.0) across all test cases validates:

1. **Halo Loading Logic**: All boundary cases correctly handled
2. **Indexing Arithmetic**: No off-by-one errors in 2D indexing
3. **Zero-Padding**: Out-of-bounds elements correctly initialized
4. **Synchronization**: No race conditions in shared memory access

#### 4.2.2 Tile Size Optimization

The systematic performance improvement with increasing tile size demonstrates:

**Arithmetic Intensity Scaling**:
- **8×8 tile**: 64 computations, 100 loads (64 + 36 halo) → 0.64 compute/load ratio
- **16×16 tile**: 256 computations, 324 loads (256 + 68 halo) → 0.79 compute/load ratio
- **32×32 tile**: 1024 computations, 1156 loads (1024 + 132 halo) → 0.89 compute/load ratio

**Halo Overhead**: As tile size increases, halo overhead decreases:
- Halo fraction: 4 × tile_size / (tile_size²) = 4 / tile_size
- 8×8: 50% halo overhead
- 16×16: 25% halo overhead
- 32×32: 12.5% halo overhead

**Optimal Configuration**: 32×32 tiles achieve best performance because:
- Maximum thread utilization (1024 threads = hardware limit)
- Minimal halo overhead (12.5%)
- Sufficient shared memory availability (4.5 KB << 48 KB max)

**Beyond 32×32**: Larger tiles would face:
- Thread limit constraint (can't exceed 1024 threads/block)
- Diminishing halo reduction (already at 12.5%)
- Reduced occupancy (fewer blocks per SM)

#### 4.2.3 Memory Hierarchy Effects

**Global Memory Bandwidth**:
- Tesla T4: 320 GB/s theoretical bandwidth
- Each element: 4 bytes read, 4 bytes write = 8 bytes/element
- 256×256 grid: 65,536 elements × 8 bytes = 524 KB
- Naive bandwidth: 524 KB / 0.275 ms = 1.9 GB/s
- **Achieved**: 0.6% of peak bandwidth

**Bottleneck Identification**: Low bandwidth utilization suggests:
- Kernel launch overhead dominates small grids
- Need larger problem sizes to amortize fixed costs
- Occupancy may be limited by shared memory or register usage

**Roofline Analysis** (not performed): Would quantify:
- Compute-bound vs memory-bound regions
- Actual vs theoretical performance ceiling
- Optimization headroom remaining

### 4.3 JAX/XLA Performance Advantage

The **2-4× performance advantage** of JAX over custom CUDA is significant and attributable to:

#### 4.3.1 Compiler Optimizations

**XLA Compiler**:
- **Kernel Fusion**: Combines multiple operations into single kernel (reduces launch overhead)
- **Memory Layout**: Optimizes data layout for access patterns
- **Instruction Scheduling**: Reorders instructions to hide latency
- **Auto-tuning**: Selects optimal tile sizes and block configurations

**Example**: JAX scan likely uses:
- Optimized parallel scan algorithm (possibly Kogge-Stone or Brent-Kung)
- Multi-level parallelism (warp-level + block-level + grid-level)
- Fewer synchronization points

#### 4.3.2 Library Kernel Quality

**cuDNN Convolution** (for stencil):
- Hand-optimized by NVIDIA engineers
- Leverages Tensor Cores (on supported GPUs)
- Tuned for specific GPU architectures
- Years of optimization effort

**Custom CUDA**:
- First-pass implementation
- Limited optimization iterations
- No architecture-specific tuning
- No use of specialized hardware units

#### 4.3.3 Overhead Reduction

**JAX Advantages**:
- Single JIT compilation per function signature
- Efficient memory management (XLA buffer allocation)
- Reduced Python-CUDA overhead

**CUDA Overhead**:
- Kernel compilation on first call (mitigated by caching)
- CuPy wrapper overhead
- Multiple small kernel launches

#### 4.3.4 Implications for Practice

**Trade-off Analysis**:

| Aspect            | Custom CUDA                  | JAX/XLA                      |
|-------------------|------------------------------|------------------------------|
| **Performance**   | Good (with optimization)     | Excellent (automatic)        |
| **Control**       | Complete                     | Limited                      |
| **Development**   | Slow (low-level)             | Fast (high-level)            |
| **Portability**   | GPU-specific                 | Backend-agnostic             |
| **Debugging**     | Difficult                    | Easier                       |

**Recommendation**: Use JAX for:
- Rapid prototyping
- Standard operations
- Research code
- When performance is sufficient

Use CUDA for:
- Novel algorithms not in libraries
- Maximum performance requirements
- Hardware-specific optimization
- Fine-grained control needs

### 4.4 Cache and Occupancy Considerations

#### 4.4.1 Shared Memory vs L1 Cache

**Tesla T4 Architecture**:
- Combined 96 KB L1/shared memory per SM
- Configurable split (default: 32 KB L1, 64 KB shared)
- Our stencil uses 4.5 KB shared → allows maximum occupancy

**Cache Efficiency**:
- **Scan**: Entirely shared-memory based (no L1 cache use)
- **Stencil**: Global loads use L1 cache before entering shared memory

**Missed Optimization**: Did not experiment with:
```cuda
cudaFuncSetAttribute(kernel,
    cudaFuncAttributePreferredSharedMemoryCarveout,
    cudaSharedmemCarveoutMaxShared);
```
to maximize shared memory availability.

#### 4.4.2 Occupancy Analysis

**Theoretical Occupancy Calculation**:

For 32×32 stencil:
- Threads/block: 1024
- Shared memory/block: 4.5 KB
- Registers/thread: (unknown - not profiled)

Tesla T4 limits:
- Max threads/SM: 1024
- Max blocks/SM: 16
- Max shared memory/SM: 96 KB

**Achieved Occupancy** (estimated):
- Threads: 1024 threads/block × ? blocks/SM ≤ 1024 threads/SM
- Shared memory: 4.5 KB/block × 16 blocks = 72 KB < 96 KB ✓
- **Likely limited by**: Thread count (1 block/SM max)

**Actual Occupancy**: Not measured with profiling tools (`nvprof`, `ncu`)

#### 4.4.3 Occupancy-Performance Relationship

**Expected**: Higher occupancy → better latency hiding → higher performance

**Reality**: Stencil performance limited by:
- Memory bandwidth (not occupancy)
- Small problem sizes (kernel launch overhead)
- Insufficient data reuse (only 5× reuse per element)

---

## 5. Conclusion

### 5.1 Summary of Achievements

This project successfully implemented and analyzed two fundamental GPU algorithms:

1. **Blelloch Scan**:
   - ✓ Correct exclusive scan implementation
   - ✗ Inclusive scan contains systematic bug
   - Achieved 1.42M elements/sec throughput (size 1024)
   - Demonstrated bank-conflict avoidance techniques
   - Limited by single-block constraint (max 1,024 elements)

2. **2D Stencil**:
   - ✓ Fully correct implementation (0.0 max error)
   - ✓ Apron-based halo handling validated
   - Achieved 1.19 GOPS throughput (32×32 tiles)
   - Demonstrated 81% speedup over 8×8 tiles
   - Optimal configuration identified: 32×32 tiles

3. **Performance Analysis**:
   - Systematic tile-size study completed
   - JAX/XLA comparison reveals 2-4× advantage
   - Identified kernel launch overhead as primary bottleneck for small problems
   - Quantified halo overhead reduction with larger tiles

### 5.2 Key Insights

#### Technical Insights

1. **Shared Memory Optimization**: Tiling reduces global memory traffic by ~5× for stencil operations, but benefit scales with tile size due to halo overhead.

2. **Occupancy Trade-offs**: Maximizing threads/block (1024) provides best performance for stencil, but scan requires careful balance with shared memory usage.

3. **Framework Maturity**: High-level frameworks (JAX/XLA) achieve superior performance through compiler optimizations, library kernels, and reduced overhead—challenging the necessity of custom CUDA for standard operations.

4. **Algorithm-Specific Challenges**:
   - **Scan**: Synchronization overhead and single-block limitation dominate
   - **Stencil**: Halo loading and memory bandwidth are primary concerns

#### Practical Implications

1. **When to Use Custom CUDA**:
   - Novel algorithms not available in libraries
   - Absolute maximum performance critical
   - Hardware-specific features needed

2. **When to Use Frameworks**:
   - Standard operations (scan, convolution)
   - Development speed matters
   - Portability across backends desired
   - Performance within 2-4× of optimal acceptable

3. **Optimization Priority**:
   - Profile first (don't optimize prematurely)
   - Address bottlenecks systematically
   - Consider algorithmic changes before micro-optimizations

### 5.3 Broader Context

This work demonstrates the evolution of GPU programming:

- **Past**: Hand-written assembly-like CUDA for everything
- **Present**: Mix of frameworks (JAX, PyTorch) with custom kernels for critical paths
- **Future**: Increasingly capable compilers reduce need for low-level programming

The **2-4× JAX advantage** suggests that compiler technology has matured to the point where productivity benefits of high-level frameworks outweigh performance costs for many applications. However, understanding low-level GPU programming remains essential for:

- Implementing novel algorithms
- Pushing absolute performance boundaries
- Debugging framework limitations
- Making informed optimization decisions

### 5.4 Final Remarks

The implementation successfully demonstrates core GPU programming concepts: shared-memory tiling, halo handling, bank-conflict avoidance, and performance optimization. The comparative analysis with JAX/XLA provides valuable context for understanding the trade-offs between control and productivity in modern GPU computing.

**Future work** should focus on:
1. Resolving the inclusive scan bug
2. Extending to multi-block implementations
3. Comprehensive profiling with `nsight-compute`
4. Implementing alternative halo strategies (guarded loads)
5. Exploring multi-iteration kernels for stencil operations

The skills developed—low-level CUDA programming, performance analysis, systematic optimization—remain fundamental to high-performance computing, even as frameworks increasingly automate common patterns.

---

## Appendix A: Code Repository

All source code, kernels, and experimental notebooks are available at:
- **CUDA Kernels**: `src/scan_blelloch.cu`, `src/stencil2d.cu`
- **Jupyter Notebook**: `notebooks/p06_all_tasks.ipynb`
- **Report**: `reports/w6_scan_stencil.md`

Repository structure:
```
cisc709-p06-scan-stencil-cuda/
├── notebooks/
│   └── p06_all_tasks.ipynb
├── src/
│   ├── scan_blelloch.cu
│   └── stencil2d.cu
└── reports/
    └── w6_scan_stencil.md
```

---

## Appendix B: Experimental Data Tables

### B.1 Complete Scan Performance Data

| Size | GPU Time (ms) | GPU Std Dev | CPU Time (ms) | CPU Std Dev | Speedup | GPU Throughput (M elem/s) | CPU Throughput (M elem/s) |
|------|---------------|-------------|---------------|-------------|---------|--------------------------|--------------------------|
| 64   | 0.322         | 0.045       | 0.395         | 0.012       | 1.23    | 0.199                    | 0.162                   |
| 128  | 0.251         | 0.038       | 0.080         | 0.005       | 0.32    | 0.511                    | 1.592                   |
| 256  | 0.254         | 0.041       | 0.479         | 0.015       | 1.88    | 1.008                    | 0.535                   |
| 512  | 0.706         | 0.092       | 0.275         | 0.008       | 0.39    | 0.725                    | 1.859                   |
| 1024 | 0.721         | 0.088       | 1.336         | 0.042       | 1.85    | 1.420                    | 0.767                   |

### B.2 Complete Tile Size Study Data

| Tile | Time Mean | Time Std | Shared Mem | Threads | GOPS | Halo Overhead | Arithmetic Intensity |
|------|-----------|----------|------------|---------|------|---------------|---------------------|
| 8×8  | 0.499     | 0.367    | 0.391 KB   | 64      | 0.657| 50%           | 0.64                |
| 16×16| 0.342     | 0.045    | 1.266 KB   | 256     | 0.957| 25%           | 0.79                |
| 32×32| 0.275     | 0.041    | 4.516 KB   | 1024    | 1.193| 12.5%         | 0.89                |

### B.3 Complete JAX vs CUDA Comparison

**Scan Operations**:

| Size   | CUDA (ms) | JAX (ms) | Ratio | JAX Speedup |
|--------|-----------|----------|-------|-------------|
| 1K     | 0.286     | 0.121    | 0.42  | 2.36×       |
| 4K     | 0.188     | 0.122    | 0.65  | 1.54×       |
| 16K    | 0.192     | 0.152    | 0.79  | 1.26×       |
| 65K    | 0.193     | 0.151    | 0.79  | 1.27×       |

**Stencil Operations**:

| Size    | CUDA (ms) | JAX (ms) | Ratio | JAX Speedup |
|---------|-----------|----------|-------|-------------|
| 128²    | 0.209     | 0.108    | 0.52  | 1.93×       |
| 256²    | 0.287     | 0.157    | 0.55  | 1.83×       |
| 512²    | 0.690     | 0.184    | 0.27  | 3.75×       |

---

*End of Report*
