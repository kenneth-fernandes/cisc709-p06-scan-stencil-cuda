# CISC-709 P06: SCAN & STENCIL - GPU Implementation

**Course**: CISC-709 - Contemporary Computing Systems Programming (CCSP)  
**Assignment**: P06 -  SCAN & STENCIL - Prefix Operations; Sliding Windows; Shared‑memory Tiling  
**Focus**: CUDA implementation of parallel scan and 2D stencil algorithms  

---

## Overview

This project implements and analyzes two fundamental GPU algorithms:

1. **Blelloch Scan** - Work-efficient parallel prefix sum with bank-conflict avoidance
2. **2D Stencil** - Tiled shared-memory kernel with apron-based halo handling

The implementation demonstrates key GPU programming concepts including shared-memory optimization, synchronization, and performance tuning. Comparative analysis against JAX/XLA implementations provides insights into the trade-offs between custom CUDA kernels and high-level frameworks.

### Key Results

- **Scan Performance**: 1.42M elements/sec throughput (exclusive scan)
- **Stencil Performance**: 1.19 GOPS with 32×32 tiling
- **JAX Advantage**: 2-4× faster than custom CUDA (compiler optimizations)
- **Tile Optimization**: 81% speedup from 8×8 to 32×32 tiles

---

## Project Structure

```
cisc709-p06-scan-stencil-cuda/
├── README.md                    # This file
├── notebooks/
│   └── p06_all_tasks.ipynb     # Main Jupyter notebook with all experiments
├── src/
│   ├── scan_blelloch.cu        # CUDA kernel for Blelloch scan
│   └── stencil2d.cu            # CUDA kernel for 2D stencil
└── reports/
    └── w6_scan_stencil.md      # Comprehensive technical report
```

---

## Requirements

### Hardware
- NVIDIA GPU with CUDA support (Compute Capability 5.0+)
- Tested on: Tesla T4 (Compute Capability 7.5)
- Minimum 2GB GPU memory

### Software
- **CUDA Toolkit**: 12.4 or higher
- **Python**: 3.12 or higher
- **Operating System**: Linux (Ubuntu 20.04+) or compatible environment

### Python Dependencies

```bash
numpy>=1.24.0
cupy-cuda12x>=12.0.0  # Match your CUDA version
numba>=0.60.0
jax[cuda12]>=0.4.0
matplotlib>=3.7.0
pandas>=2.0.0
jupyter>=1.0.0
```

---

## Installation

### 1. Clone the Repository

```bash
git clone <repository-url>
cd cisc709-p06-scan-stencil-cuda
```

### 2. Set Up Python Environment

Using conda (recommended):

```bash
conda create -n cuda-scan python=3.12
conda activate cuda-scan
```

Or using venv:

```bash
python -m venv venv
source venv/bin/activate  # On Windows: venv\Scripts\activate
```

### 3. Install Dependencies

```bash
# Install CUDA-compatible packages
pip install numpy pandas matplotlib jupyter

# Install CuPy (match your CUDA version)
pip install cupy-cuda12x  # For CUDA 12.x

# Install Numba and JAX
pip install numba
pip install jax[cuda12] -f https://storage.googleapis.com/jax-releases/jax_cuda_releases.html
```

### 4. Verify GPU Access

```python
import numba.cuda as cuda
print(f"CUDA Available: {cuda.is_available()}")
print(f"GPU: {cuda.get_current_device().name}")
```

---

## Usage

### Running the Full Notebook

```bash
jupyter notebook notebooks/p06_all_tasks.ipynb
```

The notebook contains:
- **Cell 1**: System and GPU information
- **Cells 2-9**: Blelloch scan implementation and benchmarks
- **Cells 10-15**: 2D stencil implementation and tile-size study
- **Cells 16-17**: JAX/XLA comparative implementations
- **Cells 18-19**: Performance visualization and analysis

Execute cells sequentially from top to bottom.

### Quick Test

Run a quick correctness test:

```python
import numpy as np
import cupy as cp

# Load and compile scan kernel
from cupy import RawModule

# Test exclusive scan
data = np.array([1, 2, 3, 4, 5, 6, 7, 8], dtype=np.float32)
result = blelloch_scan_gpu(data, inclusive=False)
expected = np.array([0, 1, 3, 6, 10, 15, 21, 28], dtype=np.float32)

print(f"Correctness: {np.allclose(result, expected)}")
```

### Running Individual Kernels

The CUDA kernels can be compiled and tested independently:

```python
# Compile Blelloch scan kernel
with open('src/scan_blelloch.cu', 'r') as f:
    scan_kernel = cp.RawModule(code=f.read())
    blelloch_scan = scan_kernel.get_function('blelloch_scan_kernel')

# Compile stencil kernel
with open('src/stencil2d.cu', 'r') as f:
    stencil_kernel = cp.RawModule(code=f.read())
    stencil_2d = stencil_kernel.get_function('stencil_2d_kernel')
```

---

## Implementation Details

### Blelloch Scan Algorithm

**Algorithm**: Two-phase work-efficient parallel prefix sum
- **Upsweep Phase**: Binary reduction tree (O(log n) depth)
- **Downsweep Phase**: Distribution of partial sums (O(log n) depth)
- **Work Complexity**: O(n) total work
- **Bank Conflict Avoidance**: Stride-based indexing

**Limitations**:
- Single-block implementation (max 1,024 elements)
- Requires power-of-2 array sizes (automatic padding)
- Known bug in inclusive scan mode

**Key Files**:
- `src/scan_blelloch.cu` - CUDA kernel implementation
- Notebook cells 2-9 - Python wrapper and benchmarks

### 2D Stencil Operation

**Pattern**: 5-point stencil (blur/heat diffusion)
```
output[i,j] = 0.25 × (top + bottom + left + right)
```

**Optimization Strategy**:
- **Tiled shared memory**: Reduces global memory access by ~5×
- **Apron method**: Explicit halo loading by boundary threads
- **Tile sizes tested**: 8×8, 16×16, 32×32
- **Optimal configuration**: 32×32 (1.19 GOPS)

**Key Files**:
- `src/stencil2d.cu` - CUDA kernel implementation
- Notebook cells 10-15 - Python wrapper and tile-size study

### JAX/XLA Comparison

Alternative implementations using JAX for performance comparison:
- **Scan**: `jax.numpy.cumsum()` with JIT compilation
- **Stencil**: Convolution-based using `lax.conv_general_dilated()`

**Results**: JAX is 2-4× faster due to:
- XLA compiler optimizations (kernel fusion, auto-tuning)
- Highly optimized library kernels (cuDNN for convolution)
- Reduced kernel launch overhead

---

## Performance Results

### Scan Performance (Exclusive Mode)

| Array Size | GPU Time (ms) | CPU Time (ms) | Speedup | Throughput (M elem/s) |
|-----------|---------------|---------------|---------|----------------------|
| 64        | 0.322         | 0.395         | 1.23×   | 0.199               |
| 128       | 0.251         | 0.080         | 0.32×   | 0.511               |
| 256       | 0.254         | 0.479         | 1.88×   | 1.008               |
| 512       | 0.706         | 0.275         | 0.39×   | 0.725               |
| 1024      | 0.721         | 1.336         | 1.85×   | **1.420**           |

**Observation**: Variable performance due to kernel launch overhead on small arrays.

### Stencil Performance (256×256 Grid)

| Tile Size | Time (ms) | Shared Mem (KB) | Threads/Block | Throughput (GOPS) |
|-----------|-----------|-----------------|---------------|-------------------|
| 8×8       | 0.499     | 0.391           | 64            | 0.657            |
| 16×16     | 0.342     | 1.266           | 256           | 0.957            |
| 32×32     | 0.275     | 4.516           | 1024          | **1.193**        |

**Insight**: Larger tiles reduce halo overhead (50% → 25% → 12.5%) and maximize occupancy.

### CUDA vs JAX/XLA

| Operation   | Problem Size | CUDA (ms) | JAX (ms) | JAX Speedup |
|-------------|--------------|-----------|----------|-------------|
| Scan        | 1,024        | 0.286     | 0.121    | 2.36×       |
| Scan        | 65,536       | 0.193     | 0.151    | 1.27×       |
| Stencil     | 128×128      | 0.209     | 0.108    | 1.93×       |
| Stencil     | 512×512      | 0.690     | 0.184    | 3.75×       |

**Conclusion**: JAX/XLA provides substantial performance advantage through compiler optimizations.

---

## Known Issues

### 1. Inclusive Scan Bug

**Status**: Known issue
**Severity**: High
**Description**: Inclusive scan produces incorrect results with errors scaling linearly with array size.

```python
# Example of failure
data = np.array([1, 2, 3, 4], dtype=np.float32)
result_inc = blelloch_scan_gpu(data, inclusive=True)
expected = np.array([1, 3, 6, 10], dtype=np.float32)
# Result: INCORRECT (error ~73 for n=16)

result_exc = blelloch_scan_gpu(data, inclusive=False)
expected = np.array([0, 1, 3, 6], dtype=np.float32)
# Result: CORRECT (error = 0.0)
```

**Root Cause**: Downsweep phase incorrectly handles final element in inclusive mode.

**Workaround**: Use exclusive scan only, or convert: `inclusive = exclusive[1:] + total_sum`

### 2. Array Size Limitation

**Limitation**: Maximum 1,024 elements for scan operation
**Reason**: Single-block implementation + shared memory constraints (48 KB)
**Future Work**: Implement multi-block hierarchical scan

---

## Troubleshooting

### CUDA Not Available

```python
# Error: CUDA not available
import numba.cuda as cuda
print(cuda.is_available())  # Returns False
```

**Solutions**:
1. Check NVIDIA driver: `nvidia-smi`
2. Verify CUDA installation: `nvcc --version`
3. Reinstall CuPy with correct CUDA version
4. Check GPU compatibility (Compute Capability ≥ 5.0)

### Out of Memory Errors

```python
# Error: Out of memory
cupy.cuda.runtime.CUDARuntimeError: cudaErrorMemoryAllocation
```

**Solutions**:
1. Reduce problem size
2. Clear GPU memory: `cp.get_default_memory_pool().free_all_blocks()`
3. Check available memory: `cp.cuda.Device().mem_info`

### Kernel Compilation Errors

```python
# Error: Compilation failed
cupy._core.core.CUDACompilationError
```

**Solutions**:
1. Check CUDA syntax in `.cu` files
2. Verify kernel function signature matches Python call
3. Enable verbose compilation: `os.environ['CUPY_DUMP_CUDA_SOURCE_ON_ERROR'] = '1'`

---

## Reproducing Results

To reproduce all experimental results:

```bash
# 1. Start Jupyter
jupyter notebook notebooks/p06_all_tasks.ipynb

# 2. Execute all cells in order (Cell → Run All)

# 3. Results will be displayed inline and saved to variables:
#    - scan_perf_results (DataFrame)
#    - tile_results (DataFrame)
#    - jax_comparison (DataFrame)

# 4. Visualizations generated automatically in cell 19
```

Expected execution time: ~2-5 minutes on Tesla T4

---

## Documentation

### Technical Report

Comprehensive analysis available in: `reports/w6_scan_stencil.md`

**Contents**:
- Detailed algorithm descriptions
- Implementation methodology
- Performance analysis and discussion
- JAX/XLA comparison
- Future work recommendations

### Code Documentation

All functions include docstrings:

```python
def blelloch_scan_gpu(data, inclusive=True):
    """
    GPU Blelloch scan implementation

    Args:
        data: Input array (NumPy)
        inclusive: True for inclusive scan, False for exclusive

    Returns:
        Scanned array (NumPy)
    """
```

---

## Performance Tuning Tips

### For Scan Operations

1. **Use power-of-2 sizes**: Avoids padding overhead
2. **Batch small arrays**: Amortize kernel launch overhead
3. **Consider JAX for production**: 2× faster with same API
4. **Profile bank conflicts**: Use `ncu --metrics l1tex__data_bank_conflicts`

### For Stencil Operations

1. **Use 32×32 tiles**: Optimal for Tesla T4 architecture
2. **Increase problem size**: Better GPU utilization on large grids
3. **Consider multi-iteration kernels**: Time-blocking for temporal locality
4. **Test guarded loads**: Alternative to apron method (fewer memory loads)

### General GPU Optimization

1. **Profile first**: `nsight-compute` for detailed metrics
2. **Check occupancy**: `ncu --metrics sm__warps_active.avg.pct_of_peak`
3. **Measure bandwidth**: `ncu --metrics dram__throughput`
4. **Optimize memory access**: Coalesced reads, avoid bank conflicts

---

## License

This project is developed for academic purposes as part of CISC-709 coursework.

**Academic Use**: Free to use for learning and educational purposes
**Citation**: Please cite if used in academic work
**Commercial Use**: Not licensed for commercial use

---
