extern "C" __global__
void blelloch_scan_kernel(float* data, int n, int inclusive) {
    extern __shared__ float temp[];

    int tid = threadIdx.x;
    int offset = 1;

    // Simple bank conflict avoidance with stride
    int ai = tid;
    int bi = tid + blockDim.x;

    // Load input into shared memory
    if (ai < n) temp[ai] = data[ai];
    else temp[ai] = 0;

    if (bi < n) temp[bi] = data[bi];
    else temp[bi] = 0;

    // Upsweep phase
    for (int d = n >> 1; d > 0; d >>= 1) {
        __syncthreads();
        if (tid < d) {
            int ai = offset * (2 * tid + 1) - 1;
            int bi = offset * (2 * tid + 2) - 1;
            if (bi < n) temp[bi] += temp[ai];
        }
        offset *= 2;
    }

    // Clear last element for exclusive scan
    if (tid == 0) {
        if (!inclusive && n > 0) temp[n-1] = 0;
    }

    // Downsweep phase
    for (int d = 1; d < n; d *= 2) {
        offset >>= 1;
        __syncthreads();
        if (tid < d) {
            int ai = offset * (2 * tid + 1) - 1;
            int bi = offset * (2 * tid + 2) - 1;
            if (bi < n) {
                float t = temp[ai];
                temp[ai] = temp[bi];
                temp[bi] += t;
            }
        }
    }

    __syncthreads();

    // Write back to global memory
    if (ai < n) data[ai] = temp[ai];
    if (bi < n) data[bi] = temp[bi];
}
