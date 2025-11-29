extern "C" __global__
void stencil_2d_kernel(float* input, float* output, int width, int height, int tile_size) {
    extern __shared__ float shared_data[];

    int tx = threadIdx.x;
    int ty = threadIdx.y;
    int bx = blockIdx.x;
    int by = blockIdx.y;

    // Shared memory dimensions with halo
    int shared_width = tile_size + 2;

    // Global coordinates for output
    int gx = bx * tile_size + tx;
    int gy = by * tile_size + ty;

    // Load data into shared memory with halo
    // Each thread loads one element plus potentially halo elements

    // Load main tile
    int shared_x = tx + 1;  // +1 for halo
    int shared_y = ty + 1;  // +1 for halo

    if (gx < width && gy < height) {
        shared_data[shared_y * shared_width + shared_x] = input[gy * width + gx];
    } else {
        shared_data[shared_y * shared_width + shared_x] = 0.0f;
    }

    // Load halo elements (boundary threads handle this)
    // Top halo
    if (ty == 0 && gy > 0) {
        if (gx < width) {
            shared_data[0 * shared_width + shared_x] = input[(gy-1) * width + gx];
        } else {
            shared_data[0 * shared_width + shared_x] = 0.0f;
        }
    } else if (ty == 0) {
        shared_data[0 * shared_width + shared_x] = 0.0f;
    }

    // Bottom halo
    if (ty == tile_size - 1 && gy + 1 < height) {
        if (gx < width) {
            shared_data[(tile_size + 1) * shared_width + shared_x] = input[(gy+1) * width + gx];
        } else {
            shared_data[(tile_size + 1) * shared_width + shared_x] = 0.0f;
        }
    } else if (ty == tile_size - 1) {
        shared_data[(tile_size + 1) * shared_width + shared_x] = 0.0f;
    }

    // Left halo
    if (tx == 0 && gx > 0) {
        if (gy < height) {
            shared_data[shared_y * shared_width + 0] = input[gy * width + (gx-1)];
        } else {
            shared_data[shared_y * shared_width + 0] = 0.0f;
        }
    } else if (tx == 0) {
        shared_data[shared_y * shared_width + 0] = 0.0f;
    }

    // Right halo
    if (tx == tile_size - 1 && gx + 1 < width) {
        if (gy < height) {
            shared_data[shared_y * shared_width + (tile_size + 1)] = input[gy * width + (gx+1)];
        } else {
            shared_data[shared_y * shared_width + (tile_size + 1)] = 0.0f;
        }
    } else if (tx == tile_size - 1) {
        shared_data[shared_y * shared_width + (tile_size + 1)] = 0.0f;
    }

    __syncthreads();

    // Compute stencil for valid output positions
    if (gx < width && gy < height) {
        // 5-point stencil
        float result = 0.25f * (
            shared_data[(shared_y-1) * shared_width + shared_x] +  // top
            shared_data[(shared_y+1) * shared_width + shared_x] +  // bottom
            shared_data[shared_y * shared_width + (shared_x-1)] +  // left
            shared_data[shared_y * shared_width + (shared_x+1)]    // right
        );

        output[gy * width + gx] = result;
    }
}
