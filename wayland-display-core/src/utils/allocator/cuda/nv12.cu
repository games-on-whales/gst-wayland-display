// One thread per chroma sample. Read the compositor's AR24 CUDA array in
// place and write BT.709 limited-range NV12 directly to the shared pool.
__device__ unsigned char luma(uchar4 p) {
    return 16 + ((11966 * p.z + 40254 * p.y + 4064 * p.x + 32768) >> 16);
}
extern "C" __global__ void to_nv12(cudaTextureObject_t image, unsigned char *y,
        unsigned char *uv, int width, int height, int pitch, int uv_pitch) {
    int x = 2 * (blockIdx.x * blockDim.x + threadIdx.x);
    int row = 2 * (blockIdx.y * blockDim.y + threadIdx.y);
    if (x >= width || row >= height) return;
    uchar4 a = tex2D<uchar4>(image, x + .5f, row + .5f);
    uchar4 b = tex2D<uchar4>(image, x + 1.5f, row + .5f);
    uchar4 c = tex2D<uchar4>(image, x + .5f, row + 1.5f);
    uchar4 d = tex2D<uchar4>(image, x + 1.5f, row + 1.5f);
    y += row * pitch + x;
    y[0] = luma(a);
    y[1] = luma(b);
    y[pitch] = luma(c);
    y[pitch + 1] = luma(d);
    int r = a.z + b.z + c.z + d.z;
    int g = a.y + b.y + c.y + d.y;
    int blue = a.x + b.x + c.x + d.x;
    uv += (row / 2) * uv_pitch + x;
    uv[0] = 128 + ((-6596 * r - 22188 * g + 28784 * blue + 131072) >> 18);
    uv[1] = 128 + ((28784 * r - 26145 * g - 2639 * blue + 131072) >> 18);
}
