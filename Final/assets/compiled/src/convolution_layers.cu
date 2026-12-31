#include <unordered_map> 
#include "convolution_layers.h"
#define ll long long

cublasHandle_t g_cublas = nullptr;


const char* cublasGetErrorString(cublasStatus_t status) {
    switch (status) {
        case CUBLAS_STATUS_SUCCESS:          return "SUCCESS";
        case CUBLAS_STATUS_NOT_INITIALIZED:  return "NOT_INITIALIZED";
        case CUBLAS_STATUS_ALLOC_FAILED:     return "ALLOC_FAILED";
        case CUBLAS_STATUS_INVALID_VALUE:    return "INVALID_VALUE";
        case CUBLAS_STATUS_ARCH_MISMATCH:    return "ARCH_MISMATCH";
        case CUBLAS_STATUS_MAPPING_ERROR:    return "MAPPING_ERROR";
        case CUBLAS_STATUS_EXECUTION_FAILED: return "EXECUTION_FAILED";
        case CUBLAS_STATUS_INTERNAL_ERROR:   return "INTERNAL_ERROR";
        case CUBLAS_STATUS_NOT_SUPPORTED:    return "NOT_SUPPORTED";
        case CUBLAS_STATUS_LICENSE_ERROR:    return "LICENSE_ERROR";
        default:                             return "UNKNOWN";
    }
}


static std::unordered_map<unsigned long long, float*> g_scratch;
float *scratch(const int slot, const size_t n) {
    const unsigned long long key =
        ((unsigned long long)slot << 32) | (unsigned long long)n;
    auto it = g_scratch.find(key);
    if (it != g_scratch.end()) return it->second;
    float *p = nullptr;
    CUDA_CHECK(cudaMalloc(&p, n * sizeof(float)));
    g_scratch[key] = p;
    return p;
}


float *alloc(const int SIZE) {
    float *RET = nullptr;
    CUDA_CHECK(cudaMalloc(&RET, SIZE * sizeof(float)));
    return RET;
}


int *alloc_int(const int size) {
    int *ret = nullptr;
    CUDA_CHECK(cudaMalloc(&ret, size * sizeof(int)));
    return ret;
}


__global__ void fill_one(float* p, int n) { 
    CUDA_KERNEL_LOOP(i, n) p[i] = 1.0f; 
}


void get_ones(float* p, int n) {
    fill_one<<<Ceil(n, nThreads), nThreads>>>(p, n);
}


static cublasHandle_t initial_cublas() {
    if (g_cublas == nullptr) {
        CUBLAS_CHECK(cublasCreate(&g_cublas));
    }
    return g_cublas;
}


__device__ __forceinline__ float blockReduceSum(float val, float *smem) {
    const int tid = threadIdx.x;
    smem[tid] = val;
    __syncthreads();
    for (int s = blockDim.x >> 1; s > 0; s >>= 1) {
        if (tid < s) smem[tid] += smem[tid + s];
        __syncthreads();
    }
    return smem[0];
}


void gemmRowMajor( // n * k @ k * m
    bool transA, bool transB, //
    int n, int k, int m, 
    const float *A, const float *B, float *C,
    const float alpha, const float beta) {
        if(beta == 0.0f) CUDA_CHECK(cudaMemset(C, 0.0f, n * m * sizeof(float)));
        int lda = transA ? n : k;
        int ldb = transB ? k : m;
        cublasOperation_t opA = transA ? CUBLAS_OP_T : CUBLAS_OP_N;
        cublasOperation_t opB = transB ? CUBLAS_OP_T : CUBLAS_OP_N;
        CUBLAS_CHECK(cublasSgemm(initial_cublas(), opB, opA, m, n, k, &alpha,
                                B, ldb, A, lda, &beta, C, m));
    }


FloatTensor matmul(FloatTensor &A, FloatTensor &B, 
    const bool transA, const bool transB, const float alpha) {
        if (A.shape().size() != 2 ||
            B.shape().size() != 2) throw std::length_error("Matrix multiplication: invalid shape.");
        std::vector<size_t> shapeA = A.shape();
        std::vector<size_t> shapeB = B.shape();
        const size_t n = shapeA[transA], m = shapeA[transA ^ 1]; // A(n * m)
        const size_t l = shapeB[transB ^ 1]; // B(m * l)
        std::vector<size_t> shapeC = {n, l};
        FloatTensor C(shapeC, Device::GPU);
        gemmRowMajor(transA, transB, n, m, l, A.data(), B.data(), C.data(), alpha, 0.0f);
        CUDA_CHECK(cudaGetLastError());
        return C;
    }


__global__ void ewiseMul_kernel(
    const int n,
    const float *A, const float *B, 
    float *C, const float alpha) {
        CUDA_KERNEL_LOOP(i, n) {
            C[i] = alpha * A[i] * B[i];
        }
    }


FloatTensor ewiseMul(
    FloatTensor &A, FloatTensor &B,
    const float alpha) {
        const std::vector<size_t> shapeA = A.shape(), shapeB = B.shape();
        if (shapeA != shapeB) throw std::length_error("EWise multiplication: shape mismatch.");
        FloatTensor C(shapeA, Device::GPU);
        ewiseMul_kernel<<<grid(A.size()), nThreads>>>(A.size(), A.data(), B.data(), C.data(), alpha);
        CUDA_CHECK(cudaGetLastError());
        return C;
    }


__global__ void mulScalar_kernel(
    const int n, const float scalar, 
    const float *A, float *B) {
        CUDA_KERNEL_LOOP(i, n) {
            B[i] = A[i] * scalar;
        }
    }


FloatTensor mulScalar(
    FloatTensor &A, const float scalar) {
        const std::vector<size_t> shapeA = A.shape();
        FloatTensor B(shapeA, Device::GPU);
        mulScalar_kernel<<<grid(A.size()), nThreads>>>(A.size(), scalar, A.data(), B.data());
        CUDA_CHECK(cudaGetLastError());
        return B;
    }


__global__ void ewiseDiv_kernel(
    const int n,
    const float *A, const float *B, 
    float *C, const float alpha) {
        CUDA_KERNEL_LOOP(i, n) {
            C[i] = fabsf(B[i]) < 1e-9f ? 0.0f : alpha * A[i] / B[i];
        }
    }


FloatTensor ewiseDiv(
    FloatTensor &A, FloatTensor &B,
    const float alpha) {
        const std::vector<size_t> shapeA = A.shape(), shapeB = B.shape();
        if (shapeA != shapeB) throw std::length_error("EWise multiplication: shape mismatch.");
        FloatTensor C(shapeA, Device::GPU);
        ewiseMul_kernel<<<grid(A.size()), nThreads>>>(A.size(), A.data(), B.data(), C.data(), alpha);
        CUDA_CHECK(cudaGetLastError());
        return C;
    }


__global__ void addScalar_kernel(
    const int n, const float scalar, 
    const float *A, float *B) {
        CUDA_KERNEL_LOOP(i, n) {
            B[i] = A[i] + scalar;
        }
    }


FloatTensor addScalar(
    FloatTensor &A, const float scalar) {
        const std::vector<size_t> shapeA = A.shape();
        FloatTensor B(shapeA, Device::GPU);
        addScalar_kernel<<<grid(A.size()), nThreads>>>(A.size(), scalar, A.data(), B.data());
        CUDA_CHECK(cudaGetLastError());
        return B;
    }


__global__ void add_kernel(
    size_t size, 
    float *A, float *B, float *C,
    const float alpha, const float beta) {
        CUDA_KERNEL_LOOP(i, size) {
            C[i] = alpha * A[i] + beta * B[i];
        }
    }


FloatTensor tensorAdd(
    FloatTensor &A, FloatTensor &B,
    const float beta, const float alpha) {
        const std::vector<size_t> shapeA = A.shape(), shapeB = B.shape();
        if (shapeA != shapeB) throw std::length_error("Tensor Add: shape mismatch.");
        FloatTensor C(shapeA, Device::GPU);
        add_kernel<<<grid(A.size()), nThreads>>>(A.size(), A.data(), B.data(), C.data(), alpha, beta);
        CUDA_CHECK(cudaGetLastError());
        return C;
    }


__global__ void sub_kernel(
    size_t size, 
    float *A, float *B, float *C,
    const float alpha, const float beta) {
        CUDA_KERNEL_LOOP(i, size) {
            C[i] = alpha * A[i] - beta * B[i];
        }
    }


FloatTensor tensorSub(
    FloatTensor &A, FloatTensor &B,
    const float beta, const float alpha) {
        const std::vector<size_t> shapeA = A.shape(), shapeB = B.shape();
        if (shapeA != shapeB) throw std::length_error("Tensor Subtraction: shape mismatch.");
        FloatTensor C(A.shape(), Device::GPU);
        sub_kernel<<<grid(A.size()), nThreads>>>(A.size(), A.data(), B.data(), C.data(), alpha, beta);
        CUDA_CHECK(cudaGetLastError());
        return C;
    }


__global__ void inplace_add_kernel(
    size_t size, 
    float *A, float *B,
    const float beta) {
        CUDA_KERNEL_LOOP(i, size) {
            A[i] += beta * B[i];
        }
    }


void inplaceAdd(
    FloatTensor &A, FloatTensor &B,
    const float beta) {
        const std::vector<size_t> shapeA = A.shape(), shapeB = B.shape();
        if (shapeA != shapeB) throw std::length_error("Tensor Subtraction: shape mismatch.");
        inplace_add_kernel<<<grid(A.size()), nThreads>>>(A.size(), A.data(), B.data(), beta);
        CUDA_CHECK(cudaGetLastError());
    }


__global__ void inplace_sub_kernel(
    size_t size, 
    float *A, float *B,
    const float beta) {
        CUDA_KERNEL_LOOP(i, size) {
            A[i] -= beta * B[i];
        }
    }


void inplaceSub(
    FloatTensor &A, FloatTensor &B,
    const float beta) {
        const std::vector<size_t> shapeA = A.shape(), shapeB = B.shape();
        if (shapeA != shapeB) throw std::length_error("Tensor Subtraction: shape mismatch.");
        inplace_sub_kernel<<<grid(A.size()), nThreads>>>(A.size(), A.data(), B.data(), beta);
        CUDA_CHECK(cudaGetLastError());
    }


__global__ void Log_kernel(
    const int n, 
    const float *A, float *B) {
        CUDA_KERNEL_LOOP(i, n) {
            B[i] = __logf(A[i]);
        }
    }


FloatTensor Log(
    FloatTensor &A) {
        const std::vector<size_t> shapeA = A.shape();
        FloatTensor B(shapeA, Device::GPU);
        Log_kernel<<<grid(A.size()), nThreads>>>(A.size(), A.data(), B.data());
        CUDA_CHECK(cudaGetLastError());
        return B;
    }


__global__ void Exp_kernel(
    const int n, 
    const float *A, float *B) {
        CUDA_KERNEL_LOOP(i, n) {
            B[i] = expf(A[i]);
        }
    }


FloatTensor Exp(
    FloatTensor &A) {
        const std::vector<size_t> shapeA = A.shape();
        FloatTensor B(shapeA, Device::GPU);
        Exp_kernel<<<grid(A.size()), nThreads>>>(A.size(), A.data(), B.data());
        CUDA_CHECK(cudaGetLastError());
        return B;
    }

// ================================================================================================
// Convolution layer: im2col to accelerate the calculation
// ================================================================================================

__global__ void im2col_kernel(      // transform all images in the batch to column at once with no loop
    const int N, const int C_in, const int h, const int w,
    const int out_h, const int out_w, 
    const int kernel_h, const int kernel_w,
    const int stride_h, const int stride_w, 
    const int pad_h, const int pad_w,
    const float *X, float *col) {
        const int AREA = h * w; 
        const int out_AREA = out_h * out_w;
        const int K = C_in * kernel_h * kernel_w;
        const int size = N * K * out_AREA;
        const int NA = N * out_AREA;
        CUDA_KERNEL_LOOP (idx, size) {
            const int row = idx / NA;
            const int rem = idx % NA;
            const int n = rem / out_AREA;
            const int p = rem % out_AREA;

            const int r = row / kernel_w;
            const int kw = row % kernel_w;
            const int c = r / kernel_h;
            const int kh = r % kernel_h;

            const int oh = p / out_w;
            const int ow = p % out_w;
            const int ih = oh * stride_h + kh - pad_h;
            const int iw = ow * stride_w + kw - pad_w;

            col[idx] = (ih >= 0 && ih < h && iw >= 0 && iw < w) ?
                X[(size_t)(n * C_in + c) * AREA + ih * w + iw] : 0.0f;
        }
    }


__global__ void col2im_kernel(
    const int N, const int C_in, 
    const int h, const int w,
    const int out_h, const int out_w, 
    const int kernel_h, const int kernel_w,
    const int stride_h, const int stride_w, 
    const int pad_h, const int pad_w,
    const float *dcol, float *dX) {
        const int AREA = h * w;
        const int out_AREA = out_h * out_w;
        const int K = C_in * kernel_h * kernel_w;
        const int size = N * K * out_AREA;
        const int NA = N * out_AREA;
        CUDA_KERNEL_LOOP (idx, size) {
            const int row = idx / NA;
            const int rem = idx % NA;
            const int n = rem / out_AREA;
            const int p = rem % out_AREA;

            const int r = row / kernel_w;
            const int kw = row % kernel_w;
            const int c = r / kernel_h;
            const int kh = r % kernel_h;

            const int oh = p / out_w;
            const int ow = p % out_w;
            const int ih = oh * stride_h + kh - pad_h;
            const int iw = ow * stride_w + kw - pad_w;

            if (ih >= 0 && ih < h && iw >= 0 && iw < w)
                atomicAdd(&dX[(size_t)(n * C_in + c) * AREA + ih * w + iw], dcol[idx]);
        }
    }


__global__ void transpose_kernel(       // the calculation result would be Yt, so remember to transpose it and to add the bias.
    const int N, const int C, 
    const int out_AREA, const float *Yt, 
    const float *b, float *Y) {
        const int n = N * C * out_AREA;
        CUDA_KERNEL_LOOP(i, n) {
            const int r = i / (C * out_AREA);
            const int c = (i / out_AREA) % C;
            const int p = i % out_AREA;
            Y[i] = Yt[(size_t)(c * N + r) * out_AREA + p] + b[c];
        }
    }


__global__ void transpose_kernel_no_bias(       // no need to add the bias if BatchNorm is applied after the convolution layer.
    const int N, const int C, 
    const int out_AREA, const float *Yt, 
    float *Y) {
        const int n = N * C * out_AREA;
        CUDA_KERNEL_LOOP(i, n) {
            const int r = i / (C * out_AREA);
            const int c = (i / out_AREA) % C;
            const int p = i % out_AREA;
            Y[i] = Yt[(size_t)(c * N + r) * out_AREA + p];
        }
    }


__global__ void Cmajor_kernel(      // transpose the data into channel-major order.
    const int N, const int C, 
    const int out_AREA, 
    const float *dY, float *dYt) {
        const int size = N * C * out_AREA;
        CUDA_KERNEL_LOOP(idx, size) {
            const int n = idx / (C * out_AREA);
            const int c = (idx / out_AREA) % C;
            const int p = idx % out_AREA;
            dYt[(size_t)(c * N + n) * out_AREA + p] = dY[idx];
        }
    }


FloatTensor conv_forward(
    const FloatTensor &X, // X(N * C_in * h * w)
    const FloatTensor &W, // W(C_out * C_in * kernel_h * kernel_w)
    const FloatTensor &b, // b(C_out)
    const int stride_h, const int stride_w,
    const std::string mode) {
        const std::vector<size_t> X_shape = X.shape();
        const int N = X_shape[0];
        const int C_in = X_shape[1];
        const int h = X_shape[2];
        const int w = X_shape[3];
        const std::vector<size_t> W_shape = W.shape();
        const int C_out = W_shape[0];
        const int kernel_h = W_shape[2];
        const int kernel_w = W_shape[3];
        const int pad_h = (mode == "zero") * kernel_h / 2;
        const int pad_w = (mode == "zero") * kernel_w / 2;
        const int out_h = (h + 2 * pad_h - kernel_h) / stride_h + 1;
        const int out_w = (w + 2 * pad_w - kernel_w) / stride_w + 1;

        std::vector<size_t> Y_shape = {(size_t)N, (size_t)C_out, (size_t)out_h, (size_t)out_w};
        FloatTensor Y(Y_shape, Device::GPU);

        const int out_AREA = out_h * out_w;
        const int K = C_in * kernel_h * kernel_w;

        float *col = scratch(0, N * K * out_AREA);
        float *Yt = scratch(1, N * C_out * out_AREA);

        im2col_kernel<<<grid(N * K * out_AREA), nThreads>>>(N, C_in, h, w, out_h, out_w, kernel_h, kernel_w, 
                stride_h, stride_w, pad_h, pad_w, X.data(), col);
        CUDA_CHECK(cudaGetLastError());

        gemmRowMajor(0, 0, C_out, K, N * out_AREA, W.data(), col, Yt, 1.0f, 0.0f); // W(C_out * K) @ col(K * AREA) -> Yn(C_out * AREA)
        CUDA_CHECK(cudaGetLastError());

        transpose_kernel<<<grid(N * C_out * out_AREA), nThreads>>>(N, C_out, out_AREA, Yt, b.data(), Y.data());
        CUDA_CHECK(cudaGetLastError());

        return Y;
    }


FloatTensor conv_forward_no_bias(
    const FloatTensor &X, // X(N * C_in * h * w)
    const FloatTensor &W, // W(C_out * C_in * kernel_h * kernel_w)
    const int stride_h, const int stride_w,
    const std::string mode) {
        const std::vector<size_t> X_shape = X.shape();
        const int N = X_shape[0];
        const int C_in = X_shape[1];
        const int h = X_shape[2];
        const int w = X_shape[3];
        const std::vector<size_t> W_shape = W.shape();
        const int C_out = W_shape[0];
        const int kernel_h = W_shape[2];
        const int kernel_w = W_shape[3];
        const int pad_h = (mode == "zero") * kernel_h / 2;
        const int pad_w = (mode == "zero") * kernel_w / 2;
        const int out_h = (h + 2 * pad_h - kernel_h) / stride_h + 1;
        const int out_w = (w + 2 * pad_w - kernel_w) / stride_w + 1;

        std::vector<size_t> Y_shape = {(size_t)N, (size_t)C_out, (size_t)out_h, (size_t)out_w};
        FloatTensor Y(Y_shape, Device::GPU);

        const int out_AREA = out_h * out_w;
        const int K = C_in * kernel_h * kernel_w;

        float *col = scratch(0, N * K * out_AREA);
        float *Yt = scratch(1, N * C_out * out_AREA);

        im2col_kernel<<<grid(N * K * out_AREA), nThreads>>>(N, C_in, h, w, out_h, out_w, kernel_h, kernel_w, 
                stride_h, stride_w, pad_h, pad_w, X.data(), col);
        CUDA_CHECK(cudaGetLastError());

        gemmRowMajor(0, 0, C_out, K, N * out_AREA, W.data(), col, Yt, 1.0f, 0.0f); // W(C_out * K) @ col(K * AREA) -> Yn(C_out * AREA)
        CUDA_CHECK(cudaGetLastError());

        transpose_kernel_no_bias<<<grid(N * C_out * out_AREA), nThreads>>>(N, C_out, out_AREA, Yt, Y.data());
        CUDA_CHECK(cudaGetLastError());

        return Y;
    }


__global__ void conv_grad_b_kernel(
    const int N, const int C, 
    const int out_AREA, 
    const float *dYt, float *db) {
        __shared__ float smem[nThreads];
        const int c = blockIdx.x;
        const float *dYc = dYt + (size_t)c * (N * out_AREA);
        float s = 0.0f;
        for (int i = threadIdx.x; i < N * out_AREA; i += blockDim.x) s += dYc[i];
        s = blockReduceSum(s, smem);
        if (threadIdx.x == 0) db[c] = s;
    }


std::vector<FloatTensor> conv_backward(
    const FloatTensor &X, // X(N * C_in * h * w)
    const FloatTensor &W, // W(C_out * C_in * kernel_h * kernel_w)
    const FloatTensor &dY, // dY(N * C_out * out_h * out_w)
    const int stride_h, const int stride_w,
    const std::string mode) {
        const std::vector<size_t> X_shape = X.shape();
        const int N = X_shape[0];
        const int C_in = X_shape[1];
        const int h = X_shape[2];
        const int w = X_shape[3];
        const std::vector<size_t> W_shape = W.shape();
        const int C_out = W_shape[0];
        const int kernel_h = W_shape[2];
        const int kernel_w = W_shape[3];
        const int pad_h = (mode == "zero") * kernel_h / 2;
        const int pad_w = (mode == "zero") * kernel_w / 2;
        const int out_h = (h + 2 * pad_h - kernel_h) / stride_h + 1;
        const int out_w = (w + 2 * pad_w - kernel_w) / stride_w + 1;

        const int out_AREA = out_h * out_w; 
        const int K = C_in * kernel_h * kernel_w;

        FloatTensor dX(X.shape(), Device::GPU, 1);
        FloatTensor dW(W.shape(), Device::GPU);
        FloatTensor db({(size_t)C_out}, Device::GPU);

        float *col = scratch(0, N * K * out_AREA);
        float *dcol = scratch(2, N * K * out_AREA);
        float *dYt = scratch(3, N * C_out * out_AREA);

        im2col_kernel<<<grid((size_t)N * K * out_AREA), nThreads>>>(
            N, C_in, h, w, out_h, out_w, kernel_h, kernel_w,
            stride_h, stride_w, pad_h, pad_w, X.data(), col);
        CUDA_CHECK(cudaGetLastError());

        Cmajor_kernel<<<grid((size_t)N * C_out * out_AREA), nThreads>>>(N, C_out, out_AREA, dY.data(), dYt);
        CUDA_CHECK(cudaGetLastError());

        gemmRowMajor(0, 1, C_out, N * out_AREA, K, dYt, col, dW.data(), 1.0f, 0.0f);
        CUDA_CHECK(cudaGetLastError());

        conv_grad_b_kernel<<<C_out, nThreads>>>(N, C_out, out_AREA, dYt, db.data());
        CUDA_CHECK(cudaGetLastError());

        gemmRowMajor(1, 0, K, C_out, N * out_AREA, W.data(), dYt, dcol, 1.0f, 0.0f);
        CUDA_CHECK(cudaGetLastError());
        
        col2im_kernel<<<grid((size_t)N * K * out_AREA), nThreads>>>(
            N, C_in, h, w, out_h, out_w, kernel_h, kernel_w,
            stride_h, stride_w, pad_h, pad_w, dcol, dX.data());
        CUDA_CHECK(cudaGetLastError());

        return {dX, dW, db};
    }


std::vector<FloatTensor> conv_backward_no_bias(
    const FloatTensor &X, // X(N * C_in * h * w)
    const FloatTensor &W, // W(C_out * C_in * kernel_h * kernel_w)
    const FloatTensor &dY, // dY(N * C_out * out_h * out_w)
    const int stride_h, const int stride_w,
    const std::string mode) {
        const std::vector<size_t> X_shape = X.shape();
        const int N = X_shape[0];
        const int C_in = X_shape[1];
        const int h = X_shape[2];
        const int w = X_shape[3];
        const std::vector<size_t> W_shape = W.shape();
        const int C_out = W_shape[0];
        const int kernel_h = W_shape[2];
        const int kernel_w = W_shape[3];
        const int pad_h = (mode == "zero") * kernel_h / 2;
        const int pad_w = (mode == "zero") * kernel_w / 2;
        const int out_h = (h + 2 * pad_h - kernel_h) / stride_h + 1;
        const int out_w = (w + 2 * pad_w - kernel_w) / stride_w + 1;

        const int out_AREA = out_h * out_w; 
        const int K = C_in * kernel_h * kernel_w;

        FloatTensor dX(X.shape(), Device::GPU, 1);
        FloatTensor dW(W.shape(), Device::GPU);

        float *col = scratch(0, N * K * out_AREA);
        float *dcol = scratch(2, N * K * out_AREA);
        float *dYt = scratch(3, N * C_out * out_AREA);

        im2col_kernel<<<grid((size_t)N * K * out_AREA), nThreads>>>(
            N, C_in, h, w, out_h, out_w, kernel_h, kernel_w,
            stride_h, stride_w, pad_h, pad_w, X.data(), col);
        CUDA_CHECK(cudaGetLastError());

        Cmajor_kernel<<<grid((size_t)N * C_out * out_AREA), nThreads>>>(N, C_out, out_AREA, dY.data(), dYt);
        CUDA_CHECK(cudaGetLastError());

        gemmRowMajor(0, 1, C_out, N * out_AREA, K, dYt, col, dW.data(), 1.0f, 0.0f);
        CUDA_CHECK(cudaGetLastError());

        gemmRowMajor(1, 0, K, C_out, N * out_AREA, W.data(), dYt, dcol, 1.0f, 0.0f);
        CUDA_CHECK(cudaGetLastError());
        
        col2im_kernel<<<grid((size_t)N * K * out_AREA), nThreads>>>(
            N, C_in, h, w, out_h, out_w, kernel_h, kernel_w,
            stride_h, stride_w, pad_h, pad_w, dcol, dX.data());
        CUDA_CHECK(cudaGetLastError());

        return {dX, dW};
    }

// ================================================================================================
// MaxPooling layer: set your parameters or use the classic kernel 2 and stride 2 to downsample the data.
// ================================================================================================

__global__ void max_pool_forward_kernel(
    int N, int C, int h, int w, 
    int out_h, int out_w, int kernel_h, int kernel_w, 
    int stride_h, int stride_w, int pad_h, int pad_w, 
    const float* X, float* out, int* out_mask) {
    int AREA = h * w;
    int out_AREA = out_h * out_w;
    CUDA_KERNEL_LOOP(idx, N * C * out_AREA) {
        int n  = idx / out_w / out_h / C;
        int c  = (idx / out_w / out_h) % C;
        int ph = (idx / out_w) % out_h;
        int pw = idx % out_w;
        int sh = ph * stride_h - pad_h;
        int sw = pw * stride_w - pad_w;
        float max_v = -INFINITY;
        int max_pos = -1;
        int xn = n * C * AREA + c * AREA;
        for (int kh = 0; kh < kernel_h; ++kh) {
            for (int kw = 0; kw < kernel_w; ++kw) {
                int ih = sh + kh;
                int iw = sw + kw;
                if (ih < 0 || ih >= h || iw < 0 || iw >= w) continue;
                float v = X[xn + ih * w + iw];
                if (v > max_v) {
                    max_v = v;
                    max_pos = ih * w + iw; 
                }
            }
        }
        out[idx] = max_v;
        out_mask[idx] = max_pos;
    }
}

__global__ void max_pool_backward_kernel(
    int N, int C, int h, int w,
    int out_h, int out_w, int kernel_h, int kernel_w, 
    int stride_h, int stride_w, int pad_h, int pad_w, 
    float* dX, const float* dout, const int* out_mask) {
        int AREA = h * w;
        int out_AREA = out_h * out_w;
        CUDA_KERNEL_LOOP(idx, N * C * out_AREA) {
            int n  = idx / out_w / out_h / C;
            int c  = (idx / out_w / out_h) % C;
            int dxn = n * C * AREA + c * AREA;
            int pos = out_mask[idx];
            if (pos >= 0) atomicAdd(&dX[dxn + pos], dout[idx]);
        }
    }


std::pair<FloatTensor, IntTensor> max_pool_forward(
    const FloatTensor &X_tensor, // X(N * C * h * w)
    const int kernel_h, const int kernel_w,
    const int stride_h, const int stride_w,
    const int pad_h, const int pad_w) {
        const std::vector<size_t> X_shape = X_tensor.shape();
        const int N = X_shape[0];
        const int C = X_shape[1];
        const int h = X_shape[2];
        const int w = X_shape[3];

        const int out_h = (h + 2 * pad_h - kernel_h) / stride_h + 1;
        const int out_w = (w + 2 * pad_w - kernel_w) / stride_w + 1;
        const int out_AREA = out_h * out_w;

        const float *X = X_tensor.data();

        std::vector<size_t> out_shape = {(size_t)N, (size_t)C, (size_t)out_h, (size_t)out_w};
        FloatTensor out_tensor(out_shape, Device::GPU);
        float *out = out_tensor.data();

        IntTensor mask_tensor(out_shape, Device::GPU);
        int *mask = mask_tensor.data();

        max_pool_forward_kernel<<<grid(N * C * out_AREA), nThreads>>>(N, C, h, w, out_h, out_w, 
            kernel_h, kernel_w, stride_h, stride_w, pad_h, pad_w, X, out, mask);
        CUDA_CHECK(cudaGetLastError());

        return {out_tensor, mask_tensor};
    }


FloatTensor max_pool_backward(
    const FloatTensor &X_tensor, // X(N * C * h * w)
    const FloatTensor &dout_tensor, // dout(N * C * h * w)
    const IntTensor &mask_tensor, // mask(N * c * out_h * out_w)
    const int kernel_h, const int kernel_w,
    const int stride_h, const int stride_w,
    const int pad_h, const int pad_w) {
        const std::vector<size_t> X_shape = X_tensor.shape();
        const int N = X_shape[0];
        const int C = X_shape[1];
        const int h = X_shape[2];
        const int w = X_shape[3];

        const int out_h = dout_tensor.shape()[2];
        const int out_w = dout_tensor.shape()[3];
        const int out_AREA = out_h * out_w;

        const float *dout = dout_tensor.data();
        const int *mask = mask_tensor.data();
        FloatTensor dX_tensor(X_tensor.shape(), Device::GPU, 1);
        float *dX = dX_tensor.data();
        CUDA_CHECK(cudaMemset(dX, 0.0f, X_tensor.size() * sizeof(float)));

        max_pool_backward_kernel<<<grid(N * C * out_AREA), nThreads>>>(N, C, h, w, out_h,out_w,
            kernel_h, kernel_w, stride_h, stride_w, pad_h, pad_w, dX, dout, mask);
        CUDA_CHECK(cudaGetLastError());

        return dX_tensor;
    }

// ================================================================================================
// Linear leyer
// ================================================================================================

FloatTensor fc_forward(
    const FloatTensor &X_tensor, // X(N * C * h * w) -> (N * C_in)
    const FloatTensor &W_tensor, // W(C_out * C_in)
    const FloatTensor &b_tensor) { // b(C_out)
        const int N = X_tensor.shape()[0];

        std::vector<size_t> W_shape = W_tensor.shape();
        const int C_out = W_shape[0];
        const int C_in = W_shape[1];

        const float *X = X_tensor.data();
        const float *W = W_tensor.data();
        const float *b = b_tensor.data();

        FloatTensor Y_tensor({(size_t)N, (size_t)C_out}, Device::GPU);
        float *Y = Y_tensor.data();

        float *ones = scratch(4, N);
        get_ones(ones, N);

        gemmRowMajor(0, 0, N, 1, C_out, ones, b, Y); // add bias I(N * 1) @ b(1, C_out) -> Y(N, C_out)
        CUDA_CHECK(cudaGetLastError());
        gemmRowMajor(0, 1, N, C_in, C_out, X, W, Y, 1.0f, 1.0f); // X(N, C_in) @ W(C_out * C_in).T -> Y(N * C_out)
        CUDA_CHECK(cudaGetLastError());

        return Y_tensor;
    }


std::vector<FloatTensor> fc_backward(
    const FloatTensor &X_tensor,
    const FloatTensor &W_tensor,
    const FloatTensor &dY_tensor) {
        const int N = X_tensor.shape()[0];

        std::vector<size_t> W_shape = W_tensor.shape();
        const int C_out = W_shape[0];
        const int C_in = W_shape[1];

        const float *X = X_tensor.data();
        const float *W = W_tensor.data();
        const float *dY = dY_tensor.data();

        FloatTensor dX_tensor(X_tensor.shape(), Device::GPU);
        float *dX = dX_tensor.data();
        FloatTensor dW_tensor(W_tensor.shape(), Device::GPU);
        float *dW = dW_tensor.data();
        FloatTensor db_tensor({(size_t)C_out}, Device::GPU);
        float *db = db_tensor.data();

        float *ones = scratch(4, N);
        get_ones(ones, N);

        gemmRowMajor(0, 0, N, C_out, C_in, dY, W, dX); // dY(N * C_out) @ W(C_out * C_in) -> dX(N, C_in)
        CUDA_CHECK(cudaGetLastError());

        gemmRowMajor(1, 0, C_out, N, C_in, dY, X, dW); // dYt(C_out * N) @ X(N * C_in) -> dW(C_out * C_in)
        CUDA_CHECK(cudaGetLastError());
        
        gemmRowMajor(0, 0, 1, N, C_out, ones, dY, db); // I(1 * N) @ dY(N * C_out -> db(C_out)
        CUDA_CHECK(cudaGetLastError());

        return {dX_tensor, dW_tensor, db_tensor};
    }
// ================================================================================================
// Cross Entropy loss: one of the most classic loss functions, or you can use the softmax alone to get the scores of the classes.
// ================================================================================================

__global__ void softmax_forward_kernel( // Y[n, c] = exp(X[n, c] - max_v) / \sum_c {exp(X[n, c] - max_v} )
    const int N, const int C,
    const float *X, float *P) {
    CUDA_KERNEL_LOOP(n, N) {
        const float* Xn = X + n * C;
        float *Pn = P + n * C;
        float max_v = -INFINITY;
        for (int c = 0; c < C; ++c) {
            max_v = fmaxf(max_v, Xn[c]);
        }
        float s = 0.0f;
        for (int c = 0; c < C; ++c) {
            float e = __expf(Xn[c] - max_v);
            Pn[c] = e;
            s += e;
        }
        const float inv = 1.0f / s;
        for (int c = 0; c < C; ++c) {
            Pn[c] *= inv;
        }
    }
}


FloatTensor softmax_forward(
    const FloatTensor &X_tensor) {
        const int N = X_tensor.shape()[0];
        const int C = X_tensor.shape()[1];

        const float *X = X_tensor.data();
        FloatTensor P_tensor(X_tensor.shape(), Device::GPU);
        float *P = P_tensor.data();

        softmax_forward_kernel<<<grid(N), nThreads>>>(N, C, X, P);
        CUDA_CHECK(cudaGetLastError());
        
        return P_tensor;
    }


__global__ void cross_entropy_loss_kernel(
    const int N, const int C,
    const float *P, const int *tags,
    float *L) {
        CUDA_KERNEL_LOOP(n, N) {
            atomicAdd(L, -__logf(P[n * C + tags[n]] + 1e-9) / N);
        }
    }


__global__ void cross_entropy_backward_kernel( // dX[n, c] = Y[n, c] * (dY[n, c] - \sum_j {dY[n, j] * Y[n, j]} )
    const int N, const int C,
    const int *tags,
    const float *P, float *dX) {
    CUDA_KERNEL_LOOP(n, N) {
        const float* Pn = P + n * C;
        float* dXn = dX + n * C;
        for (int c = 0; c < C; ++c) {
            dXn[c] = (Pn[c] - 1.0f * (c == tags[n])) * (1.0f / N);
        }
    }
}


float cross_entropy_loss(
    const FloatTensor &P_tensor,
    const IntTensor &tags_tensor) {
        const int N = P_tensor.shape()[0];
        const int C = P_tensor.shape()[1];

        const float *P = P_tensor.data();
        const int *tags = tags_tensor.data();
        
        float *L = scratch(5, 1);
        CUDA_CHECK(cudaMemset(L, 0.0f, sizeof(float)));

        cross_entropy_loss_kernel<<<grid(N), nThreads>>>(N, C, P, tags, L);
        CUDA_CHECK(cudaGetLastError());

        float loss;
        CUDA_CHECK(cudaMemcpy(&loss, L, sizeof(float), cudaMemcpyDeviceToHost));

        return loss;
    }


FloatTensor cross_entropy_backward(
    const FloatTensor &P_tensor,
    const IntTensor &tags_tensor) {
        const int N = P_tensor.shape()[0];
        const int C = P_tensor.shape()[1];

        const float *P = P_tensor.data();
        const int *tags = tags_tensor.data();

        FloatTensor dX_tensor(P_tensor.shape(), Device::GPU);
        float *dX = dX_tensor.data();

        cross_entropy_backward_kernel<<<grid(N), nThreads>>>(N, C, tags, P, dX);
        CUDA_CHECK(cudaGetLastError());

        return dX_tensor;
    }

// ================================================================================================
// Activate functions
// ================================================================================================

__global__ void relu_forward_kernel(
    const float *x, float *out, int n) {
        CUDA_KERNEL_LOOP(i, n) {
            out[i] = x[i] > 0.0f ? x[i] : 0.0f;
        }
    }


__global__ void relu_backward_kernel(
    const float* dY, const float* x, float* dx, int n) {
        CUDA_KERNEL_LOOP(i, n) {
            dx[i] = x[i] > 0.0f ? dY[i] : 0.0f;
        }
    }


FloatTensor relu_forward(
    const FloatTensor x_tensor) {
        const int x_size = x_tensor.size();
        const float *x = x_tensor.data();
        FloatTensor out_tensor(x_tensor.shape(), Device::GPU);
        float *out = out_tensor.data();
        relu_forward_kernel<<<grid(x_size), nThreads>>>(x, out, x_size);
        CUDA_CHECK(cudaGetLastError());
        return out_tensor;
    }


FloatTensor relu_backward(
    const FloatTensor x_tensor,
    const FloatTensor dY_tensor) {
        const int x_size = x_tensor.size();
        const float *x = x_tensor.data();
        const float *dY = dY_tensor.data();
        FloatTensor dx_tensor(x_tensor.shape(), Device::GPU);
        float *dx = dx_tensor.data();
        relu_backward_kernel<<<grid(x_size), nThreads>>>(dY, x, dx, x_size);
        CUDA_CHECK(cudaGetLastError());
        return dx_tensor;
    }


__global__ void sigmoid_forward_kernel(
    const float* x, float* out, int n) {
        CUDA_KERNEL_LOOP(i, n) {
            out[i] = 1.0f / (1.0f + expf(-x[i]));
        }
    }


__global__ void sigmoid_backward_kernel(
    const float* dY, const float* x, float* dx, int n) {
        CUDA_KERNEL_LOOP(i, n) {
            float s = 1.0f / (1.0f + expf(-x[i]));
            dx[i] = dY[i] * s * (1.0f - s);
        }
    }


FloatTensor sigmoid_forward(
    const FloatTensor x_tensor) {
        const int x_size = x_tensor.size();
        const float *x = x_tensor.data();
        FloatTensor out_tensor(x_tensor.shape(), Device::GPU);
        float *out = out_tensor.data();
        sigmoid_forward_kernel<<<grid(x_size), nThreads>>>(x, out, x_size);
        CUDA_CHECK(cudaGetLastError());
        return out_tensor;
    }


FloatTensor sigmoid_backward(
    const FloatTensor x_tensor,
    const FloatTensor dY_tensor) {
        const int x_size = x_tensor.size();
        const float *x = x_tensor.data();
        const float *dY = dY_tensor.data();
        FloatTensor dx_tensor(x_tensor.shape(), Device::GPU);
        float *dx = dx_tensor.data();
        sigmoid_backward_kernel<<<grid(x_size), nThreads>>>(dY, x, dx, x_size);
        CUDA_CHECK(cudaGetLastError());
        return dx_tensor;
    }

// ================================================================================================
// Optimizers
// ================================================================================================

__global__ void sgd_update_kernel(
    const int n, float *A, float *v,
    const float *grad, const float lr, const float beta) {
        CUDA_KERNEL_LOOP(i, n) {
            v[i] = beta * v[i] - lr * grad[i];
            A[i] += v[i];
        }
    }


void sgd_update(
    FloatTensor &A, FloatTensor &grad,
    FloatTensor &v, const float lr, const float beta) {
        sgd_update_kernel<<<grid(A.size()), nThreads>>>(A.size(), A.data(), v.data(), grad.data(), lr, beta);
        CUDA_CHECK(cudaGetLastError());
    }


__global__ void adam_update_kernel(
    const int n, float *A, float *m, float *v, 
    const float *grad, const float ub1, const float ub2,
    const float lr, const float b1, const float b2, const float eps) {
        CUDA_KERNEL_LOOP(i, n) {
            m[i] = b1 * m[i] + (1.0f - b1) * grad[i];
            v[i] = b2 * v[i] + (1.0f - b2) * grad[i] * grad[i];
            A[i] -= lr * (m[i] / ub1) / (sqrtf(v[i] / ub2) + eps);
        }
    }


void adam_update(
    FloatTensor &A, FloatTensor &grad, 
    FloatTensor &m, FloatTensor &v,
    const float ub1, const float ub2, const float lr, 
    const float b1, const float b2, const float eps) {
        adam_update_kernel<<<grid(A.size()), nThreads>>>(A.size(), A.data(), m.data(),  
            v.data(), grad.data(), 1.0f - ub1, 1.0f - ub2, lr, b1, b2, eps);
        CUDA_CHECK(cudaGetLastError());
    }

// ================================================================================================
// Normalization layers
// ================================================================================================

// BatchNorm: often used after a convolution layer.
__global__ void bn_mean_kernel(     // calculate the mean of the batch.
    const int N, const int C,
    const int HW, const int K,
    const float *X, float *save_mean) {
        __shared__ float smem[nThreads];
        const int k = blockIdx.x / C;
        const int c = blockIdx.x % C;
        const int per = (N + K - 1) / K;
        const int n_lo = k * per;
        const int n_hi = min(n_lo + per, N);
        float s = 0.0f;
        for (int n = n_lo; n < n_hi; ++n) {
            const float *Xnc = X + (size_t)(n * C + c) * HW;
            for (int i = threadIdx.x; i < HW; i += blockDim.x) s += Xnc[i];
        }
        s = blockReduceSum(s, smem);
        if (threadIdx.x == 0) atomicAdd(&save_mean[c], s / (float)(N * HW));
    }


__global__ void bn_var_kernel( // calculate the variance of the batch.
    const int N, const int C, 
    const int HW, const int K, 
    const float *X, const float *save_mean,
    float *save_var, const float eps) {
        __shared__ float smem[nThreads];
        const int k = blockIdx.x / C;
        const int c = blockIdx.x % C;
        const int per = (N + K - 1) / K;
        const int n_lo = k * per;
        const int n_hi = min(n_lo + per, N);
        const float mu = save_mean[c];
        float s = 0.0f;
        for (int n = n_lo; n < n_hi; ++n) {
            const float *Xnc = X + (size_t)(n * C + c) * HW;
            for (int i = threadIdx.x; i < HW; i += blockDim.x) {
                const float d = Xnc[i] - mu;
                s += d * d;
            }
        }
        s = blockReduceSum(s, smem);
        if (threadIdx.x == 0) atomicAdd(&save_var[c], s);
    }


__global__ void bn_invstd_kernel(       //calculate the standard deviation.
    const int C, const float M, 
    const float *save_var, float *save_invstd, 
    const float eps) {
        CUDA_KERNEL_LOOP(c, C) {
            save_invstd[c] = rsqrtf(save_var[c] / M + eps);
        }
    }


__global__ void bn_affine_kernel(       // the affine step with gamma and beta.
    const int total, const int C, const int HW,
    const float *X, const float *mean, const float *invstd,
    const float *gamma, const float *beta, float *Y) {
        CUDA_KERNEL_LOOP(i, total) {
            const int c = (i / HW) % C;
            Y[i] = (X[i] - mean[c]) * invstd[c] * gamma[c] + beta[c];
        }
    }


__global__ void bn_rsqrt_kernel(
    const int C, const float *var, float *invstd, const float eps) {
        CUDA_KERNEL_LOOP(c, C) invstd[c] = rsqrtf(var[c] + eps);
    }


std::vector<FloatTensor> bn_train_forward(
    const FloatTensor &X, const FloatTensor &gamma, 
    const FloatTensor &beta, const float eps) {
        const std::vector<size_t> shapeX = X.shape();
        if (shapeX.size() != 2 && shapeX.size() != 4)
            throw std::length_error("BatchNorm: only 2D / 4D input supported.");
        const int N = (int)shapeX[0];
        const int C = (int)shapeX[1];
        const int K = 8;
        int HW = 1;
        for (size_t i = 2; i < shapeX.size(); ++i) HW *= (int)shapeX[i];
        if (gamma.size() != (size_t)C || beta.size() != (size_t)C)
            throw std::length_error("BatchNorm: parameter shape mismatch.");

        FloatTensor Y(shapeX, Device::GPU);
        FloatTensor mean({(size_t)C}, Device::GPU, 1);
        FloatTensor var({(size_t)C}, Device::GPU, 1);
        FloatTensor invstd({(size_t)C}, Device::GPU);

        bn_mean_kernel<<<C * K, nThreads>>>(N, C, HW, K, X.data(), mean.data());
        CUDA_CHECK(cudaGetLastError());

        bn_var_kernel<<<C * K, nThreads>>>(N, C, HW, K, X.data(), mean.data(), var.data(), eps);
        CUDA_CHECK(cudaGetLastError());
        
        bn_invstd_kernel<<<grid(C), nThreads>>>(C, (float)(N * HW), var.data(), invstd.data(), eps);

        bn_affine_kernel<<<grid(X.size()), nThreads>>>(X.size(), C, HW, X.data(),
            mean.data(), invstd.data(), gamma.data(), beta.data(), Y.data());
        CUDA_CHECK(cudaGetLastError());

        return {Y, mean, invstd};
    }


FloatTensor bn_eval_forward(
    const FloatTensor &X, const FloatTensor &gamma, 
    const FloatTensor &beta, const FloatTensor &running_mean, 
    const FloatTensor &running_var, const float eps) {
        const std::vector<size_t> shapeX = X.shape();
        const int C = (int)shapeX[1];
        int HW = 1;
        for (size_t i = 2; i < shapeX.size(); ++i) HW *= (int)shapeX[i];

        FloatTensor Y(shapeX, Device::GPU);
        FloatTensor invstd({(size_t)C}, Device::GPU);

        bn_rsqrt_kernel<<<grid(C), nThreads>>>(C, running_var.data(), invstd.data(), eps);
        CUDA_CHECK(cudaGetLastError());

        bn_affine_kernel<<<grid(X.size()), nThreads>>>(X.size(), C, HW, X.data(),
            running_mean.data(), invstd.data(), gamma.data(), beta.data(), Y.data());
        CUDA_CHECK(cudaGetLastError());
        return Y;
    }
    

__global__ void bn_update_running_kernel(
    const int C, const float M,
    const float *save_mean, const float *save_invstd,
    float *running_mean, float *running_var,
    const float momentum, const float eps) {
        CUDA_KERNEL_LOOP(c, C) {
            const float mu  = save_mean[c];
            const float var = 1.0f / (save_invstd[c] * save_invstd[c]) - eps;
            const float unbiased = (M > 1.0f) ? var * M / (M - 1.0f) : var;
            running_mean[c] = (1.0f - momentum) * running_mean[c] + momentum * mu;
            running_var[c]  = (1.0f - momentum) * running_var[c]  + momentum * unbiased;
        }
    }


void bn_update_running(
    FloatTensor &running_mean, FloatTensor &running_var,
    const FloatTensor &save_mean, const FloatTensor &save_invstd,
    const float momentum, const float M, const float eps) {
        bn_update_running_kernel<<<grid(save_mean.size()), nThreads>>>(
            (int)save_mean.size(), M,save_mean.data(), save_invstd.data(),
            running_mean.data(), running_var.data(), momentum, eps);
        CUDA_CHECK(cudaGetLastError());
    }


__global__ void bn_grad_param_kernel(
    const int N, const int C, 
    const int HW, const int K,
    const float *X, const float *dY,
    const float *mean, const float *invstd,
    float *dgamma, float *dbeta) {
        __shared__ float s1[nThreads], s2[nThreads];
        const int k = blockIdx.x / C;
        const int c = blockIdx.x % C;
        const int per = (N + K - 1) / K;
        const int n_lo = k * per;
        const int n_hi = min(n_lo + per, N);
        const float mu = mean[c], ist = invstd[c];
        float a = 0.0f, b = 0.0f;
        for (int n = n_lo; n < n_hi; ++n) {
            const size_t base = (size_t)(n * C + c) * HW;
            for (int i = threadIdx.x; i < HW; i += blockDim.x) {
                const float xhat = (X[base + i] - mu) * ist;
                const float g = dY[base + i];
                a += g;
                b += g * xhat;
            }
        }
        a = blockReduceSum(a, s1);
        b = blockReduceSum(b, s2);
        if (threadIdx.x == 0) {
            atomicAdd(&dbeta[c], a);
            atomicAdd(&dgamma[c], b);
        }
    }


__global__ void bn_grad_x_kernel(
    const int total, const int C, const int HW, const float M,
    const float *X, const float *dY, const float *gamma,
    const float *mean, const float *invstd,
    const float *sum_dy, const float *sum_dy_xhat, float *dX) {
        CUDA_KERNEL_LOOP(i, total) {
            const int c = (i / HW) % C;
            const float ist  = invstd[c];
            const float xhat = (X[i] - mean[c]) * ist;
            dX[i] = gamma[c] * ist *
                    (dY[i] - sum_dy[c] / M - xhat * sum_dy_xhat[c] / M);
        }
    }


std::vector<FloatTensor> bn_train_backward(
    const FloatTensor &X, const FloatTensor &gamma,
    const FloatTensor &save_mean, const FloatTensor &save_invstd,
    const FloatTensor &dY) {
        const std::vector<size_t> shapeX = X.shape();
        const int N = (int)shapeX[0];
        const int C = (int)shapeX[1];
        const int K = 8;
        int HW = 1;
        for (size_t i = 2; i < shapeX.size(); ++i) HW *= (int)shapeX[i];

        FloatTensor dX(shapeX, Device::GPU);
        FloatTensor dgamma({(size_t)C}, Device::GPU, 1);
        FloatTensor dbeta({(size_t)C}, Device::GPU, 1);

        bn_grad_param_kernel<<<C * K, nThreads>>>(N, C, HW, K, X.data(), dY.data(),
            save_mean.data(), save_invstd.data(), dgamma.data(), dbeta.data());
        CUDA_CHECK(cudaGetLastError());

        bn_grad_x_kernel<<<grid(X.size()), nThreads>>>(X.size(), C, HW, (float)(N * HW),
            X.data(), dY.data(), gamma.data(),
            save_mean.data(), save_invstd.data(),
            dbeta.data(), dgamma.data(), dX.data());
        CUDA_CHECK(cudaGetLastError());

        return {dX, dgamma, dbeta};
    }


__global__ void bn_eval_grad_x_kernel(
    const int total, const int C, const int HW,
    const float *dY, const float *gamma, const float *invstd, float *dX) {
        CUDA_KERNEL_LOOP(i, total) {
            const int c = (i / HW) % C;
            dX[i] = dY[i] * gamma[c] * invstd[c];
        }
    }


std::vector<FloatTensor> bn_eval_backward(
    const FloatTensor &X, const FloatTensor &gamma,
    const FloatTensor &running_mean, const FloatTensor &running_var,
    const FloatTensor &dY, const float eps) {
        const std::vector<size_t> shapeX = X.shape();
        const int N = (int)shapeX[0];
        const int C = (int)shapeX[1];
        const int K = 8;
        int HW = 1;
        for (size_t i = 2; i < shapeX.size(); ++i) HW *= (int)shapeX[i];

        FloatTensor dX(shapeX, Device::GPU);
        FloatTensor dgamma({(size_t)C}, Device::GPU);
        FloatTensor dbeta({(size_t)C}, Device::GPU);
        FloatTensor invstd({(size_t)C}, Device::GPU);

        bn_rsqrt_kernel<<<grid(C), nThreads>>>(C, running_var.data(), invstd.data(), eps);
        CUDA_CHECK(cudaGetLastError());

        bn_grad_param_kernel<<<C * K, nThreads>>>(N, C, HW, K, X.data(), dY.data(),
            running_mean.data(), invstd.data(), dgamma.data(), dbeta.data());
        CUDA_CHECK(cudaGetLastError());

        bn_eval_grad_x_kernel<<<grid(X.size()), nThreads>>>(X.size(), C, HW,
            dY.data(), gamma.data(), invstd.data(), dX.data());
        CUDA_CHECK(cudaGetLastError());

        return {dX, dgamma, dbeta};
    }


// LayerNorm: often used after a linear layer, the steps are similar to the bn but actually simpler.
__global__ void ln_mean_kernel(
    const int N, const int C,
    const float *X, float *mean) {
        __shared__ float smem[nThreads];
        const int row = blockIdx.x;
        const float *Xr = X + (size_t)row * C;
        float s = 0.0f;
        for (int c = threadIdx.x; c < C; c += blockDim.x) s += Xr[c];
        s = blockReduceSum(s, smem);
        if (threadIdx.x == 0) mean[row] = s / (float)C;
    }


__global__ void ln_var_kernel(
    const int N, const int C,
    const float *X, const float *mean,
    float *invstd, const float eps) {
        __shared__ float smem[nThreads];
        const int row = blockIdx.x;
        const float *Xr = X + (size_t)row * C;
        const float mu = mean[row];
        float s = 0.0f;
        for (int c = threadIdx.x; c < C; c += blockDim.x) {
            const float d = Xr[c] - mu;
            s += d * d;
        }
        s = blockReduceSum(s, smem);
        if (threadIdx.x == 0) invstd[row] = rsqrtf(s / (float)C + eps);
    }


__global__ void ln_affine_kernel(
    const int total, const int C,
    const float *X, const float *mean, const float *invstd,
    const float *gamma, const float *beta, float *Y) {
        CUDA_KERNEL_LOOP(i, total) {
            const int c = i % C;
            const int row = i / C;
            Y[i] = (X[i] - mean[row]) * invstd[row] * gamma[c] + beta[c];
        }
    }


std::vector<FloatTensor> ln_forward(
    const FloatTensor &X, const FloatTensor &gamma, 
    const FloatTensor &beta, const float eps) {
        const std::vector<size_t> shapeX = X.shape();
        if (shapeX.size() < 2)
            throw std::length_error("LayerNorm: input must have at least 2 dims.");
        const int N = (int)shapeX[0];
        int C = 1;
        for (size_t i = 1; i < shapeX.size(); ++i) C *= (int)shapeX[i];
        if (gamma.size() != (size_t)C || beta.size() != (size_t)C)
            throw std::length_error("LayerNorm: parameter shape mismatch.");

        FloatTensor Y(shapeX, Device::GPU);
        FloatTensor mean({(size_t)N}, Device::GPU);
        FloatTensor invstd({(size_t)N}, Device::GPU);

        ln_mean_kernel<<<N, nThreads>>>(N, C, X.data(), mean.data());
        CUDA_CHECK(cudaGetLastError());

        ln_var_kernel<<<N, nThreads>>>(N, C, X.data(), mean.data(), invstd.data(), eps);
        CUDA_CHECK(cudaGetLastError());

        ln_affine_kernel<<<grid(X.size()), nThreads>>>(X.size(), C, X.data(), mean.data(), 
            invstd.data(), gamma.data(), beta.data(), Y.data());
        CUDA_CHECK(cudaGetLastError());

        return {Y, mean, invstd};
    }


__global__ void ln_grad_param_kernel(
    const int N, const int C,
    const float *X, const float *dY,
    const float *mean, const float *invstd,
    float *dgamma, float *dbeta) {
        __shared__ float s1[nThreads], s2[nThreads];
        const int c = blockIdx.x;
        float a = 0.0f, b = 0.0f;
        for (int row = 0; row < N; ++row) {
            const size_t i = (size_t)row * C + c;
            const float xhat = (X[i] - mean[row]) * invstd[row];
            const float dy   = dY[i];
            a += dy;
            b += dy * xhat;
        }
        a = blockReduceSum(a, s1);
        b = blockReduceSum(b, s2);
        if (threadIdx.x == 0) { dbeta[c] = a; dgamma[c] = b; }
    }


__global__ void ln_row_reduce_kernel(
    const int N, const int C,
    const float *X, const float *dY,
    const float *mean, const float *invstd,
    float *row_mean_dy, float *row_mean_dy_xhat) {
        __shared__ float s1[nThreads], s2[nThreads];
        const int row = blockIdx.x;
        const float *Xr  = X  + (size_t)row * C;
        const float *dYr = dY + (size_t)row * C;
        const float mu = mean[row], ist = invstd[row];
        float a = 0.0f, b = 0.0f;
        for (int c = threadIdx.x; c < C; c += blockDim.x) {
            const float xhat = (Xr[c] - mu) * ist;
            const float dy   = dYr[c];
            a += dy;
            b += dy * xhat;
        }
        a = blockReduceSum(a, s1);
        b = blockReduceSum(b, s2);
        if (threadIdx.x == 0) {
            row_mean_dy[row]      = a / (float)C;
            row_mean_dy_xhat[row] = b / (float)C;
        }
    }


__global__ void ln_grad_x_kernel(
    const int n, const int C,
    const float *X, const float *dY,
    const float *gamma, const float *mean, const float *invstd,
    const float *row_mean_dy, const float *row_mean_dy_xhat, float *dX) {
        CUDA_KERNEL_LOOP(i, n) {
            const int c = i % C, row = i / C;
            const float ist  = invstd[row];
            const float xhat = (X[i] - mean[row]) * ist;
            dX[i] = gamma[c] * ist *
                    (dY[i] - row_mean_dy[row] - xhat * row_mean_dy_xhat[row]);
        }
    }


std::vector<FloatTensor> ln_backward(
    const FloatTensor &X, const FloatTensor &gamma,
    const FloatTensor &mean, const FloatTensor &invstd,
    const FloatTensor &dY) {
        const std::vector<size_t> shapeX = X.shape();
        const int N = (int)shapeX[0];
        int C = 1;
        for (size_t i = 1; i < shapeX.size(); ++i) C *= (int)shapeX[i];

        FloatTensor dX(shapeX, Device::GPU);
        FloatTensor dgamma({(size_t)C}, Device::GPU);
        FloatTensor dbeta({(size_t)C}, Device::GPU);
        FloatTensor row_mean_dy({(size_t)N}, Device::GPU);
        FloatTensor row_mean_dy_xhat({(size_t)N}, Device::GPU); 

        ln_grad_param_kernel<<<C, nThreads>>>(N, C, X.data(), dY.data(),
            mean.data(), invstd.data(), dgamma.data(), dbeta.data());
        CUDA_CHECK(cudaGetLastError());

        ln_row_reduce_kernel<<<N, nThreads>>>(N, C, X.data(), dY.data(), mean.data(), 
            invstd.data(), row_mean_dy.data(), row_mean_dy_xhat.data());
        CUDA_CHECK(cudaGetLastError());

        ln_grad_x_kernel<<<grid(X.size()), nThreads>>>(X.size(), C, X.data(), dY.data(),
            gamma.data(), mean.data(), invstd.data(),
            row_mean_dy.data(), row_mean_dy_xhat.data(), dX.data());
        CUDA_CHECK(cudaGetLastError());

        return {dX, dgamma, dbeta};
    }

// ================================================================================================
// Global Average Pooling: agrgegates spatial information of the feature map.
// ================================================================================================

__global__ void ga_pool_forward_kernel(
    const int N, const int C, const int AREA,
    const float *X, float *Y) {
        const int size = N * C * AREA;
        const float invAREA = 1.0f / (float)AREA;
        CUDA_KERNEL_LOOP(i, size) {
            const int idx = i / AREA;
            atomicAdd(&Y[(size_t)idx], X[i] * invAREA);
        }
    }


FloatTensor ga_pool_forward(
    FloatTensor &X) {
        const std::vector<size_t> shapeX = X.shape();
        if (X.shape().size() < 3) 
            throw std::length_error("MeanPool: input must have at least 3 dims.");
        const int N = shapeX[0];
        const int C = shapeX[1];
        int AREA = 1;
        for (size_t i = 2; i < shapeX.size(); ++i) AREA *= (int)shapeX[i];

        FloatTensor Y({(size_t)N, (size_t)C}, Device::GPU, 1);
        ga_pool_forward_kernel<<<grid(N * C * AREA), nThreads>>>(N, C, AREA, X.data(), Y.data());
        CUDA_CHECK(cudaGetLastError());
        return Y;
    }


__global__ void ga_pool_backward_kernel(
    const int N, const int C, 
    const int AREA,
    const float *dY, float *dX) {
        const int size = N * C * AREA;
        const float invAREA = 1.0f / (float)AREA;
        CUDA_KERNEL_LOOP(i, size) {
            const int idx = i / AREA;
            dX[i] = dY[(size_t)idx] * invAREA;
        }
    }


FloatTensor ga_pool_backward(
    FloatTensor &X, FloatTensor &dY) {
        const std::vector<size_t> shapeX = X.shape();
        const int N = shapeX[0];
        const int C = shapeX[1];
        int AREA = 1;
        for (size_t i = 2; i < shapeX.size(); ++i) AREA *= (int)shapeX[i];

        FloatTensor dX(shapeX, Device::GPU);
        ga_pool_backward_kernel<<<grid(N * C * AREA), nThreads>>>(N, C, AREA, dY.data(), dX.data());
        CUDA_CHECK(cudaGetLastError());
        return dX;
    }

// ================================================================================================
// Scale: SEBlock's
// ================================================================================================

__global__ void scale2d_forward_kernel(
    const int N, const int C,
    const int AREA,
    const float *X, const float *scale,
    float *Y) {
        const int size = N * C * AREA;
        CUDA_KERNEL_LOOP(i, size) {
            Y[i] = X[i] * scale[i / AREA];
        }
    }


FloatTensor scale2d_forward(
    FloatTensor &X, FloatTensor &scale) {
        std::vector<size_t> shapeX = X.shape();
        if (X.shape().size() < 3) 
            throw std::length_error("MeanPool: input must have at least 3 dims.");
        const int N = shapeX[0];
        const int C = shapeX[1];
        int AREA = 1;
        for (size_t i = 2; i < shapeX.size(); ++i) AREA *= (int)shapeX[i];

        FloatTensor Y(shapeX, Device::GPU);
        scale2d_forward_kernel<<<grid(N * C * AREA), nThreads>>>(N, C, AREA, X.data(), scale.data(), Y.data());
        CUDA_CHECK(cudaGetLastError());
        return Y;
    }


__global__ void scale2d_backward_kernel(
    const int N, const int C,
    const int AREA, const float *X, 
    const float *scale, const float *dY, 
    float *dX, float * dscale) {
        const int size = N * C * AREA;
        CUDA_KERNEL_LOOP(i, size) {
            const int c = i / AREA;
            dX[i] = dY[i] * scale[c];
            atomicAdd(&dscale[c], dY[i] * X[i]);
        }
    }


std::vector<FloatTensor> scale2d_backward(
    FloatTensor &X, FloatTensor &scale,
    FloatTensor &dY) {
        std::vector<size_t> shapeX = X.shape();
        if (X.shape().size() < 3) 
            throw std::length_error("MeanPool: input must have at least 3 dims.");
        const int N = shapeX[0];
        const int C = shapeX[1];
        int AREA = 1;
        for (size_t i = 2; i < shapeX.size(); ++i) AREA *= (int)shapeX[i];

        FloatTensor dX(shapeX, Device::GPU);
        FloatTensor dscale(scale.shape(), Device::GPU, 1);
        scale2d_backward_kernel<<<grid(N * C * AREA), nThreads>>>(
            N, C, AREA, X.data(), scale.data(), dY.data(), dX.data(), dscale.data());
        CUDA_CHECK(cudaGetLastError());
        return {dX, dscale};
    }