#pragma once

#include <stdio.h>
#include <string.h>
#include <cmath>
#include <vector>
#include <memory>
#include <stdexcept>
#include <cuda.h>
#include <cuda_runtime.h>
#include <pybind11/numpy.h> 


#define ll long long
#define nThreads 512
#define Ceil(a, b) (((a) + (b) - 1) / (b))
#define grid(n) Ceil(n, nThreads)


#define CUDA_CHECK(expr) do {                                          \
    cudaError_t _err = (expr);                                         \
    if (_err != cudaSuccess) {                                         \
        fprintf(stderr, "CUDA error %s:%d: %s\n",                      \
                __FILE__, __LINE__, cudaGetErrorString(_err));         \
        throw std::runtime_error(cudaGetErrorString(_err));            \
    }                                                                  \
} while (0)


#define CUDA_KERNEL_LOOP(i, n)                                 \
    for (ll i = blockIdx.x * blockDim.x + threadIdx.x;         \
         i < (n);                                              \
         i += blockDim.x * gridDim.x)


enum class Device {
    CPU,
    GPU
};


template <typename T>       // fit for different variable type.
class Storage {
private:
    Device device_;
    size_t size_;
    std::shared_ptr<T[]> data_;
public:
    Storage(size_t size, Device device, bool zero_init = false): device_(device), size_(size) {
        if (size > SIZE_MAX / sizeof(T)) throw std::length_error("Storage: size overflow.");

        if (device_ == Device::CPU) {
            data_ = std::shared_ptr<T[]>(new T[size_](), [](T* p) { delete[] p; });
        } else if (device == Device::GPU) {
            T* d = nullptr;
            if (size > 0) { 
                CUDA_CHECK(cudaMalloc(reinterpret_cast<void**>(&d), size_ * sizeof(T)));
                if (zero_init) CUDA_CHECK(cudaMemset(d, 0, size_ * sizeof(T)));     // just allocate the space unless zero_init needed to reduce time consumption.
            }
            data_ = std::shared_ptr<T[]>(d, [](T* p) { if (p) cudaFree(p); });
        } else {
            throw std::runtime_error("Storage: unsupported device type.");
        }
    }

    T *data() {
        return data_.get();
    }

    size_t size() const {
        return size_;
    }

    size_t memory() const {
        return size_ * sizeof(T);
    }

    Device device() const{
        return device_;
    }
};

template <typename T>
class Tensor {
private:
    std::shared_ptr<Storage<T>> storage_;
    std::vector<size_t> shape_;
    size_t size_;
    
    size_t cal_size() const {
        size_t s = 1;
        for (auto &d: shape_) {
            if(d > 0 && s > SIZE_MAX / d) throw std::length_error("Tensor: size overflow.");
            s *= d;
        }
        return s;
    }

public:
    Tensor(const std::vector<size_t>& shape, Device device, bool zero_init = false): shape_(shape) {
        size_ = cal_size();
        storage_ = std::make_shared<Storage<T>>(size_, device, zero_init);
    }

    ~Tensor() = default;

    Device device() const {
        return storage_->device();
    }

    const std::vector<size_t>& shape() const {
        return shape_;
    }

    size_t size() const {
        return size_;
    }

    void reshape(const std::vector<size_t> new_shape) {
        size_t new_size = 1;
        for (size_t d: new_shape) {
            if (d <= 0) throw std::length_error("Tensor reshape: invalid shape.");
            new_size *= d;
        }
        if (new_size != size_) throw std::length_error("Tensor reshape: invalid shape.");
        shape_ = new_shape;
    }

    void set_data(const T *d, size_t d_size, Device d_device) {
        if (d_size != size_) throw std::invalid_argument("Tensor: size mismatch.");
        if (size_ == 0) return;

        T* dst = storage_->data();
        const size_t nbytes = size_ * sizeof(T);

        if (device() == Device::CPU) {
            if (d_device == Device::CPU) std::memcpy(dst, d, nbytes);
            else CUDA_CHECK(cudaMemcpy(dst, d, nbytes, cudaMemcpyDeviceToHost));
        }
        else {
            if (d_device == Device::CPU) CUDA_CHECK(cudaMemcpy(dst, d, nbytes, cudaMemcpyHostToDevice));
            else CUDA_CHECK(cudaMemcpy(dst, d, nbytes, cudaMemcpyDeviceToDevice));
        }
    }

    Tensor cpu() const {
        if(storage_->device() == Device::CPU) {
            return *this;
        }
        
        Tensor t(shape_, Device::CPU);
        CUDA_CHECK(cudaMemcpy(t.storage_->data(), storage_->data(),
                    size_ * sizeof(T), cudaMemcpyDeviceToHost));
        return t;
    }

    Tensor gpu() const {
        if(storage_->device() == Device::GPU) {
            return *this;
        }

        Tensor t(shape_, Device::GPU);
        CUDA_CHECK(cudaMemcpy(t.storage_->data(), storage_->data(),
                    size_ * sizeof(T), cudaMemcpyHostToDevice));
        return t;
    }

    T* data() {
        return storage_->data();
    }

    const T* data() const {
        return storage_->data();
    }

    void print_data() {
        Tensor<T> host = this->cpu();
        const T *p = host.data();
        for (size_t i = 0; i < size_; ++i) {
            if constexpr (std::is_integral_v<T>) printf("%lld\n", (long long)p[i]);
            else printf("%.4f\n", (double)p[i]);
        }
    }
};


using FloatTensor = Tensor<float>;
using IntTensor = Tensor<int>;