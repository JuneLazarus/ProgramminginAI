#pragma once

#include <stdio.h>
#include <string.h>
#include <string>
#include <cmath>
#include <climits>
#include <memory>
#include <stdexcept>
#include <cuda.h>
#include <cuda_runtime.h>
#include <cublas_v2.h>
#include <curand.h>
#include <pybind11/pybind11.h>
#include <tensor.h>


extern cublasHandle_t g_cublas;


const char* cublasGetErrorString(cublasStatus_t status);


#define CUBLAS_CHECK(expr) do {                                          \
    cublasStatus_t _err = (expr);                                        \
    if (_err != CUBLAS_STATUS_SUCCESS) {                                 \
        fprintf(stderr, "CUBLAS error %s:%d: %s\n",                      \
                __FILE__, __LINE__, cublasGetErrorString(_err));         \
        throw std::runtime_error(cublasGetErrorString(_err));            \
    }                                                                    \
} while (0)


#define CURAND_CHECK(expr)                                          \
    do {                                                            \
        curandStatus_t _e = (expr);                                 \
        if (_e != CURAND_STATUS_SUCCESS) {                          \
            fprintf(stderr, "CURAND %d: %d\n", __LINE__, (int)_e);  \
            throw std::runtime_error("curand error");               \
        }                                                           \
    } while (0)


float *alloc(const int SIZE);


int *alloc_int(const int size);


void get_ones(float* p, int n);


void gemmRowMajor( // n * k @ k * m
    bool transA, bool transB, //
    int n, int k, int m, 
    const float *A, const float *B, float *C,
    const float alpha = 1.0f, const float beta = 0.0f);


FloatTensor matmul(FloatTensor &A, FloatTensor &B, 
    const bool transA, const bool transB, const float alpha);
    
    
FloatTensor ewiseMul(
    FloatTensor &A, FloatTensor &B,
    const float alpha);
    
    
FloatTensor ewiseDiv(
    FloatTensor &A, FloatTensor &B,
    const float alpha);


FloatTensor mulScalar(
    FloatTensor &A, const float scalar);


FloatTensor addScalar(
    FloatTensor &A, const float scalar);


FloatTensor tensorAdd(
    FloatTensor &A, FloatTensor &B,
    const float beta = 1.0f, const float alpha = 1.0f);


FloatTensor tensorSub(
    FloatTensor &A, FloatTensor &B,
    const float beta = 1.0f, const float alpha = 1.0f);


void inplaceAdd(
    FloatTensor &A, FloatTensor &B,
    const float beta);


void inplaceSub(
    FloatTensor &A, FloatTensor &B,
    const float beta);


FloatTensor Log(FloatTensor &A);


FloatTensor Exp(FloatTensor &A);


FloatTensor conv_forward(
    const FloatTensor &X, // X(N * C_in * h * w)
    const FloatTensor &W, // W(C_out * C_in * kernel_h * kernel_w)
    const FloatTensor &b, // b(C_out)
    const int stride_h, const int stride_w,
    const std::string mode = "zero");


FloatTensor conv_forward_no_bias(
    const FloatTensor &X, // X(N * C_in * h * w)
    const FloatTensor &W, // W(C_out * C_in * kernel_h * kernel_w)
    const int stride_h, const int stride_w,
    const std::string mode = "zero");
    

std::vector<FloatTensor> conv_backward(
    const FloatTensor &X, // X(N * C_in * h * w)
    const FloatTensor &W, // W(C_out * C_in * kernel_h * kernel_w)
    const FloatTensor &dY, // dY(N * C_out * out_h * out_w)
    const int stride_h, const int stride_w,
    const std::string mode = "zero");
    

std::vector<FloatTensor> conv_backward_no_bias(
    const FloatTensor &X, // X(N * C_in * h * w)
    const FloatTensor &W, // W(C_out * C_in * kernel_h * kernel_w)
    const FloatTensor &dY, // dY(N * C_out * out_h * out_w)
    const int stride_h, const int stride_w,
    const std::string mode = "zero");


std::pair<FloatTensor, IntTensor> max_pool_forward(
    const FloatTensor &X_tensor, // X(N * C * h * w)
    const int kernel_h, const int kernel_w,
    const int stride_h, const int stride_w,
    const int pad_h, const int pad_w);


FloatTensor max_pool_backward(
    const FloatTensor &X_tensor, // dX(N * C * h * w)
    const FloatTensor &dout_tensor, // dout(N * C * h * w)
    const IntTensor &mask_tensor, // mask(N * c * out_h * out_w)
    const int kernel_h, const int kernel_w,
    const int stride_h, const int stride_w,
    const int pad_h, const int pad_w);


FloatTensor fc_forward(
    const FloatTensor &X_tensor, // X(N * C * h * w) -> (N * C_in)
    const FloatTensor &W_tensor, // W(C_out * C_in)
    const FloatTensor &b_tensor);

    
std::vector<FloatTensor> fc_backward(
    const FloatTensor &X_tensor,
    const FloatTensor &W_tensor,
    const FloatTensor &dY_tensor);


FloatTensor softmax_forward(
    const FloatTensor &X_tensor);


float cross_entropy_loss(
    const FloatTensor &P_tensor,
    const IntTensor &tags_tensor);


FloatTensor cross_entropy_backward(
    const FloatTensor &P_tensor,
    const IntTensor &tags_tensor);


FloatTensor relu_forward(
    const FloatTensor x_tensor);


FloatTensor relu_backward(
    const FloatTensor x_tensor,
    const FloatTensor grad_tensor);


FloatTensor sigmoid_forward(
    const FloatTensor x_tensor);

    
FloatTensor sigmoid_backward(
    const FloatTensor x_tensor,
    const FloatTensor grad_tensor);


void sgd_update(
    FloatTensor &A, FloatTensor &grad,
    FloatTensor &v, const float lr, const float beta);


void adam_update(
    FloatTensor &A, FloatTensor &grad, 
    FloatTensor &m, FloatTensor &v,
    const float ub1, const float ub2, const float lr, 
    const float b1, const float b2, const float eps);


std::vector<FloatTensor> bn_train_forward(
    const FloatTensor &X, const FloatTensor &gamma, 
    const FloatTensor &beta, const float eps = 1e-5f);


FloatTensor bn_eval_forward(
    const FloatTensor &X, const FloatTensor &gamma, const FloatTensor &beta,
    const FloatTensor &running_mean, const FloatTensor &running_var,
    const float eps = 1e-5f);
    

void bn_update_running(
    FloatTensor &running_mean, FloatTensor &running_var,
    const FloatTensor &save_mean, const FloatTensor &save_invstd,
    const float momentum, const float M, const float eps = 1e-5f);


std::vector<FloatTensor> bn_train_backward(
    const FloatTensor &X, const FloatTensor &gamma,
    const FloatTensor &save_mean, const FloatTensor &save_invstd,
    const FloatTensor &dY);


std::vector<FloatTensor> bn_eval_backward(
    const FloatTensor &X, const FloatTensor &gamma,
    const FloatTensor &running_mean, const FloatTensor &running_var,
    const FloatTensor &dY, const float eps = 1e-5f);


std::vector<FloatTensor> ln_forward(
    const FloatTensor &X, const FloatTensor &gamma, 
    const FloatTensor &beta, const float eps = 1e-5f);


std::vector<FloatTensor> ln_backward(
    const FloatTensor &X, const FloatTensor &gamma,
    const FloatTensor &mean, const FloatTensor &invstd,
    const FloatTensor &dY);


FloatTensor ga_pool_forward(
    FloatTensor &X);


FloatTensor ga_pool_backward(
    FloatTensor &X, FloatTensor &dY);


FloatTensor scale2d_forward(
    FloatTensor &X, FloatTensor &scale);


std::vector<FloatTensor> scale2d_backward(
    FloatTensor &X, FloatTensor &scale,
    FloatTensor &dY);