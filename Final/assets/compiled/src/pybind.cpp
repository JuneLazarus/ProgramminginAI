#include "tensor.h"
#include "convolution_layers.h"
#include <pybind11/pybind11.h>
#include <pybind11/numpy.h>
#include <pybind11/stl.h>

namespace py = pybind11;


template <typename T>
static py::array_t<T> to_npy(const Tensor<T> &t) {
    Tensor<T> host = t.cpu();
    std::vector<py::ssize_t> shape(t.shape().begin(), t.shape().end());
    py::array_t<T> arr(shape);
    std::memcpy(arr.mutable_data(), host.data(), t.size() * sizeof(T));
    return arr;    
}


template <typename T>
static Tensor<T> assign_data(py::array_t<T, py::array::c_style | py::array::forcecast> arr, Device d) {
        auto buf = arr.request();
        std::vector<size_t> shape(buf.ndim);
        for (int i = 0; i < buf.ndim; ++i)
            shape[i] = static_cast<size_t>(buf.shape[i]);
        size_t n = 1;
        for (auto s : shape) n *= s;
        Tensor<T> t(shape, d);
        t.set_data(static_cast<const T*>(buf.ptr), n, Device::CPU);
        return t;
    }


  PYBIND11_MODULE(mytensor, m) {
    py::enum_<Device>(m, "Device")
    .value("CPU", Device::CPU)
    .value("GPU", Device::GPU)
    .export_values();

    py::class_<FloatTensor>(m, "FloatTensor")
    .def(py::init<const std::vector<size_t>&, Device>())
    .def("shape", &FloatTensor::shape)
    .def("size", &FloatTensor::size)
    .def("reshape", &FloatTensor::reshape)
    .def("device", &FloatTensor::device)
    .def("cpu", &FloatTensor::cpu)
    .def("gpu", &FloatTensor::gpu)
    .def("print_data", &FloatTensor::print_data);

    py::class_<IntTensor>(m, "IntTensor")
    .def(py::init<const std::vector<size_t>&, Device>())
    .def("shape", &IntTensor::shape)
    .def("size", &IntTensor::size)
    .def("reshape", &IntTensor::reshape)
    .def("device", &IntTensor::device)
    .def("cpu", &IntTensor::cpu)
    .def("gpu", &IntTensor::gpu)
    .def("print_data", &IntTensor::print_data);
    
    m.def("to_np_float", &to_npy<float>);
    m.def("to_np_int", &to_npy<int>);
    
    m.def("assign_float", &assign_data<float>);
    m.def("assign_int", &assign_data<int>);
    
    m.def("matmul", &matmul,
        py::arg("A"), py::arg("B"),
        py::arg("transA") = 0, py::arg("transB") = 0,
        py::arg("alpha") = 1.0f);

    m.def("ewiseMul", &ewiseMul,
        py::arg("A"), py::arg("B"),
        py::arg("alpha") = 1.0f);

    m.def("ewiseDiv", &ewiseDiv,
        py::arg("A"), py::arg("B"),
        py::arg("alpha") = 1.0f);

    m.def("mulScalar", &mulScalar);

    m.def("addScalar", &addScalar);

    m.def("tensorAdd", &tensorAdd,
        py::arg("A"), py::arg("B"),
        py::arg("beta") = 1.0f,
        py::arg("alpha") = 1.0f);

    m.def("tensorSub", &tensorSub,
        py::arg("A"), py::arg("B"),
        py::arg("beta") = 1.0f,
        py::arg("alpha") = 1.0f);

    m.def("inplaceAdd", &inplaceAdd,
        py::arg("A"), py::arg("B"),
        py::arg("beta") = 1.0f);

    m.def("inplaceSub", &inplaceSub,
        py::arg("A"), py::arg("B"),
        py::arg("beta") = 1.0f);

    m.def("Log", &Log);

    m.def("Exp", &Exp);
    
    m.def("conv_forward", &conv_forward,
        py::arg("X_tensor"),
        py::arg("W_tensor"),
        py::arg("b_tensor"),
        py::arg("stride_h") = 1,
        py::arg("stride_w") = 1,
        py::arg("mode") = "zero");
    
    m.def("conv_forward_no_bias", &conv_forward_no_bias,
        py::arg("X_tensor"),
        py::arg("W_tensor"),
        py::arg("stride_h") = 1,
        py::arg("stride_w") = 1,
        py::arg("mode") = "zero");

    m.def("conv_backward", &conv_backward,
        py::arg("X_tensor"),
        py::arg("W_tensor"),
        py::arg("dY_tensor"),
        py::arg("stride_h") = 1,
        py::arg("stride_w") = 1,
        py::arg("mode") = "zero");

    m.def("conv_backward_no_bias", &conv_backward_no_bias,
        py::arg("X_tensor"),
        py::arg("W_tensor"),
        py::arg("dY_tensor"),
        py::arg("stride_h") = 1,
        py::arg("stride_w") = 1,
        py::arg("mode") = "zero");

    m.def("max_pool_forward", &max_pool_forward,
        py::arg("X_tensor"),
        py::arg("kernel_h") = 2,
        py::arg("kernel_w") = 2,
        py::arg("stride_h") = 2,
        py::arg("stride_w") = 2,
        py::arg("pad_h") = 0,
        py::arg("pad_w") = 0);

    m.def("max_pool_backward", &max_pool_backward,
        py::arg("X_tensor"),
        py::arg("dout_tensor"),
        py::arg("mask_tensor"),
        py::arg("kernel_h") = 2,
        py::arg("kernel_w") = 2,
        py::arg("stride_h") = 2,
        py::arg("stride_w") = 2,
        py::arg("pad_h") = 0,
        py::arg("pad_w") = 0);

    m.def("fc_forward", &fc_forward);
    m.def("fc_backward", &fc_backward);

    m.def("softmax_forward", &softmax_forward);
    m.def("ce_loss", &cross_entropy_loss);
    m.def("ce_backward", &cross_entropy_backward);

    m.def("relu_forward", &relu_forward);
    m.def("relu_backward", &relu_backward);

    m.def("sigmoid_forward", &sigmoid_forward);
    m.def("sigmoid_backward", &sigmoid_backward);

    m.def("sgd_update", &sgd_update,
        py::arg("A"), py::arg("grad"), py::arg("v"),
        py::arg("lr") = 0.005f,
        py::arg("beta") = 0.9f);

    m.def("adam_update", &adam_update,
        py::arg("A"), py::arg("grad"), 
        py::arg("m"), py::arg("v"),
        py::arg("ub1"), py::arg("ub2"),
        py::arg("lr") = 0.005f,
        py::arg("b1") = 0.9f, py::arg("b2") = 0.999f,
        py::arg("eps") = 1e-8f);

    m.def("bn_train_forward", &bn_train_forward,
        py::arg("X"), py::arg("gamma"), 
        py::arg("beta"), py::arg("eps") = 1e-5);

    m.def("bn_eval_forward", &bn_eval_forward,
        py::arg("X"), py::arg("gamma"), 
        py::arg("beta"), py::arg("running_mean"), 
        py::arg("running_var"), py::arg("eps") = 1e-5);

    m.def("bn_update_running", &bn_update_running,
        py::arg("running_mean"), py::arg("running_var"),
        py::arg("save_mean"), py::arg("save_invstd"),
        py::arg("momentum"), py::arg("M"),
        py::arg("eps") = 1e-5);

    m.def("bn_train_backward", &bn_train_backward,
        py::arg("X"), py::arg("gamma"),
        py::arg("save_mean"), py::arg("save_invstd"),
        py::arg("dY"));

    m.def("bn_eval_backward", &bn_eval_backward,
        py::arg("X"), py::arg("gamma"),
        py::arg("running_mean"), py::arg("running_var"),
        py::arg("dY"), py::arg("eps") = 1e-5f);

    m.def("ln_forward", &ln_forward,
    py::arg("X"), py::arg("gamma"),
    py::arg("beta"), py::arg("eps") = 1e-5f);

    m.def("ln_backward", &ln_backward,
    py::arg("X"), py::arg("gamma"),
    py::arg("mean"), py::arg("invstd"),
    py::arg("dY"));

    m.def("ga_pool_forward", &ga_pool_forward,
        py::arg("X"));

    m.def("ga_pool_backward", &ga_pool_backward,
        py::arg("X"), py::arg("dY"));

    m.def("scale2d_forward", &scale2d_forward,
        py::arg("X"), py::arg("scale"));

    m.def("scale2d_backward", &scale2d_backward,
        py::arg("X"), py::arg("scale"),
        py::arg("dY"));
}