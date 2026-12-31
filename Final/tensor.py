import numpy as np
from typing import List, Optional, Tuple, Union
from ops import Op, Value, compute_gradient
import assets.compiled.mytensor as mt


class Tensor(Value):
    def __init__(self, array, *, device = mt.Device.GPU, requires_grad=True, **kwargs):
        if isinstance(array, Tensor):
            if device is None:
                device = array.device
            if device == array.device:
                cached_data = array.realize_cached_data()
            else:
                cached_data = Tensor._array(array.numpy(), device=device)
        else:
            device = device if device else mt.Device.CPU
            cached_data = Tensor._array(array, device=device)

        self._init(None, [], cached_data = cached_data, requires_grad = requires_grad)
        self.grad = None,
        self.m = None,
        self.v = None 

    @classmethod
    def _FloatTensor(cls, ft):
        t = cls.__new__(cls)
        t._init(None, [], cached_data=ft, requires_grad=True)
        return t

    @staticmethod
    def _array(arr, device):
        if isinstance(arr, mt.FloatTensor):
            return arr
        return mt.assign_float(
            np.ascontiguousarray(arr, dtype=np.float32), mt.Device.GPU)

    @staticmethod
    def make_from_op(op: Op, inputs: List["Value"]):
        tensor = Tensor.__new__(Tensor)
        tensor._init(op, inputs)
        if not tensor.requires_grad:
            return tensor.detach()
        tensor.realize_cached_data()
        return tensor

    @staticmethod
    def make_const(data, requires_grad=False):
        tensor = Tensor.__new__(Tensor)
        tensor._init(
            None,
            [],
            cached_data=data
            if not isinstance(data, Tensor)
            else data.realize_cached_data(),
            requires_grad=requires_grad,
        )
        return tensor

    @property
    def data(self):
        return self.detach()

    @data.setter
    def data(self, value):
        assert isinstance(value, Tensor)
        self.cached_data = value.realize_cached_data()

    def detach(self):
        return Tensor.make_const(self.realize_cached_data())

    @property
    def shape(self):
        data = self.realize_cached_data()
        if isinstance(data, float):
            return ()
        return tuple(data.shape()) 

    @property
    def device(self):
        return self.realize_cached_data.device()

    def backward(self, out_grad = None):
        if out_grad is None:
            out_grad = Tensor._FloatTensor(
                mt.assign_float(np.array(1.0, np.float32), mt.Device.GPU))
        compute_gradient(self, out_grad)
        

    def __repr__(self):
        return "Tensor(" + str(self.numpy()) + ")"

    def __str__(self):
        return self.numpy().__str__()

    def numpy(self):
        data = self.realize_cached_data()
        if isinstance(data, mt.FloatTensor):
            return mt.to_np_float(data)
        return data


    def __add__(self, other):
        if isinstance(other, Tensor):
            return EWiseAdd()(self, other)
        elif other == 0:
            return self
        else:
            return AddScalar(other)(self)

    def __mul__(self, other):
        if isinstance(other, Tensor):
            return EWiseMul()(self, other)
        else:
            return MulScalar(other)(self)

    def __pow__(self, other):
        if isinstance(other, Tensor):
            return EWisePow()(self, other)
        else:
            return PowerScalar(other)(self)

    def __sub__(self, other):
        if isinstance(other, Tensor):
            return EWiseAdd()(self, Negate()(other))
        else:
            return AddScalar(-other)(self)

    def __truediv__(self, other):
        if isinstance(other, Tensor):
            return EWiseDiv()(self, other)
        else:
            return DivScalar(other)(self)

    def __matmul__(self, other):
        return MatMul()(self, other)

    def matmul(self, other):
        return MatMul()(self, other)

    def sum(self, axes=None):
        return Summation(axes)(self)

    def broadcast_to(self, shape):
        return BroadcastTo(shape)(self)

    def reshape(self, shape):
        return Reshape(shape)(self)

    def __neg__(self):
        return Negate()(self)

    def transpose(self, axes=None):
        return Transpose(axes)(self)

    __radd__ = __add__
    __rmul__ = __mul__
    __rsub__ = __sub__
    __rmatmul__ = __matmul__

class TensorOp(Op):
    def __call__(self, *args):
        tensor_cls = type(args[0])
        return tensor_cls.make_from_op(self, args)


def _sum_to(grad, shape):
    shape = tuple(shape)
    gshape = tuple(grad.shape() if callable(grad.shape) else grad.shape)
    extra = len(gshape) - len(shape)
    axes = tuple(range(extra)) + tuple(
        extra + i for i, s in enumerate(shape) if s == 1 and gshape[extra + i] != 1
    )
    grad = summation(grad, axes = axes) if axes else grad
    return reshape(grad, shape) if grad.shape != shape else grad


class EWiseAdd(TensorOp):
    def compute(self, a, b):
        return mt.tensorAdd(a, b)

    def gradient(self, out_grad, node):
        if not isinstance(node.inputs[0], Tensor) or not isinstance(
            node.inputs[1], Tensor
        ):
            raise ValueError("Both inputs must be tensors.") 
        return _sum_to(out_grad, node.inputs[0].shape), _sum_to(out_grad, node.inputs[1].shape)

def add(a, b):
    return EWiseAdd()(a, b)


class AddScalar(TensorOp):
    def __init__(self, scalar):
        self.scalar = scalar

    def compute(self, a):
        return mt.addScalar(a, self.scalar)

    def gradient(self, out_grad, node):
        return out_grad

def add_scalar(a, scalar):
    return AddScalar(scalar)(a)


class EWiseMul(TensorOp):
    def compute(self, a, b):
        return mt.ewiseMul(a, b)

    def gradient(self, out_grad, node):
        if not isinstance(node.inputs[0], Tensor) or not isinstance(
            node.inputs[1], Tensor
        ):
            raise ValueError("Both inputs must be tensors.")
        lhs, rhs = node.inputs
        return _sum_to(out_grad * rhs, lhs.shape), _sum_to(out_grad * lhs, rhs.shape)

def multiply(a, b):
    return EWiseMul()(a, b)


class MulScalar(TensorOp):
    def __init__(self, scalar):
        self.scalar = scalar

    def compute(self, a):
        return mt.mulScalar(a, self.scalar)

    def gradient(self, out_grad, node):
        return (out_grad * self.scalar,)

def mul_scalar(a, scalar):
    return MulScalar(scalar)(a)


class EWisePow(TensorOp):
    """逐点乘方"""

    def compute(self, a, b):
        return mt.Exp(mt.ewiseMul(b, mt.Log(a)))

    def gradient(self, out_grad, node):
        if not isinstance(node.inputs[0], Tensor) or not isinstance(
            node.inputs[1], Tensor
        ):
            raise ValueError("Both inputs must be tensors.")

        a, b = node.inputs[0], node.inputs[1]
        grad_a = out_grad * b * (a ** (b - 1))
        grad_b = out_grad * (a**b) * log(a)
        return _sum_to(grad_a, a.shape), _sum_to(grad_b, b.shape)

def power(a, b):
    return EWisePow()(a, b)


class PowerScalar(TensorOp):
    """逐点乘方，用标量做指数"""

    def __init__(self, scalar: int):
        self.scalar = scalar

    def compute(self, a): 
        return mt.Exp(mt.mulScalar(mt.Log(a), float(self.scalar)))

    def gradient(self, out_grad, node): 
        return out_grad * self.scalar * power_scalar(node.inputs[0], (self.scalar - 1))    

def power_scalar(a, scalar):
    return PowerScalar(scalar)(a)


class EWiseDiv(TensorOp):
    """逐点相除"""

    def compute(self, a, b): 
        return  mt.ewiseDiv(a, b)
        
    def gradient(self, out_grad, node): 
        if not isinstance(node.inputs[0], Tensor) or not isinstance(
            node.inputs[1], Tensor
        ):
            raise ValueError("Both inputs must be tensors.") 
        a, b = node.inputs[0], node.inputs[1]
        grad_a = out_grad * 1 / b
        grad_b = out_grad * (-a) / b ** 2
        return _sum_to(grad_a, a.shape), _sum_to(grad_b, b.shape)

def divide(a, b):
    return EWiseDiv()(a, b)


class DivScalar(TensorOp):
    def __init__(self, scalar):
        self.scalar = scalar

    def compute(self, a): 
        return mt.mulScalar(a, 1.0 / self.scalar)    

    def gradient(self, out_grad, node): 
        return out_grad / self.scalar

def divide_scalar(a, scalar):
    return DivScalar(scalar)(a)


class Transpose(TensorOp):
    def __init__(self, axes: Optional[tuple] = None):
        self.axes = axes

    def compute(self, a): 
        axes = self.axes
        if axes is None:
            axes = len(a.shape()) - 1, len(a.shape()) - 2
        perm = list(range(len(a.shape())))
        perm[axes[0]], perm[axes[1]] = perm[axes[1]], perm[axes[0]]
        return np.transpose(a, perm)      

    def gradient(self, out_grad, node): 
        return transpose(out_grad, self.axes)

def transpose(a, axes=None):
    return Transpose(axes)(a)


def _resolve_shape(shape, size):
    shape = list(shape) if isinstance(shape, (tuple, list)) else [shape]
    shape = [int(s) for s in shape]
    if -1 in shape:
        if shape.count(-1) > 1:
            raise ValueError("Only one dimension can be -1 in reshape.")
        known = 1
        for s in shape:
            if s != -1:
                known *= s
        shape[shape.index(-1)] = size // known
    return tuple(shape)


class Reshape(TensorOp):
    def __init__(self, shape):
        self.shape = shape

    def compute(self, a): 
        b = mt.mulScalar(a, 1.0)
        b.reshape(_resolve_shape(self.shape, b.size()))
        return b

    def gradient(self, out_grad, node): 
        shape = node.inputs[0].shape
        b = mt.mulScalar(out_grad.realize_cached_data(), 1.0)
        b.reshape(_resolve_shape(shape, b.size()))
        return Tensor._FloatTensor(b)    

def reshape(a, shape):
    return Reshape(shape)(a)


class BroadcastTo(TensorOp):
    def __init__(self, shape):
        self.shape = shape

    def compute(self, a): 
        return np.broadcast_to(a, self.shape)       

    def gradient(self, out_grad, node): 
        input_shape = node.inputs[0].shape
        node_shape = self.shape
        ext = len(node_shape) - len(input_shape)
        axes = tuple(range(ext)) + tuple(axis + ext for axis, s in enumerate(input_shape) if s == 1 and node_shape[axis + ext] != 1)
        grad = summation(out_grad, axes) if axes else out_grad
        return reshape(grad, input_shape)

def broadcast_to(a, shape):
    return BroadcastTo(shape)(a)


class Summation(TensorOp):
    def __init__(self, axes: Optional[tuple] = None):
        self.axes = axes

    def compute(self, a): 
        return a.sum(axis = self.axes)     

    def gradient(self, out_grad, node): 
        input_shape = node.inputs[0].shape
        axes = self.axes
        if axes is None:
            axes = tuple(range(len(input_shape)))
        if isinstance(axes, int):
            axes = (axes,)
        node_shape = list(input_shape)
        for axis in axes:
            node_shape[axis] = 1
        return broadcast_to(reshape(out_grad, node_shape), input_shape)

def summation(a, axes=None):
    return Summation(axes)(a)


class MatMul(TensorOp):
    def compute(self, a, b): 
        return mt.matmul(a, b)
        
    def gradient(self, out_grad, node): 
        a = node.inputs[0].realize_cached_data()
        b = node.inputs[1].realize_cached_data()
        g = out_grad.realize_cached_data()
        a_grad = Tensor._FloatTensor(mt.matmul(g, b, False, True, 1.0))
        b_grad = Tensor._FloatTensor(mt.matmul(a, g, True, False, 1.0))
        return a_grad, b_grad        

def matmul(a, b):
    return MatMul()(a, b)


class Negate(TensorOp):
    def compute(self, a): 
        return mt.mulScalar(a, -1.0)

    def gradient(self, out_grad, node): 
        return -out_grad

def negate(a):
    return Negate()(a)


class Log(TensorOp):
    def compute(self, a): 
        return mt.Log(a)    

    def gradient(self, out_grad, node): 
        return (out_grad / node.inputs[0],)

def log(a):
    return Log()(a)


class Exp(TensorOp):
    def compute(self, a): 
        return mt.Exp(a);      

    def gradient(self, out_grad, node):
        return (out_grad * node,)

def exp(a):
    return Exp()(a)


class ReLU(TensorOp):
    def compute(self, x): 
        return mt.relu_forward(x)  

    def gradient(self, out_grad, node):
        x = node.inputs[0].realize_cached_data()
        g = out_grad.realize_cached_data()
        return Tensor._FloatTensor(mt.relu_backward(x, g))

def relu(a):
    return ReLU()(a)


class Sigmoid(TensorOp):
    def compute(self, x):
        return mt.sigmoid_forward(x)

    def gradient(self, out_grad, node): 
        x = node.inputs[0].realize_cached_data()
        g = out_grad.realize_cached_data()
        return Tensor._FloatTensor(mt.sigmoid_backward(x, g))

def sigmoid(a):
    return Sigmoid()(a)


class Conv2d(TensorOp):
    def __init__(self, sh = 1, sw = 1, mode = 'zero'):
        self.sh, self.sw = sh, sw
        self.mode = mode

    def compute(self, X, W, b):
        return mt.conv_forward(X, W, b, self.sh, self.sw, self.mode)
    
    def gradient(self, out_grad, node):
        a, w = node.inputs[0].realize_cached_data(), node.inputs[1].realize_cached_data()
        g = out_grad.realize_cached_data()
        dX, dW, db = mt.conv_backward(a, w, g, self.sh, self.sw, self.mode)
        return (Tensor._FloatTensor(dX), Tensor._FloatTensor(dW), Tensor._FloatTensor(db))

def conv2d(X, W, b, sh, sw, mode = 'zero'):
    return Conv2d(sh, sw, mode)(X, W, b)


class Conv2dNoBias(TensorOp):
    def __init__(self, sh = 1, sw = 1, mode = 'zero'):
        self.sh, self.sw = sh, sw
        self.mode = mode

    def compute(self, X, W):
        return mt.conv_forward_no_bias(X, W, self.sh, self.sw, self.mode)
    
    def gradient(self, out_grad, node):
        a, w = node.inputs[0].realize_cached_data(), node.inputs[1].realize_cached_data()
        g = out_grad.realize_cached_data()
        dX, dW = mt.conv_backward_no_bias(a, w, g, self.sh, self.sw, self.mode)
        return (Tensor._FloatTensor(dX), Tensor._FloatTensor(dW))

def conv2dNoBias(X, W, sh, sw, mode = 'zero'):
    return Conv2dNoBias(sh, sw, mode)(X, W)


class MaxPool2d(TensorOp):
    def __init__(self, kh = 2, kw = 2, sh = 2, sw = 2, ph = 0, pw = 0):
        self.kh, self.kw = kh, kw
        self.sh, self.sw = sh, sw
        self.ph, self.pw = ph, pw
        self.mask = None

    def compute(self, X):
        out, mask = mt.max_pool_forward(X, self.kh, self.kw, self.sh, self.sw, self.ph, self.pw)
        self.mask = mask
        return out

    def gradient(self, out_grad, node):
        X = node.inputs[0].realize_cached_data()
        g = out_grad.realize_cached_data()
        return Tensor._FloatTensor(mt.max_pool_backward(X, g, self.mask, self.kh, self.kw, self.sh, self.sw, self.ph, self.pw))

def maxpool2d(X, kh = 2, kw = 2, sh = 2, sw = 2, ph = 0, pw = 0):
    return MaxPool2d(kh, kw, sh, sw, ph, pw)(X)


class GAPool2d(TensorOp):
    def compute(self, X):
        return mt.ga_pool_forward(X)

    def gradient(self, out_grad, node):
        X = node.inputs[0].realize_cached_data()
        g = out_grad.realize_cached_data()
        return Tensor._FloatTensor(mt.ga_pool_backward(X, g))

def gapool2d(X):
    return GAPool2d()(X)


class Linear(TensorOp):
    def compute(self, X, w, b):
        return mt.fc_forward(X, w, b)

    def gradient(self, out_grad, node):
        X, W = node.inputs[0].realize_cached_data(), node.inputs[1].realize_cached_data()
        g = out_grad.realize_cached_data()
        dX, dW, db = mt.fc_backward(X, W, g)
        return (Tensor._FloatTensor(dX), Tensor._FloatTensor(dW), Tensor._FloatTensor(db))

def linear(a, w, b):
    return Linear()(a, w, b)


class CrossEntropyLoss(TensorOp):
    def __init__(self, tags):
        self.tags = tags
        self.P = None

    def compute(self, a):
        self.P = mt.softmax_forward(a)
        return mt.ce_loss(self.P, self.tags)

    def gradient(self, out_grad, node):
        return Tensor._FloatTensor(mt.ce_backward(self.P, self.tags))

def celoss(a, tags):
    return CrossEntropyLoss(tags)(a)


class BatchNorm(TensorOp):
    def __init__(self, training, running_mean, running_var, eps = 1e-5):
        self.training = training
        self.eps = eps
        self.running_mean = running_mean
        self.running_var = running_var
        self.save_mean = None
        self.save_invstd = None

    def compute(self, X, gamma, beta):
        if self.training:
            out, self.save_mean, self.save_invstd = mt.bn_train_forward(X, gamma, beta, self.eps)
            return out
        return mt.bn_eval_forward(X, gamma, beta, self.running_mean, self.running_var, self.eps)

    def gradient(self, out_grad, node):
        X = node.inputs[0].realize_cached_data()
        gamma = node.inputs[1].realize_cached_data()
        g = out_grad.realize_cached_data()
        if self.training:
            dX, dgamma, dbeta = mt.bn_train_backward(X, gamma, self.save_mean, self.save_invstd, g)
        else:
            dX, dgamma, dbeta = mt.bn_eval_backward(X, gamma, self.running_mean, self.running_var, g, self.eps)
        return (Tensor._FloatTensor(dX), Tensor._FloatTensor(dgamma), Tensor._FloatTensor(dbeta))

def batchnorm(x, gamma, beta, running_mean, running_var, training = True, momentum = 0.1, eps = 1e-5):
    op = BatchNorm(training, running_mean, running_var, eps)
    out = op(x, gamma, beta)
    if training:
        M = float(x.shape[0])
        for s in x.shape[2:]:
            M *= s
        mt.bn_update_running(running_mean, running_var, op.save_mean, op.save_invstd, momentum, M, eps)
    return out


class LayerNorm(TensorOp):
    def __init__(self, eps):
        self.eps = eps
        self.mean = None
        self.invstd = None

    def compute(self, X, gamma, beta):
        out, self.mean, self.invstd = mt.ln_forward(X, gamma, beta, self.eps)
        return out

    def gradient(self, out_grad, node):
        X = node.inputs[0].realize_cached_data()
        gamma = node.inputs[1].realize_cached_data()
        g = out_grad.realize_cached_data()
        dX, dgamma, dbeta = mt.ln_backward(X, gamma, self.mean, self.invstd, g)
        return (Tensor._FloatTensor(dX), Tensor._FloatTensor(dgamma), Tensor._FloatTensor(dbeta))

def layernorm(x, gamma, beta, eps = 1e-5):
    return LayerNorm(eps)(x, gamma, beta)


class Scale2d(TensorOp):
    def compute(self, X, scale):
        return mt.scale2d_forward(X, scale)

    def gradient(self, out_grad, node):
        X = node.inputs[0].realize_cached_data()
        scale = node.inputs[1].realize_cached_data()
        g = out_grad.realize_cached_data()
        dX, dscale =  mt.scale2d_backward(X, scale, g)
        return (Tensor._FloatTensor(dX), Tensor._FloatTensor(dscale))

def scale2d(x, scale):
    return Scale2d()(x, scale)