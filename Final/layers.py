from tensor import *
import pickle
import os

# ================================================================================================ #
# Utils
# ================================================================================================ #

def tensor_float(x):
    return Tensor(x)


def tensor_int(x):
    return mt.assign_int(x, mt.Device.GPU)


def collect_bn_buffers(layers):

    def iter_modules(layers):
        for l in layers:
            yield l
            if isinstance(l, ResidualBlock):
                yield from iter_modules([l.fn])
                if l.proj is not None:
                    yield from iter_modules([l.proj])
            elif isinstance(l, Sequential):
                yield from iter_modules(l.layers)

    return [l for l in iter_modules(layers) if isinstance(l, BatchNormLayer)]


# Sequential: remember to use this when implementing a residual block. 
class Sequential:
    def __init__(self, *layers):
        self.layers = list(layers)

    def __call__(self, x):
        for layer in self.layers:
            x = layer(x)
        return x

    def parameters(self):
        seen, params = set(), []
        for l in self.layers:
            if hasattr(l, 'parameters'):
                for p in l.parameters():
                    if id(p) not in seen:
                        seen.add(id(p))
                        params.append(p)
        return params

    def train(self):
        for layer in self.layers:
            fn = getattr(layer, 'train', None)
            if callable(fn):
                fn()
        return self

    def eval(self):
        for layer in self.layers:
            fn = getattr(layer, 'eval', None)
            if callable(fn):
                fn()
        return self
                
# ================================================================================================ #
# Networks
# ================================================================================================ #

# Net: init you network with this.
class Net:
    def __init__(self, model = None, optimizer = None, scheduler = None, 
                 args = None, optimizer_args = None, scheduler_args = None, name = 'unnamed'):
        if model is None:
            raise ValueError('Requires a model.')
        self.model = model
        self.args = {'epochs': 10, 'batchsize': 128,} if args is None else args
        self.epochs = self.args['epochs']
        self.batchsize = self.args['batchsize']
        self.trained_epochs = 0
        
        self.params = self.get_params()
        self.optimizer = optimizer(self.params, **(optimizer_args or {})) if optimizer else SGD(self.params)
        self.scheduler = scheduler(self.optimizer, **(scheduler_args or {})) if scheduler else None

        self.name = name
        self.training = True
        self.loss = None

    def get_params(self):
        params = []
        for l in self.model:
            if hasattr(l, 'parameters'):
                for p in l.parameters():
                    params.append(p)
        return params

    def set_mode(self, mode):
        self.training = (mode == 'train')
        for layer in self.model:
            fn = getattr(layer, mode, None)
            if callable(fn):
                fn()

    def train(self, x, y):
        self.set_mode('train')
        for layer in self.model:
            x = layer(x)
        loss = celoss(x, y)
        self.loss = loss.numpy()
        loss.backward()
        self.optimizer.step()

    def eval(self):
        self.set_mode('eval')
        print(f'trained epochs: {self.trained_epochs}.')

    def forward(self, x):
        for layer in self.model:
            x = layer(x)
        return x

    def scheduler_step(self):
        if self.scheduler:
            self.scheduler.step()

    def get_name(self):
        return f'{self.name}_{type(self.optimizer).__name__}_{self.trained_epochs}'

    def save(self):
        state = {
            'parameters':  [p.numpy() for p in self.params],
            'buffers': [
                {'rm': mt.to_np_float(l.running_mean),
                 'rv': mt.to_np_float(l.running_var),
                 'n':  l.num_batches_tracked}
                for l in collect_bn_buffers(self.model)
                ],
            'optimizer':     {'lr': self.optimizer.lr, 'type': type(self.optimizer).__name__} if self.optimizer else None,
            'scheduler':   {'epoch': self.scheduler.epoch} if self.scheduler else None,
            'trained_epochs': self.trained_epochs, 
        }
        os.makedirs('./assets/saves', exist_ok = True)
        name = self.get_name()
        with open(f'./assets/saves/{name}.pkl', 'wb') as f:
            pickle.dump(state, f)

    def load(self, name):
        if name is None:
            raise ValueError('Requires a model name.')
        with open(f'./assets/saves/{name}.pkl', 'rb') as f:
            state = pickle.load(f)
        if len(state['parameters']) != len(self.params):
            raise ValueError(f'parameter mismatch: {len(state["parameters"])} saved vs {len(self.params)} created.')
        for p, arr in zip(self.params, state['parameters']):
            p.cached_data = mt.assign_float(
                np.ascontiguousarray(arr, dtype=np.float32), mt.Device.GPU)
        i = 0
        for l, b in zip(collect_bn_buffers(self.model), state['buffers']):
            l.running_mean = mt.assign_float(b['rm'], mt.Device.GPU)
            l.running_var  = mt.assign_float(b['rv'], mt.Device.GPU)
            l.num_batches_tracked = b['n']
        if state['optimizer'] and self.optimizer:
            self.optimizer.lr = state['optimizer']['lr']
        if state['scheduler'] and self.scheduler:
            self.scheduler.epoch = state['scheduler']['epoch']
        self.trained_epochs = state.get('trained_epochs', 0)

# ================================================================================================ #
# Blocks
# ================================================================================================ #

# ResidualBlock: please init the proj if the shape changes.
class ResidualBlock:
    def __init__(self, fn, proj = None):
        self.fn = fn
        self.proj = proj

    def __call__(self, x):
        if self.proj is None:
            return add(self.fn(x), x)
        else:
            return add(self.fn(x), self.proj(x))

    def parameters(self):
        if self.proj is None:
            return self.fn.parameters()
        else:
            return self.fn.parameters() + self.proj.parameters()

    def train(self):
        for sub in (self.fn, self.proj):
            fn = getattr(sub, 'train', None)
            if callable(fn):
                fn()
        return self

    def eval(self):
        for sub in (self.fn, self.proj):
            fn = getattr(sub, 'eval', None)
            if callable(fn):
                fn()
        return self


# SEBlock
class SEBlock:
    def __init__(self, C, r):
        self.fn = Sequential(
            GlobalAveragePoolLayer(),
            LinearLayer(C, C // r),
            ReLULayer(),
            LinearLayer(C // r, C),
            SigmoidLayer()
        )

    def __call__(self, x):
        scale = self.fn(x)
        return scale2d(x, scale)

    def parameters(self):
        return self.fn.parameters()

    def train(self):
        self.fn.train()
        return self

    def eval(self):
        self.fn.eval()
        return self

# ================================================================================================ #
# Optimizers
# ================================================================================================ #

# SGD with momentum
class SGD:
    def __init__(self, params, lr = 1e-2, beta = 0.9):
        self.params = params
        self.lr = lr
        self.beta = beta
        for p in self.params:
            shp = tuple(p.realize_cached_data().shape())
            p.v = mt.assign_float(np.zeros(shp, np.float32), mt.Device.GPU)

    def step(self):
        for p in self.params:
            if p.grad is not None:
                mt.sgd_update(p.realize_cached_data(),
                              p.grad.realize_cached_data(),
                              p.v, self.lr, self.beta)


# Adam
class Adam:
    def __init__(self, params, lr = 1e-3, b1 = 0.9, b2 = 0.999, eps = 1e-8):
        self.params = params 
        self.lr = lr
        self.b1, self.b2, self.eps = b1, b2, eps
        self.ub1, self.ub2 = 1.0, 1.0
        self.t = 0
        for p in params:
            shp = tuple(p.realize_cached_data().shape())
            p.m = mt.assign_float(np.zeros(shp, np.float32), mt.Device.GPU)
            p.v = mt.assign_float(np.zeros(shp, np.float32), mt.Device.GPU)

    def step(self):
        self.t += 1
        self.ub1 *= self.b1
        self.ub2 *= self.b2
        for p in self.params:
            if p.grad is not None:
                mt.adam_update(p.realize_cached_data(),
                                   p.grad.realize_cached_data(),
                                   p.m, p.v, self.ub1, self.ub2,
                                   self.lr, self.b1, self.b2, self.eps)

# ================================================================================================ #
# Schedulers
# ================================================================================================ #

# StepLR
class StepLR:
    def __init__(self, optimizer, step_size = 10, gamma = 0.1):
        self.optimizer = optimizer
        self.step_size = max(1, step_size)
        self.gamma = gamma
        self.epoch = 0

    def step(self):
        self.epoch += 1
        if self.epoch % self.step_size == 0:
            self.optimizer.lr *= self.gamma

    def get_lr(self):
        return self.optimizer.lr

# ================================================================================================ #
# Layers
# ================================================================================================ #

#Convolution: please enter the number of in_channels and out_channels to init the layer, and set the parameters if you want.
class Conv2dLayer:
    def __init__(self, in_ch, out_ch, kernel = 3, stride = 1, mode = 'zero', add_bias = True):
        fan_in = in_ch * kernel * kernel
        W = np.random.randn(out_ch, in_ch, kernel, kernel).astype(np.float32)
        W *= np.sqrt(2.0 / fan_in)
        self.weight = Tensor(W)
        self.bias = Tensor(np.zeros(out_ch, np.float32)) if add_bias else None
        self.stride = stride
        self.mode = mode
        self.add_bias = add_bias

    def __call__(self, x):
        if self.add_bias:
            return conv2d(x, self.weight, self.bias, self.stride, self.stride, self.mode)
        else:
            return conv2dNoBias(x, self.weight, self.stride, self.stride, self.mode)

    def parameters(self):
        if self.add_bias:
            return [self.weight, self.bias]
        else:
            return [self.weight]


# MaxPoolLayer: you can set the hyperparameters yourself.
class MaxPoolLayer:
    def __init__(self, kernel = 2, stride = 2, pad = 0):
        self.kernel = kernel
        self.stride = stride
        self.pad = pad

    def __call__(self, x):
        return maxpool2d(x, self.kernel, self.kernel, self.stride, self.stride, self.pad, self.pad)


class GlobalAveragePoolLayer:
    def __call__(self, x):
        return gapool2d(x)


# Linear: please enter the number of in_channels and out_channels to init the layer.
class LinearLayer:
    def __init__(self, in_ch, out_ch):
        W = np.random.randn(out_ch, in_ch).astype(np.float32)
        W *= np.sqrt(2.0 / in_ch)
        self.weight = Tensor(W)
        self.bias = Tensor(np.zeros(out_ch, np.float32))

    def __call__(self, x):
        return linear(x, self.weight, self.bias)

    def parameters(self):
        return [self.weight, self.bias]


# ReLU
class ReLULayer:
    def __call__(self, x):
        return relu(x)


# Sigmoid
class SigmoidLayer:
    def __call__(self, x):
        return sigmoid(x)


# Batchnorm: please enter the number of channels to init the layer, and you can set other parameters.
class BatchNormLayer:
    def __init__(self, C, momentum=0.1, eps=1e-5):
        self.gamma = Tensor(np.ones(C, np.float32))
        self.beta  = Tensor(np.zeros(C, np.float32))
        self.running_mean = mt.assign_float(np.ascontiguousarray(np.zeros(C, np.float32)), mt.Device.GPU)
        self.running_var  = mt.assign_float(np.ascontiguousarray(np.ones(C, np.float32)), mt.Device.GPU)
        self.momentum, self.eps = momentum, eps
        self.training = True
        self.num_batches_tracked = 0

    def train(self):
        self.training = True
        return self
    
    def eval(self):
        self.training = False
        return self

    def __call__(self, x):
        if self.training:
            self.num_batches_tracked += 1
            m = self.momentum if self.num_batches_tracked > 20 else 1.0 / self.num_batches_tracked
        else:
            m = 0.0
        return batchnorm(x, self.gamma, self.beta, self.running_mean, self.running_var,
                         training = self.training, momentum = m, eps = self.eps)

    def parameters(self):
        return [self.gamma, self.beta]


# layernorm: please enter the number of channels to init the layer.
class LayerNormLayer:
    def __init__(self, C):
        self.gamma = Tensor(np.ones(C, np.float32))
        self.beta  = Tensor(np.zeros(C, np.float32))

    def __call__(self, x):
        return layernorm(x, self.gamma, self.beta)

    def parameters(self):
        return [self.gamma, self.beta]


# Dropout: not implemented yet.
class DropoutLayer:
    def __init__(self):
        self.mask = None

    def __call__(self, x):
        raise NotImplementedError('The door cannot be opened from this side.')

# ================================================================================================ #
# Models
# ================================================================================================ #

def simple_cnn(out_dims):
    return [
        BatchNormLayer(3),
        Conv2dLayer(3, 32, add_bias = False),
        BatchNormLayer(32),
        ReLULayer(),
        MaxPoolLayer(2, 2),
        Conv2dLayer(32, 64, add_bias = False),
        BatchNormLayer(64),
        ReLULayer(),
        MaxPoolLayer(2, 2),
        Conv2dLayer(64, 128, add_bias = False),
        BatchNormLayer(128),
        ReLULayer(),
        MaxPoolLayer(2, 2),
        Conv2dLayer(128, 256, add_bias = False),
        BatchNormLayer(256),
        ReLULayer(),
        MaxPoolLayer(2, 2),
        Conv2dLayer(256, 512, add_bias = False),
        BatchNormLayer(512),
        ReLULayer(),
        GlobalAveragePoolLayer(),
        LinearLayer(512, 384),
        LayerNormLayer(384),
        ReLULayer(),
        LinearLayer(384, out_dims)
    ]


def ResNet18(out_dims):
    def BottleNeck(C_in, C_out, stride = 1):
        proj = None
        if stride != 1 or C_in != C_out:
            proj = Sequential(
                Conv2dLayer(C_in, C_out, kernel = 1, stride = stride, add_bias = 0),
                BatchNormLayer(C_out),
            )
        return ResidualBlock(
            Sequential(
                Conv2dLayer(C_in, C_out, stride = stride, add_bias = 0),
                BatchNormLayer(C_out),
                ReLULayer(),
                Conv2dLayer(C_out, C_out, add_bias = 0),
                BatchNormLayer(C_out),
            ),
            proj
        )
    return [
        Conv2dLayer(3, 64, add_bias = 0),
        BatchNormLayer(64),
        ReLULayer(),
        BottleNeck(64, 64),
        ReLULayer(),
        BottleNeck(64, 64),
        ReLULayer(),
        BottleNeck(64, 128, stride = 2),
        ReLULayer(),
        BottleNeck(128, 128),
        ReLULayer(),
        BottleNeck(128, 256, stride = 2),
        ReLULayer(),
        BottleNeck(256, 256),
        ReLULayer(),
        BottleNeck(256, 512, stride = 2),
        ReLULayer(),
        BottleNeck(512, 512),
        ReLULayer(),
        GlobalAveragePoolLayer(),
        LinearLayer(512, out_dims)
    ]


def ResNet50(out_dims):
    def BottleNeck(C_in, C_out, stride = 1):
        proj = None
        if stride != 1 or C_in != 4 * C_out:
            proj = Sequential(
                Conv2dLayer(C_in, 4 * C_out, kernel = 1, stride = stride, add_bias = 0),
                BatchNormLayer(4 * C_out),
            )
        return ResidualBlock(
            Sequential(
                Conv2dLayer(C_in, C_out, kernel = 1, add_bias = 0),
                BatchNormLayer(C_out),
                ReLULayer(),
                Conv2dLayer(C_out, C_out, stride = stride, add_bias = 0),
                BatchNormLayer(C_out),
                ReLULayer(),
                Conv2dLayer(C_out, 4 * C_out, kernel = 1, add_bias = 0),
                BatchNormLayer(4 * C_out),
            ),
            proj
        )
    return [
        Conv2dLayer(3, 64, kernel = 7, stride = 2, add_bias = 0),
        BatchNormLayer(64),
        MaxPoolLayer(2, 2),
        BottleNeck(64, 64, stride = 2),
        ReLULayer(),
        BottleNeck(256, 64),
        ReLULayer(),
        BottleNeck(256, 64),
        ReLULayer(),
        BottleNeck(256, 128, stride = 2),
        ReLULayer(),
        BottleNeck(512, 128),
        ReLULayer(),
        BottleNeck(512, 128),
        ReLULayer(),
        BottleNeck(512, 128),
        ReLULayer(),
        BottleNeck(512, 256, stride = 2),
        ReLULayer(),
        BottleNeck(1024, 256),
        ReLULayer(),
        BottleNeck(1024, 256),
        ReLULayer(),
        BottleNeck(1024, 256),
        ReLULayer(),
        BottleNeck(1024, 256),
        ReLULayer(),
        BottleNeck(1024, 256),
        ReLULayer(),
        BottleNeck(1024, 512, stride = 2),
        ReLULayer(),
        BottleNeck(2048, 512),
        ReLULayer(),
        BottleNeck(2048, 512),
        ReLULayer(),
        GlobalAveragePoolLayer(),
        LinearLayer(2048, out_dims)
    ]


def MyResNet(out_dims):
    def BottleNeck(C_in, C_out, stride = 1):
        proj = None
        if stride != 1 or C_in != C_out:
            proj = Sequential(
                Conv2dLayer(C_in, C_out, kernel = 1, stride = stride, add_bias = 0),
                BatchNormLayer(C_out),
            )
        return ResidualBlock(
            Sequential(
                Conv2dLayer(C_in, C_out, stride = stride, add_bias = 0),
                BatchNormLayer(C_out),
                ReLULayer(),
                Conv2dLayer(C_out, C_out, add_bias = 0),
                BatchNormLayer(C_out),
                SEBlock(C_out, 4),
            ),
            proj
        )
    return [
        Conv2dLayer(3, 32, add_bias = 0),
        BatchNormLayer(32),
        ReLULayer(),
        BottleNeck(32, 32),
        ReLULayer(),
        BottleNeck(32, 64, stride = 2),
        ReLULayer(),
        BottleNeck(64, 128, stride = 2),
        ReLULayer(),
        BottleNeck(128, 256, stride = 2),
        ReLULayer(),
        BottleNeck(256, 256),
        ReLULayer(),
        GlobalAveragePoolLayer(),
        LinearLayer(256, out_dims)
    ]