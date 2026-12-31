from tensor import *
from layers import *
import numpy as np
import pickle
import time
import os

np.random.seed(0)
os.makedirs("./assets/dataset", exist_ok = True)
os.makedirs("./assets/compiled", exist_ok = True)
os.makedirs("./assets/runs", exist_ok = True)
os.makedirs("./assets/saves", exist_ok = True)

# ================================================================================================ #
# Data processors
# ================================================================================================ #

# Dataloader
def unpickle(path):
    with open(path, "rb") as fo:
        return pickle.load(fo, encoding="bytes")

def dataloader():
    base_dir = os.path.join("assets", "dataset", "cifar-10-batches-py")

    xs, ys = [], []
    for i in range(1, 6):
        d = unpickle(os.path.join(base_dir, f"data_batch_{i}"))
        xs.append(d[b"data"])
        ys.extend(d[b"labels"])

    x_tr = np.concatenate(xs).reshape(-1, 3, 32, 32)
    x_tr = x_tr.astype(np.float32) 
    x_tr *= (1.0 / 255.0)
    y_tr = np.array(ys, np.int32)

    d = unpickle(os.path.join(base_dir, "test_batch"))
    x_te = d[b"data"].reshape(-1, 3, 32, 32).astype(np.float32) / 255.0
    y_te = np.array(d[b"labels"], np.int32)

    print(f"train.size: {y_tr.shape[0]}")
    print(f"test.size:  {y_te.shape[0]}")
    return x_tr, y_tr, x_te, y_te


# Resize the images with bilinear-interpolation, not used here.
def resize(X, target_size):
    n, c, w, h = X.shape
    tw, th = target_size
    sw, sh = 1.0 * w / tw, 1.0 * h / th
    gw, gh = np.arange(tw), np.arange(th)
    mw, mh = np.clip(gw * sw, 0, w - 1), np.clip(gh * sh, 0, h - 1)
    bw, bh = np.floor(mw).astype(int), np.floor(mh).astype(int)
    bw1, bh1 = np.minimum(bw + 1, w - 1), np.minimum(bh + 1, h - 1)
    cw, ch = mw - bw, mh - bh

    ni  = np.arange(n)[:, None, None, None]
    ci  = np.arange(c)[None, :, None, None]
    wi  = bw[None, None, :, None];  wi1 = bw1[None, None, :, None]
    hi  = bh[None, None, None, :];  hi1 = bh1[None, None, None, :]
    cw_ = cw[None, None, :, None];  ch_ = ch[None, None, None, :]

    out = ((1 - cw_) * (1 - ch_) * X[ni, ci, wi,  hi]
         + (1 - cw_) * ch_        * X[ni, ci, wi,  hi1]
         + cw_       * (1 - ch_) * X[ni, ci, wi1, hi]
         + cw_       * ch_        * X[ni, ci, wi1, hi1])
    return out.astype(np.float32)

# Data augmentation
def augment(x):
    n, _, h, w = x.shape
    padded = np.pad(x, ((0, 0), (0, 0), (4, 4), (4, 4)), mode='constant')
    dy = np.random.randint(0, 9, n)
    dx = np.random.randint(0, 9, n)
    out = np.empty_like(x)
    for i in range(n):
        out[i] = padded[i, :, dy[i]:dy[i] + h, dx[i]:dx[i] + w] # random translation
    flip = np.random.rand(n) < 0.5
    out[flip] = out[flip][:, :, :, ::-1] # random flip
    return out

# ================================================================================================ #
# train, validate and test
# ================================================================================================ #

# Test your network when finishing the training.
def test(x_te, y_te, net):
    net.eval()
    n = y_te.shape[0]
    correct = 0
    for i in range(0, n, net.batchsize):
        x = tensor_float(x_te[i: i + net.batchsize])
        y = y_te[i: i + net.batchsize]
        l = len(y)
        x = net.forward(x)
        batch_correct = (np.argmax(x.numpy(), axis = 1) == y).sum()
        correct += batch_correct
        # print(f'batch acc: {(batch_correct / l):.3f}.')
    print(f'acc: {(correct / n):.3f}.')
        

# Validate after an epoch.
def val(x_val, y_val, net):
    net.eval()
    n = y_val.shape[0]
    correct = 0
    for i in range(0, n, net.batchsize):
        x = tensor_float(x_val[i: i + net.batchsize])
        y = y_val[i: i + net.batchsize]
        x = net.forward(x)
        correct += (np.argmax(x.numpy(), axis = 1) == y).sum()
    acc = correct / n
    print(f'epoch acc: {(acc):.3f}.')
    return acc


# Train your network.
def train(x_tr, y_tr, net):
    log_path = os.path.join('assets', 'runs', f'{net.get_name()}.csv')
    with open(log_path, 'w') as f:
        f.write('epoch,step,train_loss,val_acc\n')

    global_step = 0
    x_val, y_val = x_tr[-1000:].copy(), y_tr[-1000:].copy()
    x_tr, y_tr = x_tr[:-1000].copy(), y_tr[:-1000].copy()
    
    n = x_tr.shape[0]
    start_time = time.time()
    best_acc = -1.0

    for epoch in range(net.epochs):
        print(f'epoch {epoch + 1} training.')
        epoch_start_time = time.time()

        order = np.random.permutation(n)
        x_tr, y_tr = x_tr[order], y_tr[order]
        # print(f'reordered in {(time.time() - epoch_start_time):.2f} (s).')

        epoch_loss = 0.0
        batches = 0
        for i in range(0, n, net.batchsize):
            batches += 1
            global_step +=1
            x = tensor_float(augment(x_tr[i: i + net.batchsize]))
            y = tensor_int(y_tr[i: i + net.batchsize])
            net.train(x, y)
            epoch_loss += net.loss

        net.trained_epochs += 1
        print(f'epoch {epoch + 1} validating.')
        acc = val(x_val, y_val, net)
        epoch_loss /= batches
        print(f'epoch loss: {(epoch_loss):.3f}.')
        with open(log_path, 'a') as f:
            f.write(f'{epoch+1},{global_step},{epoch_loss:.6f},{acc:.6f}\n')
        if acc > best_acc:
            best_acc = acc
            net.save()
        net.scheduler_step()

        epoch_end_time = time.time()
        print(f'epoch trained in {(epoch_end_time - epoch_start_time):.2f} (s).')
    
    end_time = time.time()
    print(f'total time: {(end_time - start_time):.2f} (s).')


# Init your network and start to train.
if __name__ == '__main__':
    x_tr, y_tr, x_te, y_te = dataloader()

    # Implement your own model or use the preset models, including a simple cnn, ResNet18 and ResNet50.
    """ model = [
        Conv2dLayer(3, 64),
        BatchNormLayer(64),
        ReLULayer(),
        MaxPoolLayer(),
        LinearLayer(64, 10)
        ] """
    # model = simple_cnn(10)
    model = MyResNet(10)
    # model = ResNet18(10)
    
    args = {'epochs': 30, 'batchsize': 128, }
    optimizer_args = {'lr': 0.02, }
    scheduler_args = {'step_size': 20, 'gamma': 0.1, }
    net = Net(model = model, optimizer = SGD, scheduler = StepLR, 
              args = args, optimizer_args = optimizer_args, scheduler_args = scheduler_args, 
              name = "MR10")
    
    # Load a trained model if you want.
    # net.load('simple_cnn_Adam_30')
    
    train(x_tr, y_tr, net)
    test(x_te, y_te, net)