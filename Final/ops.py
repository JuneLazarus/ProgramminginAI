import numpy as np
from typing import List, Optional, Tuple, Union
import assets.compiled.mytensor as mt

TENSOR_COUNTER = 0

class Op:
    def __call__(self, *args):
        raise NotImplementedError()

    def compute(self, *args: Tuple[np.ndarray]):
        raise NotImplementedError()

    def gradient(
        self, out_grad: "Value", node: "Value"
    ) -> Union["Value", Tuple["Value"]]:
        raise NotImplementedError()

    def gradient_as_tuple(self, out_grad: "Value", node: "Value") -> Tuple["Value"]:
        output = self.gradient(out_grad, node)
        if isinstance(output, tuple):
            return output
        elif isinstance(output, list):
            return tuple(output)
        else:
            return (output,)
        


class Value:
    op: Optional[Op]
    inputs: List["Value"]
    cached_data: np.ndarray
    requires_grad: bool

    def realize_cached_data(self):
        if self.cached_data is not None:
            return self.cached_data
        self.cached_data = self.op.compute(
            *[x.realize_cached_data() for x in self.inputs]
        )
        return self.cached_data

    def is_leaf(self):
        return self.op is None

    def __del__(self):
        try:
            TENSOR_COUNTER -= 1
        except Exception:
            pass

    def _init(
        self,
        op,
        inputs,
        *,
        num_outputs: int = 1,
        cached_data: List[object] = None,
        requires_grad: Optional[bool] = None,
    ):
        global TENSOR_COUNTER
        TENSOR_COUNTER += 1
        if requires_grad is None:
            requires_grad = any(x.requires_grad for x in inputs)
        self.op = op
        self.inputs = inputs
        self.num_outputs = num_outputs
        self.cached_data = cached_data
        self.requires_grad = requires_grad
        self.grad = None

    @classmethod
    def make_const(cls, data, *, requires_grad=False):
        value = cls.__new__(cls)
        value._init(
            None,
            [],
            cached_data=data,
            requires_grad=requires_grad,
        )
        return value

    @classmethod
    def make_from_op(cls, op: Op, inputs: List["Value"]):
        value = cls.__new__(cls)
        value._init(op, inputs)

        if not value.requires_grad:
            return value.detach()
        value.realize_cached_data()
        return value
    

def compute_gradient(output_tensor, out_grad):      # auto-diff with stack
    node_to_output_grads_list = {}
    node_to_output_grads_list[output_tensor] = [out_grad]

    def find_topo_sort(node_list: List[Value]) -> List[Value]:
        visited = set()
        topo_order = []
        for node in node_list:
            stack = [(node, iter(node.inputs))]
            while stack:
                curr, it = stack[-1]        
                prev = next(it, None)
                if prev is None:       
                    topo_order.append(curr)
                    visited.add(curr)
                    stack.pop()
                elif prev not in visited:   
                    stack.append((prev, iter(prev.inputs)))
        return topo_order

    reverse_topo_order = list(reversed(find_topo_sort([output_tensor])))

    for node in reverse_topo_order:
        grad = sum(node_to_output_grads_list[node])
        node.grad = grad
        if node.is_leaf():
            continue
        input_grads = node.op.gradient_as_tuple(grad, node)
        for input_node, input_grad in zip(node.inputs, input_grads):
            if input_node not in node_to_output_grads_list:
                node_to_output_grads_list[input_node] = []
            node_to_output_grads_list[input_node].append(input_grad)