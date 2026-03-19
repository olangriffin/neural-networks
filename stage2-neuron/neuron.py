import math

class Value:
  def __init__(self, data):
    self.data = data
    self.grad = 0.0
    self._prev = set()
    self._backward = lambda: None

  def __add__(self, other):
    out = Value(self.data + other.data)
    out._prev = {self, other}
    def _backward():
        self.grad += 1.0 * out.grad
        other.grad += 1.0 * out.grad
    out._backward = _backward
    return out

  def __mul__(self, other):
    out = Value(self.data * other.data)
    out._prev = {self, other}
    def _backward():
        self.grad += other.data * out.grad
        other.grad += self.data * out.grad
    out._backward = _backward
    return out

  def tanh(self):
    t = math.tanh(self.data)
    out = Value(t)
    out._prev = {self}
    def _backward():
        self.grad += (1 - t**2) * out.grad
    out._backward = _backward
    return out

  def backward(self):
    topo = []
    visited = set()

    def build_topo(v):
      if v not in visited:
        visited.add(v)
        for parent in v._prev:
          build_topo(parent)
        topo.append(v)
    build_topo(self)

    self.grad = 1.0
    for node in reversed(topo):
      node._backward()


  def __repr__(self):
    return f"Value(data={self.data})"

import random

class Neuron:
  def __init__(self, nin):
    self.w = [Value(random.uniform(-1, 1)) for _ in range(nin)]
    self.b = Value(random.uniform(-1, 1))

  def __call__(self, x):
    act = sum((wi * xi for wi, xi in zip(self.w, x)), self.b)
    return act.tanh()

  def parameters(self):
    return self.w + [self.b]

n = Neuron(2)
x = [Value(2.0), Value(3.0)]
out = n(x)
out.backward()
for p in n.parameters():
    print(p, p.grad)
