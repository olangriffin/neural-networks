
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
            self.grad = 1.0
            other.grad = 1.0
        out._backward = _backward
        return out

    def __mul__(self, other):
        out = Value(self.data * other.data)
        out._prev = {self, other}
        def _backward():
            self.grad = other.data
            other.grad = self.data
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
