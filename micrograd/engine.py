import math

from graphviz import Digraph

class Value:
    def __init__(self, data, inputs = None, label = None, _op = None) -> None:
        self.data = data
        self.grad = 0
        self.inputs = () if inputs is None else inputs
        self._backwards = lambda : None
        self.label = "" if label is None else label
        self._op = _op if _op is not None else ""
    
    def __add__(self, other) -> "Value":
        other = other if isinstance(other,Value) else Value(other)
        
        result = Value(self.data+other.data,(self,other),_op="+")
        
        def _backwards():
            self.grad += result.grad
            other.grad += result.grad
        
        result._backwards = _backwards
        
        return result
    
    def __radd__(self, other) -> "Value":
        return self + other
    
    def __sub__(self, other) -> "Value":
        return self + (other * -1)
    
    def __rsub__(self, other):
        return -1 * (self-other)
    
    def __mul__(self, other) -> "Value":
        other = other if isinstance(other,Value) else Value(other)
        
        result = Value(self.data * other.data,(self,other),_op="*")
        
        def _backwards():
            self.grad += result.grad * other.data
            other.grad += result.grad * self.data
        
        result._backwards = _backwards
        
        return result
    
    def __rmul__(self, other) -> "Value":
        return self * other
    
    def __truediv__(self, other) -> "Value":
        other = other if isinstance(other,Value) else Value(other)
        
        return self * (other ** -1)
    
    def __rtruediv__(self, other) -> "Value":
        other = other if isinstance(other,Value) else Value(other)
        
        return (self ** -1) * other
    
    def __pow__(self, other) -> "Value":
        other = other if isinstance(other,Value) else Value(other)
        
        out = self.data ** other.data
        
        result = Value(out, (self,other),_op="^")
        
        def _backwards():
            self.grad += result.grad * (other.data) * (self.data ** (other.data-1))
            other.grad += 0 if self.data <= 0 else result.grad * out * math.log(self.data)
        
        result._backwards = _backwards
        
        return result
        
    def __rpow__(self, other) -> "Value":
        other = Value(other)
        
        return other ** self
    
    def exp(self) -> "Value":
        return math.e ** self
    
    def relu(self) -> "Value":
        result = Value(max(self.data,0),(self,),_op="relu")
        
        def _backwards():
            self.grad += result.grad * max(0,math.copysign(1,self.data))
        
        result._backwards = _backwards
        
        return result
    
    def sigmoid(self) -> "Value":
        out = 1/(1+math.exp(-1 * self.data))
        
        result = Value(out,(self,),_op="sigmoid")
        
        def _backwards():
            self.grad += result.grad * out * (1-out)
        
        result._backwards = _backwards
        
        return result
    
    def backwards(self):
        topo = []
        visited = set()
        def build_topo(v):
            if v not in visited:
                visited.add(v)
                for child in v.inputs:
                    build_topo(child)
                topo.append(v)
        
        build_topo(self)
        
        self.grad = 1
        
        for v in reversed(topo):
            v._backwards()
    
    def __repr__(self) -> str:
        return f"Val : {self.data}"
    
    @classmethod
    def trace(cls,root : "Value"):
        # builds a set of all nodes and edges in a graph
        nodes, edges = set(), set()
        def build(v : "Value"):
            if v not in nodes:
                nodes.add(v)
                for child in v.inputs:
                    edges.add((child, v))
                    build(child)
        build(root)
        return nodes, edges
    
    @classmethod
    def draw_dot(cls, root : "Value"):
        dot = Digraph(format='svg', graph_attr={'rankdir': 'LR'}) # LR = left to right

        nodes, edges = Value.trace(root)
        for n in nodes:
            uid = str(id(n))
            # for any value in the graph, create a rectangular ('record') node for it
            dot.node(name = uid, label = "{ %s | data %.4f | grad %.4f }" % (n.label, n.data, n.grad), shape='record')
            if n._op:
                # if this value is a result of some operation, create an op node for it
                dot.node(name = uid + n._op, label = n._op)
                # and connect this node to it
                dot.edge(uid + n._op, uid)

        for n1, n2 in edges:
            # connect n1 to the op node of n2
            dot.edge(str(id(n1)), str(id(n2)) + n2._op)

        return dot
    
    def draw(self):
        return self.draw_dot(self)
        
class Loss:
    @classmethod
    def MSE(cls,y,y_pred : list[Value]) -> "Value":
        return sum(((y_pred_i-y_i)**2 for (y_i,y_pred_i) in zip(y,y_pred,strict=True)), Value(0)) / len(y)