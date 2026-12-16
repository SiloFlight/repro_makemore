import random
from .engine import Value,Loss

class Neuron:
    def __init__(self, n_in : int, w = None, b = None, act = False):
        w = [Value(random.uniform(-1,1)) for i in range(n_in)] if w is None else [Value(w[i]) for i in range(len(w))]
        b = Value(random.uniform(-1,1)) if b is None else Value(b)
        
        assert len(w) == n_in
        
        self.w = w
        self.b = b
        self.act = act
    
    def __call__(self,x) -> Value:
        out = sum([w * x_i for (w,x_i) in zip(self.w,x)]) + self.b
        out = out if not self.act else out.relu()
        return out
    
    def parameters(self) -> list[Value]:
        return [w for w in self.w] + [self.b]
    

class Layer:
    def __init__(self, n_in : int, n_out, act = False):
        self.neurons = [Neuron(n_in,act=act) for i in range(n_out)]
    
    def __call__(self,x) -> list[Value]:
        return [N(x) for N in self.neurons]
    
    def parameters(self) -> list[Value]:
        return [w for N in self.neurons for w in N.parameters()]

class MLP:
    def __init__(self, n_in, n_outs) -> None:
        model_dim = (n_in,) + n_outs
        self.layers = [Layer(model_dim[i],model_dim[i+1],True) for i in range(len(model_dim)-2)]
        self.layers += [Layer(model_dim[-2],model_dim[-1])]
        
    def __call__(self, x) -> list[Value]:
        for L in self.layers:
            x = L(x)
        
        return x
    
    def parameters(self) -> list[Value]:
            return [w for L in self.layers for w in L.parameters()]
    
    def zero_params(self):
        for p in self.parameters():
            p.grad = 0
    
    def train(self, X, Y, lr : float):
        """ Performs a step of gradient descent on model weights with respect to the given examples, X, and labels, Y, with learning rate lr
        """
        self.zero_params()
        
        y_pred = [self(x)[0] for x in X]
        
        l = Loss.MSE(Y,y_pred)
        
        l.backwards()
        
        for param in self.parameters():
            param.data -= param.grad * lr
            

