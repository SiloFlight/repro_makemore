from typing import Any

import torch

class Linear:
    def __init__(self, in_dim, out_dim, init_factor : float = 1, has_bias = False, generator = None) -> None:
        generator = torch.Generator().manual_seed(0) if generator is None else generator
        
        self.W = torch.randn((in_dim,out_dim),generator=generator) * init_factor / in_dim ** .5
        self.B = None if not has_bias else torch.zeros((out_dim,))
        
        for param in self.params():
            param.requires_grad = True
    
    def __call__(self, x : torch.Tensor) -> Any:
        out = x @ self.W
        
        if self.B is not None:
            out = out + self.B
        
        self.out = out
        
        return out
    
    def params(self):
        return [self.W] + ([self.B] if self.B is not None else [])
        

class BatchNorm:
    def __init__(self, in_shape, epsilon = 1e-5,momentum = .1) -> None:
        self.training = True
        
        self.gamma = torch.ones(in_shape)
        self.beta = torch.zeros(in_shape)
        
        self.running_mean = torch.zeros(in_shape)
        self.running_var = torch.ones(in_shape)
        
        self.momentum = momentum
        self.eps = epsilon
        
        for param in self.params():
            param.requires_grad = True
    
    def __call__(self, x : torch.Tensor):
        if self.training == True:
            if x.ndim == 2:
                dim = 0
            elif x.ndim == 3:
                dim = (0,1)
                
            xmean = x.mean(dim=dim)
            xvar = x.var(dim=dim)
        else:
            xmean = self.running_mean
            xvar = self.running_var
        
        if self.training == True:
            with torch.no_grad():
                self.running_mean = (1-self.momentum) * self.running_mean + xmean * self.momentum
                self.running_var = (1-self.momentum) * self.running_var + xvar * self.momentum
            
        
        self.out = self.gamma * (x-xmean) / torch.sqrt(xvar+self.eps) + self.beta
        
        return self.out
    
    def params(self):
        return [self.gamma,self.beta]
class Tanh:
    def __init__(self) -> None:
        pass
    
    def __call__(self, x : torch.Tensor) -> Any:
        self.out = torch.tanh(x)
        return self.out
    
    def params(self):
        return []
    
class Flatten:
    def __init__(self, n : int) -> None:
        """n is the number of consecutive elements to concatenate."""
        self.n = n
    
    def __call__(self,x : torch.Tensor):
        B, L, C = x.shape
        self.out = x.view((B,L//self.n, self.n*C))
        if self.out.shape[1] == 1:
            self.out = torch.squeeze(self.out,dim=1)
        return self.out
    
    def params(self):
        return []
    
class Embedding:
    def __init__(self, embedding_num,embedding_dim : int) -> None:
        self.L = Linear(embedding_num,embedding_dim)
    
    def __call__(self, x : torch.Tensor):
        self.out = self.L(x)
        return self.out
    
    def params(self):
        return self.L.params()

class Sequential:
    def __init__(self, layers):
        self.layers = layers
    
    def __call__(self, x : torch.Tensor) -> Any:
        for l in self.layers:
            x = l(x)
        
        self.out = x
        return self.out
    
    def params(self):
        return [p for l in self.layers for p in l.params()]