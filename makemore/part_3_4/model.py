import torch

from makemore.data import get_itoa,get_atoi
from makemore.part_3_4.layers import Linear,Tanh,BatchNorm

class CharacterModel:
    def __init__(self, alphabet : list[str],embedding_dim : int, hidden_dimensions : list[int], context_len : int, generator = None) -> None:
        self.generator = generator if generator is not None else torch.Generator().manual_seed(0)
        
        self.alphabet = alphabet
        self.atoi = get_atoi(alphabet)
        self.itoa = get_itoa(alphabet)
        
        self.context_len = context_len
        
        self.embedding = Linear(len(alphabet),embedding_dim,init_factor=len(alphabet)**.5,has_bias=True,generator=self.generator)
        self.hidden_layers = []
        
        if len(hidden_dimensions) > 0:
            self.hidden_layers += [
                Linear(embedding_dim * context_len ,hidden_dimensions[0],init_factor=5/3,generator=self.generator),
                BatchNorm(hidden_dimensions[0]),
                Tanh()]
            
            for i in range(len(hidden_dimensions)-1):
                self.hidden_layers += [
                    Linear(hidden_dimensions[i],hidden_dimensions[i+1],init_factor=5/3,generator=self.generator),
                    BatchNorm(hidden_dimensions[i+1]),
                    Tanh()]
            
            self.fc = Linear(hidden_dimensions[-1],len(alphabet),init_factor=.01,generator=self.generator,has_bias=True)
        else:
            self.fc = Linear(embedding_dim * context_len, len(alphabet),init_factor=.01,generator=self.generator,has_bias=True)
    
    def set_training(self,training : bool):
        for layer in self.hidden_layers:
            if isinstance(layer,BatchNorm):
                layer.training = training
            
    def forward(self,x : torch.Tensor):
        x = self.embedding(x)
        x = x.view((x.shape[0],-1))
        for layer in self.hidden_layers:
            x = layer(x)
        
        x = self.fc(x)
        
        return x
    
    def compute_loss(self,X,Y):
        
        logits = self.forward(X)
        
        return torch.nn.functional.cross_entropy(logits,Y)
    
    def train(self, X, Y, lr):
        self.set_training(True)
        
        self.zero_grad()
        
        L = self.compute_loss(X,Y)
        
        L.backward()
        
        self.update_params(lr)
        
        return L.item()
        
    def params(self):
        return [p for param in [self.embedding.params(),self.fc.params()] for p in param] + [p for layer in self.hidden_layers for p in layer.params()]
    
    def zero_grad(self):
        for p in self.params():
            p.grad = None
    
    def update_params(self,lr):
        for p in self.params():
            with torch.no_grad():
                p -= p.grad * lr
    
    def generate_example(self):
        self.set_training(False)
        
        s = ""
        prev = "." * self.context_len
        
        with torch.no_grad():
            while True:
                inp = torch.nn.functional.one_hot(torch.tensor([self.atoi[c] for c in prev]),len(self.alphabet)).float().unsqueeze(0)
                
                logits = self.forward(inp)
                
                p = torch.softmax(logits,dim=1)
                
                idx = int(torch.multinomial(p,num_samples=1,generator=self.generator).item())
                
                if idx == 0:
                    return s
                
                s += self.itoa[idx]
                prev = prev[1:] + self.itoa[idx]
        
        