import torch

from makemore.data import load_bigrams,get_alphabet,get_atoi,get_itoa

class CountModelNN:
    def __init__(self, alphabet, generator = None) -> None:
        self.W = torch.randn((len(alphabet),len(alphabet)),generator=generator,requires_grad=True)
        
        self.alphabet = alphabet
        self.atoi = get_atoi(alphabet)
        self.itoa = get_itoa(alphabet)
        
        self.generator = generator if generator is not None else torch.Generator().manual_seed(2147483647)
    
    @classmethod
    def softmax(cls, v):
        v = torch.exp(v)
        
        v = v / torch.sum(v,dim=1,keepdim=True)
        return v
    
    @classmethod
    def compute_nll(cls, y_pred,y):
        predicted_probs = y_pred[torch.arange(len(y_pred)),y]
        
        return -1 * torch.log(predicted_probs).mean()
    
    @classmethod
    def compute_l2(cls, W, lam : float = 1e-2):
        return lam*(torch.pow(W,2)).mean()
    
    @classmethod
    def Uniform(cls,alphabet):
        M = CountModelNN(alphabet)
        M.W = torch.ones((len(alphabet),len(alphabet)),requires_grad=True).float()

        return M
    
    def encode(self,X : torch.Tensor):
            
        return torch.nn.functional.one_hot(X,num_classes=len(self.alphabet)).float()
    
    def train(self, X,Y, lr):
        X_enc = self.encode(X)
        
        self.W.grad = None
        
        y_pred = X_enc @ self.W
        y_pred = self.softmax(y_pred)
        
        nll = self.compute_nll(y_pred,Y)
        
        l2 = self.compute_l2(self.W)
        
        loss = nll + l2
        
        loss.backward()
        
        self.W.data -= self.W.grad * lr
        
        return nll.item(),l2.item()
        
    
    def generate_example(self):
        s = ""
        prev_idx = 0
        
        while True:
            p = self.softmax(self.encode(torch.tensor([prev_idx])) @ self.W)
            
            idx = int(torch.multinomial(p,num_samples=1,generator=self.generator).item())
            
            if idx == 0:
                break
            
            s += self.itoa[idx]
            
            prev_idx = idx
        
        return s