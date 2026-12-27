import torch

from makemore.part_3_4.layers import Linear,BatchNorm,Sequential,Flatten,Embedding,Tanh
from makemore.data import get_atoi,get_itoa


class WaveNet:
    def __init__(self,
                 alphabet : list[str],
                 embedding_dim : int,
                 log_2_context_len : int,
                 latent_dim : int) -> None:
        
        self.generator = torch.Generator().manual_seed(42)
        
        self.alphabet = alphabet
        self.atoi = get_atoi(alphabet)
        self.itoa = get_itoa(alphabet)

        self.context_len = 2 ** log_2_context_len

        flatten_1 = self.create_flatten_block(embedding_dim,latent_dim,2)
        flatten_layers = [*flatten_1] + [l for i in range(log_2_context_len-1) for l in self.create_flatten_block(latent_dim,latent_dim,2)]
        
        layers = [Embedding(len(alphabet),embedding_dim)] + flatten_layers + [Linear(latent_dim,len(alphabet),init_factor=.01,has_bias=True,generator=self.generator)]
        
        self.seq = Sequential(layers)
    
    def create_flatten_block(self,in_dim,out_dim,consecutive_elements):
        return [Flatten(consecutive_elements),Linear(consecutive_elements*in_dim,out_dim,generator=self.generator),BatchNorm(out_dim),Tanh()]
    
    def zero_grad(self):
        for p in self.params():
            p.grad = None
    
    def update_params(self,lr):
        with torch.no_grad():
            for p in self.params():
                p -= p.grad * lr
        
    def params(self):
        return self.seq.params()
    
    def forward(self,x : torch.Tensor):
        return self.seq(x)
    
    def set_training(self, training : bool):
        for layer in self.seq.layers:
            if isinstance(layer, BatchNorm):
                layer.training = training

    def train(self, X : torch.Tensor, Y : torch.Tensor, lr : float) -> float:
        self.set_training(True)

        self.zero_grad()

        L = self.compute_loss(X, Y)

        L.backward()

        self.update_params(lr)

        return L.item()

    def compute_loss(self, X : torch.Tensor, Y : torch.Tensor) -> torch.Tensor:
        logits = self.forward(X)

        return torch.nn.functional.cross_entropy(logits, Y)

    def generate_sample(self, generator = None) -> str:
        self.set_training(False)

        end = self.atoi["."]
        context = [end] * self.context_len
        s = ""

        with torch.no_grad():
            while True:
                x = torch.nn.functional.one_hot(torch.tensor([context]), len(self.alphabet)).float()  # (1, context_len, 27)

                logits = self.forward(x)

                p = torch.softmax(logits, dim=1)

                idx = int(torch.multinomial(p, num_samples=1, generator=generator).item())

                if idx == end:
                    return s

                s += self.itoa[idx]
                context = context[1:] + [idx]