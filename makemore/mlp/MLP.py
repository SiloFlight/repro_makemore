import torch
from makemore.data import get_atoi,get_itoa

class MLPModel:
    def __init__(self,alphabet, context_len,embedding_dim, latent_dim,generator = None) -> None:
        self.alphabet = alphabet
        self.atoi = get_atoi(alphabet)
        self.itoa = get_itoa(alphabet)
        
        self.context_len = context_len
        self.embedding_dim = embedding_dim
        self.latent_dim = latent_dim
        
        self.generator = generator if generator is not None else torch.Generator().manual_seed(5)
        
        self.embedding_layer = (
            torch.randn((len(alphabet),embedding_dim),generator=self.generator,requires_grad=True),
            torch.randn((embedding_dim,),generator=self.generator,requires_grad=True)
        )
        
        self.hidden_layer = (
            torch.randn((embedding_dim*context_len,latent_dim),generator=self.generator,requires_grad=True),
            torch.randn((latent_dim,),generator=self.generator,requires_grad=True)
        )

        self.fc_layer = (
            torch.randn((latent_dim,len(alphabet)),generator=self.generator,requires_grad=True),
            torch.randn((len(alphabet),),generator=self.generator,requires_grad=True)
        )
        
        self.layers = [self.embedding_layer,self.hidden_layer,self.fc_layer]
    
    def forward(self, X : torch.Tensor):
        #Embedding
        X = X @ self.embedding_layer[0] + self.embedding_layer[1]
        
        #Concatenation
        X = X.view((X.shape[0],-1))

        #Hidden Layer
        X = torch.tanh(X @ self.hidden_layer[0] + self.hidden_layer[1])
        
        # FC Layer
        X = X @ self.fc_layer[0] + self.fc_layer[1]
        
        return X
    
    def zero_grad(self):
        for layer in self.layers:
            layer[0].grad = None
            layer[1].grad = None
    
    def update_weights(self,lr):
        with torch.no_grad():
            for layer in self.layers:
                layer[0].data -= layer[0].grad * lr
                layer[1].data -= layer[1].grad * lr
    
    def compute_loss(self,X,Y):
        logits = self.forward(X)
        
        loss = torch.nn.functional.cross_entropy(logits,Y)
        
        return loss
        
    
    def train(self, X : torch.Tensor,Y : torch.Tensor,lr) -> torch.Tensor:
        self.zero_grad()
        
        loss = self.compute_loss(X,Y)
        
        loss.backward()
        
        self.update_weights(lr)
        
        return loss
    
    def generate_example(self) -> str:
        prev = "." * self.context_len
        
        s = ""
        
        while True:
            # C x A
            inp = torch.nn.functional.one_hot(torch.tensor([self.atoi[c] for c in prev]),num_classes=len(self.alphabet)).float().unsqueeze(0)
            
            # A
            logits = self.forward(inp)
            
            p = torch.softmax(logits,dim=1)
            
            idx = int(torch.multinomial(p,num_samples=1,generator=self.generator).data)
            
            if idx == 0:
                return s
            
            s += self.itoa[idx]
            prev = prev[1:] + self.itoa[idx]
        
        

if __name__ == "__main__":
    import makemore.data as data
    
    context_len = 5
    embedding_dim = 4
    hidden_dim = 128
    
    batch_size = 64
    
    words = data.load_names()
    bigrams = data.load_bigrams(words)
    
    alphabet = data.get_alphabet(bigrams)
    X,Y = data.create_MLP_examples(words,context_len)
    train,val,test = data.create_split(X,Y)
    
    M = MLPModel(alphabet,context_len,embedding_dim,hidden_dim)
    
    M.generate_example()
    
    for i in range(30000):
        idx = torch.randint(0,train[0].shape[0],(batch_size,))
        
        X_batch = train[0][idx]
        Y_batch = train[1][idx]
        
        L = M.train(X_batch,Y_batch,.25)
        
        if i % 10000 == 0:
            print(f"Training Loss : {L.data}")
            val_loss = M.compute_loss(val[0],val[1])
            print(f"Val Loss : {val_loss.data}")
    
    for i in range(40):
        print(M.generate_example())
    