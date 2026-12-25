import random
from pathlib import Path

import torch

def load_names() -> list[str]:
    names = None
    
    with open(Path(__file__).resolve().parent / "names.txt") as f:
        names = [s.strip() for s in f.readlines()]
        
    return names

def load_bigrams(names = None) -> list[tuple[str,str]]:
    names = load_names() if names is None else names
    
    bigrams = []
    
    for name in names:
        s = "."+name+"."
        
        for (c1,c2) in zip(s,s[1:]):
            bigrams.append((c1,c2))
            
    return bigrams

def get_alphabet(bigrams = None) -> list[str]:
    bigrams = load_bigrams() if bigrams is None else bigrams
    
    chars = sorted(list({c for b in bigrams for c in b}))
    
    return sorted(chars)

def get_atoi(alphabet = None) -> dict[str,int]:
    alphabet = get_alphabet() if alphabet is None else alphabet
    
    return { c:i  for (i,c) in enumerate(alphabet)}

def get_itoa(alphabet = None) -> dict[int,str]:
    alphabet = get_alphabet() if alphabet is None else alphabet
    
    return { i: c  for (i,c) in enumerate(alphabet)}

def create_bigram_examples(bigrams = None) -> tuple[torch.Tensor,torch.Tensor]:
    bigrams = load_bigrams() if bigrams is None else bigrams
    
    alphabet = get_alphabet(bigrams)
    
    atoi = get_atoi(alphabet)
    
    xs = torch.tensor([atoi[bigram[0]] for bigram in bigrams])
    ys = torch.tensor([atoi[bigram[1]] for bigram in bigrams])
    
    
    X = torch.nn.functional.one_hot(xs,num_classes=len(alphabet)).float()
    
    return X,ys
    
def create_MLP_examples(words = None, context_len : int = 3) -> tuple[torch.Tensor, torch.Tensor]:
    words = words if words is not None else load_names()
    
    alpabhet = get_alphabet(load_bigrams(words))
    
    atoi = get_atoi()
    
    examples = []
    for word in words:
        s = "." * context_len + word + "."
        
        for i in range(len(s)-context_len):
            examples.append((s[i:i+context_len],s[i+context_len]))
            
   
    X = torch.tensor([ [atoi[c] for c in context] for context,_ in examples])
    X = torch.nn.functional.one_hot(X,num_classes=len(alpabhet)).float()
    
    Y = torch.tensor([atoi[label] for _,label in examples])
    
    
    
    return X,Y

def create_split(X,Y):
    idx = torch.arange(len(X))
    idx = idx[torch.randperm(len(idx))]
    
    n1 = int(len(X) * .8)
    n2 = int(len(X) * .9)
    
    X_train, Y_train = X[idx[:n1]],Y[idx[:n1]]
    X_val, Y_val = X[idx[n1:n2]],Y[idx[n1:n2]]
    X_test, Y_test = X[idx[n2:]],Y[idx[n2:]]
    
    
    return ((X_train,Y_train),(X_val,Y_val),(X_test,Y_test))

def get_batch(X,Y,batch_size):
    idx = torch.randint(0,X.shape[0],(batch_size,))
            
    X_batch = X[idx]
    Y_batch = Y[idx]
    
    return X_batch,Y_batch