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

def create_examples(bigrams = None) -> tuple[torch.Tensor,torch.Tensor]:
    bigrams = load_bigrams() if bigrams is None else bigrams
    
    alphabet = get_alphabet(bigrams)
    
    atoi = get_atoi(alphabet)
    
    xs = torch.tensor([atoi[bigram[0]] for bigram in bigrams])
    ys = torch.tensor([atoi[bigram[1]] for bigram in bigrams])
    
    
    X = torch.nn.functional.one_hot(xs,num_classes=len(alphabet)).float()
    
    return X,ys
    
