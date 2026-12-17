import torch

from makemore.data import load_bigrams,get_alphabet,get_atoi,get_itoa

class CountModel:
    def __init__(self, alphabet, probability_matrix, generator = None) -> None:
        self.alphabet = alphabet
        self.probability_matrix = probability_matrix
        self.atoi = get_atoi(alphabet)
        self.itoa = get_itoa(alphabet)
        
        self.generator = generator if generator is not None else torch.Generator().manual_seed(2147483647)
        
    def get_prob(self,c1 : str,c2 : str):
        return self.probability_matrix[self.atoi[c1],self.atoi[c2]]
    
    def generate_sample(self) -> str:
        prev = "."
        s = ""
        
        while True:
            p = self.probability_matrix[self.atoi[prev]]
            
            ix = torch.multinomial(p, num_samples=1, replacement=True, generator=self.generator).item()
            
            c = self.itoa[int(ix)]
            
            s += c
            
            if c == ".":
                return s[:-1]
            
            prev = c
    
    def compute_NLL(self,bigrams) -> torch.Tensor:
        
        c1s = torch.tensor([self.atoi[c1] for c1,_ in bigrams])
        c2s = torch.tensor([self.atoi[c2] for _,c2 in bigrams])
        
        loss = -torch.log(self.probability_matrix[c1s,c2s]).mean()
        
        return loss
    
    @classmethod
    def uniform_model(cls, alphabet):
        P = torch.ones((len(alphabet),len(alphabet)))
        P /= P.sum(dim=1,keepdim=True)
        return CountModel(alphabet,P)

def create_occurrence_matrix(bigrams = None):
    bigrams = load_bigrams() if bigrams is None else bigrams
    
    alphabet = get_alphabet(bigrams)
    
    atoi = get_atoi(alphabet)
    
    occurences = torch.zeros((len(alphabet),len(alphabet)))
    
    for c1,c2 in bigrams:
        occurences[atoi[c1],atoi[c2]] += 1
    
    return occurences

def create_probaility_matrix(occurence_matrix = None, smoothing_factor : float = .1):
    occurence_matrix = create_occurrence_matrix() if occurence_matrix is None else occurence_matrix
    
    occurence_matrix = occurence_matrix+smoothing_factor
    
    P = (occurence_matrix)  / occurence_matrix.sum(dim=1,keepdim=True)
    
    return P

def create_model(bigrams = None) -> CountModel:
    bigrams = load_bigrams() if bigrams is None else bigrams
    
    alphabet = get_alphabet(bigrams)
    
    occurence_matrix = create_occurrence_matrix(bigrams)
    
    probability_matrix = create_probaility_matrix(occurence_matrix)
    
    return CountModel(alphabet,probability_matrix)

if __name__ == "__main__":
    bigrams = load_bigrams()

    M1 = create_model(bigrams)
    
    print(M1.compute_NLL(bigrams))