import torch

class Mirror:
    def __init__(self,mirror_index,mirror_signs,num_single_input) -> None:
       self.mirror_index = mirror_index
       self.mirror_signs = torch.tensor(mirror_signs)
       self.num_single_input = num_single_input
    
    def mirror(self,input):
        input_batch_size = input.shape[0]
        input = input.clone()
        input_reshaped = input.view(-1,self.num_single_input)
        mirror_input_reshaped = input_reshaped[...,self.mirror_index] * self.mirror_signs.to(input.device)
        mirror_input = mirror_input_reshaped.reshape(input_batch_size,-1)
        return mirror_input