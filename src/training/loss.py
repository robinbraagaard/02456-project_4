import torch
import torch.nn as nn


class DPRLoss(nn.Module):
    def __init__(self):
        super().__init__()
    
    def forward(self, queries: torch.tensor, documents: torch.tensor):
        """
        @param queries: batch_size x embedding_dim
        @param documents: batch_size x embedding_dim

        Computes cross entropy between the query 

        Returns: A 1d torch tensor 
        """
        dpr_loss = -torch.log(torch.exp(torch.sum(documents * queries, dim = 1)) / torch.sum(torch.exp(documents @ queries.T), dim = 0))
        return dpr_loss