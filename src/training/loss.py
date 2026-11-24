import torch
import torch.nn as nn
import math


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
        queries = queries / math.sqrt(queries.size(1))  # We scale the queries to mitigate the effect that a large dot product can have on softmax.
        max_scores = torch.max(documents @ queries.T, dim = 0).values   # We substract each query's max score to ensure that we do not have exponential overflow
        dpr_loss = -torch.log(torch.exp(torch.sum(documents * queries, dim = 1) - max_scores) / torch.sum(torch.exp(documents @ queries.T - max_scores), dim = 0))
        
        return dpr_loss