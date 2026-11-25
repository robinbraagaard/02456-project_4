import os
import random
from pathlib import Path
import numpy as np
import torch
import torch.nn as nn
from tqdm import tqdm
from src.training.loss import DPRLoss

os.environ["TOKENIZERS_PARALLELISM"] = "false"

class Trainer:
    def __init__(self, 
                 tokenizer, 
                 lr: float = 1e-3, 
                 batch_size: int = 64, 
                 num_steps: int = 5000, 
                 validation_every_steps: int = 500, 
                 checkpoint_dir: str = "outputs/checkpoints"):
        
        self.criterion = DPRLoss()
        self.tokenizer = tokenizer
        self.tokenizer_args = {"padding": True, "truncation": True, "max_length": 256, "return_tensors": "pt"}
        self.lr = lr
        self.batch_size = batch_size
        self.num_steps = num_steps
        self.validation_every_steps = validation_every_steps
        self.checkpoint_dir = Path(checkpoint_dir)
        self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    def make_batch(self, batch: list[dict], random_positive: bool):
        questions = [b["question"] for b in batch]

        if random_positive == True:
            passages = [random.choice(b["text"]) for b in batch]
        else:
            passages = [b["text"][0] for b in batch]

        question_tokens = self.tokenizer(questions, **self.tokenizer_args)
        passage_tokens = self.tokenizer(passages, **self.tokenizer_args)

        return question_tokens, passage_tokens

    def validate(self, query_encoder: nn.Module, document_encoder: nn.Module, val_loader, n_val_rows: int):
        val_loss_batches = []

        with torch.no_grad():
            query_encoder.eval()
            document_encoder.eval()

            for batch in val_loader:
                question_tokens, passage_tokens = self.make_batch(batch, random_positive = False)
                question_tokens = question_tokens.to(self.device)
                passage_tokens = passage_tokens.to(self.device)
                query_embeddings = query_encoder(question_tokens["input_ids"], question_tokens["attention_mask"])
                document_embeddings = document_encoder(passage_tokens["input_ids"], passage_tokens["attention_mask"])
                loss = self.criterion(query_embeddings, document_embeddings).mean()
                val_loss_batches.append(loss.item() * len(batch))

            query_encoder.train()
            document_encoder.train()

        return np.sum(val_loss_batches) / n_val_rows

    def train(self, query_encoder: nn.Module, document_encoder: nn.Module, train_dataset, val_dataset):
        query_encoder = query_encoder.to(self.device)
        document_encoder = document_encoder.to(self.device)

        parameters = list(query_encoder.parameters()) + list(document_encoder.parameters())
        optimiser = torch.optim.AdamW(parameters, lr = self.lr)

        train_loader = torch.utils.data.DataLoader(train_dataset,
                                                   batch_size = self.batch_size,
                                                   shuffle = True,
                                                   num_workers = 2,
                                                   collate_fn = list,
                                                   drop_last = True)
        val_loader = torch.utils.data.DataLoader(val_dataset,
                                                 batch_size = self.batch_size,
                                                 shuffle = False,
                                                 num_workers = 2,
                                                 collate_fn = list)

        self.checkpoint_dir.mkdir(parents = True, exist_ok = True)
        query_checkpoint_file = self.checkpoint_dir / "query_encoder.ckpt"
        document_checkpoint_file = self.checkpoint_dir / "document_encoder.ckpt"

        train_losses = []
        val_losses = []
        train_loss_batches = []

        query_encoder.train()
        document_encoder.train()
        step = 0
        epoch = 0

        with tqdm(total = self.num_steps) as pbar:
            while step < self.num_steps:
                for batch in train_loader:
                    question_tokens, passage_tokens = self.make_batch(batch, random_positive = True)
                    question_tokens = question_tokens.to(self.device)
                    passage_tokens = passage_tokens.to(self.device)

                    optimiser.zero_grad()
                    query_embeddings = query_encoder(question_tokens["input_ids"], question_tokens["attention_mask"])
                    document_embeddings = document_encoder(passage_tokens["input_ids"], passage_tokens["attention_mask"])

                    loss = self.criterion(query_embeddings, document_embeddings).mean()
                    loss.backward()
                    optimiser.step()
                    step += 1
                    pbar.update(1)
                    train_loss_batches.append(loss.item())

                    if step % 5 == 0:
                        loss = loss.detach().cpu()
                        pbar.set_description(f"epoch={epoch}, step={step}, loss={loss:.3f}")

                    if step % self.validation_every_steps == 0:
                        train_losses.append(np.mean(train_loss_batches))
                        train_loss_batches = []
                        val_loss = self.validate(query_encoder, document_encoder, val_loader, len(val_dataset))
                        val_losses.append(val_loss)
                        print(f"Step {step:<5}   training loss: {train_losses[-1]:.3f}   validation loss: {val_loss:.3f}")

                    if step % 50 == 0:
                        torch.save(query_encoder.state_dict(), query_checkpoint_file)
                        torch.save(document_encoder.state_dict(), document_checkpoint_file)

                    if step >= self.num_steps:
                        break

                epoch += 1

        return train_losses, val_losses