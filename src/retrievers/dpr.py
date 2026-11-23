import torch
import transformers
from src.retrievers.models.base_retriever import Retriever
from src.retrievers.models.encoder_1 import TransformerEncoder

class DPR(Retriever):
    def __init__(self, cfg, documents: list[dict] = None, index_path: str = None):
        super(DPR, self).__init__(documents, index_path)
        self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        self.tokenizer = transformers.AutoTokenizer.from_pretrained("bert-base-uncased")
        self.tokenizer_args = {"padding": True, "truncation": True, "return_tensors": "pt"}
        self.cfg = cfg
        self.__load_models()
        document_texts = [document.GetText() for document in self.index.GetDocuments()]
        self.document_vectors = self.Encode(self.document_encoder, document_texts)
    
    def __load_models(self):
        # n_heads, n_layers, emb_in, hidden_dim, feed_forward_dim
        self.query_encoder = TransformerEncoder(
            vocab_size = 30522,
            max_len = 512,
            n_layers = self.cfg.model.n_layers,
            n_heads = self.cfg.model.n_heads,
            emb_dim = self.cfg.model.emb_dim,
            hidden_dim = self.cfg.model.hidden_dim,
            feed_forward_dim = self.cfg.model.feed_forward_dim,
        )
        self.document_encoder = TransformerEncoder(
            vocab_size = 30522,
            max_len = 512,
            n_layers = self.cfg.model.n_layers,
            n_heads = self.cfg.model.n_heads,
            emb_dim = self.cfg.model.emb_dim,
            hidden_dim = self.cfg.model.hidden_dim,
            feed_forward_dim = self.cfg.model.feed_forward_dim,
        )

        self.query_encoder.cfg = self.cfg
        self.document_encoder.cfg = self.cfg

        query_weights_path = self.cfg.model.get('query_encoder_weights_path', None)
        if query_weights_path:
            self.query_encoder.load_state_dict(torch.load(query_weights_path, map_location = "cpu"))

        document_weights_path = self.cfg.model.get('document_encoder_weights_path', None)
        if document_weights_path:
            self.document_encoder.load_state_dict(torch.load(document_weights_path, map_location = "cpu"))

        self.query_encoder = self.query_encoder.to(self.device)
        self.document_encoder = self.document_encoder.to(self.device)
        self.query_encoder.eval()
        self.document_encoder.eval()

    def Encode(self, encoder, texts: list[str], batch_size: int = 64) -> torch.tensor:
        vectors = []

        with torch.no_grad():
            for start in range(0, len(texts), batch_size):
                batch_texts = texts[start:start + batch_size]
                tokens = self.tokenizer(batch_texts, **self.tokenizer_args)
                tokens = tokens.to(self.device)
                batch_vectors = encoder(tokens["input_ids"], tokens["attention_mask"])
                vectors.append(batch_vectors.cpu())

            return torch.cat(vectors)

    def CalculateScores(self, queries: list[str]):
        query_vectors = self.Encode(self.query_encoder, queries)
        scores = query_vectors @ self.document_vectors.T
        
        return scores.numpy()

    

        

