import os
import json
import hydra
import transformers
from src.data_utils.corpus import Corpus
from src.retrievers.tf_idf import TFIDF
from src.retrievers.bm25 import BM25
from src.retrievers.dpr import DPR
from src.retrievers.models.encoder import TransformerEncoder
from src.training.trainer import Trainer
from src.data_utils.query import Query
from src.retrievers.utils import retrieveQueryAndGetRelevancies
from src.evaluation.metrics import Evaluate

def build_encoder(cfg):
    encoder = TransformerEncoder(
        vocab_size = 30522,
        max_len = 512,
        n_layers = cfg.model.n_layers,
        n_heads = cfg.model.n_heads,
        emb_dim = cfg.model.emb_dim,
        hidden_dim = cfg.model.hidden_dim,
        feed_forward_dim = cfg.model.feed_forward_dim)
    encoder.cfg = cfg

    return encoder

def train_dpr(cfg, corpus):
    tokenizer = transformers.AutoTokenizer.from_pretrained("bert-base-uncased")
    query_encoder = build_encoder(cfg)
    document_encoder = build_encoder(cfg)
    checkpoint_dir = os.path.dirname(cfg.model.query_encoder_weights_path)
    trainer = Trainer(tokenizer, lr = cfg.model.lr, batch_size = cfg.model.batch_size, num_steps = cfg.model.num_steps, checkpoint_dir = checkpoint_dir)
    train_losses, val_losses = trainer.train(query_encoder, document_encoder, corpus.train, corpus.val)

    with open(os.path.join(checkpoint_dir, "losses.json"), "w") as f:
        json.dump({"train": train_losses, "val": val_losses}, f)

@hydra.main(config_path='config', config_name='fiqa_experiment.yaml', version_base=None)
def main(cfg):
    ### Load a dataset
    corpus = Corpus(dataset_name=cfg.dataset.name, base_dir=f'{cfg.base_path}/retrieval_data')
    ### Prepare queries
    train_queries = [Query(corpus.train['question'][idx], 
                           id=corpus.train['query_id'][idx], 
                           relevant_document_ids=corpus.relevant_ids[corpus.train['query_id'][idx]]
                           ) 
                        for idx in range(corpus.train.num_rows)
                    ]

    val_queries =   [Query(corpus.val['question'][idx], 
                         id=corpus.val['query_id'][idx], 
                         relevant_document_ids=corpus.relevant_ids[corpus.val['query_id'][idx]]
                           ) 
                        for idx in range(corpus.val.num_rows)
                    ]
    
    test_queries =  [Query(corpus.test['question'][idx], 
                           id=corpus.test['query_id'][idx], 
                           relevant_document_ids=corpus.relevant_ids[corpus.test['query_id'][idx]]
                           ) 
                        for idx in range(corpus.test.num_rows)
                    ]
    
    ### Initialize the retrievers chosen in config/retriever
    if cfg.retriever.method == "tf-idf":
        retriever = TFIDF(documents = corpus.all_documents)
    elif cfg.retriever.method == "bm25":
        retriever = BM25(documents = corpus.all_documents)
    elif cfg.retriever.method == "dpr":
        checkpoints_exist = os.path.exists(cfg.model.query_encoder_weights_path) and os.path.exists(cfg.model.document_encoder_weights_path)
        if cfg.model.train or not checkpoints_exist:
            train_dpr(cfg, corpus)
        retriever = DPR(cfg, documents = corpus.all_documents)
    
    ### Retrieve top-k relevant queries
    if cfg.evaluate_train == True:
        train_relevancies = retrieveQueryAndGetRelevancies(retriever, train_queries, k=cfg.top_k)
        train_scores = Evaluate(train_relevancies, train_queries)
    else:
        train_scores = None

    val_relevancies = retrieveQueryAndGetRelevancies(retriever, val_queries, k=cfg.top_k)
    test_relevancies = retrieveQueryAndGetRelevancies(retriever, test_queries, k=cfg.top_k)

    ### Evaluate
    train_scores = Evaluate(train_relevancies, train_queries)
    val_scores = Evaluate(val_relevancies, val_queries)
    test_scores = Evaluate(test_relevancies, test_queries)

    print(f'Train results: {train_scores}')
    print(f'Val results: {val_scores}')
    print(f'Test results: {test_scores}')

    results_dir = "outputs/results"
    os.makedirs(results_dir, exist_ok = True)
    results_file = os.path.join(results_dir, f"{cfg.dataset.name}_{cfg.retriever.method}_k{cfg.top_k}.json")
    with open(results_file, "w") as f:
        json.dump({"train": train_scores, "val": val_scores, "test": test_scores}, f)

if __name__ == '__main__':
    main()