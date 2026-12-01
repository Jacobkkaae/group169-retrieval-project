import hydra
from src.data_utils.corpus import Corpus
from src.retrievers.tf_idf import TFIDF
from src.retrievers.bm25 import BM25
from src.retrievers.dpr import DPR
from src.data_utils.query import Query
from src.retrievers.utils import retrieveQueryAndGetRelevancies
from src.evaluation.metrics import Evaluate
from src.retrievers.base_retriever import Retriever
from src.training.trainer import Trainer
import torch
from src.training.dataset_real import Dataset_real
from datasets import concatenate_datasets
from torch.utils.data import ConcatDataset, Dataset
import json
from pathlib import Path
from datetime import datetime


def getRunName(cfg):
    if cfg.retriever.method != 'dpr':
        return f'{cfg.retriever.method}_eval_{cfg.dataset.name}'

    if not cfg.model.get('load_trained_weights', True):
        model_name = 'base_bert' if cfg.model.init == 'pretrained' else 'untrained_scratch'
        return f'{model_name}_eval_{cfg.dataset.name}'

    model_name = 'finetuned' if cfg.model.init == 'pretrained' else 'scratch'
    return f'{model_name}_trained_{cfg.model.trained_on}_eval_{cfg.dataset.name}'


def saveResults(cfg, results: dict):
    run_name = getRunName(cfg)
    output = {
        'run': run_name,
        'retriever': cfg.retriever.method,
        'evaluated_on': cfg.dataset.name,
        'top_k': cfg.top_k,
        'date': datetime.now().strftime('%Y-%m-%d %H:%M'),
        'results': results,
    }

    if cfg.retriever.method == 'dpr':
        output['model'] = {
            'init': cfg.model.init,
            'load_trained_weights': cfg.model.get('load_trained_weights', True),
            'trained_on': cfg.model.trained_on,
            'pooling_type': cfg.model.pooling_type,
            'max_question_length': cfg.model.max_question_length,
            'max_document_length': cfg.model.max_document_length,
            'epochs': cfg.model.epochs,
            'lr': cfg.model.lr,
            'batch_size': cfg.model.batch_size,
        }

    Path('results').mkdir(exist_ok=True)
    save_path = f'results/{run_name}.json'
    with open(save_path, 'w') as f:
        json.dump(output, f, indent=4)

    print(f'Saved results to {save_path}')

@hydra.main(config_path='config', config_name='fiqa_experiment.yaml', version_base=None)
def main(cfg):
    ### Load a dataset
    corpus = Corpus(dataset_name=cfg.dataset.name, base_dir=f'{cfg.base_path}/retrieval_data')

    print("Cuda installed ?",torch.cuda.is_available())
    print("GPU name:",torch.cuda.get_device_name(0))

    train_queries = []
    val_queries = []
    test_queries = []
    all_queries = []
    
    if corpus.train is not None:
        ### Prepare queries
        train_queries = [Query(corpus.train['question'][idx], 
                            id=corpus.train['query_id'][idx], 
                            relevant_document_ids=corpus.relevant_ids[corpus.train['query_id'][idx]]
                            ) 
                            for idx in range(corpus.train.num_rows)
                        ]
    #print("train queries: ", len(train_queries))

    if corpus.val is not None:
        val_queries =   [Query(corpus.val['question'][idx], 
                            id=corpus.val['query_id'][idx], 
                            relevant_document_ids=corpus.relevant_ids[corpus.val['query_id'][idx]]
                            ) 
                            for idx in range(corpus.val.num_rows)
                        ]

        #print("val queries: ", len(val_queries))

        all_queries = train_queries + val_queries 

    raw_ds = Dataset()
    if corpus.ds is Dataset:
        raw_ds = concatenate_datasets([corpus.ds['train'], corpus.ds['validation']])

    if corpus.test is not None:
        test_queries =  [Query(corpus.test['question'][idx], 
                            id=corpus.test['query_id'][idx], 
                            relevant_document_ids=corpus.relevant_ids[corpus.test['query_id'][idx]]
                            ) 
                            for idx in range(corpus.test.num_rows)
                        ]

        #print("test queries: ", len(test_queries))
    
        all_queries += test_queries

        if corpus.ds is Dataset and raw_ds is Dataset:
            raw_ds = concatenate_datasets([raw_ds, corpus.ds['test']]) 

    #print("all queries amount: ", len(all_queries))

    dataset = Dataset_real(raw_ds)

    #print("Dataset length: ", len(dataset))
    # cfg.model.get('query_encoder_weights_path', None):

    ### Initialize retriever
    if cfg.retriever.method == 'tf-idf':
        retriever = TFIDF(documents=corpus.all_documents)
    elif cfg.retriever.method == 'bm25':
        retriever = BM25(documents=corpus.all_documents)
    elif cfg.retriever.method == 'dpr':
        retriever = DPR(cfg=cfg.model)

        if cfg.model.mode == 'train':
            trainer = Trainer(corpus=corpus, retriever=retriever, cfg = cfg)
            trainer.train()
            del trainer
            retriever = DPR(cfg=cfg.model)

        retriever.build_index(corpus.all_documents)
        
    ### Retrieve top-k relevant queries and evaluate
    results = {}
    for split_name, queries in [('Train', train_queries), ('Val', val_queries), ('Test', test_queries)]:
        if len(queries) == 0:
            continue

        relevancies = retrieveQueryAndGetRelevancies(retriever, queries, k=cfg.top_k)
        scores = Evaluate(relevancies, queries)
        results[split_name] = scores
        print(f'{split_name} results: {scores}')

    saveResults(cfg, results)

if __name__ == '__main__':
    main()