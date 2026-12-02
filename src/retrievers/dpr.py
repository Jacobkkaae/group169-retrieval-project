from src.retrievers.models.encoder import TransformerEncoder
import torch.nn as nn
from src.data_utils.dataset import DocumentDataset
import torch
from transformers import BertTokenizer
import torch.nn.functional as F
from pathlib import Path

class DPR(nn.Module):
    def __init__(self, cfg):
        super().__init__()
        self.cfg = cfg
        self.tokenizer = BertTokenizer.from_pretrained('bert-base-uncased')
        self.__load_models()

    
    def __load_models(self):

        if self.cfg.mode == 'train' and not self.cfg.get('load_trained_weights', True):
            raise ValueError("load_trained_weights=false is for evaluating base BERT only. Training would overwrite the saved weights.")

        self.query_encoder = TransformerEncoder(n_layers = self.cfg.n_layers, n_heads = self.cfg.n_heads,
                                           emb_dim = self.cfg.emb_dim, feed_forward_dim = self.cfg.feed_forward_dim,
                                           pooling = self.cfg.pooling_type, max_token_len = self.cfg.max_token_length,
                                           gradient_checkpointing = self.cfg.gradient_checkpointing, device = self.cfg.device, cfg = self.cfg, name = 'query')
        self.document_encoder = TransformerEncoder(n_layers = self.cfg.n_layers, n_heads = self.cfg.n_heads,
                                           emb_dim = self.cfg.emb_dim, feed_forward_dim = self.cfg.feed_forward_dim,
                                           pooling = self.cfg.pooling_type, max_token_len = self.cfg.max_token_length,
                                           gradient_checkpointing = self.cfg.gradient_checkpointing, device = self.cfg.device, cfg = self.cfg, name = 'doc')

        if self.cfg.get('init', 'scratch') == 'pretrained':
            self.query_encoder.load_pretrained_weights(self.cfg.pretrained_name)
            self.document_encoder.load_pretrained_weights(self.cfg.pretrained_name)

        
        # self.query_encoder.to(self.cfg.device)
        # print("Query on: ", self.query_encoder.device)
        # self.document_encoder.to(self.cfg.device)
        # print("Document on: ", self.document_encoder.device)
        
        if self.cfg.get('load_trained_weights', True):
            query_weights_path = self.cfg.get('query_encoder_weights_path', None)
            if query_weights_path and Path(query_weights_path).is_file():
                self.query_encoder.load_state_dict(torch.load(query_weights_path))
            else:
                print(f"No trained weights found at {query_weights_path}, using the initial weights")

            document_weights_path = self.cfg.get('document_encoder_weights_path', None)
            if document_weights_path and Path(document_weights_path).is_file():
                self.document_encoder.load_state_dict(torch.load(document_weights_path))


    def run_inference(self, question_input_ids, question_attention_mask,
            text_input_ids, text_attention_mask, k_value = None):
        embedded_questions = self.query_encoder.forward(question_input_ids, question_attention_mask)
        embedded_documents = self.document_encoder.forward(text_input_ids, text_attention_mask)

        embedded_questions = F.normalize(embedded_questions, dim=-1)
        embedded_documents = F.normalize(embedded_documents, dim=-1)
    
        question_dot_products = self.compute_dot_products(embedded_questions, embedded_documents) / 0.05

        if k_value != None:
             pass
        
        return question_dot_products

    @torch.no_grad()
    def encode_texts(self, texts: list[str], encoder: TransformerEncoder, max_length: int, batch_size: int = 256):
        encoder.eval()
        embeddings = []

        for start in range(0, len(texts), batch_size):
            batch_texts = texts[start:start + batch_size]
            tokens = self.tokenizer(batch_texts, padding=True, truncation=True, max_length=max_length, return_tensors='pt')

            input_ids = tokens['input_ids'].to(self.cfg.device)
            attention_mask = tokens['attention_mask'].to(self.cfg.device)

            with torch.amp.autocast(device_type=self.cfg.device, dtype=torch.bfloat16):
                embedding = encoder(input_ids, attention_mask)

            embeddings.append(F.normalize(embedding.float(), dim=-1))

        return torch.cat(embeddings)

    def build_index(self, documents):
        self.documents = DocumentDataset(documents).GetDocuments()
        document_texts = [document.GetText() for document in self.documents]

        self.document_embeddings = self.encode_texts(document_texts, self.document_encoder, self.cfg.max_document_length)

    def Lookup(self, queries: list[str], k: int, batch_size: int = 1024) -> list:
        query_embeddings = self.encode_texts(queries, self.query_encoder, self.cfg.max_question_length)

        retrieved_documents = []

        for start in range(0, len(query_embeddings), batch_size):
            scores = self.compute_dot_products(query_embeddings[start:start + batch_size], self.document_embeddings)
            top_k_indices = scores.topk(k, dim=1).indices

            for document_indices in top_k_indices.tolist():
                retrieved_documents.append([self.documents[index] for index in document_indices])

        return retrieved_documents

    def compute_dot_products(self, embedded_questions, embedded_documents):

        question_dot_products = embedded_questions @ embedded_documents.T

        return question_dot_products
