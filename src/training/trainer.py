import torch
import torch.nn as nn
from src.training.loss import DPRLoss
from src.training.dataset_real import Dataset_real
from torch.utils.data import DataLoader
import random
from src.retrievers.models.encoder import TransformerEncoder
from src.retrievers.dpr import DPR
from datasets import Dataset
from src.training.collator import RetrievalCollator
from transformers import get_linear_schedule_with_warmup, BertTokenizerFast
import time
from pathlib import Path

class Trainer:
    def __init__(self, retriever: DPR, corpus, cfg):
        self.criterion = DPRLoss()
        self.corpus = corpus
        self.cfg = cfg
        self.tokenizer = BertTokenizerFast.from_pretrained('bert-base-uncased')
        self.retriever = retriever 
        self.optimizer = torch.optim.AdamW(self.retriever.parameters(), lr=self.cfg.model.lr)
        self.device = torch.device(self.cfg.model.device)
        self.collator = RetrievalCollator(self.tokenizer)
        self.load_dataset()
        self.training_dataloader = DataLoader(self.training_dataset, batch_size=self.cfg.model.batch_size, shuffle=True, drop_last=True,
                        num_workers=4, persistent_workers=True, collate_fn=self.collator, pin_memory=False)
        self.validation_dataloader = DataLoader(self.validation_dataset, batch_size=self.cfg.model.batch_size, shuffle=True, drop_last=True,
                        num_workers=4, persistent_workers=True, collate_fn=self.collator, pin_memory=False)
        



    def train(self):
        loss_fn = nn.CrossEntropyLoss()

        print("Parameters:", sum(p.numel() for p in self.retriever.parameters()))
        
        epochs = self.cfg.model.epochs

        total_steps = len(self.training_dataloader) * epochs

        scheduler = get_linear_schedule_with_warmup(self.optimizer, num_warmup_steps=200, num_training_steps=total_steps)

        #example = next(iter(dataloader))
        running_accuracy = torch.zeros((), device=self.device)
        best_validation_loss = float('inf')

        validation_accuracy, validation_loss = self.run_validation()
        print(f"Validation loss: {validation_loss}, Validation accuracy: {validation_accuracy}")

        for epoch in range(epochs):
            for iteration, example in enumerate(self.training_dataloader):
            #for iteration in range (400):
                
                with torch.amp.autocast(device_type='cuda', dtype=torch.bfloat16):
                    question_input_ids = example['questions']['input_ids'].to(self.device, non_blocking=True)
                    question_attention_mask = example['questions']['attention_mask'].to(self.device, non_blocking=True)
                    text_input_ids = example['texts']['input_ids'].to(self.device, non_blocking=True)
                    text_attention_mask = example['texts']['attention_mask'].to(self.device, non_blocking=True)

                    query_ids = example['query_ids']
                    doc_ids = example['doc_ids']

                with torch.amp.autocast(device_type="cuda", dtype=torch.bfloat16):
                    question_dot_products = self.retriever.run_inference(question_input_ids, question_attention_mask,
                                                                         text_input_ids, text_attention_mask)

                targets = torch.arange(question_dot_products.size(0), device=self.device)

                loss = loss_fn(question_dot_products.float(), targets)

                self.optimizer.zero_grad()
                loss.backward()
                self.optimizer.step()
                scheduler.step()

                accuracy = (question_dot_products.argmax(dim=1) == targets).float().mean()

                running_accuracy += accuracy.detach()

                if iteration % 10 == 0:
                    print(f"Loss: {loss.item():.6f}, Accuracy (avg last 10): {running_accuracy / 10:.10f}")
                    running_accuracy.zero_()

            print(f"Epoch [{epoch+1}/{epochs}], Loss: {loss.item():.8f}")

            validation_accuracy, validation_loss = self.run_validation()
            print(f"Validation loss: {validation_loss:.8f}, Validation accuracy: {validation_accuracy:.8f}")

            if validation_loss < best_validation_loss:
                best_validation_loss = validation_loss
                Path(self.cfg.model.query_encoder_weights_path).parent.mkdir(parents=True, exist_ok=True)
                torch.save(self.retriever.query_encoder.state_dict(), self.cfg.model.query_encoder_weights_path)
                torch.save(self.retriever.document_encoder.state_dict(), self.cfg.model.document_encoder_weights_path)



            

    def run_validation(self):

        self.retriever.eval()
        loss_fn = nn.CrossEntropyLoss(reduction='sum')

        total_correct, total_loss, total_examples = 0, 0.0, 0

        with torch.no_grad():
            for iteration, example in enumerate(self.validation_dataloader):
                    question_input_ids = example['questions']['input_ids'].to(self.device, non_blocking=True)
                    question_attention_mask = example['questions']['attention_mask'].to(self.device, non_blocking=True)
                    text_input_ids = example['texts']['input_ids'].to(self.device, non_blocking=True)
                    text_attention_mask = example['texts']['attention_mask'].to(self.device, non_blocking=True)

                    with torch.amp.autocast(device_type='cuda', dtype=torch.bfloat16):
                        question_dot_products = self.retriever.run_inference(question_input_ids, question_attention_mask,
                                                                                text_input_ids, text_attention_mask)
                    question_dot_products = question_dot_products.float()

                    targets = torch.arange(question_dot_products.size(0), device=self.device)
                    total_loss += loss_fn(question_dot_products, targets).item()
                    total_correct += (question_dot_products.argmax(dim=1) == targets).sum().item()
                    total_examples += targets.size(0)

        self.retriever.train()

        return total_correct / total_examples, total_loss / total_examples

    def load_dataset(self):
        token_lengths = f"{self.cfg.model.max_question_length}_{self.cfg.model.max_document_length}"
        training_path = f"retrieval_data/tokenized_data/{self.cfg.dataset.name}/tokenized_training_data_{token_lengths}"
        training_data_path =  Path(training_path)

        if training_data_path.exists():
            self.training_dataset = Dataset.load_from_disk(training_path)
        else:
            self.raw_training_dataset = self.corpus.ds['train']
            self.training_dataset = self.raw_training_dataset.map(self.pretokenize_function, batched=True, batch_size=1000)
            self.training_dataset.save_to_disk(training_path)

        validation_path = f"retrieval_data/tokenized_data/{self.cfg.dataset.name}/tokenized_validation_data_{token_lengths}"
        validation_data_path = Path(validation_path)

        if validation_data_path.exists():
            self.validation_dataset = Dataset.load_from_disk(validation_path)

        else:
            self.raw_validation_dataset = self.corpus.ds['validation']
            self.validation_dataset = self.raw_validation_dataset.map(self.pretokenize_function, batched=True, batch_size=1000)
            self.validation_dataset.save_to_disk(validation_path)

    def pretokenize_function(self, examples):

        tokenized_questions = self.tokenizer(examples['question'], truncation=True, max_length=self.cfg.model.max_question_length)['input_ids']
        first_passages = [passages[0] for passages in examples['text']]
        tokenized_texts = self.tokenizer(first_passages, truncation=True, max_length=self.cfg.model.max_document_length)['input_ids']

        return { "tokenized_question": tokenized_questions, "tokenized_text": tokenized_texts }
