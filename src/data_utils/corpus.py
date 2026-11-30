import os
import shutil
import json
from datasets import Dataset, DatasetDict, load_from_disk
from src.data_utils.download_retrieval_datasets import get_fiqa_dataset, get_squad_dataset

class Corpus:
    def __init__(self, dataset_name: str, base_dir: str):
        self.dataset_name = dataset_name
        if not os.path.exists(f'{base_dir}/{self.dataset_name}'):
            raw_data_dir = f'{base_dir}/raw'
            os.makedirs(raw_data_dir, exist_ok=True)
            # load and process data
            self.ds = self.__load_data(base_dir=raw_data_dir)
            self.__rename_columns()
            self.relevant_ids = self.__assign_ids()
            os.makedirs(f'{base_dir}/{self.dataset_name}', exist_ok=True)
            DatasetDict(self.ds).save_to_disk(f'{base_dir}/{self.dataset_name}')
            with open(f'{base_dir}/{self.dataset_name}/relevant_ids.json', 'w') as f:
                json.dump(self.relevant_ids, f)
            
            print(f'Saved {self.dataset_name} dataset to path {base_dir}/{self.dataset_name}.')
            shutil.rmtree(f'{base_dir}/raw')
        else:
            self.ds = load_from_disk(f'{base_dir}/{self.dataset_name}')
            with open(f'{base_dir}/{self.dataset_name}/relevant_ids.json', 'r') as f:
                self.relevant_ids = json.load(f)

        if self.dataset_name == 'squad':
            self.__split_validation_into_test()


    @property
    def train(self):
        return self.ds.get('train', None)
    
    @property
    def val(self):
        return self.ds.get('validation', None)

    @property
    def test(self):
        return self.ds.get('test', None)

    @property
    def all_documents(self):
        train_text, train_ids = list(self.train['text']), list(self.train['document_id'])
        val_text, val_ids =     list(self.val['text']), list(self.val['document_id'])
        
        all_text = train_text + val_text
        all_ids = train_ids   + val_ids

        if self.test is not None:
            test_text, test_ids = list(self.test['text']), list(self.test['document_id'])
            all_text += test_text
            all_ids  += test_ids

        unique_text = []
        unique_ids = []
        seen_ids = set()

        for texts, ids in zip(all_text, all_ids):
            for text, _id in zip(texts, ids):
                if _id not in seen_ids:
                    seen_ids.add(_id)
                    unique_text.append([text])
                    unique_ids.append([_id])

        return Dataset.from_dict({'text': unique_text,
                                  'document_id': unique_ids})


    def __split_validation_into_test(self):
        validation = self.ds['validation']
        titles = validation['title']

        split_index = len(validation) // 2
        while titles[split_index] == titles[split_index - 1]:
            split_index += 1

        self.ds['test'] = validation.select(range(split_index, len(validation)))
        self.ds['validation'] = validation.select(range(split_index))

    def __load_data(self, base_dir) -> dict[Dataset]:
        assert self.dataset_name in ['squad', 'fiqa'], f'Dataset {self.dataset_name} not supported. Options are ["squad", "fiqa"]'
        
        if self.dataset_name == 'fiqa':
            ds = get_fiqa_dataset(base_dir)

        elif self.dataset_name == 'squad':
            ds = get_squad_dataset(base_dir)

        return {key: ds[key] for key in ds.keys()}

    def __rename_columns(self) -> dict[Dataset]:
        column_mapping = {'fiqa':  'ground_truths',
                          'squad': 'context'
                         }
        
        for key in self.ds:
            self.ds[key] = self.ds[key].rename_column(column_mapping[self.dataset_name], 'text')

            if self.dataset_name == 'squad':
                self.ds[key] = self.ds[key].map(lambda example: {'text': [example['text']]})
        return self.ds

    def __assign_ids(self):
        q_id_counter = 0
        doc_id_counter = 0
        relevant_document_ids = {}
        document_text_to_id = {}

        for key in self.ds:
            query_ids = []
            document_ids = []
            all_documents = self.ds[key]['text']
            for i in range(len(self.ds[key])):
                query_ids.append(f'q{q_id_counter}')
                documents = all_documents[i]
                relevant_ids = []
                for doc in documents:
                    if doc not in document_text_to_id:
                        document_text_to_id[doc] = f'doc{doc_id_counter}'
                        doc_id_counter += 1
                    relevant_ids.append(document_text_to_id[doc])
                
                document_ids.append(relevant_ids)
                
                relevant_document_ids[f'q{q_id_counter}'] = relevant_ids
                q_id_counter += 1
                
            self.ds[key] = self.ds[key].add_column('query_id', query_ids)
            self.ds[key] = self.ds[key].add_column('document_id', document_ids)

        return relevant_document_ids
            