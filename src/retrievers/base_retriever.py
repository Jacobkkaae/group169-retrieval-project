import os
import pickle
import numpy as np
from abc import ABC, abstractmethod
from src.data_utils.dataset import DocumentDataset

class Retriever(ABC):
    def __init__(self, documents: list[dict] = None, index_path: str = None) -> None:
        if not index_path is None:
            self.index = self.__LoadIndex(index_path)
        else:
            self.index = self.__BuildIndex(documents)
    
    def __BuildIndex(self, documents: list[dict]):
        """
        @param dataset: The dataset for which an index containing embeddings should be built.
        """
        index = DocumentDataset(documents)
        return index
    
    def __LoadIndex(self, index_path: str):
        """
        @param index_path: The path to the pre-computed index.
        """
        file = open(index_path, 'rb')
        index = pickle.load(file)
        file.close()
        return index
    
    def SaveIndex(self, index_path: str):
        """
        @param index_path: The path to save the pre-computed index.
        """
        if not os.path.exists(os.path.dirname(index_path)):
            os.makedirs(os.path.dirname(index_path))
        file = open(index_path, 'wb')
        pickle.dump(self.index, file)
        file.close()

        
    @abstractmethod
    def CalculateScores(self, query: str):
        raise NotImplementedError("Must overwrite")
    
    def Lookup(self, queries: list[str], k: int, batch_size: int = 1024) -> list:
        """
        @param queries: The input text(s) to which relevant passages should be found.
        @param k: The number of relevant passages to retrieve for each input query.
        @param batch_size: Number of queries scored at a time. Scoring all queries at once needs a dense
                           n_queries x n_documents matrix, which does not fit in memory for SQuAD.
        """
        documents = self.index.GetDocuments()
        k = min(k, len(documents))
        retrieved_documents = []

        for start in range(0, len(queries), batch_size):
            scores = np.asarray(self.CalculateScores(queries[start:start + batch_size]))
            top_k_indices = np.argsort(-scores, axis=1, kind='stable')[:, :k]
            retrieved_documents.extend([documents[index] for index in row] for row in top_k_indices.tolist())

        return retrieved_documents