from src.data_utils.query import Query

def calculateRecall(relevancies: list[bool], query: Query):
    return sum(relevancies) / min(len(relevancies), query.getNumberOfRelevantDocuments())

def calculatePrecision(relevancies: list[bool]):
    precision = sum(relevancies) / len(relevancies)
    return precision

def calculateMeanReciprocalRank(relevancies: list[bool]):
    mean_reciprocal_rank = 0
    
    for index, bool in enumerate(relevancies):
        if bool == True:
            mean_reciprocal_rank = 1 / (index+1)
            break


    return mean_reciprocal_rank

def Evaluate(relevancies: list[list[bool]], queries: list[Query]):
    assert len(relevancies) == len(queries), 'The number of relevant passages must match the number of queries'
    scores = {'recall': None}
    n_queries = len(queries)
    total_recall = 0
    total_precision = 0
    total_mean_reciprocal_rank = 0
    
    for i in range(n_queries):
        total_recall += calculateRecall(relevancies[i], queries[i])
        total_precision += calculatePrecision(relevancies[i])
        total_mean_reciprocal_rank += calculateMeanReciprocalRank(relevancies[i])
    
    scores['recall'] = total_recall / n_queries
    scores['precision'] = total_precision / n_queries
    scores['MRR'] = total_mean_reciprocal_rank / n_queries
    return scores
