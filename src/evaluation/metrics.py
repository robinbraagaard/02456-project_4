from src.data_utils.query import Query

def calculateRecall(relevancies: list[bool], query: Query):
    return sum(relevancies) / min(len(relevancies), query.getNumberOfRelevantDocuments())

def calculatePrecision(relevancies: list[bool]):        # https://en.wikipedia.org/wiki/Precision_and_recall
    return sum(relevancies) / len(relevancies)

def calculateReciprocalRank(relevancies: list[bool]):       # https://en.wikipedia.org/wiki/Mean_reciprocal_rank
    for rank, is_it_relevant in enumerate(relevancies, start = 1):
        if is_it_relevant == True:
            return 1 / rank
    return 0

def Evaluate(relevancies: list[list[bool]], queries: list[Query]):
    assert len(relevancies) == len(queries), 'The number of relevant passages must match the number of queries'
    scores = {'recall': None, 'precision': None, 'mrr': None}
    n_queries = len(queries)
    total_recall = 0
    total_precision = 0
    total_reciprocal_rank = 0
    
    for i in range(n_queries):
        total_recall += calculateRecall(relevancies[i], queries[i])
        total_precision += calculatePrecision(relevancies[i])
        total_reciprocal_rank += calculateReciprocalRank(relevancies[i])
    
    scores['recall'] = total_recall / n_queries
    scores['precision'] = total_precision / n_queries
    scores['mrr'] = total_reciprocal_rank / n_queries
    return scores
