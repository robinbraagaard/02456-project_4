from src.data_utils.document import Document
from src.retrievers.base_retriever import Retriever
import numpy as np
from scipy.sparse import lil_matrix


class TFIDF(Retriever):
    def __init__(self, documents: list[dict] = None, index_path: str = None) -> None:
        super(TFIDF, self).__init__(documents, index_path)
        self.corpus_vocabulary = self.GetCorpusVocabulary()
        self.idf = self.GetInverseDocumentFrequencies()

        # Only run if we are in TFIDF class
        if type(self) == TFIDF:
            self.tfidf_matrix = self.GetDocumentsTFIDFVectors()

    def PreprocessText(self, text: str) -> list[str]:
        """
        Remove unwanted charatcters from text and lowercase
        """
        words = text.lower().split()
        for w in range(len(words)):
            words[w] = words[w].strip('.,!?()[]{}"\'') 
        return words
        
    def GetQueryVocabulary(self, query: str) -> list[str]:
        """
        Returns all unique words in a query
        """
        query = self.PreprocessText(query)
        query = set(query)
        query = list(query)
        return query
        

    def GetDocumentVocabulary(self, document: Document) -> list[str]:
        """
        Returns all unique words in a document
        """
        text = document.GetText()
        text = self.PreprocessText(text)
        text = set(text)
        text = list(text)
        return text
    
    def GetCorpusVocabulary(self) -> set[str]:
        """
        Returns all unique words in ALL documents.
        """
        # Use map function for more efficient processing
        processed_texts = map(lambda doc: set(self.PreprocessText(doc.GetText())), self.index.GetDocuments())
        corpus_vocabulary = set().union(*processed_texts)
        return corpus_vocabulary

    def GetDocumentFrequencies(self) -> dict[str, int]:
        """
        Returns a dict with terms and counts of how many documents the term occurs in (counted once per document).
        """
        frequencies = {}
        for term in self.corpus_vocabulary:
            frequencies[term] = 0

        for doc in self.index.GetDocuments():
            for term in self.GetDocumentVocabulary(doc):
                frequencies[term] += 1

        return frequencies
        
       
    def GetInverseDocumentFrequencies(self) -> dict[str, float]:
        """
        Returns a dict with terms and their corresponding inverse document frequencies.
        """
        N = len(self.index.GetDocuments())
        frequencies = self.GetDocumentFrequencies()
        idf_values = {}
        for term in frequencies:
            idf_values[term] = np.log(N / (frequencies[term]))
        return idf_values



    def GetDocumentTermCounts(self, document: Document):
        """
        Returns a dict on the form {term: num_occurences} for an input Document.
        """
        term_counts = {}
        for term in self.GetDocumentVocabulary(document):
            term_counts[term] = 0
        for word in self.PreprocessText(document.GetText()):
            term_counts[word] += 1

        return term_counts

    def GetDocumentsTFIDFVectors(self):
        """
        Returns a n_documents x n_terms matrix whose element (i, j) is the td-idf score of the j'th term in the i'th document.
        """
        # Create a mapping from terms to indices
        self.term_to_index = {term: idx for idx, term in enumerate(self.corpus_vocabulary)}

        # Initialize a sparse matrix
        n_documents = len(self.index.GetDocuments())
        n_terms = len(self.corpus_vocabulary)
        tfidf_matrix = lil_matrix((n_documents, n_terms), dtype=np.float32)

        # TODO: Add tf-idf code

        documents = self.index.GetDocuments()

        for i in range(n_documents):
            document = documents[i]
            term_counts = self.GetDocumentTermCounts(document)
            if len(term_counts) == 0:
                continue                # Some documents can be empty in dataset.

            max_count = max(term_counts.values())

            for term in term_counts:
                TF = term_counts[term] / max_count
                IDF = self.idf[term]
                
                column = self.term_to_index[term] 
                tfidf_matrix[i, column] = TF * IDF
                
        return tfidf_matrix.tocsr()   # Convert to CSR format for efficient row slicing
    
    def QueryToVector(self, queries: list[str]):
        """ Converts a query or batch of queries into a sparse vector matching the vocab size with counts
        of how many times the term occurs.
        
        Args:
            query (str): The query to convert
        
        Returns:
            csr_matrix: A sparse vector representation of the query
        """
        query_vector = lil_matrix((len(queries), len(self.corpus_vocabulary)), dtype=np.float32)

        # TODO: add code
    
        for i in range(len(queries)):
            query = queries[i]
            words = self.PreprocessText(query)
            for w in words:
                if w not in self.term_to_index:
                    continue
                column = self.term_to_index[w]
                query_vector[i, column] += 1
    
        return query_vector.tocsr()

    #@time_func
    def CalculateScores(self, queries: list[str]):
        """Calculate scores for a query
        
        Args:
            query (str): The query to calculate scores for
        
        Returns:
            np.array: An array of scores for each document

            num_queries x num_documents where (i, j) = ∑_i TF-IDF(q_i, D_j; D) 
        
        """
        # Convert the queries to a vector
        query_vectors = self.QueryToVector(queries) # n_queries x vocab size
        scores = query_vectors.dot(self.tfidf_matrix.T).toarray() # n_queries x n_documents
        return scores
    