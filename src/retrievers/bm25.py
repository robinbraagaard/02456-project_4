from scipy.sparse import lil_matrix
from src.retrievers.tf_idf import TFIDF
from src.data_utils.document import Document
import numpy as np

class BM25(TFIDF):
    def __init__(self, documents: list[dict] = None, index_path: str = None, k1: float = 1.5, b: float = 0.75) -> None:
        super(BM25, self).__init__(documents, index_path)
        self.k1 = k1
        self.b = b
        self.idf = self.GetBM25InverseDocumentFrequencies()
        self.bm25_matrix = self.GetDocumentsBM25Vectors()

    
    def GetDocumentLengths(self):
        document_lengths = {}
        average_document_length = 0
        for document in self.index.GetDocuments():
            length = len(self.PreprocessText(document.GetText()))
            document_lengths[document] = length
            average_document_length += length
        return document_lengths, average_document_length/len(self.index.GetDocuments())
    
    # TODO: Add methods for computing self.bm25_matrix

    def GetBM25InverseDocumentFrequencies(self) -> dict[str, float]:
        """
        Returns a dict with terms and their corresponding inverse document frequencies.
        """
        N = len(self.index.GetDocuments())
        frequencies = self.GetDocumentFrequencies()
        idf_values = {}
        for term in frequencies:
            idf_values[term] = np.log((N + 1)/ ((frequencies[term] + 0.5)))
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

    def GetDocumentsBM25Vectors(self):
        """
        Returns a n_documents x n_terms matrix whose element (i, j) is the bm25 score of the j'th term in the i'th document.
        """
        # Create a mapping from terms to indices
        self.term_to_index = {term: idx for idx, term in enumerate(self.corpus_vocabulary)}

        # Initialize a sparse matrix
        n_documents = len(self.index.GetDocuments())
        n_terms = len(self.corpus_vocabulary)
        bm25_matrix = lil_matrix((n_documents, n_terms), dtype=np.float32)

        # Add bm25 code

        documents = self.index.GetDocuments()
        document_lengths, average_document_length = self.GetDocumentLengths()

        for i in range(n_documents):
            document = documents[i]
            term_counts = self.GetDocumentTermCounts(document)

            for term in term_counts:
                TF = (term_counts[term] * (self.k1 + 1)) / (term_counts[term] + self.k1 * (1 - self.b + self.b*(document_lengths[document] / average_document_length)))
                IDF = self.idf[term]

                column = self.term_to_index[term]
                bm25_matrix[i, column] = TF * IDF

        return bm25_matrix.tocsr()
            

    def CalculateScores(self, queries: list[str]):
        """Calculate scores for a query
        
        Args:
            query (str): The query to calculate scores for
        
        Returns:
            np.array: An array of scores for each document
        """
        query_vector = self.QueryToVector(queries)
        scores = query_vector.dot(self.bm25_matrix.T).toarray()
        return scores