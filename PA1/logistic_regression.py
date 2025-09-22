# CS542 Fall 2025 Programming Assignment 1
# Logistic Regression Classifier

import os
import numpy as np
from collections import defaultdict
from math import ceil
from random import Random


'''
Computes the logistic function.
'''
def sigma(z):
    return 1 / (1 + np.exp(-z))

class LogisticRegression():

    def __init__(self, n_features=4):
        
        # Be sure to use the right class_dict for each data set
        self.class_dict = {'neg': 0, 'pos': 1}
#         self.class_dict = {'action': 0, 'comedy': 1}

        # Use of self.feature_dict is optional for this assignment
        self.feature_dict = {'fast': 0, 'couple': 1, 'shoot': 2, 'fly': 3, 'fun':4}
        
        # Use with self.feature_dict:
#         self.n_features = len(self.feature_dict) 

        # Use with self.class_dict (when self.feature_dict is not used):
        self.n_features = n_features 
    
        self.theta = np.zeros(self.n_features + 1) # weights (and bias)

    '''
    Loads a dataset. Specifically, returns a list of filenames, and dictionaries
    of classes and documents such that:
    classes[filename] = class of the document
    documents[filename] = feature vector for the document (use self.featurize)
    '''
    def load_data(self, data_set):
        filenames = []
        classes = dict()
        documents = dict()
        # iterate over documents
        for root, dirs, files in os.walk(data_set):
            label = os.path.basename(root) # Extracts the last component of the path
            if label not in self.class_dict:
                continue 
            for name in files:
                path = os.path.join(root, name)
                with open(path, "r", encoding="utf-8", errors="ignore") as f:
                    # BEGIN STUDENT CODE
                    # Store list of tokens. We featurize in self.featurize(documents[name])
                    # grader-safe
                    # END STUDENT CODE
        return filenames, classes, documents

    '''
    Given a document (as a list of words), returns a feature vector.
    Note that the last element of the vector, corresponding to the bias, is a
    "dummy feature" with value 1.
    '''
   
    
    def featurize(self, document):
        vector = np.zeros(self.n_features + 1)
        
        # Rail guard. Works in case documents are lists or strings.
        tokens = document if isinstance(document, list) else str(document).lower().split() 
        
        # your code here
        # BEGIN STUDENT CODE
        # END STUDENT CODE
        
        vector[-1] = 1
        return vector

    '''
    Trains a logistic regression classifier on a training set.
    '''
    def train(self, train_set, batch_size=3, n_epochs=1, eta=0.1):
        filenames, classes, documents = self.load_data(train_set) 
        filenames = sorted(filenames)
        n_minibatches = ceil(len(filenames) / batch_size)
        
        for epoch in range(n_epochs):
            print("Epoch {:} out of {:}".format(epoch + 1, n_epochs))
            loss = 0
            
            for i in range(n_minibatches):
                # list of filenames in minibatch
                minibatch = filenames[i * batch_size: (i + 1) * batch_size]
                
                # Explore first document and get info about the shape (to make sure x and theta are compatible)
                first_vector = self.featurize(documents[minibatch[0]])
                shape = first_vector.shape[0]
                
                # Preventing theta to be of wrong length
                if getattr(self, "theta", None) is None or self.theta.shape[0] != shape:
                    self.theta = np.zeros(shape, dtype=np.float64)
                    
                # create and fill in matrix x and vector y
                # BEGIN STUDENT CODE
        
                # compute y_hat
                # update loss
                # Prevent logs from seeing any zeros (avoid getting infinites during training)
                # compute gradient
                # update weights (and bias)
                # END STUDENT CODE
                
            loss /= len(filenames)
            print("Average Train Loss: {}".format(loss))
            # randomize order
            Random(epoch).shuffle(filenames)
            filenames.sort()

    '''
    Tests the classifier on a development or test set.
    Returns a dictionary of filenames mapped to their correct and predicted
    classes such that:
    results[filename]['correct'] = correct class
    results[filename]['predicted'] = predicted class
    '''
    def test(self, dev_set):
        results = defaultdict(dict)
        filenames, classes, documents = self.load_data(dev_set)
        for name in filenames:
            # get most likely class (recall that P(y=1|x) = y_hat)
            # BEGIN STUDENT CODE
            # END STUDENT CODE
        return results

    '''
    Given results, calculates the following:
    Precision, Recall, F1 for each class
    Accuracy overall
    Also, prints evaluation metrics in readable format.
    '''

    def evaluate(self, results):
        pass


if __name__ == '__main__':
    
    # Use with self.feature_dict:
#     lr = LogisticRegression() 

#     Use with self.class_dict (when self.feature_dict is not used):
    lr = LogisticRegression(n_features=400) 
    
    # Make sure these point to the right directories
    lr.train('movie_reviews/dev', batch_size=300, n_epochs=100, eta=0.01)
#     lr.train('movie_reviews_small/train', batch_size=1, n_epochs=10, eta=0.1)
#     lr.train('movie_reviews_test/train', batch_size=1, n_epochs=10, eta=0.1)
    results = lr.test('movie_reviews/dev')
#     results = lr.test('movie_reviews_small/test')
#     results = lr.test('movie_reviews_test/test')
    print("results size:", len(results))
    lr.evaluate(results)
