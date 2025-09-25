
import numpy as np
from sklearn.metrics import confusion_matrix, ConfusionMatrixDisplay, accuracy_score
from util import load, build_vocabulary, get_bags_of_sifts, createHistogram, translateNumberToLabel
from matplotlib import pyplot as plt
from classifiers import nearest_neighbor_classify, svm_classify

print('Getting paths and labels for all train and test data\n')
train_image_paths, train_labels = load("sift/train")
test_image_paths, test_labels = load("sift/test")

''' Step 1: Represent each image with the appropriate feature
 Each function to construct features should return an N x d matrix, where
 N is the number of paths passed to the function and d is the 
 dimensionality of each image representation. '''

        
print('Extracting SIFT features\n')
#TODO: You code build_vocabulary function in util.py
kmeans = build_vocabulary(train_image_paths, vocab_size=200)

#TODO: You code get_bags_of_sifts function in util.py 
train_image_feats = get_bags_of_sifts(train_image_paths, kmeans)
test_image_feats = get_bags_of_sifts(test_image_paths, kmeans)
        
#If you want to avoid recomputing the features while debugging the
#classifiers, you can either 'save' and 'load' the extracted features
#to/from a file.

''' Step 2: Classify each test image by training and using the appropriate classifier
 Each function to classify test features will return an N x l cell array,
 where N is the number of test cases and each entry is a string indicating
 the predicted one-hot vector for each test image.'''

print('Using nearest neighbor classifier to predict test set categories\n')
#TODO: YOU CODE nearest_neighbor_classify function from classifers.py
pred_labels_knn = nearest_neighbor_classify(train_image_feats, train_labels, test_image_feats)
createHistogram(train_image_feats, train_image_paths)

print('Using support vector machine to predict test set categories\n')
#TODO: YOU CODE svm_classify function from classifers.py
pred_labels_svm = svm_classify(train_image_feats, train_labels, test_image_feats)

print('---Evaluation---\n')

knn_accuracy = accuracy_score(pred_labels_knn, test_labels)
svm_accuracy = accuracy_score(pred_labels_svm, test_labels)

print("KNN Score: ", round(knn_accuracy, 3))
print("SVM Score: ", round(svm_accuracy, 3))

label = translateNumberToLabel(test_image_paths, test_labels)
confusion_matrix_knn_sift = confusion_matrix(pred_labels_knn, test_labels)
disp = ConfusionMatrixDisplay(confusion_matrix=confusion_matrix_knn_sift, display_labels=label)
disp.plot()
plt.title("Confusion Matrix for KNN")
plt.show() 


confusion_matrix_svm_sift = confusion_matrix(pred_labels_svm, test_labels)
disp = ConfusionMatrixDisplay(confusion_matrix=confusion_matrix_svm_sift, display_labels=label)
disp.plot()
plt.title("Confusion Matrix for SVM")
plt.show() 

