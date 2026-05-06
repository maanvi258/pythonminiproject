# Heart Disease Prediction

---

## Loading Dataset
#importing libraries
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
import copy,math
import warnings
warnings.filterwarnings("ignore", category=FutureWarning)

#Loading Dataset
db = pd.read_csv('heart.csv')
---

## Dataset Description
print("Dataset Shape:", db.shape)
print("\nFirst few rows:")
print(db.head())
print("\nDataset Info:")
print(db.info())
Problem Type: Binary Classification

---
## EDA
print("\nTarget Variable Distribution:")
print(db['target'].value_counts())
##Statistical Summary
print("\nStatistical Summary:")
for col in ['age', 'trestbps', 'chol', 'thalach', 'oldpeak']:
    print(f"\nColumn Name: {col}")
    print(f"Mean: {db[col].mean().__round__(2)}")
    print(f"Median: {db[col].median()}")
    print(f"Mode: {db[col].mode()[0]}")
    print(f"Standard Deviation: {db[col].std()}")
## Data Visualization
#Target distribution
plt.figure(figsize=(6,4))
db['target'].value_counts().plot(kind='bar', color=['skyblue', 'red'])
plt.title('Target Variable Distribution')
plt.xlabel('Target')
plt.ylabel('Count')
plt.show()
#Feature relationship (correlation heatmap or 2-feature scatter)
plt.figure(figsize=(8,6))
sns.heatmap(db.corr(), annot=True, fmt=".2f")
plt.title('Correlation Heatmap')
plt.show()

#Outlier check (boxplot or histogram)
db.hist(figsize=(12,8), edgecolor='black')
plt.show()
### Findings

● **What the target distribution indicates (skew, imbalance, spread)**

Target Distribution indicates low class imbalance as both bars in histogram are of similar height.

● **Any strong feature relationships or lack thereof**

*Relationships With target*:
Features like cp(0.43),thalach(0.42),slope(0.35),restecg(0.13) have the highest positive correlation with target.
Features like exang(-0.44),oldpeak(-0.44),ca(-0.38),thal(-0.34) have highest negative correlation with target.

*Notable relationships among features*:
oldpeak vs slope: −0.58
cp vs exang: −0.40
age vs thalach: −0.39
thalach vs exang: −0.38
thalach vs oldpeak: −0.35

● **Presence of outliers or scale differences and their possible impact**

Outliers are present in chol,trestbps,oldpeak

Scale indifference in features like chol(100-600), trestbps(100-200), thalach(~80-200).

Impact: Outliers may distort distributions or large range features might dominate. Hence, scaling is necessary.

---
## Data Preprocessing

# Missing Value Handling
print("\nMissing Values:")
print(db.isnull().sum())
#Splitting Dataset
def train_test_split(db, test_size=0.2, random_state=15):
    testset_size=int(len(db)*test_size)
    train_set,test_set=np.split(db.sample(frac=1, random_state=random_state), [len(db)-testset_size])
    return train_set, test_set
def divide_features_labels(db):
    X = db[db.columns[:-1]].values
    y=db[db.columns[-1]].values
    return X, y
train_set, test_set = train_test_split(db, test_size=0.2, random_state=30)
#Feature Scaling-Standardization:
for col in ['age', 'trestbps', 'chol', 'thalach', 'oldpeak']:
    mean = train_set[col].mean()
    std = train_set[col].std()
    train_set[col] = (train_set[col] - mean) / std
    test_set[col] = (test_set[col] - mean) / std
x_train,y_train=divide_features_labels(train_set)
x_test,y_test=divide_features_labels(test_set)
**Why chosen imputation and encoding methods suit this dataset**

Since the dataset contains no missing values, imputation was not applied to avoid unnecessary distortion of feature distributions. Categorical columns are already numerically encoded, so no extra encoding was required. 

**Whether scaling changes feature dominance**

Standardization prevents large-scale features like chol, trestbps from dominating the gradient updates, improving convergence and allowing the model to better learn based on the data.

**One concrete data-leakage risk in this dataset and how it was avoided**

A concrete leakage risk is feature scaling using mean and std computed from the full dataset, which leads to test data affecting training data. This was avoided by computing mean & std only on the training split and applying the same transformation to the test split.

---
## Logistic Regression: Supervised Learning Model
def sigmoid(z):
    return 1 / (1 + np.exp(-z))

def predict(X,w,b):
    z=np.dot(X,w)+b
    g=sigmoid(z)
    return g
def compute_cost(X,y,w,b):
    m=X.shape[0]
    cost=0.
    for i in range(m):
        f_i=predict(X[i],w,b)
        cost+=-(y[i]*(np.log(f_i)))-((1-y[i])*(np.log(1-f_i)))
    cost=cost/m
    return cost
def compute_gradient(X, y, w, b):
    m,n = X.shape
    dj_dw = np.zeros((n,))
    dj_db = 0.
    for i in range (m):
        f_i = predict(X[i],w,b)
        err_i=f_i-y[i]
        for j in range(n):
            dj_dw[j]=dj_dw[j]+err_i*X[i,j]
        dj_db=dj_db+err_i
    dj_dw=dj_dw/m
    dj_db=dj_db/m

    return dj_dw,dj_db
def fit(X, y, w_in, b_in, alpha, iters):
    w=copy.deepcopy(w_in)
    b=b_in
    for i in range(iters):
        dj_dw,dj_db=compute_gradient(X,y,w,b)

        w=w-alpha*dj_dw
        b=b-alpha*dj_db

        if i% math.ceil(iters / 10) == 0:
            print(f"Iteration {i:4d}: Cost {compute_cost(X,y,w,b)}")
        
    return w,b
w_tmp  = np.zeros_like(x_train[0])
b_tmp  = 0.
iters = 10000
alpha = 0.1

w_out,b_out=fit(x_train,y_train,w_tmp,b_tmp,alpha,iters)
print(f"\nUpdated parameters: w:{w_out}, b:{b_out}")
##Evaluation
def evaluate_model(X, y, w, b, threshold=0.5):
    m = X.shape[0]
    correct = 0
    for i in range(m):
        f_i = predict(X[i], w, b)
        prediction = 1 if f_i >= threshold else 0
        if prediction == y[i]:
            correct += 1
    accuracy = correct / m
    return accuracy

train_accuracy = evaluate_model(x_train, y_train, w_out, b_out)
test_accuracy = evaluate_model(x_test, y_test, w_out, b_out)
print(f"\nTraining Accuracy: {train_accuracy * 100:.2f}%")
print(f"Testing Accuracy: {test_accuracy * 100:.2f}%")
##Equivalent SKLearn Model
from sklearn.linear_model import LogisticRegression
model = LogisticRegression()
model.fit(x_train, y_train)
sklearn_train_accuracy = model.score(x_train, y_train)
sklearn_test_accuracy = model.score(x_test, y_test)
print(f"\nSKLearn Training Accuracy: {sklearn_train_accuracy * 100:.2f}%")
print(f"SKLearn Testing Accuracy: {sklearn_test_accuracy * 100:.2f}%")
**Effect of algorithm assumptions on results**

Assumption 1: Features combine linearly in form w.x+b \
Accuracy of ~85% shows that linear decision boundary is sufficient

Assumption 2: Multicollinearity may destabilize weights \
Features having strong correlation on heatmap (oldpeak vs slope) can affect coefficient stability

**Sensitivity to parameters (e.g., k, learning rate)**

The model is sensitive to learning rate alpha; Too high alpha causes divergence, while too low alpha slows training. With alpha=10000 and 10,000 iterations the cost decreases smoothly, indicating stable convergence. Final accuracy can also depend on classification threshold(default 0.5).

**Where and why errors occur (at least one concrete example)**

A failure occurs when predicted probability is exactly 0 or 1, which causes log(0) in `compute_cost` and causing NaN cost.

---
## K-Means Clustering: Unsupervised Model

def kMeans_init_centroids(X, K):
    randidx = np.random.permutation(X.shape[0])
    centroids = X[randidx[:K]]
    return centroids
def find_nearest_centroid(X, centroids):
    K = centroids.shape[0]
    idx = np.zeros(X.shape[0], dtype=int)
    for i in range(X.shape[0]):
        dist=[]
        for j in range(K):
            a=np.linalg.norm(X[i]-centroids[j])
            dist.append(a)
        idx[i]=np.argmin(dist)
    return idx
def compute_centroids(X,idx,K):
    m, n = X.shape
    centroids = np.zeros((K, n))
    for i in range(K):
        points=X[idx==i]
        centroids[i]=np.mean(points,axis=0)
    return centroids
def run_kMeans(X,centroids,iter):
    K=centroids.shape[0]
    for i in range(iter):
        idx=find_nearest_centroid(X,centroids)
        centroids=compute_centroids(X,idx,K)
        if i%10==0:
            print(f"Iteration {i} Completed\n")
    return centroids,idx
def predict_kmeans(X,centroids):
    dist=[]
    for j in range(centroids.shape[0]):
        a=np.linalg.norm(X-centroids[j],axis=1)
        dist.append(a)
    dist=np.array(dist)
    idx=np.argmin(dist,axis=0)
    return idx
K = 2
max_iters = 100

initial_centroids = kMeans_init_centroids(x_train, K)

centroids, idx = run_kMeans(x_train, initial_centroids, max_iters)
def evaluate_kMeans(X,y,centroids):
    idx=predict_kmeans(X,centroids)
    m=X.shape[0]
    correct=0
    for i in range(m):
        if idx[i]==y[i]:
            correct+=1
    accuracy=correct/m
    return accuracy
kMeans_train_accuracy=evaluate_kMeans(x_train,y_train,centroids)
kMeans_test_accuracy=evaluate_kMeans(x_test,y_test,centroids)

print(f"\nK-Means Training Accuracy: {kMeans_train_accuracy * 100:.2f}%")
print(f"K-Means Testing Accuracy: {kMeans_test_accuracy * 100:.2f}%")
#Visualization
plt.figure(figsize=(10,2))
for k in range(K):
    cluster_points=x_train[predict_kmeans(x_train,centroids)==k]
    plt.scatter(cluster_points[:,0],cluster_points[:,1],label=f'Cluster {k}')
plt.scatter(centroids[:,0],centroids[:,1],s=300,c='red',marker='X',label='Centroids')
plt.show()
