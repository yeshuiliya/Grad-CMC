import numpy as np
from sklearn import metrics
from scipy.optimize import linear_sum_assignment

def bestMap(y_pred, y_true):
    D = max(y_pred.max(), y_true.max()) + 1
    w = np.zeros((D, D), dtype=np.int64)
    for i in range(y_pred.size):
        w[y_pred[i], y_true[i]] += 1
    ind = linear_sum_assignment(w.max() - w)
    np.asarray(ind)
    ind = np.transpose(ind)
    label=np.zeros(y_pred.size)
    for i in range(y_pred.size):
        label[i]=ind[y_pred[i]][1]
    return label.astype(np.int64)

def cluster_acc(y_true, y_pred):
    y_true = y_true.astype(np.int64)
    assert y_pred.size == y_true.size
    D = max(y_pred.max(), y_true.max()) + 1
    w = np.zeros((D, D), dtype=np.int64)
    for i in range(y_pred.size):
        w[y_pred[i], y_true[i]] += 1
    ind = linear_sum_assignment(w.max() - w)
    indx_list = []
    for i in range(len(ind[0])):
        indx_list.append((ind[0][i], ind[1][i]))
    return sum([w[i1, j1] for (i1, j1) in indx_list]) * 1.0 / y_pred.size

def purity(y_true, y_pred):
    y_voted_labels = np.zeros(y_true.shape)
    labels = np.unique(y_true)
    ordered_labels = np.arange(labels.shape[0])
    for k in range(labels.shape[0]):
        y_true[y_true == labels[k]] = ordered_labels[k]
    labels = np.unique(y_true)
    bins = np.concatenate((labels, [np.max(labels)+1]), axis=0)

    for cluster in np.unique(y_pred):
        hist, _ = np.histogram(y_true[y_pred == cluster], bins=bins)
        winner = np.argmax(hist)
        y_voted_labels[y_pred == cluster] = winner

    return metrics.accuracy_score(y_true, y_voted_labels)

def clusteringMetrics(trueLabel, predictiveLabel):
    y_pred = bestMap(predictiveLabel,trueLabel)
    ACC = cluster_acc(trueLabel, y_pred)
    NMI = metrics.normalized_mutual_info_score(trueLabel, y_pred)
    Purity = purity(trueLabel.reshape((-1, 1)), y_pred.reshape(-1, 1))
    ARI = metrics.adjusted_rand_score(trueLabel, y_pred)
    Fscore = metrics.fowlkes_mallows_score(trueLabel, y_pred)
    Precision = metrics.precision_score(trueLabel, y_pred, average='macro')
    Recall = metrics.recall_score(trueLabel, y_pred, average='macro')
    VMeasure = metrics.v_measure_score(trueLabel, y_pred)
    return ACC, NMI, ARI, Purity, Fscore, Precision, Recall, VMeasure

def test(y_true, y_pred):
    acc, nmi, ari, pur, fscore, precision, recall, vmeasure = clusteringMetrics(y_true, y_pred)
    print("ACC: %.4f, NMI: %.4f, ARI: %.4f, PUR: %.4f, Fscore: %.4f, Precision: %.4f, Recall: %.4f, V-measure: %.4f, " %
          (acc, nmi, ari, pur, fscore, precision, recall, vmeasure))
    return acc, nmi, ari, pur, fscore, precision, recall, vmeasure
