import numpy as np
from tqdm import tqdm
import matplotlib.pyplot as plt
import json

def CalcHammingDist(B1, B2):
    q = B2.shape[1]
    distH = 0.5 * (q - np.dot(B1, B2.transpose()))
    return distH

def CalcTopMapWithPR(qB, queryL, rB, retrievalL, topk):
    num_query = queryL.shape[0]
    num_gallery = retrievalL.shape[0]
    topkmap = 0
    prec = np.zeros((num_query, num_gallery))
    recall = np.zeros((num_query, num_gallery))
    for iter in tqdm(range(num_query)):
        gnd = (np.dot(queryL[iter, :], retrievalL.transpose()) > 0).astype(np.float32)
        hamm = CalcHammingDist(qB[iter, :], rB)
        ind = np.argsort(hamm)
        gnd = gnd[ind]

        tgnd = gnd[0:topk]
        tsum = np.sum(tgnd).astype(int)
        if tsum == 0:
            continue
        count = np.linspace(1, tsum, tsum)
        all_sim_num = np.sum(gnd)

        prec_sum = np.cumsum(gnd)
        return_images = np.arange(1, num_gallery + 1)

        prec[iter, :] = prec_sum / return_images
        recall[iter, :] = prec_sum / all_sim_num

        assert recall[iter, -1] == 1.0
        assert all_sim_num == prec_sum[-1]

        tindex = np.asarray(np.where(tgnd == 1)) + 1.0
        topkmap_ = np.mean(count / (tindex))
        topkmap = topkmap + topkmap_
    topkmap = topkmap / num_query
    index = np.argwhere(recall[:, -1] == 1.0)
    index = index.squeeze()
    prec = prec[index]
    recall = recall[index]
    cum_prec = np.mean(prec, 0)
    cum_recall = np.mean(recall, 0)

    return topkmap, cum_prec, cum_recall


if __name__ == '__main__':
    plt.rcParams['font.sans-serif'] = 'Times New Roman'
    plt.rcParams['font.size'] = 12
    plt.rcParams['axes.unicode_minus'] = False
    # Precision Recall Curve data
    pr_data = {
        "DHTA": "output/06 PR_curve/DHTA_HashNet32.json",
        "SAAT": "output/06 PR_curve/SAAT_HashNet32.json",
        "Ours": "output/06 PR_curve/HTNN_HashNet32.json",
    }
    N = 150
    # N = -1
    for key in pr_data:
        path = pr_data[key]
        pr_data[key] = json.load(open(path))

    markers = ".........................."
    method2marker = {}
    i = 0
    for method in pr_data:
        method2marker[method] = markers[i]
        i += 1

    plt.figure(figsize=(20, 4.5))

    plt.subplot(131)
    plt.title('HashNet')
    for method in pr_data:
        P, R, draw_range = pr_data[method]["P"], pr_data[method]["R"], pr_data[method]["index"]
        print(len(P))
        print(len(R))
        plt.plot(R, P, linestyle="-", marker='', label=method, linewidth=2.0)
    plt.grid(True, linestyle='--', which='both')
    plt.xlim(0.05, 1)
    plt.ylim(0, 1)
    plt.xlabel('Recall')
    plt.ylabel('Precision')
    plt.legend()

    plt.subplot(133)
    plt.title('HashNet')
    for method in pr_data:
        P, R, draw_range = pr_data[method]["P"][:N], pr_data[method]["R"][:N], pr_data[method]["index"][:N]
        plt.plot(draw_range, P, linestyle="-", marker='', label=method, linewidth=2.0)
    plt.xlim(50, 1000)
    plt.ylim(0, 1)
    plt.grid(True, linestyle='--', which='both')
    plt.xlabel('Number of Top Ranked Samples')
    plt.ylabel('Precision')
    plt.legend()
    plt.savefig("output/pr_HashNet.svg")
    plt.show()

