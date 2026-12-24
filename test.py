import os
import numpy as np
import torch
import matplotlib.pyplot as plt
from sklearn.datasets import fetch_lfw_people
from sklearn.metrics import roc_curve, auc, accuracy_score
from sklearn.decomposition import PCA
from model import FaceNet

os.makedirs("plots", exist_ok=True)

# C1: Load saved model (no training code)
ckpt = torch.load("models/facenet_best.pt", map_location="cpu", weights_only=True)
model = FaceNet(emb_dim=ckpt["embedding_size"])
model.load_state_dict(ckpt["weights"])
model.eval()

# Load unseen test_people (exact same seed 42 split as Colab)
lfw = fetch_lfw_people(min_faces_per_person=0, color=True)
counts = np.bincount(lfw.target)
people = np.arange(len(lfw.target_names))
np.random.seed(42)
np.random.shuffle(people)
test_people = people[int(0.85 * len(people)):]

# C2: Verification (1,000 same + 1,000 different pairs)
test_a = test_people[counts[test_people] >= 2]
pairs, labels = [], []
for _ in range(1000):
    x = np.random.choice(test_a)
    a, p = np.random.choice(np.where(lfw.target == x)[0], 2, replace=False)
    n = np.random.choice(np.where(lfw.target == np.random.choice(test_people[test_people != x]))[0])
    pairs += [(a, p), (a, n)]
    labels += [1, 0]

v1 = torch.tensor(lfw.images[[i for i, j in pairs]]).permute(0, 3, 1, 2)
v2 = torch.tensor(lfw.images[[j for i, j in pairs]]).permute(0, 3, 1, 2)
with torch.no_grad():
    dists = ((model(v1) - model(v2)) ** 2).sum(1).numpy()

fpr, tpr, thresholds = roc_curve(labels, -dists)
roc_auc = auc(fpr, tpr)
best_thresh = float(-thresholds[np.argmax(tpr - fpr)])
acc = accuracy_score(labels, dists < best_thresh)
print(f"[Verification] AUC: {roc_auc:.4f} | Best Threshold: {best_thresh:.4f} | Accuracy: {acc:.4f}")

# Save threshold into checkpoint for Part D (B4 requirement)
ckpt["threshold"] = best_thresh
torch.save(ckpt, "models/facenet_best.pt")

# C3: Identification (Compare Nearest Neighbor vs Class Centroids + "Unknown")
gallery_embs, gallery_names, centroids, queries = [], [], {}, []
for p in test_a[:20]:
    photos = np.where(lfw.target == p)[0]
    embs = model(torch.tensor(lfw.images[photos]).permute(0, 3, 1, 2)).detach()
    name = lfw.target_names[p]
    for e in embs[:-1]:
        gallery_embs.append(e)
        gallery_names.append(name)
    centroids[name] = embs[:-1].mean(dim=0)
    queries.append((embs[-1], name, photos[-1]))

for p in test_people[counts[test_people] == 1][:10]:
    idx = np.where(lfw.target == p)[0][0]
    emb = model(torch.tensor(lfw.images[idx:idx+1]).permute(0, 3, 1, 2)).detach()[0]
    queries.append((emb, "Unknown", idx))

nn_correct, cent_correct, results_log = 0, 0, []
for q_emb, true_name, idx in queries:
    # Nearest Neighbor
    nn_dists = [((q_emb - e) ** 2).sum().item() for e in gallery_embs]
    nn_idx = int(np.argmin(nn_dists))
    nn_pred = gallery_names[nn_idx] if nn_dists[nn_idx] < best_thresh else "Unknown"
    nn_correct += (nn_pred == true_name)

    # Class Centroids
    c_names = list(centroids.keys())
    c_dists = [((q_emb - centroids[n]) ** 2).sum().item() for n in c_names]
    c_idx = int(np.argmin(c_dists))
    c_pred = c_names[c_idx] if c_dists[c_idx] < best_thresh else "Unknown"
    cent_correct += (c_pred == true_name)
    results_log.append((idx, true_name, c_pred, c_dists[c_idx]))

print(f"[Identification] Nearest Neighbor: {nn_correct}/{len(queries)} | Class Centroids: {cent_correct}/{len(queries)}")

# C4: Plots (ROC, Distance Histogram, PCA, Correct/Wrong Examples)
labels_np = np.array(labels)
fig, ax = plt.subplots(1, 2, figsize=(11, 4))
ax[0].plot(fpr, tpr, label=f"AUC = {roc_auc:.3f}")
ax[0].set_title("ROC Curve"); ax[0].set_xlabel("FPR"); ax[0].set_ylabel("TPR"); ax[0].legend()

ax[1].hist(dists[labels_np == 1], bins=30, alpha=0.6, label="Same Person")
ax[1].hist(dists[labels_np == 0], bins=30, alpha=0.6, label="Different Person")
ax[1].axvline(best_thresh, color="red", linestyle="--", label=f"Threshold={best_thresh:.2f}")
ax[1].set_title("Distance Histogram"); ax[1].set_xlabel("Squared Distance"); ax[1].legend()
plt.tight_layout(); plt.savefig("plots/roc_and_hist.png"); plt.show()

# PCA plot of 6 people with 5+ photos in test set
pca_people = test_people[counts[test_people] >= 5][:6]
all_e, all_l = [], []
for p in pca_people:
    photos = np.where(lfw.target == p)[0][:8]
    embs = model(torch.tensor(lfw.images[photos]).permute(0, 3, 1, 2)).detach().numpy()
    all_e.append(embs)
    all_l.extend([lfw.target_names[p]] * len(embs))

pts = PCA(n_components=2).fit_transform(np.vstack(all_e))
plt.figure(figsize=(7, 5))
for name in set(all_l):
    mask = [l == name for l in all_l]
    plt.scatter(pts[mask, 0], pts[mask, 1], label=name)
plt.title("Test Embeddings (2D PCA)"); plt.legend(fontsize=8)
plt.savefig("plots/pca_embeddings.png"); plt.show()

# Correct and wrong prediction examples
correct_ex = [r for r in results_log if r[1] == r[2]][:2]
wrong_ex = [r for r in results_log if r[1] != r[2]][:2]
examples = correct_ex + wrong_ex
fig, axes = plt.subplots(1, len(examples), figsize=(12, 3))
for ax_i, (idx, true_n, pred_n, dist_v) in zip(axes, examples):
    ax_i.imshow(lfw.images[idx])
    ax_i.set_title(f"True: {true_n}\nPred: {pred_n} ({dist_v:.2f})", fontsize=8)
    ax_i.axis("off")
plt.tight_layout(); plt.savefig("plots/examples.png"); plt.show()
