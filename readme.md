## **Facial Recognition System**

An end-to-end facial recognition and verification system built with PyTorch, OpenCV, FastAPI, and vanilla HTML/CSS/JavaScript. The model learns 128-dimensional L2-normalized face embeddings on the Labeled Faces in the Wild (LFW) dataset using a Siamese CNN trained with custom triplet loss and online triplet mining.



## Setup & Installation

1. Clone the repository:bash
git clone https://github.com/Rummantouqeer/facial-recognition-project.git
cd facial-recognition-project

2. Install dependencies:bash
pip install -r requirements.txt
Use code with caution.


## How to Run


1. Training & Experiments (Google Colab / Jupyter)

Open 01_exploringdata.ipynb to view or re run dataset exploration, identity disjoint splitting (70% train / 15% validation / 15% test), triplet mining experiments, and model training. The best checkpoint is saved to models/facenet_best.pt.

2. Evaluation & Threshold Selection (test.py)

Run the standalone evaluation script on unseen test identities (contains zero training code):
bash
python test.py

This script computes verification ROC-AUC, selects the optimal squared-distance threshold (0.5664), evaluates gallery identification with "Unknown" stranger rejection, saves the threshold into models/facenet_best.pt, and outputs evaluation plots into plots/.

3. Live Web Application (app.py)

Start the FastAPI server:
bash
python -m uvicorn app:app --reload

Open http://127.0.0.1:8000 in your browser:
1. Add people: Enrol a name and clear front facing photo into the gallery.
2. Photo: Upload an image to detect faces, view bounding boxes, distance scores, latency (ms), and FPS.
3. Video: Upload a video file and adjust Frame Skip (default every 3rd frame) for smooth playback.
4. Webcam: Run real time webcam recognition with configurable frame skipping and live FPS telemetry.

Experimental Results & Justifications


1. Dataset Exploration (image_sizes.png)

• Total Images: 13,233 color images across 5,749 unique people (62×47×3 cropped tensors; 250×250 original lfw_funneled files).
• Class Imbalance: 4,069 identities have only 1 photo, while the largest class (George W. Bush) has 530 photos.
• Identity Disjoint Split: Split by person (4,024 train, 862 val, 863 test) with verified zero overlap.

2. Triplet Mining Comparison (loss_comparison.png & auc_comparison.png)

• Easy Mining (0.8050 AUC): Selects negatives already beyond the margin (d_an >= d_ap + 0.2), resulting in near zero training loss (0.0619 → 0.0114) and slow validation improvement.
• Semi-Hard Mining (0.8575 AUC): Selects negatives inside the margin zone (d_ap < d_an < d_ap + 0.2), producing steady loss convergence (0.0985 → 0.0498) and the highest validation AUC.
• Hard Mining (0.8178 AUC): Selects the closest lookalike (argmin), keeping training loss near the margin (~0.2000) and causing a temporary validation AUC drop at Epoch 7 (0.7188) before recovering.

3. Hyperparameter Justification (Compared at Epoch 5)


Experiment	Margin	Embedding Size	Epoch 5 Val AUC	Epoch 10 Val AUC
Easy Mining
	0.2	128	0.7850	0.8050
Semi-Hard Mining (Selected)
	0.2	128	0.8130	0.8575
Hard Mining
	0.2	128	0.7712	0.8178
Semi-Hard (Larger Margin)
	0.5	128	0.8021	—
Semi-Hard (Smaller Embedding)
	0.2	64	0.7932	—

3. Hyperparameter Justification (Compared at Epoch 5)Export to Sheets
• Margin (0.2 vs 0.5): margin = 0.2 outperformed 0.5 by +0.0109 AUC at Epoch 5 because a smaller margin prevents early gradient collapse on L2-normalized unit embeddings.
• Embedding Size (128 vs 64): embedding_size = 128 outperformed 64 by +0.0198 AUC at Epoch 5, providing higher representational capacity for subtle facial variations.

4. Unseen Test Set Evaluation (roc_and_hist.png, pca_embeddings.png, examples.png)

• Verification (2,000 test pairs): ROC-AUC = 0.8423, Best Squared-Distance Threshold = 0.5664, Accuracy = 77.55%.
• Identification (20 known test people + 10 "Unknown" strangers): Both Nearest Neighbor and Class Centroids achieved 11/30 accuracy. Class Centroids was selected for deployment because storing one mean embedding per enrolled identity reduces memory usage and speeds up real-time inference.
