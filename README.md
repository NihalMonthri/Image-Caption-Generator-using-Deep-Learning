# Image Caption Generator Using Deep Learning

An image captioning system that combines **Computer Vision and Natural Language Processing** to automatically generate natural-language descriptions of images using a CNN-based feature extractor and a Transformer encoder-decoder architecture.

## Overview

This project implements an automated image caption generation model using deep learning. It extracts visual features from input images using a pretrained **InceptionV3** network and generates descriptive captions through a custom **Transformer-based encoder-decoder architecture**.

The model is trained on the **Microsoft COCO 2017 dataset**, learning relationships between visual representations and textual descriptions to generate contextually relevant captions for previously unseen images.

## Model Architecture

The system consists of three major components.

### 1. Image Feature Extraction — InceptionV3

- Uses pretrained InceptionV3 with ImageNet weights.
- Removes the classification head (`include_top=False`).
- Freezes the pretrained CNN parameters.
- Extracts spatial feature representations from input images.
- Reshapes the feature maps into a sequence for Transformer processing.

### 2. Transformer Encoder

- Processes extracted image features.
- Uses multi-head self-attention to learn relationships between different visual regions.
- Incorporates layer normalization and a feed-forward network.
- Produces contextualized image representations.

### 3. Transformer Decoder

- Uses token and positional embeddings to represent input captions.
- Implements masked self-attention to prevent access to future tokens.
- Uses cross-attention to connect generated text with encoded image features.
- Applies feed-forward layers, dropout, and layer normalization.
- Uses a softmax output layer to predict the next word in the caption sequence.

## Dataset

The model uses the **Microsoft COCO 2017 Training Dataset**.

- Images: COCO training images.
- Annotations: Human-written image captions.
- Multiple captions are associated with individual images.

Dataset: [MS COCO](https://cocodataset.org/)

### Data Preprocessing

- Extracts image-caption pairs from the COCO annotations JSON file.
- Converts captions to lowercase.
- Removes punctuation and normalizes whitespace.
- Adds `[start]` and `[end]` tokens to caption sequences.
- Uses TensorFlow `TextVectorization` for tokenization.
- Limits vocabulary size to 10,000 tokens.
- Sets maximum caption sequence length to 40 tokens.
- Resizes images to 299 × 299 pixels.
- Normalizes image pixel values to the range [0, 1].
- Splits the dataset into 80% training and 20% validation sets based on unique image paths.

## Training Configuration

| Parameter | Value |
|---|---:|
| Feature Extractor | InceptionV3 |
| Encoder | Transformer |
| Decoder | Transformer |
| Embedding Dimension | 512 |
| Feed-Forward Units | 512 |
| Encoder Attention Heads | 1 |
| Decoder Attention Heads | 8 |
| Vocabulary Size | 10,000 |
| Maximum Sequence Length | 40 |
| Batch Size | 32 |
| Optimizer | Adam |
| Loss Function | Sparse Categorical Crossentropy |
| Maximum Epochs | 10 |
| Early Stopping Patience | 3 |

The training pipeline also incorporates image augmentation using random horizontal flipping, rotation, and contrast adjustment.

## Model Training

The model is trained using a custom TensorFlow Keras training pipeline.

- Extracts image features using the frozen InceptionV3 network.
- Encodes visual representations using the Transformer encoder.
- Feeds shifted caption sequences into the Transformer decoder.
- Predicts the next token in each caption.
- Applies padding masks when calculating loss and accuracy.
- Uses gradient-based optimization to update the Transformer parameters.
- Implements early stopping with restoration of the best weights.

## Caption Generation

For a new image, the model:

1. Loads and preprocesses the input image.
2. Extracts image features using InceptionV3.
3. Generates contextual visual representations through the Transformer encoder.
4. Initializes the decoder with the `[start]` token.
5. Predicts subsequent words autoregressively using the Transformer decoder.
6. Stops generation when the `[end]` token is produced or the maximum sequence length is reached.

The final output is a natural-language description of the input image.

## Evaluation

The project evaluates generated captions using BLEU (Bilingual Evaluation Understudy), a metric that measures n-gram overlap between generated captions and reference descriptions.

| Evaluation Metric | Score |
|---|---:|
| BLEU-1 | 0.379877 |
| BLEU-2 | 0.167031 |

These scores represent unigram and bigram overlap, respectively.

## Technologies Used

- **Programming Language:** Python
- **Deep Learning Framework:** TensorFlow, Keras
- **Computer Vision:** InceptionV3, PIL
- **Natural Language Processing:** Transformer, TextVectorization
- **Data Processing:** NumPy, Pandas
- **Visualization:** Matplotlib
- **Dataset:** Microsoft COCO 2017

## Installation and Usage

### 1. Clone the Repository

```bash
git clone https://github.com/NihalMonthri/Image-Caption-Generator-using-Deep-Learning.git
cd Image-Caption-Generator-using-Deep-Learning
```

### 2. Install Dependencies

```bash
pip install tensorflow numpy pandas matplotlib pillow tqdm requests
```

### 3. Download the Dataset

Download the MS COCO 2017 training images and captions annotations:

[https://cocodataset.org/#download](https://cocodataset.org/#download)

Organize the dataset so that the image directory and annotation JSON file can be accessed by the notebook.

### 4. Configure Dataset Paths

Update the image directory and annotation file paths in the notebook to match your local dataset location.

### 5. Run the Notebook

```bash
jupyter notebook
```

Open and run `image caption generator.ipynb` sequentially to preprocess the dataset, train the model, and generate captions for sample images.

## Applications

- Automated image description and accessibility.
- Image indexing and content-based retrieval.
- Multimedia content management.
- Computer vision and natural language processing research.

## Future Improvements

- Experiment with larger datasets and more advanced vision-language architectures.
- Improve caption generation quality through hyperparameter optimization.
- Explore beam search and other decoding strategies.
- Evaluate performance using additional metrics such as METEOR, ROUGE-L, and CIDEr.
- Develop an interactive web application for image caption generation.

## Author

**Nihal Monthri**

- GitHub: [NihalMonthri](https://github.com/NihalMonthri)

