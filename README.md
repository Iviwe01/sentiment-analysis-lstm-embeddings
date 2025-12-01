# Sentiment Analysis with LSTM Networks and Word Embeddings

**Author:** Iviwe Mtambeka

A comprehensive deep learning project implementing sentiment classification using Bidirectional LSTM/GRU networks with both learned and pre-trained (GloVe) word embeddings. This project includes extensive experiments on imbalanced datasets, class-weighting strategies, and production deployment recommendations.

## Project Overview

This repository contains two main classification tasks:

1. **Author Identification**: Multi-class classification (3 authors) achieving 83% accuracy using GloVe embeddings
2. **Airline Twitter Sentiment Analysis**: Sentiment classification (negative/neutral/positive) achieving 79.2% accuracy with 92.1% negative recall on imbalanced data

## Key Features

- **Multiple Architectures**: Baseline BiLSTM, BiGRU, and hybrid LSTM-GRU configurations
- **Embedding Strategies**: Learned embeddings from scratch and pre-trained GloVe 300d vectors
- **Imbalanced Data Handling**: Class weighting, upsampling, and threshold tuning experiments
- **Comprehensive Evaluation**: Learning curves, confusion matrices, per-class metrics, and model comparison tables
- **Production Recommendations**: Detailed analysis with deployment-ready guidance

## Results Summary

### Airline Twitter Sentiment Classification

| Model | Accuracy | Negative Recall | Weighted F1 | Notes |
|-------|----------|----------------|-------------|-------|
| Baseline BiLSTM | **79.20%** | **92.1%** | 0.784 | Best negative recall |
| Neg-Focused Hybrid (1.6×) | **79.23%** | 91.2% | **0.785** | Best F1-score |
| Neg-Focused GRU (2.0×) | 70.17% | 91.2% | 0.645 | Over-correction |
| Balanced Training | 77.10% | 89.3% | 0.766 | Upsampling approach |

**Key Finding:** The baseline BiLSTM with equal class weights achieved the highest negative recall (92.1%) while maintaining excellent overall accuracy, outperforming more complex weighting schemes.

### Author Identification

- **Accuracy**: 83% on 3-class classification
- **Architecture**: Bidirectional LSTM with frozen GloVe embeddings
- **Embeddings**: GloVe 6B 300-dimensional pre-trained vectors

## Dataset Information

### Airline Sentiment Dataset
- **Size**: 14,640 tweets
- **Classes**: Negative (63%), Neutral (17%), Positive (13%)
- **Imbalance**: Highly skewed toward negative sentiment
- **Features**: Tweet text (average 17.65 words, max 36 words)

### Author Dataset
- **Authors**: Mary Shelley (MWS), Edgar Allan Poe (EAP), H.P. Lovecraft (HPL)
- **Features**: Literary text excerpts
- **Max Length**: 100 words per sample

## Technical Implementation

### Dependencies
- TensorFlow/Keras
- NumPy, Pandas
- Scikit-learn
- Matplotlib, Seaborn
- Python 3.x

### Model Architecture (Baseline BiLSTM)
```
Embedding Layer (vocab_size × 128)
    ↓
SpatialDropout1D (0.3)
    ↓
Bidirectional LSTM (128 units, return_sequences=True)
    ↓
GlobalMaxPooling1D
    ↓
Dense (128, relu) + Dropout (0.3)
    ↓
Dense (3, softmax)
```

### Training Configuration
- **Optimizer**: Adam
- **Loss**: Categorical Crossentropy
- **Early Stopping**: Validation accuracy monitoring with patience=2
- **Batch Size**: 128
- **Max Epochs**: 10-15 (early stopped)

## Experiments Conducted

### 1. Class Weighting
Tested asymmetric loss weighting (1.6× and 2.0× for negative class) to address class imbalance. Results showed that excessive weighting (2.0×) paradoxically reduced negative recall below baseline.

### 2. Balanced Training via Upsampling
Oversampled minority classes to equalize training distribution. This approach reduced overall performance, demonstrating that the natural class distribution provides valuable learning signal.

### 3. Threshold Tuning
Adjusted decision thresholds from 0.40 to 0.60. Minimal impact observed (91.2% to 92.0% negative recall), indicating well-calibrated model predictions.

### 4. Pre-trained Embeddings
Leveraged GloVe 6B embeddings for author identification, achieving superior performance compared to learned embeddings alone. Frozen embedding weights with 96% vocabulary coverage.

## Installation and Usage

### Prerequisites
```bash
pip install tensorflow numpy pandas scikit-learn matplotlib seaborn
```

### Download GloVe Embeddings (Optional)
The notebook automatically downloads GloVe 6B embeddings (~860MB) when needed:
```python
# Automatic download handled in notebook
# Manual download: https://nlp.stanford.edu/projects/glove/
```

### Running the Notebook
1. Clone this repository
2. Ensure datasets are in the same directory as the notebook
3. Open `Session_06_Embedding_Assignment.ipynb` in Jupyter
4. Run cells sequentially

## Project Structure
```
.
├── Session_06_Embedding_Assignment.ipynb   # Main notebook with all experiments
├── Airline_sentiment.csv                   # Twitter airline sentiment dataset
├── author_dataset.csv                      # Author identification dataset
├── .gitignore                              # Excludes large GloVe files
└── README.md                               # This file
```

## Key Insights

1. **Simplicity Wins**: The baseline BiLSTM without class weighting achieved the best negative recall, demonstrating that simpler models can outperform complex tuning strategies.

2. **Over-Correction Backfires**: Excessive class weighting (2.0×) reduced performance on the target class while collapsing minority class recall, highlighting the risk of aggressive imbalance correction.

3. **Natural Distribution Matters**: Balanced training via upsampling reduced performance across all metrics, suggesting the original class distribution provides important learning signal.

4. **Pre-trained Embeddings Excel**: GloVe embeddings significantly improved author identification accuracy, capturing rich semantic relationships that learned embeddings alone could not.

## Production Recommendations

For airline sentiment deployment, we recommend:

- **Primary Model**: Baseline BiLSTM (simplest, highest negative recall at 92.1%)
- **Alternative**: Hybrid 1.6× model (best F1-score at 0.785)
- **Monitoring**: Track performance drift as customer language evolves
- **Future Enhancements**: Attention mechanisms, domain-specific embeddings, ensemble methods

## Performance Metrics

### Baseline BiLSTM Detailed Results
- **Overall Accuracy**: 79.20%
- **Negative Class**: 92.1% recall, 83% precision
- **Neutral Class**: 54% recall, 63% precision
- **Positive Class**: 61% recall, 80% precision
- **Weighted F1**: 0.784

## References

- GloVe: Global Vectors for Word Representation (Pennington et al., 2014)
- Bidirectional LSTM: Schuster & Paliwal (1997)
- Airline Twitter Sentiment Dataset: Kaggle/Crowdflower

## License

This project is available for educational and research purposes.

## Contact

**Iviwe Mtambeka**
- GitHub: [@Iviwe01](https://github.com/Iviwe01)

---

*Last Updated: December 2025*
