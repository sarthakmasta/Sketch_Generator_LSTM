# Conditional Sketch Generation with LSTM

A deep learning model that generates hand-drawn-like sketches conditioned on category labels using LSTM networks and Mixture Density Networks (MDN). Trained on Google's Quick, Draw! dataset with 30 different object categories.

![Generated Sketches](samples.png)

## Model Architecture

**ConditionalSketchLSTM** combines category embeddings with stroke sequences to generate realistic sketches:

- **Category Embedding**: 256-dimensional learned representations for 30 object classes
- **LSTM Backbone**: 4-layer LSTM with hidden dimension of 1024 and 20% dropout
- **MDN Head**: 5-component Gaussian mixture for modeling stroke offsets (Δx, Δy)
- **Pen State Predictor**: Binary classifier for pen-up/pen-down states

**Total Parameters**: ~30M

### Key Design Decisions

1. **Mixture Density Network**: Uses 5 Gaussian components to capture the nature of drawing strokes, allowing the model to represent uncertainty and multiple possible next strokes.

2. **Offset Representation**: Models relative stroke offsets (Δx, Δy) normalized by canvas size rather than absolute coordinates.

3. **Two-Step Training**: Initial training revealed underfitting, so I employed a two-phase approach:
   - **Phase 1** (12 epochs): Warmup + cosine annealing.
   - **Phase 2** (8 epochs): Lower learning rate (0.0002) + cosine annealing. Fine-tuning from best checkpoint.

4. **Temperature-Controlled Sampling**: Generation uses temperature scaling to control creativity.

## Training Process

### Dataset
- **Source**: Google Quick, Draw! dataset
- **Categories**: 30 object classes
- **Samples**: ~1.6M training drawings, ~178K validation
- **Preprocessing**: Stroke sequences converted to (Δx, Δy, pen) format with normalization
- **Loss Function**: Combined MDN negative log-likelihood for stroke offsets + binary cross-entropy for pen states.

## Installation

```bash
# Install dependencies
pip install requirements.txt

# Download the Quick, Draw! dataset (handled automatically in notebook)
```

## Usage

```python
# Load the model
model = ConditionalSketchLSTM(num_categories=30, embedding_dim=256, 
                              hidden_dim=1024, num_layers=4)
model.load_state_dict(torch.load('sketch_lstm_best.pth'))
model.eval()

# Generate a sketch
strokes = generate_sketch('cat', temperature=0.5, max_strokes=150)

# Visualize
plot_sketch(strokes, title='Generated Cat')
```

### Temperature Control
- **Low (0.1-0.3)**: Conservative, faithful to training data
- **Medium (0.4-0.6)**: Balanced creativity and recognizability  
- **High (0.7-1.0)**: Creative, more varied but potentially abstract

## Results

The model successfully generates recognizable sketches across all 30 categories. Lower temperatures (0.25) produce cleaner, and better examples.

## Acknowledgments

Dataset: Google Creative Lab's [Quick, Draw!](https://quickdraw.withgoogle.com/data)

## License

This project is available under the MIT License.
