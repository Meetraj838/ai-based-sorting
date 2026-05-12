# LearnedSort — AI-Based Sorting Algorithm

A Python implementation of a **learned index-based sorting algorithm** that trains a linear CDF model on a sample of the input data to predict each element's final sorted position, enabling sub-linear bucket placement before falling back to classical sorting for cleanup.

Comes with two visualization modes — a **live Matplotlib dashboard** and a **browser-based web visualizer** — as well as a benchmark suite comparing it against Python's built-in `sorted()` and NumPy's sort.

---

## How It Works

Traditional sorting algorithms are comparison-based and distribution-agnostic. LearnedSort exploits the structure of the input distribution by learning a model of it first.

**Six phases per recursion level:**

1. **Sampling** — Draw a small random sample from the input (default: 10%)
2. **Model Training** — Fit a linear regression over the empirical CDF of the sample to approximate `P(X ≤ x)`
3. **Bucket Assignment** — Use the trained model to predict each element's normalized position and map it to a bucket index
4. **Recursive Sort** — Recursively sort each bucket; fall back to insertion sort for buckets below a size threshold
5. **Insertion Pass** — Run a global insertion sort pass over the concatenated result to correct inter-bucket ordering errors from model inaccuracies
6. **Overflow Merge** — Merge-sort any elements that exceeded bucket capacity back into the result

```
Input Array
    │
    ├─► Sample → Train CDFModel (linear regression)
    │
    ├─► Predict bucket index for each element → BucketManager
    │         │
    │         ├─ Buckets with capacity  →  Recursive LearnedSort
    │         └─ Overflow               →  Insertion Sort / Merge
    │
    └─► Insertion Pass → Final sorted output
```

---

## Project Structure

```
AI BASED SORTING/
├── main.py                        # Entry point — CLI, data generation, live dashboard
├── requirements.txt
│
├── algorithm/
│   ├── learned_sort.py            # Core LearnedSort class + SortConfig
│   ├── linear_model.py            # CDFModel — linear CDF approximator
│   ├── bucket.py                  # BucketManager — capacity-limited buckets + overflow
│   ├── insertion_sort.py          # Instrumented insertion sort (fallback)
│   └── __init__.py
│
├── events/
│   ├── event_bus.py               # Synchronous pub/sub event bus
│   └── __init__.py
│
├── visualization/
│   ├── dashboard.py               # 4×2 Matplotlib GridSpec dashboard (8 panels)
│   └── panels/
│       ├── array_state.py         # Live array bar chart
│       ├── bucket_fill.py         # Per-bucket fill levels
│       ├── error_dist.py          # Prediction error distribution
│       ├── input_dist.py          # Input data distribution histogram
│       ├── metrics.py             # Real-time comparisons / elapsed time
│       ├── model_training.py      # Animated CDF model fitting
│       ├── phase_log.py           # Phase change event log
│       └── recursion_tree.py      # Live recursion tree
│
├── web_viz/
│   ├── server.py                  # Lightweight HTTP server + /api/trace endpoint
│   ├── recording_bus.py           # EventBus that records the full event trace
│   └── static/
│       ├── index.html
│       ├── app.js                 # Browser-side step-through visualization
│       └── style.css
│
└── benchmarks/
    ├── compare.py                 # LearnedSort vs sorted() vs np.sort()
    └── __init__.py
```

---

## Getting Started

### Prerequisites

- Python 3.9+
- pip

### Installation

```bash
git clone https://github.com/your-username/ai-based-sorting.git
cd ai-based-sorting
pip install -r requirements.txt
```

### Run the Live Dashboard

```bash
python main.py --n 500 --distribution normal --speed slow
```

The Matplotlib dashboard will open and animate the algorithm in real time across 8 panels.

**All CLI options:**

| Flag | Default | Description |
|---|---|---|
| `--n` | `500` | Number of elements to sort |
| `--distribution` | `normal` | Input distribution (see below) |
| `--sample_rate` | `0.1` | Fraction of data sampled for CDF training |
| `--max_depth` | `4` | Max recursion depth before fallback to `sorted()` |
| `--speed` | `slow` | Animation speed: `fast` / `slow` / `step` |
| `--overflow_multiplier` | `1.5` | Bucket capacity multiplier |
| `--seed` | `42` | Random seed for reproducibility |

**Supported distributions:** `uniform`, `normal`, `bimodal`, `exponential`, `nearly_sorted`, `reverse_sorted`

### Run the Web Visualizer

```bash
python -m web_viz.server --n 200 --distribution normal
```

Opens `http://localhost:8080` in your browser. The server runs the algorithm, captures the full event trace, and serves it to a JavaScript frontend where you can step through every phase interactively.

### Run Benchmarks

```bash
python -m benchmarks.compare
```

Outputs a table comparing LearnedSort against Python's `sorted()` and `numpy.sort()` across four distributions and five input sizes (100 – 5,000 elements).

---

## Architecture

### EventBus (Pub/Sub Decoupling)

The algorithm is fully decoupled from its visualization through a synchronous publish/subscribe `EventBus`. The algorithm emits named events (`phase_change`, `element_assigned`, `model_trained`, `bucket_complete`, etc.) at each meaningful step. Dashboard panels subscribe to only the events they need, making it trivial to swap or extend the visualization without touching the core algorithm.

### CDFModel (Linear Regression)

`CDFModel` fits a degree-1 polynomial via `numpy.polyfit` over the empirical CDF of a random sample. Given a value `x`, it predicts a normalized position `p ∈ [0, 1]`, which is then scaled to a bucket index. The model also computes R² for live display during training animation.

### BucketManager (Overflow Handling)

Each bucket has a fixed capacity computed as `ceil(n / num_buckets × overflow_multiplier)`. Elements that exceed a bucket's capacity are redirected to an overflow list and merged back after recursive sorting completes.

---

## Visualization Panels

The live dashboard is a `4×2` Matplotlib grid with 8 simultaneous panels:

| Panel | Description |
|---|---|
| Input Distribution | Histogram of the raw input data |
| CDF Model Training | Animated scatter + regression line fit |
| Bucket Fill Levels | Bar chart of per-bucket occupancy |
| Array State | Live bar chart of element positions |
| Recursion Tree | Growing tree of recursive calls |
| Prediction Error | Distribution of bucket prediction errors |
| Metrics | Real-time comparisons, overflow count, elapsed time |
| Phase Log | Timestamped log of algorithm phases |

---

## Dependencies

```
numpy >= 1.24
matplotlib >= 3.8
seaborn >= 0.13
scikit-learn >= 1.3
scipy >= 1.11
```

---

## License

MIT
