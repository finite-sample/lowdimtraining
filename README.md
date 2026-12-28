# How much of a neural network's first layer do we need to train?

When the inputs stay fixed, we can reuse much of the first layer's work. On two classification problems,
refreshing the directions of the weight updates every ten steps cut the time for 80 training steps by
about a third. **Stopping ordinary training earlier gave similar predictions in about the same time.**
The choice depends on the training budget and the cost of getting a prediction wrong.

## What happened

I trained the same 32-unit network with the same initial weights for each comparison. The two datasets are
[phone activity recognition](https://archive.ics.uci.edu/dataset/240/human+activity+recognition+using+smartphones)
(561 features) and [spoken letters](https://archive.ics.uci.edu/dataset/54/isolet) (617 features). Both
use UCI's held-out participants. Lower log loss means the predicted probabilities assigned more probability
to the correct labels on average.

| Task | Training | Steps | Fit time (ms) | Log loss | Accuracy |
|---|---|---:|---:|---:|---:|
| Phone activity | Ordinary | 80 | 145.7 | 0.1679 | 93.74% |
| | Ordinary, shorter run | 52 | 96.9 | 0.1698 | 93.58% |
| | Fixed directions | 86 | 91.7 | 0.2054 | 91.89% |
| | Refreshed directions | 80 | 92.1 | 0.1682 | 93.70% |
| Spoken letters | Ordinary | 80 | 154.8 | 0.1985 | 94.25% |
| | Ordinary, shorter run | 53 | 102.3 | 0.2128 | 93.57% |
| | Fixed directions | 85 | 99.3 | 0.2260 | 93.46% |
| | Refreshed directions | 80 | 99.3 | 0.2088 | 93.83% |

[All runs behind the table](wider.csv) · [Protocol and sequence of decisions](protocol.md)

Steps and fit times are medians. Each fit time includes all updates, basis construction, caching and
conversion back to ordinary weights. I took the median of three timings per initialization and then the
median over five initializations on one CPU thread of an Apple M4. The two predictive measures are means
over the five initializations. The shorter runs use a step count chosen from training times alone.
Loading, common preprocessing, timing calibration, validation and evaluation are outside the fit clock.

The refreshed method beat the shorter ordinary run on log loss in three of five starts on each task.
For spoken letters the difference ranged from −0.0139 to +0.0031. Including validation to choose the
learning rate and momentum, the shorter ordinary run took 576 versus 631 ms on phone activity and
645 versus 703 ms on spoken letters. The five starts share a test set and measure sensitivity to
initialization. These experiments do not establish a general speed advantage.

## Which work disappears?

Write the input matrix as X and the first-layer weights as W. Ordinarily each step forms XW on the
forward pass and XᵀD on the backward pass, where D is the loss derivative with respect to XW.

The [implementation](refresh.py) starts a block with a full gradient. QR factorization gives orthonormal
columns Q spanning that gradient and the incoming momentum. Inside the block the weights are W₀ + QC.
Only the small coefficient matrix C changes in the first layer. Cache A = XW₀ and Z = XQ once. Then

```text
first-layer output before activation    A + ZC
gradient with respect to C              ZᵀD
first-layer update direction            Q Qᵀ XᵀD
```

The first update is exact because the initial gradient and incoming momentum are in the span of Q.
Later updates omit the part of the gradient perpendicular to that span. At a refresh the code folds the
weights and momentum back into the original coordinates. The network used for prediction needs no cache.

For n observations, d input features, h hidden units and r basis vectors, the two large products in an
ordinary step take about 2ndh multiply-adds. In an inner step they take about 2nrh. Each block still pays
for the full gradient, QR, XQ, and folding the updates back. The two cached arrays occupy n(h + r)
numbers. Narrow inputs offer little room for savings. Changing inputs invalidate the cache, which limits
the method to fixed features or the first trainable layer above a frozen representation.

## What changed the conclusion?

1. The [original notebooks](archive/) compared against numerical differentiation or timed different
   amounts of work. Neither can measure savings against ordinary backpropagation.
2. In the [pilot](runs.csv), a fixed basis learned from the first ten updates looked promising on wide
   inputs. On unexpanded digits, ordinary training already took just 18 ms. Expanding digits to 2,144
   features made the cache look faster relative to the wider network, but the small ordinary network
   was both faster and more accurate.
3. After selecting the learning rate and momentum on [validation data](check.csv), time-matched
   ordinary training beat the fixed basis on log loss in all ten paired fits. The fixed basis uses the
   columns of the weight change over the first ten steps.
4. [Refreshing the basis](refresh.csv) improved on the fixed approach. Every spoken-letter run chose
   the highest learning rate offered. [Widening the grid](wider.csv) with fresh initializations narrowed
   the spoken-letter advantage over the shorter ordinary run. We used the same test sets throughout
   this exploration.

## Related work

[Sequential subspace optimization](https://optimization-online.org/2005/10/1235/) uses gradients and
earlier directions to restrict the search. [DLDR](https://arxiv.org/abs/2103.11154) learns small
subspaces from training trajectories. [LoRA-FA](https://arxiv.org/abs/2308.03303) freezes a projection
and learns coefficients. [GaLore](https://proceedings.mlr.press/v235/zhao24s.html) projects gradients
to reduce optimizer memory. Here the empirical question is whether reusing the projected inputs across
steps saves enough time to justify restricting first-layer updates. The experiment makes no priority claim.

## Reproduce

Python 3.14.7 on macOS produced the recorded runs. The tests also run in a standard Python 3.13 container
with `make ci-docker`. The ISOLET reader needs `gzip` with Unix compress support.

```bash
python -m pip install -r requirements.txt pytest
python -m pytest -q
python summarize.py

mkdir -p local
curl -fL 'https://archive.ics.uci.edu/static/public/240/human+activity+recognition+using+smartphones.zip' -o local/har.zip
curl -fL 'https://archive.ics.uci.edu/static/public/54/isolet.zip' -o local/isolet.zip
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1
python verify_fits.py local/har.zip local/isolet.zip wider.csv
python pilot.py local/har.zip local/runs.csv
python optimizer_check.py local/har.zip local/isolet.zip local/check.csv
python optimizer_check.py --refresh local/har.zip local/isolet.zip local/refresh.csv
python optimizer_check.py --refresh --wider local/har.zip local/isolet.zip local/wider.csv
python summarize.py local/wider.csv
```

The optional replay checks saved choices to within 0.000001 on the original hardware. Different math
libraries can change the last digits or the basis produced by QR. The scripts verify the input archives by SHA-256, refuse to overwrite existing outputs and flush each fit
to disk. Timing-based step counts and predictions can vary by machine. In the pilot, `full` means 80
ordinary steps. The time-matched ordinary run (`matched`) took 36 to 82 steps, depending on the task
and initialization. In the three optimizer studies, `full` is the
time-matched comparison and `full80` always uses 80 steps. The `wins` column compares each method's
log loss to `full` on the same seed. The tests compare cached updates against an independent implementation
that materializes and projects the full gradient at every step.
