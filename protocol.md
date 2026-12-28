# Fixed-input training pilot

## Decision

Keep a research direction only if it can reduce held-out log loss at comparable CPU time against credible cheaper alternatives on independent problems. A faster loop or lower cost than finite differences is insufficient. This pilot can demonstrate a mechanism and identify failure cases. It cannot establish novelty, GPU speed or a general speedup.

## Design

Use 80 full-batch gradient steps (step size 0.1), 32 tanh units, a softmax head with bias and no hidden bias. All methods share the same initialization, first ten steps and preprocessing. The training inputs are fixed. Standardize features on training rows and multiply by 8 divided by the square root of the feature count. Initialize both weight matrices with independent Gaussian entries of standard deviations 1/8 and 1/sqrt(32).

Use seeds 0 through 4 for splits and initial weights. Report all four problems. Breast cancer and ten-class digits use stratified 80/20 splits. Quadratic digits uses the same rows with all pairwise products and squares and counts as a second representation, not a second independent dataset. Use the official subject split for UCI HAR (phone activity), varying only initialization. No tuning on these test sets. Seeds measure repeatability here, not population uncertainty.

Measure single-thread CPU elapsed time from cloning initial weights through materializing final weights, including basis construction, warm-up and caching. Exclude common loading, feature generation, preprocessing and evaluation. Use three shuffled blocks per seed. Compare median time within seed, then take medians across seeds. Report mean log loss and accuracy across seeds. The cache size counts extra persistent tensors, excluding training inputs, ordinary weights, transient SVD workspace and gradients.

## Comparators and exploratory extension

The original pilot uses 80 or 40 ordinary steps, freezing after step 10, two random directions in weight space, the top two input principal components, the warm-up displacement alone and the top two directions from actual gradients. One smoke run on seed 0 suggested the two-direction restriction was costly. Add a basis spanning all columns of the warm-up displacement, with coefficients free for each hidden unit. Compare with input PCA and a random subspace of matching maximum width and a basis from uncentered class sums. The latter checks whether labels alone explain the gain. Both class sums and PCA use training rows only. Also measure an ordinary training run with steps chosen by multiplying 80 by the ratio of cached to ordinary training time (separate three-run calibration for the warm-up span), using no test scores. Show actual time differences. These comparisons are exploratory.

## Optimizer check and a fresh problem

After seeing the pilot, compare the warm-up span with ordinary training, class sums and input PCA at comparable training time on HAR and on a new problem, UCI ISOLET with its official speaker split. Include ordinary 80-step training as a reference. Use five fresh initialization seeds 5–9. For each method select the learning rate (0.1 or 0.3) and momentum (0 or 0.9) by minimum validation cross-entropy, refitting on all training data. Reserve the last five distinct training participants by ID in HAR and the last group of training speakers in ISOLET for validation. Fit preprocessing separately on the training portion. Project momentum into the learned basis at step ten.

Calibrate budgets on the entire official training split, including the rows and labels later used for validation. Use only elapsed times to set the budgets. Discard the fitted weights and keep test rows out of calibration. Estimate 80-step times by the median of three runs with momentum 0.9 at rate 0.1 and scale steps in proportion to the warm-up span time, with a minimum of 11 steps. Each fixed-basis method switches to cached updates after ten ordinary steps. Report observed timings, since these are approximate matches. Also report training-time results separately from the cost of choosing hyperparameters. The primary comparison is paired test cross-entropy between the warm-up span and time-matched ordinary training. Preserve every seed, even if this check overturns the pilot. Keep the methods fixed within this check. The following explorations reuse the same test sets.

## One exploratory refresh test

The optimizer check favored ordinary training in every pair. The warm-up span may be stale. Use exactly one refresh schedule on HAR and ISOLET, five new initializations (10–14), same split and validation choices. Every ten steps, compute the full gradient and form a basis spanning its columns and the incoming momentum columns. Ten is the previous warm-up length and the geometric sum of weights in momentum 0.9. Do not search for another period. Update in those coordinates, folding both the weights and velocity back into the original space at the next boundary. Include every refresh in the timing. Compare again with time-matched full training, full 80-step training and the fixed warm-up span. Budget for 80 refresh-method steps. Test against normal gradient descent at full span. Since this is a follow-up on the same test sets, treat any win as exploratory.

## Learning-rate sensitivity

All ISOLET fits in the refresh comparison selected 0.3, the upper end of the initial grid. Repeat the refresh comparison with learning rates 0.1, 0.3, 1 and 3, initialization seeds 15–19 and the same momentum choices. Keep the original results. This is a check for dependence on optimizer tuning. Use the wider grid for the decision. Do not count the rerun as another independent dataset.
