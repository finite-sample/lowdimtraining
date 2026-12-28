# Historical notebooks

The outputs in these notebooks cannot support claims about the cost of neural network training. They are kept here to make the source of the old results inspectable.

* [low-dim-training.ipynb](low-dim-training.ipynb) computes each derivative from two separate loss evaluations. That makes a full step in its digits network cost 4,820 forward evaluations for 2,410 weights and biases. Backpropagation gets the full gradient with a single forward and backward pass. The regression example also puts standardized continuous outcomes into a binary classification loss. Its negative loss ratio has no useful interpretation. The optimizer measures regression fit on its training history, which includes its own predicted derivatives.
* [low-dim-training-2.ipynb](low-dim-training-2.ipynb) times 20 fits against the final 10 of 20. It records flattened weights, computes a basis and never uses it. Both models run the same training algorithm. The digits comparison uses zero versus the rest despite its label. The flattened weights can share storage, so a later update can overwrite earlier snapshots. Both notebooks also fit the scaler on the full sample.

The [current experiment](../README.md) uses backpropagation, train-only preprocessing and end-to-end fit times.
