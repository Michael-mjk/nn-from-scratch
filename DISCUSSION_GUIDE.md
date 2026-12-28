# Discussion guide (lab session)

## Section 1 - Forward propagation
* One layer: `z = a_prev · W + b`, then `a = f(z)`. Output: linear (regression) or softmax (classification).
* Activations: ReLU `max(0,z)`, sigmoid `1/(1+e^-z)`, tanh, Leaky ReLU.
* **Q: Why do we need an activation function?** Without it, stacked layers collapse into one linear map.
* **Q: Why did some ReLU neurons show 0?** ReLU outputs 0 for negative `z` (the neuron is "off" for this input).
* **Q: Why softmax?** It turns the outputs into probabilities that sum to 1.

## Section 2 - Loss, backprop, update
* Example loss: regression `½(ŷ−y)²`; classification `−log p(true class)`. Cost = mean over the dataset.
* Backprop = chain rule from the output back: `dZ_out = (ŷ − y)/m`, `dW = A_prevᵀ·dZ`, `dA_prev = dZ·Wᵀ`, `dZ_prev = dA_prev ⊙ f'(Z_prev)`.
* Update: `W ← W − lr·dW`.
* **Gradient check:** `(J(w+ε) − J(w−ε)) / 2ε` must match backprop; our relative error is about 1e-9.
* **Learning rates:** too small → slow; too large → cost oscillates / explodes (the third default rate diverges on purpose).
* **Q: Why is the numerical gradient not used for training?** It needs two forward passes per parameter - far too slow.

## Section 3 - Regularization
* Overfitting: training loss falls, validation loss rises (small noisy training set + big network).
* L2 shrinks all weights; L1 pushes many weights to exactly 0 (sparsity).
* Weight decay is L2 applied in the update step (identical to L2 for plain gradient descent, different for Adam).
* Dropout trains an "ensemble" of thinned networks and stops neurons from co-adapting.
* **Choosing the strength:** train for several values, pick the lowest **validation** loss (never the test loss).

## Section 4 - Classification
* 60/20/20 train/validation/test split, features scaled with statistics of the **training set only** (no leakage).
* Validation set → tune and early-stop. Test set → one final honest estimate.
* Early stopping: stop after `patience` epochs without a better validation loss; restore the best weights.
* Confusion matrix: rows = true class, columns = predicted class; the diagonal = correct.
* **Q: Why is accuracy alone not enough?** With imbalanced classes it can look high while a class is ignored → use precision / recall / F1.
