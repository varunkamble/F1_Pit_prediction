## Concepts Explained

### AUC

AUC measures how well the model ranks positive examples above negative examples.
The exact probability is less important than the ordering of predictions.

### Out-of-Fold Predictions

Out-of-fold predictions are generated for rows that the model did not use during
training. This gives a realistic estimate of model performance and prevents the
stacking model from learning from overly optimistic predictions.

### Stacking

Stacking combines several base models using a second model called a meta-model.
Here, 99 base models produced predictions, and logistic regression learned how to
combine them.

### Logits

A logit converts a probability into a value that is easier for logistic regression
to use:

$$
\operatorname{logit}(p) = \log\left(\frac{p}{1-p}\right)
$$

A probability of `0.5` has a logit of `0`; probabilities below `0.5` have negative
logits, and probabilities above `0.5` have positive logits.

### Model Diversity

Model diversity means that models make different predictions or mistakes. A weaker
model can improve an ensemble if it discovers patterns that stronger models miss.

This is why models such as factorization machines, kernels, sequence models, and
graph models were retained even when their individual AUC was lower.

### Correlated Predictions

If two models produce almost identical rankings, combining them adds little new
information. The solution therefore measured prediction correlations and favored
some less-correlated models.

### Regularization

Regularization prevents the meta-model from relying too heavily on individual base
models. L2 regularization was used because many base models were highly correlated.

### Calibration

Calibration describes whether predicted probabilities match real frequencies.
The stack was overconfident in its probability values, but this did not directly
hurt AUC because AUC depends on ranking rather than probability calibration.

### Feature Engineering

Feature engineering creates new variables from existing data. The experiments used
frequency encoding, target encoding, arithmetic interactions, quantile-rank
features, categorical variants, and sequence features.

Some features improved individual models. Others were kept because they produced
different predictions and increased ensemble diversity.

### Target Encoding

Target encoding replaces a category with a statistic based on the target, such as
the historical pit-stop rate for a driver. It must be calculated separately inside
each training fold to prevent target leakage.

### Distribution Drift

Distribution drift occurs when the test data differs from the training data.
Prediction distributions were compared between training and test data. A few of the
most diverse models showed differences in their upper-tail predictions.

### Rank Averaging

Rank averaging converts predictions to ranks before combining them. This removes
differences in probability scale and focuses only on ordering, which is appropriate
for an AUC competition.

```python
from scipy.stats import rankdata

rank_avg = 0.5 * (
    rankdata(hc) / len(hc) +
    rankdata(ls) / len(ls)
)