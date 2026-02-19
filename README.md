# Learning L2 Regularization During Training — PyData Denver (2017)

Materials for a technical talk presented at PyData Denver in May 2017
on joint optimization of regression weights and regularization strength.

## Topic

The presentation focused on a method for jointly learning regression weights and
the L2 regularization strength during training. This was positioned against
common grid-search workflows that require training many separate models to tune
the penalty term.

## Audience

The session was designed for practicing data scientists and analysts who use
regression models and want a more efficient approach to hyper-parameter
selection in day-to-day modeling work.

## Contribution

The core contribution was a single-pass alternative to traditional L2 tuning:
the model learns the regularization parameter at the same time as model
weights. This approach reduces repeated training runs and lowers the practical
cost of tuning.

## Format

The talk combined presentation slides with live coding to walk through both the
conceptual rationale and a working implementation of the method.

## Status

This repository is preserved as historical presentation material from the May
2017 PyData Denver talk by Jason Cherry.
