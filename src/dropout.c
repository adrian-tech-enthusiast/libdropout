#include <stdio.h>
#include <stdlib.h>
#include <stdint.h>
#include "../include/dropout.h"

/**
 * {@inheritdoc}
 */
struct dropout *dropout_create(int features, double rate) {
  // The rate must be in [0, 1): a rate of 1 would divide by 1 - rate = 0.
  // The conjunction also rejects NaN, which fails both comparisons.
  int rate_is_valid = (rate >= 0.0) && (rate < 1.0);
  if (features <= 0 || !rate_is_valid) {
    fprintf(stderr, "Error: dropout needs positive features and a rate in [0, 1), got features %d and rate %f.\n", features, rate);
    return NULL;
  }

  // Allocate the dropout object.
  struct dropout *dropout = (struct dropout *)malloc(sizeof(struct dropout));
  if (dropout == NULL) {
    fprintf(stderr, "Error: could not allocate the dropout.\n");
    return NULL;
  }

  // The number of mask values, checked against the allocation size limit.
  size_t mask_count = (size_t)features;
  if (mask_count > SIZE_MAX / sizeof(double)) {
    fprintf(stderr, "Error: the dropout would need more memory than addressable.\n");
    free(dropout);
    return NULL;
  }

  // Allocate the mask.
  dropout->mask = (double *)malloc(mask_count * sizeof(double));
  if (dropout->mask == NULL) {
    fprintf(stderr, "Error: could not allocate the dropout's mask.\n");
    free(dropout);
    return NULL;
  }

  // Init dropout object properties: the dimensions, the rate, and the mask
  // zero-filled; every training forward overwrites the whole mask before the
  // backward reads it.
  dropout->features = features;
  dropout->rate = rate;
  for (size_t i = 0; i < mask_count; i++) {
    dropout->mask[i] = 0.0;
  }

  // The dropout is ready.
  return dropout;
}

/**
 * {@inheritdoc}
 */
void dropout_destroy(struct dropout *dropout) {
  // Nothing to free for a NULL pointer.
  if (dropout == NULL) {
    return;
  }

  // Free the children first, then the struct itself.
  free(dropout->mask);
  dropout->mask = NULL;
  free(dropout);
}

/**
 * {@inheritdoc}
 */
int dropout_forward(struct dropout *dropout, const double *input, double *output, int is_training, double (*uniform)(void *state), void *state) {
  // Validate the pointers.
  if (dropout == NULL || input == NULL || output == NULL) {
    fprintf(stderr, "Error: a pointer is NULL in dropout_forward().\n");
    return 1;
  }

  // At eval, or at rate 0, nothing is dropped and nothing is drawn.
  if (is_training == 0 || dropout->rate == 0.0) {
    for (int i = 0; i < dropout->features; i++) {
      output[i] = input[i];
    }
    return 0;
  }

  // Training with a nonzero rate needs the caller's generator.
  if (uniform == NULL) {
    fprintf(stderr, "Error: generator pointer is NULL in dropout_forward().\n");
    return 1;
  }

  // The inverted-dropout scaling keeps the expected value of every element:
  // the kept elements carry 1 / (1 - rate), and the rest are zero.
  double scale = 1.0 / (1.0 - dropout->rate);

  // Draw one value per feature, in order: keep the element when the draw is
  // at or above the rate, drop it below.
  for (int i = 0; i < dropout->features; i++) {
    double draw = uniform(state);
    if (draw >= dropout->rate) {
      dropout->mask[i] = 1.0;
    } else {
      dropout->mask[i] = 0.0;
    }
    double kept = input[i] * dropout->mask[i];
    output[i] = kept * scale;
  }

  // The forward pass is done; the backward reuses the mask it cached.
  return 0;
}

/**
 * {@inheritdoc}
 */
int dropout_backward(struct dropout *dropout, const double *d_output, double *d_input, int is_training) {
  // Validate the pointers.
  if (dropout == NULL || d_output == NULL || d_input == NULL) {
    fprintf(stderr, "Error: a pointer is NULL in dropout_backward().\n");
    return 1;
  }

  // At eval, or at rate 0, the gradient passes through unchanged.
  if (is_training == 0 || dropout->rate == 0.0) {
    for (int i = 0; i < dropout->features; i++) {
      d_input[i] = d_output[i];
    }
    return 0;
  }

  // The same scaling the forward applied, through the mask of the latest
  // forward: the dropout is linear in its input, so the gradient is the
  // input times the kept-or-dropped mask over the scaling.
  double scale = 1.0 / (1.0 - dropout->rate);
  for (int i = 0; i < dropout->features; i++) {
    double kept = d_output[i] * dropout->mask[i];
    d_input[i] = kept * scale;
  }

  // The backward pass is done.
  return 0;
}
