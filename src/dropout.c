/**
 * @file dropout.c
 * @brief The dropout layer: what it owns, and the forward and the backward pass.
 */

#include <float.h>
#include <limits.h>
#include <math.h>
#include <stddef.h>
#include <string.h>
#include <allocator.h>
#include "../include/dropout.h"

/**
 * What the library assumes about the machine. A compiler that has it otherwise
 * stops here with the message.
 */
_Static_assert(INT_MAX == 2147483647, "libdropout needs an int of 32 bits: it counts the features");
_Static_assert(DBL_MANT_DIG == 53 && DBL_MAX_EXP == 1024, "libdropout needs the usual double of 64 bits (IEEE 754): its results depend on how that rounds");

/**
 * What the latest forward pass did, which the backward pass follows.
 */
enum latest_pass {

  /**
   * There was none, or it was refused.
   */
  LATEST_PASS_MISSING = 0,

  /**
   * It handed its input on as it was.
   */
  LATEST_PASS_UNCHANGED,

  /**
   * It dropped the values that the mask doesn't keep.
   */
  LATEST_PASS_MASKED,
};

/** {@inheritdoc} */
struct dropout {

  /**
   * The number of values of a pass.
   *
   * @var int features.
   */
  int features;

  /**
   * The probability to drop a value, in [0, 1).
   *
   * @var double rate.
   */
  double rate;

  /**
   * What the latest forward pass did.
   *
   * @var enum latest_pass latest_pass.
   */
  enum latest_pass latest_pass;

  /**
   * One number per feature: 1 when the value is kept, 0 when it is dropped. It is filled
   * when latest_pass is LATEST_PASS_MASKED.
   *
   * @var double *mask.
   */
  double *mask;
};

/**
 * Tell whether a number is in [0, 1), as a rate and a random number have to be. NaN fails
 * both comparisons.
 *
 * @param double number
 *   The number.
 *
 * @return int
 *   1 when it is; otherwise 0.
 */
static int is_below_one(double number) {
  return number >= 0.0 && number < 1.0;
}

/** {@inheritdoc} */
struct dropout *dropout_create(int features, double rate) {
  if (features <= 0 || !is_below_one(rate)) {
    return NULL;
  }
  struct dropout *dropout = allocator_allocate(1, sizeof(*dropout));
  if (dropout == NULL) {
    return NULL;
  }
  // The allocator refuses a size that no size_t can hold.
  dropout->mask = allocator_allocate_zeroed((size_t)features, sizeof(double));
  if (dropout->mask == NULL) {
    allocator_free(dropout);
    return NULL;
  }
  dropout->features = features;
  dropout->rate = rate;
  dropout->latest_pass = LATEST_PASS_MISSING;
  return dropout;
}

/** {@inheritdoc} */
void dropout_destroy(struct dropout *dropout) {
  if (dropout == NULL) {
    return;
  }
  allocator_free(dropout->mask);
  allocator_free(dropout);
}

/** {@inheritdoc} */
int dropout_features(const struct dropout *dropout) {
  if (dropout == NULL) {
    return 0;
  }
  return dropout->features;
}

/** {@inheritdoc} */
double dropout_rate(const struct dropout *dropout) {
  if (dropout == NULL) {
    return NAN;
  }
  return dropout->rate;
}

/**
 * Tell whether a pass can read one array and write the other one. Both are there, and they
 * share no memory, or they are the same array: each result needs only the value in its own
 * place.
 *
 * @param const struct dropout *dropout
 *   The dropout, for the size of the arrays.
 * @param const double *values
 *   The values that the pass reads.
 * @param const double *results
 *   The place for its results.
 *
 * @return int
 *   1 when it can; otherwise 0.
 */
static int are_arrays_allowed(const struct dropout *dropout, const double *values, const double *results) {
  if (values == NULL || results == NULL) {
    return 0;
  }
  size_t size = (size_t)dropout->features * sizeof(double);
  return values == results || !allocator_blocks_overlap(values, size, results, size);
}

/**
 * Copy one value per feature. Both arrays can be the same one.
 *
 * @param const struct dropout *dropout
 *   The dropout.
 * @param const double *values
 *   The values.
 * @param double *results
 *   The place for the copies.
 */
static void copy_values(const struct dropout *dropout, const double *values, double *results) {
  memmove(results, values, (size_t)dropout->features * sizeof(double));
}

/**
 * Draw a new mask, one number per feature and in their order. A value is kept when its number
 * isn't below the rate.
 *
 * @param struct dropout *dropout
 *   The dropout, whose mask is written.
 * @param double (*uniform)(void *state)
 *   The caller's generator.
 * @param void *state
 *   The state of the generator.
 *
 * @return int
 *   0 on success; 1 when the generator gave a number outside of [0, 1).
 *
 * @see https://jmlr.org/papers/v15/srivastava14a.html
 *   Srivastava et al., 2014, section 4.
 */
static int draw_mask(struct dropout *dropout, double (*uniform)(void *state), void *state) {
  for (int i = 0; i < dropout->features; i++) {
    double draw = uniform(state);
    if (!is_below_one(draw)) {
      return 1;
    }
    dropout->mask[i] = (draw >= dropout->rate) ? 1.0 : 0.0;
  }
  return 0;
}

/**
 * Drop the values that the mask doesn't keep, and scale the others up, so that the expected
 * value of each one stays the same. Both passes need it, because the output is linear in the
 * input.
 *
 * @param const struct dropout *dropout
 *   The dropout, with a mask.
 * @param const double *values
 *   The values, one per feature.
 * @param double *results
 *   The place for the results, one per feature.
 *
 * @see https://jmlr.org/papers/v15/srivastava14a.html
 *   Srivastava et al., 2014, section 10.
 */
static void scale_kept_values(const struct dropout *dropout, const double *values, double *results) {
  double scale = 1.0 / (1.0 - dropout->rate);
  for (int i = 0; i < dropout->features; i++) {
    double value = values[i];
    // Not a product with the mask: 0 times infinity is NaN, and a dropped value is 0.
    double kept = (dropout->mask[i] == 1.0) ? value : 0.0;
    results[i] = kept * scale;
  }
}

/** {@inheritdoc} */
int dropout_forward_training(struct dropout *dropout, const double *input, double *output, double (*uniform)(void *state), void *state) {
  if (dropout == NULL) {
    return 1;
  }
  if (dropout->rate == 0.0) {
    return dropout_forward_evaluation(dropout, input, output);
  }
  // Each refusal leaves this behind, so no backward pass can follow the pass before.
  dropout->latest_pass = LATEST_PASS_MISSING;
  if (uniform == NULL || !are_arrays_allowed(dropout, input, output)) {
    return 1;
  }
  if (draw_mask(dropout, uniform, state) != 0) {
    return 1;
  }
  scale_kept_values(dropout, input, output);
  dropout->latest_pass = LATEST_PASS_MASKED;
  return 0;
}

/** {@inheritdoc} */
int dropout_forward_evaluation(struct dropout *dropout, const double *input, double *output) {
  if (dropout == NULL) {
    return 1;
  }
  // A refusal leaves this behind, so no backward pass can follow the pass before.
  dropout->latest_pass = LATEST_PASS_MISSING;
  if (!are_arrays_allowed(dropout, input, output)) {
    return 1;
  }
  copy_values(dropout, input, output);
  dropout->latest_pass = LATEST_PASS_UNCHANGED;
  return 0;
}

/** {@inheritdoc} */
int dropout_backward(const struct dropout *dropout, const double *d_output, double *d_input) {
  if (dropout == NULL || dropout->latest_pass == LATEST_PASS_MISSING) {
    return 1;
  }
  if (!are_arrays_allowed(dropout, d_output, d_input)) {
    return 1;
  }
  if (dropout->latest_pass == LATEST_PASS_MASKED) {
    scale_kept_values(dropout, d_output, d_input);
  } else {
    copy_values(dropout, d_output, d_input);
  }
  return 0;
}
