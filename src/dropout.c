/**
 * @file dropout.c
 * @brief The dropout layer: what it owns, and the forward and the backward pass.
 */

#include <float.h>
#include <limits.h>
#include <stddef.h>
#include <allocator.h>
#include "../include/dropout.h"

/**
 * What the library assumes about the machine. A compiler that has it otherwise
 * stops here with the message.
 */
_Static_assert(INT_MAX == 2147483647, "libdropout needs an int of 32 bits: it counts the features");
_Static_assert(DBL_MANT_DIG == 53 && DBL_MAX_EXP == 1024, "libdropout needs the usual double of 64 bits (IEEE 754): its results depend on how that rounds");

/**
 * Tell whether a rate is in [0, 1). A rate of 1 would divide by 1 - rate = 0.
 *
 * @param double rate
 *   The rate.
 *
 * @return int
 *   1 when it is; otherwise 0, also for NaN.
 */
static int is_rate_valid(double rate) {
  return rate >= 0.0 && rate < 1.0;
}

/** {@inheritdoc} */
struct dropout *dropout_create(int features, double rate) {
  if (features <= 0 || !is_rate_valid(rate)) {
    return NULL;
  }
  struct dropout *dropout = allocator_allocate(1, sizeof(*dropout));
  if (dropout == NULL) {
    return NULL;
  }
  // The allocator refuses a size that no size_t can hold.
  dropout->mask = allocator_allocate((size_t)features, sizeof(double));
  if (dropout->mask == NULL) {
    allocator_free(dropout);
    return NULL;
  }
  dropout->features = features;
  dropout->rate = rate;
  for (int i = 0; i < features; i++) {
    dropout->mask[i] = 0.0;
  }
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

/**
 * Tell whether a pass drops values. The evaluation doesn't, and neither does a rate of 0: such
 * a pass hands every value on as it is.
 *
 * @param const struct dropout *dropout
 *   The dropout.
 * @param int is_training
 *   0 for the evaluation; any other number for the training.
 *
 * @return int
 *   1 when it does; otherwise 0.
 */
static int drops_values(const struct dropout *dropout, int is_training) {
  return is_training != 0 && dropout->rate != 0.0;
}

/**
 * Copy the values of one array to another one.
 *
 * @param const double *from
 *   The values.
 * @param double *to
 *   The place for the copies.
 * @param int count
 *   The number of values.
 */
static void copy_values(const double *from, double *to, int count) {
  for (int i = 0; i < count; i++) {
    to[i] = from[i];
  }
}

/**
 * Draw a new mask, one number per feature and in their order. A value is kept when its number
 * isn't below the rate.
 *
 * @param struct dropout *dropout
 *   The dropout, whose mask is written.
 * @param double (*uniform)(void *state)
 *   The caller's generator, which gives numbers in [0, 1).
 * @param void *state
 *   The state of the generator.
 *
 * @see https://jmlr.org/papers/v15/srivastava14a.html
 *   Srivastava et al., 2014, section 4.
 */
static void draw_mask(struct dropout *dropout, double (*uniform)(void *state), void *state) {
  for (int i = 0; i < dropout->features; i++) {
    double draw = uniform(state);
    dropout->mask[i] = (draw >= dropout->rate) ? 1.0 : 0.0;
  }
}

/**
 * Drop the values that the mask doesn't keep, and scale the others up, so that the expected
 * value of each one stays the same.
 *
 * Both passes need it: the output is linear in the input, so the gradient takes the same way.
 *
 * @param const struct dropout *dropout
 *   The dropout, with the mask of the latest forward pass.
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
    double kept = values[i] * dropout->mask[i];
    results[i] = kept * scale;
  }
}

/** {@inheritdoc} */
int dropout_forward(struct dropout *dropout, const double *input, double *output, int is_training, double (*uniform)(void *state), void *state) {
  if (dropout == NULL || input == NULL || output == NULL) {
    return 1;
  }
  if (!drops_values(dropout, is_training)) {
    copy_values(input, output, dropout->features);
    return 0;
  }
  if (uniform == NULL) {
    return 1;
  }
  draw_mask(dropout, uniform, state);
  scale_kept_values(dropout, input, output);
  return 0;
}

/** {@inheritdoc} */
int dropout_backward(const struct dropout *dropout, const double *d_output, double *d_input, int is_training) {
  if (dropout == NULL || d_output == NULL || d_input == NULL) {
    return 1;
  }
  if (!drops_values(dropout, is_training)) {
    copy_values(d_output, d_input, dropout->features);
    return 0;
  }
  scale_kept_values(dropout, d_output, d_input);
  return 0;
}
